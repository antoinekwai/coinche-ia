"""High-precision mirror certification and first-lead strategy report."""

import argparse
import concurrent.futures
import math
import multiprocessing as mp
import os
import random
import statistics
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from bench_clean import _distribuer
from entrainer_pli1_pro import _finish_closed_game
from ia_modele_v2 import JoueurIA_V2
from ia_pli1_pro import (
    FICHIER_PLI1_PRO_DEFAUT,
    JoueurPli1Pro,
)
from moteur import (
    COULEURS,
    cartes_jouables,
    equipe_belote,
)
from partie import jouer_donne, phase_annonces
from regles import REGLES_STANDARD


_ROOT = Path(__file__).resolve().parent
_MODEL = Path(FICHIER_PLI1_PRO_DEFAUT)
_CACHE = _ROOT / "dataset_pli1_pro_250k.npz"
_TABLE_SEED = 20261211
_DUEL_SEED = 20000
_TABLE_DEALS = 20_000
_DUEL_DEALS = 10_000
_WORKERS = min(8, os.cpu_count() or 4)
_TABLE_BOTS = None

_ACTION_TYPES = (
    "Atout fort",
    "Petit atout",
    "As ext",
    "Autre",
)


def _check_artifacts():
    if not _MODEL.is_file():
        raise FileNotFoundError(f"Checkpoint Pli1Pro absent: {_MODEL}")
    if not _CACHE.is_file():
        raise FileNotFoundError(f"Cache Pli1Pro absent: {_CACHE}")
    with np.load(_CACHE, allow_pickle=False) as archive:
        expected = {
            "features", "targets", "v2_scores", "decision_ids",
            "deal_ids", "is_lead", "is_coinched", "contract_value",
        }
        missing = expected.difference(archive.files)
        if missing:
            raise ValueError(f"Cache incomplet: {sorted(missing)}")
        if int(archive["dataset_version"]) != 1:
            raise ValueError("Version de cache Pli1Pro incompatible.")
        if int(archive["nb_donnes"]) != 250_000:
            raise ValueError("Le cache n'est pas le dataset 250k attendu.")
        row_count = len(archive["decision_ids"])
        if not (
            len(archive["deal_ids"])
            == len(archive["is_lead"])
            == len(archive["is_coinched"])
            == len(archive["contract_value"])
            == row_count
        ):
            raise ValueError("Tailles incohérentes dans le cache Pli1Pro.")

    with zipfile.ZipFile(_CACHE) as bundle:
        if "features.npy" not in bundle.namelist():
            raise ValueError("Le cache n'a pas de matrice features.")
    print(
        f"Cache existant vérifié sans régénération: 250 000 donnes, "
        f"{row_count:,} candidats; checkpoint: {_MODEL.name}.",
        flush=True,
    )


def _reset_bot(bot):
    bot.historique = []
    bot.encheres = []
    bot.belote_declaree = None
    if hasattr(bot, "last_scores"):
        bot.last_scores = None


def _duel_worker_init(model_path):
    torch.set_num_threads(1)
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Checkpoint Pli1Pro absent: {model_path}")


def _margin(result, team):
    if result is None:
        return 0.0
    return float(result["scores"][team] - result["scores"][1 - team])


def _duel_chunk(task):
    indices, seed_base, model_path = task
    players_pro = [
        JoueurPli1Pro(fichier_pli1_pro=model_path),
        JoueurPli1Pro(fichier_pli1_pro=model_path),
    ]
    players_v2 = [JoueurIA_V2(), JoueurIA_V2()]
    reports = []
    for index in indices:
        hands = _distribuer(random.Random(seed_base + index))
        dealer = index % 4
        for bot in (*players_pro, *players_v2):
            _reset_bot(bot)

        random.seed(seed_base + 2 * index)
        outbound = jouer_donne(
            dealer,
            [players_pro[0], players_v2[0], players_pro[1], players_v2[1]],
            dict(REGLES_STANDARD),
            mains=hands,
        )
        margin_outbound = _margin(outbound, 0)

        for bot in (*players_pro, *players_v2):
            _reset_bot(bot)
        random.seed(seed_base + 2 * index + 1)
        returned = jouer_donne(
            dealer,
            [players_v2[0], players_pro[0], players_v2[1], players_pro[1]],
            dict(REGLES_STANDARD),
            mains=hands,
        )
        margin_return = _margin(returned, 1)
        result = outbound if outbound is not None else returned
        contract = None if result is None else dict(result["contrat"])
        reports.append(
            {
                "deal_id": index,
                "margin": (margin_outbound + margin_return) / 2.0,
                "contract": contract,
            }
        )
    return reports


def _ci95(values):
    if len(values) < 2:
        return 0.0
    return 1.96 * statistics.stdev(values) / math.sqrt(len(values))


def _sign_test_p(wins, losses):
    non_draws = wins + losses
    if non_draws == 0:
        return 1.0
    z = max(0.0, (abs(wins - losses) - 1.0) / math.sqrt(non_draws))
    return math.erfc(z / math.sqrt(2.0))


def _duel_summary(reports, label, predicate):
    selected = [
        row for row in reports
        if predicate(row["contract"])
    ]
    values = [row["margin"] for row in selected]
    if not values:
        print(f"{label}: aucune donne", flush=True)
        return
    mean = statistics.mean(values)
    ci = _ci95(values)
    wins = sum(value > 0 for value in values)
    losses = sum(value < 0 for value in values)
    draws = len(values) - wins - losses
    p_value = _sign_test_p(wins, losses)
    print(
        f"{label:<29} {len(values):>5,} | "
        f"{mean:+.2f} ± {ci:.2f} pts | "
        f"W/L/D {wins}/{losses}/{draws} | p≈{p_value:.4f}",
        flush=True,
    )


def _run_certification_duel(model_path, workers):
    print(
        f"\n=== Certification miroir: {_DUEL_DEALS:,} donnes, "
        f"{2 * _DUEL_DEALS:,} manches, seed_base={_DUEL_SEED} ===",
        flush=True,
    )
    jobs = [
        (
            list(range(start, min(start + 25, _DUEL_DEALS))),
            _DUEL_SEED,
            str(model_path),
        )
        for start in range(0, _DUEL_DEALS, 25)
    ]
    started = time.perf_counter()
    reports = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_duel_worker_init,
        initargs=(str(model_path),),
    ) as executor:
        futures = [executor.submit(_duel_chunk, job) for job in jobs]
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            reports.extend(result)
            completed += len(result)
            if completed % 1000 == 0 or completed >= _DUEL_DEALS:
                print(
                    f"  Duel: {min(completed, _DUEL_DEALS):,}/"
                    f"{_DUEL_DEALS:,}",
                    flush=True,
                )
    elapsed = time.perf_counter() - started
    reports.sort(key=lambda row: row["deal_id"])
    print("Bilan (IC95 % des marges appariées; p≈ signe avec correction):")
    _duel_summary(reports, "Global", lambda _contract: True)
    _duel_summary(
        reports,
        "80–100 non coinchés",
        lambda contract: (
            contract is not None
            and 80 <= contract["valeur"] <= 100
            and contract.get("coinche", 0) == 0
        ),
    )
    _duel_summary(
        reports,
        "≥110 ou coinchés",
        lambda contract: (
            contract is not None
            and (
                contract["valeur"] >= 110
                or contract.get("coinche", 0) > 0
            )
        ),
    )
    _duel_summary(
        reports,
        "Coinchés seuls",
        lambda contract: (
            contract is not None and contract.get("coinche", 0) > 0
        ),
    )
    print(f"Temps total: {elapsed:.1f} s ({workers} workers).", flush=True)
    return reports


def _table_worker_init(model_path):
    global _TABLE_BOTS
    torch.set_num_threads(1)
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Checkpoint Pli1Pro absent: {model_path}")
    _TABLE_BOTS = [
        JoueurPli1Pro(fichier_pli1_pro=model_path)
        for _ in range(4)
    ]


def _role_and_attack(leader, declarer):
    if leader == declarer:
        return "preneur", True
    if leader == (declarer + 2) % 4:
        return "partenaire", True
    if declarer == (leader + 1) % 4:
        return "def_preneur_2e", False
    if declarer == (leader + 3) % 4:
        return "def_preneur_4e", False
    raise RuntimeError(f"Rôles d'entame incohérents: J{leader}, preneur J{declarer}.")


def _action_type(card, trump):
    rank, suit = card
    if suit == trump:
        return "Atout fort" if rank in ("V", "9", "A") else "Petit atout"
    return "As ext" if rank == "A" else "Autre"


def _hand_properties(hand, trump):
    trumps = [rank for rank, suit in hand if suit == trump]
    exterior_aces = [suit for rank, suit in hand if rank == "A" and suit != trump]
    counts = {
        suit: sum(card_suit == suit for _, card_suit in hand)
        for suit in COULEURS
    }
    return {
        "trump_count": len(trumps),
        "has_jack": "V" in trumps,
        "has_nine": "9" in trumps,
        "outside_aces": exterior_aces,
        "suit_counts": counts,
        "outside_lengths": [counts[suit] for suit in COULEURS if suit != trump],
    }


def _opening_type(properties):
    count = properties["trump_count"]
    jack = properties["has_jack"]
    nine = properties["has_nine"]
    if jack and nine:
        return "V+9 ≥3 atouts" if count >= 3 else "V+9 secs (2 atouts)"
    if jack:
        return "V sans 9"
    if nine:
        return "9 sans V"
    return "Ni V ni 9"


def _partner_type(properties):
    if properties["has_jack"] or properties["has_nine"]:
        return "V ou 9"
    if properties["trump_count"] > 0 and properties["outside_aces"]:
        return "Petit atout + As ext"
    if properties["trump_count"] > 0:
        return "Petit atout sans As ext"
    if properties["outside_aces"]:
        return "0 atout + As ext"
    return "0 atout sans As ext"


def _defender_type(hand, properties, trump):
    if properties["outside_aces"]:
        return "≥1 As ext"
    counts = properties["suit_counts"]
    non_ten_singleton = any(
        suit != trump
        and counts[suit] == 1
        and any(
            rank != "10" and card_suit == suit
            for rank, card_suit in hand
        )
        for suit in COULEURS
        if counts[suit] == 1
    )
    if non_ten_singleton:
        return "Singlette hors As"
    if any(length >= 3 for length in properties["outside_lengths"]):
        return "Couleur longue ≥3"
    return "Reste"


def _ace_profiles(hand, properties):
    counts = properties["suit_counts"]
    profiles = {"As-10": 0, "As sec": 0, "As accompagné": 0}
    for suit in properties["outside_aces"]:
        if ("10", suit) in hand:
            profile = "As-10"
        elif counts[suit] == 1:
            profile = "As sec"
        else:
            profile = "As accompagné"
        profiles[profile] += 1
    return profiles


def _sample_active_deal(deal_id, attempt_seed, bots):
    rng = random.Random(attempt_seed)
    hands = _distribuer(rng)
    dealer = deal_id % 4
    random.seed(attempt_seed + 1_000_003)
    for bot in bots:
        _reset_bot(bot)
    contract = phase_annonces(
        [list(hand) for hand in hands],
        dealer,
        bots,
        REGLES_STANDARD,
        afficher=False,
    )
    if contract is None:
        return None

    auctions = list(bots[(dealer + 1) % 4].encheres)
    for bot in bots:
        bot.encheres = auctions
        bot.historique = []
    leader = (dealer + 1) % 4
    hand = list(hands[leader])
    legal = cartes_jouables(hand, [], contract["atout"], leader, REGLES_STANDARD)
    chosen = bots[leader].jouer_carte(
        hand, legal, [], contract, leader, REGLES_STANDARD
    )
    if chosen not in legal:
        raise RuntimeError(f"Pli1Pro a joué illégalement {chosen!r}.")
    policy_scores = bots[leader].last_scores
    if policy_scores is None:
        raise RuntimeError("Les scores a priori Pli1Pro sont indisponibles.")
    decision_scores = {
        card: float(score)
        for card, score in zip(
            policy_scores["cards"], policy_scores["pli1_pro"]
        )
    }

    belote_team = equipe_belote(hands, contract["atout"])
    state = {
        "mains": [list(cards) for cards in hands],
        "historique": [],
        "pli": [],
        "joueur": leader,
        "jouables": list(legal),
    }
    values = {}
    team = leader % 2
    for card in legal:
        final_scores = _finish_closed_game(
            state, card, contract, auctions, bots, belote_team
        )
        values[card] = float(final_scores[team] - final_scores[1 - team])

    properties = _hand_properties(hand, contract["atout"])
    role, attacking = _role_and_attack(leader, contract["joueur"])
    if role == "preneur":
        subtype = _opening_type(properties)
    elif role == "partenaire":
        subtype = _partner_type(properties)
    else:
        subtype = _defender_type(hand, properties, contract["atout"])

    return {
        "deal_id": deal_id,
        "role": role,
        "attacking": attacking,
        "subtype": subtype,
        "hand": hand,
        "trump": contract["atout"],
        "leader": leader,
        "declarer": contract["joueur"],
        "contract_value": int(contract["valeur"]),
        "coinche": int(contract.get("coinche", 0)),
        "capot": bool(contract.get("capot", False)),
        "auctions": auctions,
        "chosen": chosen,
        "decision_scores": decision_scores,
        "values": values,
        "ace_profiles": _ace_profiles(hand, properties),
    }


def _table_chunk(task):
    chunk_id, deal_start, active_goal, seed = task
    if _TABLE_BOTS is None:
        raise RuntimeError("Workers des tableaux non initialisés.")
    records = []
    attempts = 0
    max_attempts = max(100, active_goal * 20)
    while len(records) < active_goal:
        if attempts >= max_attempts:
            raise RuntimeError(
                f"Lot {chunk_id}: {len(records)}/{active_goal} donnes actives "
                f"après {attempts} tentatives."
            )
        attempt_seed = seed + chunk_id * 1_000_000 + attempts
        deal_id = deal_start + len(records)
        result = _sample_active_deal(deal_id, attempt_seed, _TABLE_BOTS)
        attempts += 1
        if result is not None:
            records.append(result)
    return records, attempts


def _generate_table_records(nb_deals, workers):
    chunk_size = 50
    jobs = []
    start = 0
    chunk_id = 0
    while start < nb_deals:
        count = min(chunk_size, nb_deals - start)
        jobs.append((chunk_id, start, count, _TABLE_SEED))
        start += count
        chunk_id += 1

    records = []
    attempts = 0
    started = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_table_worker_init,
        initargs=(str(_MODEL),),
    ) as executor:
        futures = [executor.submit(_table_chunk, job) for job in jobs]
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            chunk_records, chunk_attempts = future.result()
            records.extend(chunk_records)
            attempts += chunk_attempts
            completed += len(chunk_records)
            if completed % 1000 == 0 or completed >= nb_deals:
                elapsed = time.perf_counter() - started
                print(
                    f"  Tableaux: {min(completed, nb_deals):,}/"
                    f"{nb_deals:,} donnes actives "
                    f"({completed / max(elapsed, 1e-9):.1f}/s)",
                    flush=True,
                )
    elapsed = time.perf_counter() - started
    records.sort(key=lambda row: row["deal_id"])
    print(
        f"Échantillon tableaux: {len(records):,} donnes actives, "
        f"{attempts:,} tentatives, {elapsed:.1f} s.",
        flush=True,
    )
    return records


def _mean_ci(values):
    if not values:
        return 0.0, 0.0
    return statistics.mean(values), _ci95(values)


def _prior_category_scores(record):
    best_cards = {}
    for card, score in record["decision_scores"].items():
        category = _action_type(card, record["trump"])
        if (
            category not in best_cards
            or score > best_cards[category][0]
        ):
            best_cards[category] = (score, card)
    return {
        category: record["values"][card]
        for category, (_, card) in best_cards.items()
    }


def _best_type_comparison(records):
    per_record = []
    means = {}
    for record in records:
        per_record.append(_prior_category_scores(record))
    for category in _ACTION_TYPES:
        values = [scores[category] for scores in per_record if category in scores]
        if values:
            means[category] = statistics.mean(values)
    ranked = sorted(means, key=means.get, reverse=True)
    if not ranked:
        return "—", "—", None
    best = ranked[0]
    if len(ranked) == 1:
        return best, "—", None
    second = ranked[1]
    differences = [
        scores[best] - scores[second]
        for scores in per_record
        if best in scores and second in scores
    ]
    if not differences:
        return best, second, None
    mean, ci = _mean_ci(differences)
    return best, second, (mean, ci, len(differences))


def _choice_distribution(records):
    counts = {category: 0 for category in _ACTION_TYPES}
    for record in records:
        counts[_action_type(record["chosen"], record["trump"])] += 1
    total = max(len(records), 1)
    return " / ".join(
        f"{counts[category] * 100.0 / total:.1f}%"
        for category in _ACTION_TYPES
    )


def _print_role_table(title, records, role, subtype_names, role_total=None):
    selected = [record for record in records if record["role"] == role]
    denominator = len(selected) if role_total is None else role_total
    print(f"\n{title} — {len(selected):,} donnes")
    print(
        "Sous-type                         N     % rôle   "
        "Choix Pli1Pro [Atout fort/Petit/As ext/Autre]     "
        "Meilleure entame (pts)       2e option   Écart pts ± IC95 %"
    )
    subtotal = 0
    for subtype in subtype_names:
        group = [record for record in selected if record["subtype"] == subtype]
        subtotal += len(group)
        pct = 100.0 * len(group) / max(denominator, 1)
        best, second, difference = _best_type_comparison(group)
        if difference is None:
            best_result = f"{best:<10} n/a"
            gap = "n/a"
        else:
            mean, ci, paired_n = difference
            best_values = [
                scores[best]
                for record in group
                if best in (scores := _prior_category_scores(record))
            ]
            best_mean = statistics.mean(best_values) if best_values else 0.0
            best_result = f"{best:<10} {best_mean:+.1f}"
            gap = f"{mean:+.1f} ± {ci:.1f} (n={paired_n})"
        print(
            f"{subtype:<33} {len(group):>6,} {pct:>8.2f}%   "
            f"{_choice_distribution(group):<43} "
            f"{best_result:<25} {second:<11} {gap}"
        )
    coverage = 100.0 * subtotal / max(denominator, 1)
    print(
        f"Couverture exclusive: {subtotal:,}/{denominator:,} "
        f"({coverage:.1f} %).",
        flush=True,
    )
    if subtotal != denominator:
        raise RuntimeError(f"Catégories non exhaustives dans {title}.")


def _print_defender_tables(records):
    categories = (
        "≥1 As ext",
        "Singlette hors As",
        "Couleur longue ≥3",
        "Reste",
    )
    for role, seat_label in (
        ("def_preneur_2e", "Preneur en 2e"),
        ("def_preneur_4e", "Preneur en 4e"),
    ):
        group = [record for record in records if record["role"] == role]
        print(f"\nTableau 3 — Défenseur entame, {seat_label} ({len(group):,})")
        print(
            "Sous-type                         N     % rôle   "
            "Profil des As (cat. As)        Choix Pli1Pro "
            "[Atout fort/Petit/As ext/Autre]     Meilleure / 2e option"
        )
        total = len(group)
        for subtype in categories:
            rows = [record for record in group if record["subtype"] == subtype]
            profile_counts = {
                label: sum(
                    record["ace_profiles"][label] for record in rows
                )
                for label in ("As-10", "As sec", "As accompagné")
            }
            profile = (
                f"10:{profile_counts['As-10']} sec:{profile_counts['As sec']} "
                f"acc:{profile_counts['As accompagné']}"
                if subtype == "≥1 As ext"
                else "—"
            )
            best, second, difference = _best_type_comparison(rows)
            if difference is None:
                comparison = f"{best} / {second}"
            else:
                mean, ci, paired_n = difference
                best_values = [
                    scores[best]
                    for row in rows
                    if best in (scores := _prior_category_scores(row))
                ]
                best_mean = (
                    statistics.mean(best_values) if best_values else 0.0
                )
                comparison = (
                    f"{best} {best_mean:+.1f} / {second}: "
                    f"{mean:+.1f}±{ci:.1f} (n={paired_n})"
                )
            print(
                f"{subtype:<33} {len(rows):>6,} "
                f"{100 * len(rows) / max(total, 1):>8.2f}%   "
                f"{profile:<29} {_choice_distribution(rows):<43} "
                f"{comparison}"
            )
        covered = sum(sum(row["subtype"] == category for row in group) for category in categories)
        pct = 100.0 * covered / max(total, 1)
        print(f"Couverture exclusive: {covered:,}/{total:,} ({pct:.1f} %).")
        if covered != total:
            raise RuntimeError(f"Catégories non exhaustives pour {seat_label}.")


def _best_value(record, predicate):
    values = [
        value for card, value in record["values"].items()
        if predicate(card, record)
    ]
    return max(values) if values else None


def _modifier_pair(records, eligible, first_predicate, second_predicate):
    first_values = []
    second_values = []
    first_actual = 0
    eligible_count = 0
    for record in records:
        if not eligible(record):
            continue
        eligible_count += 1
        first = _best_value(record, first_predicate)
        second = _best_value(record, second_predicate)
        if first is not None and second is not None:
            first_values.append(first)
            second_values.append(second)
        if first_predicate(record["chosen"], record):
            first_actual += 1
    differences = [left - right for left, right in zip(first_values, second_values)]
    mean, ci = _mean_ci(differences)
    win_rate = (
        100.0 * sum(value > 0 for value in differences) / len(differences)
        if differences else 0.0
    )
    return {
        "eligible": eligible_count,
        "n_pair": len(differences),
        "choice_first": 100.0 * first_actual / max(eligible_count, 1),
        "first_mean": statistics.mean(first_values) if first_values else 0.0,
        "second_mean": statistics.mean(second_values) if second_values else 0.0,
        "difference": mean,
        "ci95": ci,
        "first_better_pct": win_rate,
    }


def _print_auction_modifiers(records):
    total = len(records)
    defender = lambda row: not row["attacking"]
    attacker = lambda row: row["attacking"]
    ext_ace = lambda card, row: (
        card[0] == "A" and card[1] != row["trump"]
    )
    trump_card = lambda card, row: card[1] == row["trump"]

    definitions = []

    def partner_color(row):
        partner = (row["leader"] + 2) % 4
        return {
            decision[1]
            for player, decision in row["auctions"]
            if player == partner
            and isinstance(decision, tuple)
            and len(decision) == 2
        }

    def enemy_color(row):
        team = row["leader"] % 2
        return {
            decision[1]
            for player, decision in row["auctions"]
            if player % 2 != team
            and isinstance(decision, tuple)
            and len(decision) == 2
        }

    definitions.append(
        (
            "Défense: couleur annoncée par partenaire",
            lambda row: defender(row) and bool(partner_color(row)),
            (
                (
                    "couleur partenaire vs As ext",
                    lambda card, row: card[1] in partner_color(row),
                    lambda card, row: (
                        ext_ace(card, row)
                        and card[1] not in partner_color(row)
                    ),
                ),
                (
                    "couleur partenaire vs autre",
                    lambda card, row: card[1] in partner_color(row),
                    lambda card, row: (
                        card[1] not in partner_color(row)
                        and not ext_ace(card, row)
                    ),
                ),
            ),
        )
    )
    definitions.append(
        (
            "Attaque: As dans couleur annoncée adverse",
            lambda row: attacker(row) and bool(enemy_color(row)),
            (
                (
                    "As adverse vs atout",
                    lambda card, row: (
                        ext_ace(card, row)
                        and card[1] in enemy_color(row)
                    ),
                    trump_card,
                ),
                (
                    "As adverse vs autre",
                    lambda card, row: (
                        ext_ace(card, row)
                        and card[1] in enemy_color(row)
                    ),
                    lambda card, row: (
                        card[1] != row["trump"]
                        and card[1] not in enemy_color(row)
                    ),
                ),
            ),
        )
    )
    definitions.append(
        (
            "Défense: contrat coinché",
            lambda row: defender(row) and row["coinche"] > 0,
            (
                ("As ext vs atout", ext_ace, trump_card),
                (
                    "autre couleur vs atout",
                    lambda card, row: (
                        card[1] != row["trump"]
                        and not ext_ace(card, row)
                    ),
                    trump_card,
                ),
            ),
        )
    )
    aggressive = lambda card, row: (
        ext_ace(card, row)
        or (
            card[1] == row["trump"]
            and card[0] in ("V", "9", "A")
        )
    )
    definitions.append(
        (
            "Défense: contrat ≥120 ou capot",
            lambda row: (
                defender(row)
                and (row["contract_value"] >= 120 or row["capot"])
            ),
            (
                (
                    "agressif vs neutre",
                    aggressive,
                    lambda card, row: not aggressive(card, row),
                ),
            ),
        )
    )

    print("\nTableau 4 — Modificateurs d'enchère (fréquence sur les 20 000 donnes)")
    print(
        "Signal / comparaison                         n   % donnes   "
        "Pli1Pro opt.1   Moy. opt.1 / opt.2 (pts)   "
        "Δ1−2 ± IC95 %   % paires opt.1 > opt.2"
    )
    for label, eligible, comparisons in definitions:
        for comparison, first, second in comparisons:
            result = _modifier_pair(records, eligible, first, second)
            print(
                f"{label + ' / ' + comparison:<53} "
                f"{result['eligible']:>5,} "
                f"{100 * result['eligible'] / max(total, 1):>8.2f}% "
                f"{result['choice_first']:>9.1f}% "
                f"{result['first_mean']:>+8.1f} / "
                f"{result['second_mean']:>+8.1f} "
                f"{result['difference']:>+7.1f} ± {result['ci95']:.1f} "
                f"{result['first_better_pct']:>9.1f}% "
                f"(paires n={result['n_pair']})"
            )


def _print_strategy_tables(records):
    print(
        "Scores de catégorie: une seule carte par type, sélectionnée par "
        "le score Pli1Pro a priori avant le rollout.",
        flush=True,
    )
    role_titles = [
        (
            "Tableau 1 — Le preneur entame",
            "preneur",
            (
                "V+9 ≥3 atouts",
                "V+9 secs (2 atouts)",
                "V sans 9",
                "9 sans V",
                "Ni V ni 9",
            ),
        ),
        (
            "Tableau 2 — Le partenaire du preneur entame",
            "partenaire",
            (
                "V ou 9",
                "Petit atout + As ext",
                "Petit atout sans As ext",
                "0 atout + As ext",
                "0 atout sans As ext",
            ),
        ),
    ]
    for title, role, categories in role_titles:
        _print_role_table(title, records, role, categories)
    _print_defender_tables(records)
    _print_auction_modifiers(records)


def run_report(skip_duel=False):
    _check_artifacts()
    torch.set_num_threads(1)
    workers = _WORKERS
    print(f"Workers CPU: {workers}.", flush=True)

    duel = []
    if skip_duel:
        print("Duel de certification ignoré (--skip-duel).", flush=True)
    else:
        duel = _run_certification_duel(_MODEL, workers)
        if len(duel) != _DUEL_DEALS:
            raise RuntimeError(
                f"Duel incomplet: {len(duel)}/{_DUEL_DEALS} donnes."
            )

    records = _generate_table_records(_TABLE_DEALS, workers)
    if len(records) != _TABLE_DEALS:
        raise RuntimeError(
            f"Échantillon de tableaux incomplet: {len(records)}/{_TABLE_DEALS}."
        )
    role_counts = {
        role: sum(record["role"] == role for record in records)
        for role in (
            "preneur", "partenaire", "def_preneur_2e", "def_preneur_4e"
        )
    }
    print(
        "\nRépartition des rôles à l'entame: "
        + " | ".join(f"{role}={count:,}" for role, count in role_counts.items()),
        flush=True,
    )
    _print_strategy_tables(records)
    print("\nRapport terminé.", flush=True)
    return duel, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-duel",
        action="store_true",
        help="Ne relance pas le duel de certification déjà effectué.",
    )
    args = parser.parse_args()
    run_report(skip_duel=args.skip_duel)


if __name__ == "__main__":
    main()
