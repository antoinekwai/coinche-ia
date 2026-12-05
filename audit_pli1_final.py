"""Targeted, a-priori Pli 1 counterfactual audit."""

import concurrent.futures
import math
import multiprocessing as mp
import os
import random
import statistics
import time
from pathlib import Path

import torch

from bench_clean import _distribuer
from entrainer_pli1_pro import _finish_closed_game
from ia_modele_v2 import JoueurIA_V2
from ia_pli1_pro import FICHIER_PLI1_PRO_DEFAUT, JoueurPli1Pro
from moteur import COULEURS, cartes_jouables, equipe_belote
from partie import phase_annonces
from regles import REGLES_STANDARD


_MODEL = str(Path(FICHIER_PLI1_PRO_DEFAUT))
_SEED_BASE = 70_000
_ACTIVE_DEALS = 60_000
_SAMPLE_LIMIT = 1_500
_SCAN_CHUNK = 500
_ROLL_CHUNK = 50
_WORKERS = min(8, os.cpu_count() or 4)
_SCAN_BOTS = None
_ROLL_BOTS = None

_PARTNER_BANDS = ("80", "90–100", "≥110")
_DEFENSE_BANDS = ("80–90", "100–110", "120–130", "140/Capot")
_PARTNER_HANDS = (
    "Petits atouts uniquement",
    "9 sans V",
    "Possède le V",
)


def _role(leader, declarer):
    if leader == declarer:
        return "preneur"
    if leader == (declarer + 2) % 4:
        return "partenaire"
    if declarer == (leader + 1) % 4:
        return "def_preneur_2e"
    if declarer == (leader + 3) % 4:
        return "def_preneur_4e"
    raise RuntimeError(f"Rôle d'entame incohérent: J{leader}, preneur J{declarer}.")


def _contract_band(contract, partner=False):
    value = int(contract["valeur"])
    if partner:
        if value == 80:
            return "80"
        if 90 <= value <= 100:
            return "90–100"
        if value >= 110 or contract.get("capot", False):
            return "≥110"
        return None
    if 80 <= value <= 90:
        return "80–90"
    if 100 <= value <= 110:
        return "100–110"
    if 120 <= value <= 130:
        return "120–130"
    if value >= 140 or contract.get("capot", False):
        return "140/Capot"
    return None


def _partner_hand_type(hand, trump):
    trumps = [rank for rank, suit in hand if suit == trump]
    has_jack = "V" in trumps
    has_nine = "9" in trumps
    if has_jack:
        return "Possède le V"
    if has_nine:
        return "9 sans V"
    if trumps:
        return "Petits atouts uniquement"
    return None


def _declarer_trump_type(hand, trump):
    trumps = [rank for rank, suit in hand if suit == trump]
    has_jack = "V" in trumps
    has_nine = "9" in trumps
    if has_jack and has_nine:
        return "V+9"
    if has_jack:
        return "V sans 9"
    if has_nine:
        return "9 sans V"
    return "Ni V ni 9"


def _auction_suits(auctions, player):
    partner = (player + 2) % 4
    partner_colors = {
        decision[1]
        for seat, decision in auctions
        if seat == partner
        and isinstance(decision, tuple)
        and len(decision) == 2
    }
    return partner_colors


def _raw_choice_category(card, trump):
    rank, suit = card
    if suit == trump:
        return "Atout fort" if rank in ("V", "9", "A") else "Petit atout"
    if rank == "A":
        return "As ext"
    return "Autre"


def _candidate_groups(
    hand, legal, scores, trump, role, contract, partner_colors,
):
    groups = {}
    if role == "partenaire":
        groups["partner:small"] = [
            card for card in legal
            if card[1] == trump and card[0] not in ("V", "9", "A")
        ]
        groups["partner:ace"] = [
            card for card in legal
            if card[0] == "A" and card[1] != trump
        ]
        groups["partner:other"] = [
            card for card in legal
            if card[1] != trump and card[0] != "A"
        ]

    is_defense = role.startswith("def_")
    if is_defense and any(
        card[0] == "A" and card[1] != trump for card in hand
    ):
        groups["defA:shoot"] = [
            card for card in legal
            if card[0] == "A" and card[1] != trump
        ]
        groups["defA:hold"] = [
            card for card in legal
            if card[1] != trump
            and not (card[0] == "A" and card[1] != trump)
        ]

    if is_defense and not any(
        card[0] == "A" and card[1] != trump for card in hand
    ):
        groups["defB:long"] = [
            card for card in legal
            if card[1] != trump
            and card[1] not in partner_colors
            and sum(suit == card[1] for _, suit in hand) >= 3
        ]
        groups["defB:single"] = [
            card for card in legal
            if card[1] != trump
            and card[1] not in partner_colors
            and sum(suit == card[1] for _, suit in hand) == 1
        ]
        groups["defB:other"] = [
            card for card in legal
            if card[1] != trump
            and card[1] not in partner_colors
            and sum(suit == card[1] for _, suit in hand) not in (1,)
            and sum(suit == card[1] for _, suit in hand) < 3
        ]
        groups["defB:trump"] = [
            card for card in legal if card[1] == trump
        ]

    return {
        name: max(candidates, key=scores.__getitem__)
        for name, candidates in groups.items()
        if candidates
    }


def _scan_worker_init():
    global _SCAN_BOTS
    torch.set_num_threads(1)
    if not Path(_MODEL).is_file():
        raise FileNotFoundError(f"Checkpoint Pli1Pro absent: {_MODEL}")
    _SCAN_BOTS = [JoueurPli1Pro(fichier_pli1_pro=_MODEL) for _ in range(4)]


def _reset_player(player):
    player.historique = []
    player.encheres = []
    player.belote_declaree = None
    player.last_scores = None


def _make_record(hands, dealer, contract, auctions, leader, legal, choice, scores):
    trump = contract["atout"]
    role = _role(leader, contract["joueur"])
    status = "Coinché" if contract.get("coinche", 0) > 0 else "Non coinché"
    partner_colors = _auction_suits(auctions, leader)
    groups = _candidate_groups(
        hands[leader],
        legal,
        scores,
        trump,
        role,
        contract,
        partner_colors,
    )
    partner_type = None
    defense_type = None
    band = None
    if role == "partenaire":
        partner_type = _partner_hand_type(hands[leader], trump)
        if partner_type is None:
            return None
        band = _contract_band(contract, partner=True)
        if band is None:
            return None
        if not any(name.startswith("partner:") for name in groups):
            return None
    elif role.startswith("def_"):
        band = _contract_band(contract)
        if status != "Coinché" and band is None:
            return None
        has_outside_ace = any(
            rank == "A" and suit != trump for rank, suit in hands[leader]
        )
        defense_type = "avec_as" if has_outside_ace else "sans_as"
        if defense_type == "avec_as" and "defA:shoot" not in groups:
            return None
    else:
        return None

    score_by_group = {
        group: float(scores[card]) for group, card in groups.items()
    }
    declarer_hand = list(hands[contract["joueur"]])
    return {
        "dealer": dealer,
        "mains": [list(hand) for hand in hands],
        "contract": dict(contract),
        "auctions": list(auctions),
        "leader": leader,
        "role": role,
        "band": band,
        "status": status,
        "partner_type": partner_type,
        "declarer_trump_type": _declarer_trump_type(
            declarer_hand, trump
        ),
        "defense_type": defense_type,
        "trump": trump,
        "choice": choice,
        "choice_category": _raw_choice_category(choice, trump),
        "nb_trumps": sum(suit == trump for _, suit in hands[leader]),
        "hand_counts": {
            suit: sum(card_suit == suit for _, card_suit in hands[leader])
            for suit in COULEURS
        },
        "has_outside_ace": int(defense_type == "avec_as"),
        "partner_colors": tuple(partner_colors),
        "group_cards": groups,
        "group_scores": score_by_group,
        "group_targets": {},
        "legal": list(legal),
    }


def _scan_active_chunk(task):
    if _SCAN_BOTS is None:
        raise RuntimeError("Workers de balayage non initialisés.")
    chunk_id, deal_start, active_goal, seed_base = task
    selected_records = []
    attempts = 0
    max_attempts = active_goal * 10
    active_seen = 0
    while active_seen < active_goal:
        if attempts >= max_attempts:
            raise RuntimeError(
                f"Lot {chunk_id}: {active_seen}/{active_goal} donnes actives."
            )
        seed = seed_base + chunk_id * 10_000_000 + attempts
        hands = _distribuer(random.Random(seed))
        dealer = (deal_start + active_seen) % 4
        random.seed(seed + 1_000_003)
        for bot in _SCAN_BOTS:
            _reset_player(bot)
        contract = phase_annonces(
            [list(hand) for hand in hands],
            dealer,
            _SCAN_BOTS,
            dict(REGLES_STANDARD),
            afficher=False,
        )
        attempts += 1
        if contract is None:
            continue
        leader = (dealer + 1) % 4
        role = _role(leader, contract["joueur"])
        if role == "partenaire":
            partner_band = _contract_band(contract, partner=True)
            has_trump = any(
                suit == contract["atout"] for _, suit in hands[leader]
            )
            if partner_band is None or not has_trump:
                active_seen += 1
                continue
        elif role.startswith("def_"):
            is_coinched = contract.get("coinche", 0) > 0
            if not is_coinched and _contract_band(contract) is None:
                active_seen += 1
                continue
        else:
            active_seen += 1
            continue

        auctions = list(_SCAN_BOTS[leader].encheres)
        for bot in _SCAN_BOTS:
            bot.encheres = list(auctions)
            bot.historique = []
            bot.belote_declaree = None
        legal = cartes_jouables(
            hands[leader], [], contract["atout"], leader, REGLES_STANDARD
        )
        player = _SCAN_BOTS[leader]
        choice = player.jouer_carte(
            hands[leader], legal, [], contract, leader, REGLES_STANDARD
        )
        if choice not in legal:
            raise RuntimeError(f"Pli1Pro brut a joué illégalement {choice!r}.")
        if len(legal) == 1:
            scores = {legal[0]: 0.0}
        else:
            if player.last_scores is None:
                raise RuntimeError("Scores bruts Pli1Pro absents.")
            scores = {
                card: float(score)
                for card, score in zip(
                    player.last_scores["cards"],
                    player.last_scores["pli1_pro"],
                )
            }
        record = _make_record(
            hands, dealer, contract, auctions, leader, legal, choice, scores
        )
        if record is not None:
            record["deal_id"] = deal_start + active_seen
            selected_records.append(record)
        active_seen += 1
    return selected_records, attempts, active_goal


def _scan_all_deals():
    tasks = []
    start = 0
    chunk_id = 0
    while start < _ACTIVE_DEALS:
        goal = min(_SCAN_CHUNK, _ACTIVE_DEALS - start)
        tasks.append((chunk_id, start, goal, _SEED_BASE))
        start += goal
        chunk_id += 1

    reservoirs = {}
    seen = {}
    rng = random.Random(_SEED_BASE + 17)
    attempts = 0
    completed = 0
    started = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=_WORKERS,
        mp_context=mp.get_context("spawn"),
        initializer=_scan_worker_init,
    ) as executor:
        futures = [executor.submit(_scan_active_chunk, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            records, chunk_attempts, active_goal = future.result()
            attempts += chunk_attempts
            completed += active_goal
            for row in records:
                if row["role"] == "partenaire":
                    key = ("partner", row["band"], row["status"])
                else:
                    label = (
                        "Coinché"
                        if row["status"] == "Coinché"
                        else row["band"]
                    )
                    key = (row["defense_type"], label)
                seen[key] = seen.get(key, 0) + 1
                limit = _SAMPLE_LIMIT
                if (
                    row["role"].startswith("def_")
                    and row["status"] == "Non coinché"
                    and row["band"] in ("120–130", "140/Capot")
                ):
                    limit = seen[key]
                if limit == 0:
                    continue
                bucket = reservoirs.setdefault(key, [])
                if len(bucket) < limit:
                    bucket.append(row)
                else:
                    replacement = rng.randrange(seen[key])
                    if replacement < limit:
                        bucket[replacement] = row
            if completed % 5_000 == 0 or completed >= _ACTIVE_DEALS:
                elapsed = time.perf_counter() - started
                print(
                    f"Balayage: {completed:,}/{_ACTIVE_DEALS:,} actives "
                    f"({completed / max(elapsed, 1e-9):.1f}/s; "
                    f"{elapsed:.1f} s)",
                    flush=True,
                )
    elapsed = time.perf_counter() - started
    records = [row for bucket in reservoirs.values() for row in bucket]
    print(
        f"Balayage terminé: {_ACTIVE_DEALS:,} donnes actives, "
        f"{attempts:,} tentatives, {len(records):,} positions retenues; "
        f"{elapsed:.1f} s, {_WORKERS} workers.",
        flush=True,
    )
    print("Occurrences vues avant échantillonnage:")
    for key, count in sorted(seen.items(), key=lambda item: repr(item[0])):
        print(f"  {key}: {count:,} vus, {len(reservoirs[key]):,} retenus")
    return records


def _rollout_worker_init():
    global _ROLL_BOTS
    torch.set_num_threads(1)
    _ROLL_BOTS = [JoueurIA_V2() for _ in range(4)]


def _evaluate_records(records):
    if _ROLL_BOTS is None:
        raise RuntimeError("Workers de rollout non initialisés.")
    evaluated = []
    for row in records:
        state = {
            "mains": [list(hand) for hand in row["mains"]],
            "historique": [],
            "pli": [],
            "joueur": row["leader"],
            "jouables": list(row["legal"]),
        }
        belote_team = equipe_belote(row["mains"], row["trump"])
        targets = {}
        candidate_cards = list(dict.fromkeys(row["group_cards"].values()))
        for candidate in candidate_cards:
            final_scores = _finish_closed_game(
                state,
                candidate,
                row["contract"],
                row["auctions"],
                _ROLL_BOTS,
                belote_team,
            )
            targets[candidate] = float(
                final_scores[row["leader"] % 2]
                - final_scores[1 - row["leader"] % 2]
            )
        row["group_targets"] = {
            group: targets[card]
            for group, card in row["group_cards"].items()
        }
        row.pop("mains")
        row.pop("legal")
        evaluated.append(row)
    return evaluated


def _rollout_chunk(records):
    return _evaluate_records(records)


def _run_rollouts(records):
    started = time.perf_counter()
    tasks = [
        records[start:start + _ROLL_CHUNK]
        for start in range(0, len(records), _ROLL_CHUNK)
    ]
    results = []
    completed = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=_WORKERS,
        mp_context=mp.get_context("spawn"),
        initializer=_rollout_worker_init,
    ) as executor:
        futures = [executor.submit(_rollout_chunk, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.extend(result)
            completed += len(result)
            if completed % 1_000 == 0 or completed >= len(records):
                print(
                    f"Rollouts: {min(completed, len(records)):,}/"
                    f"{len(records):,} positions "
                    f"({time.perf_counter() - started:.1f} s)",
                    flush=True,
                )
    results.sort(key=lambda row: row["deal_id"])
    print(
        f"Rollouts terminés en {time.perf_counter() - started:.1f} s.",
        flush=True,
    )
    return results


def _ci95(values):
    if len(values) < 2:
        return 0.0
    return 1.96 * statistics.stdev(values) / math.sqrt(len(values))


def _paired_delta(records, first, second):
    values = [
        row["group_targets"][first] - row["group_targets"][second]
        for row in records
        if first in row["group_targets"] and second in row["group_targets"]
    ]
    if not values:
        return "n/a", 0
    return f"{statistics.mean(values):+.2f} ± {_ci95(values):.2f}", len(values)


def _percentage(records, predicate):
    if not records:
        return 0.0
    return 100.0 * sum(predicate(row) for row in records) / len(records)


def _partner_rows(records):
    print("\n=== Volet 1 — Partenaire du preneur entame ===")
    print(
        "| Palier | Contrat | Tenue partenaire | n | "
        "% Petit atout / Atout fort / As ext / Autre | "
        "Δ petit−As ext ± IC95 % (n) | Δ petit−Autre ± IC95 % (n) |"
    )
    statuses = ("Non coinché", "Coinché")
    for band in _PARTNER_BANDS:
        for status in statuses:
            for hand_type in _PARTNER_HANDS:
                group = [
                    row for row in records
                    if row["role"] == "partenaire"
                    and row["band"] == band
                    and row["status"] == status
                    and row["partner_type"] == hand_type
                ]
                if not group:
                    continue
                distribution = (
                    _percentage(group, lambda row: row["choice_category"] == "Petit atout"),
                    _percentage(group, lambda row: row["choice_category"] == "Atout fort"),
                    _percentage(group, lambda row: row["choice_category"] == "As ext"),
                    _percentage(group, lambda row: row["choice_category"] == "Autre"),
                )
                delta_ace, n_ace = _paired_delta(
                    group, "partner:small", "partner:ace"
                )
                delta_other, n_other = _paired_delta(
                    group, "partner:small", "partner:other"
                )
                print(
                    f"| {band} | {status} | {hand_type} | {len(group):,} | "
                    f"{distribution[0]:.1f} / {distribution[1]:.1f} / "
                    f"{distribution[2]:.1f} / {distribution[3]:.1f} | "
                    f"{delta_ace} (n={n_ace}) | "
                    f"{delta_other} (n={n_other}) |"
                )

    print(
        "\nSous-analyse palier 80, petits atouts uniquement : influence de la "
        "tenue réelle cachée du preneur."
    )
    print(
        "| Contrat | Tenue du preneur | n | "
        "Δ petit−As ext ± IC95 % (n) | Δ petit−Autre ± IC95 % (n) |"
    )
    for status in statuses:
        for declarer_type in ("V+9", "V sans 9", "9 sans V", "Ni V ni 9"):
            group = [
                row for row in records
                if row["role"] == "partenaire"
                and row["band"] == "80"
                and row["status"] == status
                and row["partner_type"] == "Petits atouts uniquement"
                and row["declarer_trump_type"] == declarer_type
            ]
            if not group:
                continue
            delta_ace, n_ace = _paired_delta(
                group, "partner:small", "partner:ace"
            )
            delta_other, n_other = _paired_delta(
                group, "partner:small", "partner:other"
            )
            print(
                f"| {status} | {declarer_type} | {len(group):,} | "
                f"{delta_ace} (n={n_ace}) | {delta_other} (n={n_other}) |"
            )


def _defense_rows_2a(records):
    print("\n=== Volet 2A — Défenseur avec au moins un As extérieur ===")
    print(
        "| Palier | Contrat | Atouts du défenseur | n | "
        "% Pli1Pro brut tire l'As | "
        "Δ tirer As − retenir (meilleure autre non-atout) ± IC95 % (n) |"
    )
    for band in (*_DEFENSE_BANDS, "Coinché (repère)"):
        for trump_group in ("≤2 atouts", "≥3 atouts"):
            group = [
                row for row in records
                if row["role"].startswith("def_")
                and row["defense_type"] == "avec_as"
                and (
                    row["band"] == band
                    if band != "Coinché (repère)"
                    else row["status"] == "Coinché"
                )
                and (row["status"] == "Non coinché" if band != "Coinché (repère)" else True)
                and (
                    row["nb_trumps"] <= 2
                    if trump_group == "≤2 atouts"
                    else row["nb_trumps"] >= 3
                )
            ]
            if not group:
                continue
            rate = _percentage(
                group,
                lambda row: (
                    row["choice"][0] == "A" and row["choice"][1] != row["trump"]
                ),
            )
            delta, paired_n = _paired_delta(
                group, "defA:shoot", "defA:hold"
            )
            status = "Coinché" if band == "Coinché (repère)" else "Non coinché"
            print(
                f"| {band} | {status} | {trump_group} | {len(group):,} | "
                f"{rate:.1f}% | {delta} (n={paired_n}) |"
            )


def _defense_rows_2b(records):
    print(
        "\n=== Volet 2B — Défenseur sans As extérieur, "
        "options hors couleur partenaire ==="
    )
    print(
        "| Palier | Contrat | n | "
        "Choix brut [Longue / Singlette / Autre / Atout / "
        "Couleur partenaire hors options] | "
        "Δ longue−Autre ± IC95 % (n) | Δ singlette−Autre ± IC95 % (n) |"
    )
    for band in (*_DEFENSE_BANDS, "Coinché (repère)"):
        group = [
            row for row in records
            if row["role"].startswith("def_")
            and row["defense_type"] == "sans_as"
            and (
                row["band"] == band
                if band != "Coinché (repère)"
                else row["status"] == "Coinché"
            )
            and (row["status"] == "Non coinché" if band != "Coinché (repère)" else True)
        ]
        if not group:
            continue

        def category(row):
            card = row["choice"]
            if card[1] == row["trump"]:
                return "Atout"
            if card[1] in row["partner_colors"]:
                return "Partenaire"
            count = sum(
                suit == card[1] for _, suit in row["mains"][row["leader"]]
            ) if "mains" in row else row["hand_counts"].get(card[1], 0)
            if count >= 3:
                return "Longue"
            if count == 1:
                return "Singlette"
            return "Autre"

        distribution = {
            label: 100.0 * sum(category(row) == key for row in group) / len(group)
            for label, key in (
                ("Longue", "Longue"),
                ("Singlette", "Singlette"),
                ("Autre", "Autre"),
                ("Atout", "Atout"),
                ("Partenaire", "Partenaire"),
            )
        }
        long_delta, n_long = _paired_delta(
            group, "defB:long", "defB:other"
        )
        singleton_delta, n_single = _paired_delta(
            group, "defB:single", "defB:other"
        )
        status = "Coinché" if band == "Coinché (repère)" else "Non coinché"
        print(
            f"| {band} | {status} | {len(group):,} | "
            f"{distribution['Longue']:.1f} / {distribution['Singlette']:.1f} / "
            f"{distribution['Autre']:.1f} / {distribution['Atout']:.1f} / "
            f"{distribution['Partenaire']:.1f}% | "
            f"{long_delta} (n={n_long}) | "
            f"{singleton_delta} (n={n_single}) |"
        )


def _run_smoke_test():
    print("=== Smoke test sur 100 donnes actives ===", flush=True)
    _scan_worker_init()
    started = time.perf_counter()
    rows, attempts, active = _scan_active_chunk(
        (900, 0, 100, _SEED_BASE)
    )
    elapsed = time.perf_counter() - started
    print(
        f"Smoke scan: {active} actives, {attempts} tentatives, "
        f"{elapsed:.1f} s ({active / max(elapsed, 1e-9):.1f} donnes/s), "
        f"{len(rows)} positions retenues.",
        flush=True,
    )
    _rollout_worker_init()
    chosen = []
    for type_name in ("partner", "avec_as", "sans_as"):
        row = next(
            (
                item for item in rows
                if item["group_cards"]
                if (
                    (type_name == "partner" and item["role"] == "partenaire")
                    or (
                        type_name == "avec_as"
                        and item["defense_type"] == "avec_as"
                    )
                    or (
                        type_name == "sans_as"
                        and item["defense_type"] == "sans_as"
                    )
                )
            ),
            None,
        )
        if row is not None:
            chosen.append(row)
    if chosen:
        smoke_rollouts = _evaluate_records(chosen)
        if any(not item["group_targets"] for item in smoke_rollouts):
            raise RuntimeError("Le smoke test n'a pas produit de cibles.")
    print(
        f"Smoke rollouts: {len(chosen)} positions, structures et cibles OK.",
        flush=True,
    )


def main():
    torch.set_num_threads(1)
    if not Path(_MODEL).is_file():
        raise FileNotFoundError(f"Checkpoint Pli1Pro absent: {_MODEL}")
    _run_smoke_test()
    records = _scan_all_deals()
    evaluated = _run_rollouts(records)
    _partner_rows(evaluated)
    _defense_rows_2a(evaluated)
    _defense_rows_2b(evaluated)
    print("\nAudit Pli1 ciblé terminé.", flush=True)


if __name__ == "__main__":
    main()
