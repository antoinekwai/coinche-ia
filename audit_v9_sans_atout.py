"""Audit counterintuitive non-trump leads with V+9 and three or more trumps."""

import concurrent.futures
import math
import multiprocessing as mp
import os
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import torch

from bench_clean import _distribuer
from detective_hybride import imaginer_hybride_v4
from entrainer_pli1_pro import _finish_closed_game
from ia_modele_v2 import JoueurIA_V2
from ia_pli1_pro import FICHIER_PLI1_PRO_DEFAUT, JoueurPli1Pro
from moteur import (
    COULEURS,
    ORDRE_ATOUT,
    ORDRE_NON_ATOUT,
    cartes_jouables,
    equipe_belote,
)
from partie import phase_annonces
from regles import REGLES_STANDARD


_SEED_BASE = 40_000
_ACTIVE_DEALS = 30_000
_CHUNK_SIZE = 500
_NB_WORKERS = min(8, os.cpu_count() or 4)
_MODEL_PATH = Path(FICHIER_PLI1_PRO_DEFAUT)

_WORKER_PRO_BOTS = None
_WORKER_V2_BOTS = None


def _worker_init():
    global _WORKER_PRO_BOTS, _WORKER_V2_BOTS
    torch.set_num_threads(1)
    if not _MODEL_PATH.is_file():
        raise FileNotFoundError(f"Checkpoint Pli1Pro absent: {_MODEL_PATH}")
    _WORKER_PRO_BOTS = [JoueurPli1Pro() for _ in range(4)]
    _WORKER_V2_BOTS = [JoueurIA_V2() for _ in range(4)]


def _reset_bot(bot):
    bot.historique = []
    bot.encheres = []
    bot.belote_declaree = None
    if hasattr(bot, "last_scores"):
        bot.last_scores = None


def _closed_margin(state, candidate, contract, auctions, bots, belote_team, team):
    scores = _finish_closed_game(
        state, candidate, contract, auctions, bots, belote_team
    )
    return float(scores[team] - scores[1 - team])


def _deal_profile(hand, trump, contract, auctions, declarer):
    suit_counts = {
        suit: sum(card_suit == suit for _, card_suit in hand)
        for suit in COULEURS
    }
    outside_aces = [
        suit for rank, suit in hand if rank == "A" and suit != trump
    ]
    return {
        "trump_count": suit_counts[trump],
        "contract_value": int(contract["valeur"]),
        "coinche": int(contract.get("coinche", 0)),
        "disputed": any(
            isinstance(decision, tuple)
            and len(decision) == 2
            and player % 2 != declarer % 2
            for player, decision in auctions
        ),
        "outside_ace": bool(outside_aces),
        "outside_singleton": any(
            suit != trump and suit_counts[suit] == 1 for suit in COULEURS
        ),
        "ten_without_ace": any(
            rank == "10"
            and suit != trump
            and ("A", suit) not in hand
            for rank, suit in hand
        ),
        "outside_long_suit": any(
            suit != trump and suit_counts[suit] >= 3 for suit in COULEURS
        ),
        "suit_counts": suit_counts,
    }


def _card_nature(card, trump, profile):
    rank, suit = card
    if rank == "A":
        rank_type = "As ext"
    elif rank == "10":
        rank_type = "10"
    elif rank in ("R", "D"):
        rank_type = "Roi/Dame"
    elif rank in ("7", "8", "9"):
        rank_type = "7/8/9"
    elif rank == "V":
        rank_type = "Valet ext"
    else:
        rank_type = "Autre"
    suit_length = profile["suit_counts"][suit]
    return {
        "rank_type": rank_type,
        "singleton": suit != trump and suit_length == 1,
        "length_type": "Couleur longue" if suit_length >= 3 else "Couleur courte",
    }


def _make_record(deal_id, dealer, hands, contract, auctions, leader, c_pro, c_v2):
    trump = contract["atout"]
    hand = list(hands[leader])
    profile = _deal_profile(hand, trump, contract, auctions, contract["joueur"])
    nature = _card_nature(c_pro, trump, profile)
    row = {
        "deal_id": deal_id,
        "dealer": dealer,
        "leader": leader,
        "contract": dict(contract),
        "auctions": list(auctions),
        "main": hand,
        "c_pro": c_pro,
        "c_v2": c_v2,
        "profile": profile,
        "nature": nature,
        "group": "A" if c_pro[1] == trump else "B",
    }
    if row["group"] == "B":
        legal = cartes_jouables(hand, [], trump, leader, REGLES_STANDARD)
        state = {
            "mains": [list(cards) for cards in hands],
            "historique": [],
            "pli": [],
            "joueur": leader,
            "jouables": list(legal),
        }
        belote_team = equipe_belote(hands, trump)
        team = leader % 2
        forced_cards = (("V", trump), ("9", trump))
        if c_pro not in legal or any(card not in legal for card in forced_cards):
            raise RuntimeError(
                f"Action forcée illégale dans la donne {deal_id}: {c_pro!r}"
            )
        row["scores"] = {
            "pro": _closed_margin(
                state, c_pro, contract, auctions, _WORKER_PRO_BOTS,
                belote_team, team,
            ),
            "V": _closed_margin(
                state, forced_cards[0], contract, auctions, _WORKER_PRO_BOTS,
                belote_team, team,
            ),
            "9": _closed_margin(
                state, forced_cards[1], contract, auctions, _WORKER_PRO_BOTS,
                belote_team, team,
            ),
        }
    return row


def _collect_chunk(task):
    chunk_id, deal_start, active_goal = task
    if _WORKER_PRO_BOTS is None or _WORKER_V2_BOTS is None:
        raise RuntimeError("Workers non initialisés.")
    collected = []
    attempts = 0
    active_count = 0
    max_attempts = active_goal * 10
    while active_count < active_goal:
        if attempts >= max_attempts:
            raise RuntimeError(
                f"Lot {chunk_id}: {active_count}/{active_goal} donnes actives "
                f"après {attempts} tentatives."
            )
        seed = _SEED_BASE + chunk_id * 1_000_000 + attempts
        hands = _distribuer(random.Random(seed))
        deal_id = deal_start + active_count
        dealer = deal_id % 4
        players = [
            _WORKER_PRO_BOTS[0],
            _WORKER_V2_BOTS[1],
            _WORKER_PRO_BOTS[2],
            _WORKER_V2_BOTS[3],
        ]
        for bot in (*_WORKER_PRO_BOTS, *_WORKER_V2_BOTS):
            _reset_bot(bot)
        random.seed(seed + 500_009)
        contract = phase_annonces(
            hands, dealer, players, REGLES_STANDARD, afficher=False
        )
        attempts += 1
        if contract is None:
            continue
        active_count += 1

        leader = (dealer + 1) % 4
        if contract["joueur"] != leader:
            continue
        hand = list(hands[leader])
        trump = contract["atout"]
        trump_count = sum(suit == trump for _, suit in hand)
        if (
            trump_count < 3
            or ("V", trump) not in hand
            or ("9", trump) not in hand
        ):
            continue

        auctions = list(players[leader].encheres)
        legal = cartes_jouables(hand, [], trump, leader, REGLES_STANDARD)
        for bot in (_WORKER_PRO_BOTS[leader], _WORKER_V2_BOTS[leader]):
            bot.historique = []
            bot.encheres = auctions
            bot.belote_declaree = None
        c_pro = _WORKER_PRO_BOTS[leader].jouer_carte(
            hand, legal, [], contract, leader, REGLES_STANDARD
        )
        c_v2 = _WORKER_V2_BOTS[leader].jouer_carte(
            hand, legal, [], contract, leader, REGLES_STANDARD
        )
        if c_pro not in legal or c_v2 not in legal:
            raise RuntimeError(
                f"Choix illégal à la donne {deal_id}: {c_pro!r}, {c_v2!r}"
            )
        collected.append(
            _make_record(
                deal_id, dealer, hands, contract, auctions, leader, c_pro, c_v2
            )
        )
    return collected, active_count, attempts


def _ci95(values):
    if len(values) < 2:
        return 0.0
    return 1.96 * statistics.stdev(values) / math.sqrt(len(values))


def _sign_test_p(wins, losses):
    n = wins + losses
    if not n:
        return 1.0
    z = max(0.0, (abs(wins - losses) - 1.0) / math.sqrt(n))
    return math.erfc(z / math.sqrt(2.0))


def _paired_summary(label, differences):
    wins = sum(value > 0 for value in differences)
    losses = sum(value < 0 for value in differences)
    draws = len(differences) - wins - losses
    mean = statistics.mean(differences) if differences else 0.0
    ci = _ci95(differences)
    p_value = _sign_test_p(wins, losses)
    print(
        f"{label:<24} n={len(differences):>5,}  "
        f"Δ={mean:+.2f} ± {ci:.2f} pts  "
        f"W/L/D={wins}/{losses}/{draws}  p≈{p_value:.4f}",
        flush=True,
    )


def _mean(records, key):
    return (
        statistics.mean(record["profile"][key] for record in records)
        if records else 0.0
    )


def _print_group_profile(records):
    group_a = [row for row in records if row["group"] == "A"]
    group_b = [row for row in records if row["group"] == "B"]
    print("\n=== Profil comparé Groupe B (non-atout) / Groupe A (atout) ===")
    print(f"Effectifs: Groupe A={len(group_a):,} | Groupe B={len(group_b):,}")
    print("| Mesure | Groupe A | Groupe B |")
    print("|---|---:|---:|")
    for trump_count in (3, 4, 5):
        label = "5+" if trump_count == 5 else str(trump_count)
        a_count = sum(
            row["profile"]["trump_count"] == trump_count
            if trump_count < 5 else row["profile"]["trump_count"] >= 5
            for row in group_a
        )
        b_count = sum(
            row["profile"]["trump_count"] == trump_count
            if trump_count < 5 else row["profile"]["trump_count"] >= 5
            for row in group_b
        )
        a_pct = 100.0 * a_count / max(len(group_a), 1)
        b_pct = 100.0 * b_count / max(len(group_b), 1)
        print(f"| Atouts {label} | {a_count:,} ({a_pct:.1f} %) | {b_count:,} ({b_pct:.1f} %) |")
    print(f"| Valeur moyenne du contrat | {_mean(group_a, 'contract_value'):.1f} | {_mean(group_b, 'contract_value'):.1f} |")
    for label, predicate in (
        ("Contrat ≥110", lambda p: p["contract_value"] >= 110),
        ("Contrat coinché", lambda p: p["coinche"] > 0),
        ("Enchères disputées", lambda p: p["disputed"]),
        ("≥1 As extérieur", lambda p: p["outside_ace"]),
        ("Singlette hors atout", lambda p: p["outside_singleton"]),
        ("10 sans As extérieur", lambda p: p["ten_without_ace"]),
        ("Couleur extérieure ≥3", lambda p: p["outside_long_suit"]),
    ):
        a_pct = 100.0 * sum(predicate(row["profile"]) for row in group_a) / max(len(group_a), 1)
        b_pct = 100.0 * sum(predicate(row["profile"]) for row in group_b) / max(len(group_b), 1)
        print(f"| {label} | {a_pct:.1f} % | {b_pct:.1f} % |")

    nature_counts = Counter(row["nature"]["rank_type"] for row in group_b)
    nature_order = ("As ext", "10", "Roi/Dame", "7/8/9", "Valet ext", "Autre")
    print("\nNature de la carte non-atout choisie par Pli1Pro (Groupe B):")
    for nature in nature_order:
        count = nature_counts[nature]
        pct = 100.0 * count / max(len(group_b), 1)
        print(f"  {nature:<12} {count:>5,} ({pct:5.1f} %)")
    for label, predicate in (
        ("Carte choisie singleton", lambda row: row["nature"]["singleton"]),
        ("Couleur de la carte longue", lambda row: row["nature"]["length_type"] == "Couleur longue"),
        ("Couleur de la carte courte", lambda row: row["nature"]["length_type"] == "Couleur courte"),
    ):
        count = sum(predicate(row) for row in group_b)
        print(f"  {label:<28} {count:>5,} ({100 * count / max(len(group_b), 1):5.1f} %)")
    v2_off_trump = sum(
        row["c_v2"][1] != row["contract"]["atout"] for row in group_b
    )
    print(
        f"V2 choisissait aussi un non-atout: {v2_off_trump:,}/"
        f"{len(group_b):,} ({100 * v2_off_trump / max(len(group_b), 1):.1f} %)."
    )


def _auction_text(auctions):
    rendered = []
    for player, decision in auctions:
        if isinstance(decision, tuple) and len(decision) == 2:
            value, suit = decision
            rendered.append(f"J{player}:{value}{suit}")
        else:
            rendered.append(f"J{player}:{decision}")
    return " ".join(rendered)


def _format_card(card):
    return f"{card[0]}{card[1]}"


def _format_hand(hand, trump):
    suits = [trump] + [suit for suit in COULEURS if suit != trump]
    pieces = []
    for suit in suits:
        order = ORDRE_ATOUT if suit == trump else ORDRE_NON_ATOUT
        cards = sorted(
            (card for card in hand if card[1] == suit),
            key=lambda card: order[card[0]],
            reverse=True,
        )
        pieces.append(f"{suit}: {' '.join(_format_card(card) for card in cards)}")
    return " | ".join(pieces)


def _select_qualitative(records):
    selected = []
    targets = (
        (3, False), (3, True),
        (4, False), (4, True),
        (5, False), (5, True),
    )
    remaining = list(records)
    for target_count, high in targets:
        if not remaining:
            break
        def distance(row):
            profile = row["profile"]
            row_high = (
                profile["coinche"] > 0 or profile["contract_value"] >= 110
            )
            trump_distance = (
                abs(profile["trump_count"] - target_count)
                if target_count < 5 else max(0, 5 - profile["trump_count"])
            )
            value_distance = abs(profile["contract_value"] - (120 if high else 90))
            return (
                trump_distance,
                row_high != high,
                value_distance,
                row["deal_id"],
            )
        chosen = min(remaining, key=distance)
        selected.append(chosen)
        remaining.remove(chosen)
    return selected


def _evaluate_worlds(record, worlds, bots):
    leader = record["leader"]
    contract = record["contract"]
    auctions = record["auctions"]
    main = record["main"]
    legal = cartes_jouables(main, [], contract["atout"], leader, REGLES_STANDARD)
    cards = (record["c_pro"], ("V", contract["atout"]), ("9", contract["atout"]))
    if len(worlds) != 40:
        raise RuntimeError(f"Attendu 40 mondes, obtenu {len(worlds)}.")
    outcomes = {card: [] for card in cards}
    for world in worlds:
        if world[leader] != main:
            raise RuntimeError("Le monde généré ne conserve pas la main connue.")
        state = {
            "mains": [list(hand) for hand in world],
            "historique": [],
            "pli": [],
            "joueur": leader,
            "jouables": legal,
        }
        belote_team = equipe_belote(world, contract["atout"])
        for card in cards:
            outcomes[card].append(
                _closed_margin(
                    state, card, contract, auctions, bots, belote_team, leader % 2
                )
            )
    return outcomes


def _qualitative_audit(records):
    group_b = [row for row in records if row["group"] == "B"]
    selected = _select_qualitative(group_b)
    print(
        f"\n=== Inspection qualitative ({len(selected)} mains, "
        "40 mondes compatibles chacune) ===",
        flush=True,
    )
    if len(selected) < 6:
        print(
            f"Attention: seulement {len(selected)} main(s) Groupe B disponibles "
            "dans l'échantillon.",
            flush=True,
        )
    bots = [JoueurPli1Pro() for _ in range(4)]
    torch.set_num_threads(1)
    for index, record in enumerate(selected):
        random.seed(_SEED_BASE + 9_000_000 + record["deal_id"])
        worlds = imaginer_hybride_v4(
            record["main"],
            record["leader"],
            [],
            record["auctions"],
            record["contract"],
            REGLES_STANDARD,
            nb_mondes=40,
            facteur_pool=4,
        )
        outcomes = _evaluate_worlds(record, worlds, bots)
        trump = record["contract"]["atout"]
        pro_card = record["c_pro"]
        jack_card = ("V", trump)
        nine_card = ("9", trump)
        delta_v = [
            pro - jack
            for pro, jack in zip(outcomes[pro_card], outcomes[jack_card])
        ]
        delta_9 = [
            pro - nine
            for pro, nine in zip(outcomes[pro_card], outcomes[nine_card])
        ]
        contract = record["contract"]
        contract_text = (
            f"{contract['valeur']}{trump}, preneur J{contract['joueur']}, "
            f"coinche={contract.get('coinche', 0)}, capot={contract.get('capot', False)}"
        )
        print(f"\nMain {index + 1} — donne {record['deal_id']}")
        print(f"  Contrat: {contract_text}")
        print(f"  Enchères: {_auction_text(record['auctions'])}")
        print(f"  Main: {_format_hand(record['main'], trump)}")
        print(
            f"  Choix: Pli1Pro={_format_card(pro_card)} "
            f"(V2={_format_card(record['c_v2'])})"
        )
        print(
            f"  Marque moyenne sur 40 mondes: "
            f"{_format_card(pro_card)} {statistics.mean(outcomes[pro_card]):+.2f} pts; "
            f"V {statistics.mean(outcomes[jack_card]):+.2f} pts; "
            f"9 {statistics.mean(outcomes[nine_card]):+.2f} pts"
        )
        _paired_summary("c_pro - Valet", delta_v)
        _paired_summary("c_pro - 9", delta_9)


def _collect_all():
    tasks = [
        (
            chunk_id,
            chunk_id * _CHUNK_SIZE,
            min(_CHUNK_SIZE, _ACTIVE_DEALS - chunk_id * _CHUNK_SIZE),
        )
        for chunk_id in range(math.ceil(_ACTIVE_DEALS / _CHUNK_SIZE))
    ]
    records = []
    active_done = 0
    attempts_total = 0
    started = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=_NB_WORKERS,
        mp_context=mp.get_context("spawn"),
        initializer=_worker_init,
    ) as executor:
        futures = [executor.submit(_collect_chunk, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            chunk_records, active_count, attempts = future.result()
            records.extend(chunk_records)
            active_done += active_count
            attempts_total += attempts
            elapsed = time.perf_counter() - started
            print(
                f"Collecte: {active_done:,}/{_ACTIVE_DEALS:,} actives, "
                f"{len(records):,} cas V+9 trouvés "
                f"({active_done / max(elapsed, 1e-9):.1f} actives/s)",
                flush=True,
            )
    records.sort(key=lambda row: row["deal_id"])
    elapsed = time.perf_counter() - started
    if active_done != _ACTIVE_DEALS:
        raise RuntimeError(
            f"Collecte incomplète: {active_done}/{_ACTIVE_DEALS} donnes actives."
        )
    print(
        f"Collecte terminée en {elapsed:.1f} s: {_ACTIVE_DEALS:,} donnes actives, "
        f"{attempts_total:,} tirages d'enchères, {len(records):,} cas qualifiants.",
        flush=True,
    )
    return records


def run_audit():
    torch.set_num_threads(1)
    print(
        f"Audit V+9 sans entame atout — {_ACTIVE_DEALS:,} donnes actives, "
        f"seed_base={_SEED_BASE}, workers={_NB_WORKERS}",
        flush=True,
    )
    records = _collect_all()
    group_a = [row for row in records if row["group"] == "A"]
    group_b = [row for row in records if row["group"] == "B"]
    total = len(records)
    print(
        f"\n=== Fréquence du comportement ===\n"
        f"Cas qualifiants: {total:,} / {_ACTIVE_DEALS:,} donnes actives.\n"
        f"Groupe A, Pli1Pro joue atout: {len(group_a):,} "
        f"({100 * len(group_a) / max(total, 1):.2f} %).\n"
        f"Groupe B, Pli1Pro ne joue pas atout: {len(group_b):,} "
        f"({100 * len(group_b) / max(total, 1):.2f} %).",
        flush=True,
    )
    if group_b:
        _paired_summary(
            "Groupe B: c_pro - Valet",
            [row["scores"]["pro"] - row["scores"]["V"] for row in group_b],
        )
        _paired_summary(
            "Groupe B: c_pro - 9",
            [row["scores"]["pro"] - row["scores"]["9"] for row in group_b],
        )
    else:
        print("Aucun cas Groupe B: les comparaisons appariées sont indisponibles.")
    _print_group_profile(records)
    _qualitative_audit(records)
    return records


if __name__ == "__main__":
    run_audit()
