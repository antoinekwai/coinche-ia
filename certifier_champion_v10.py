"""Targeted checks and duplicate certification of Champion V10 vs V9."""

import math
import multiprocessing as mp
import os
import random
import time

import torch

from bot_champion_v10 import BotChampionV10
from bot_champion_v9 import BotChampionV9
from moteur import COULEURS, RANGS, decompte, equipe_belote
from partie import _jouer_manche_avec_der, phase_annonces
from regles import REGLES_STANDARD, VARIANTE_POINTS_FAITS
from solveur_cpp import SolveurExactCPP


_BOTS_V10 = None
_BOTS_V9 = None


def _init_worker():
    global _BOTS_V10, _BOTS_V9
    torch.set_num_threads(1)
    _BOTS_V10 = [BotChampionV10(), BotChampionV10()]
    _BOTS_V9 = [BotChampionV9(), BotChampionV9()]


def _reset(players):
    for player in players:
        player.historique = []
        player.encheres = []
        player.belote_declaree = None


def _deal(rng):
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    rng.shuffle(deck)
    return [deck[index * 8:(index + 1) * 8] for index in range(4)]


def _play_hand(hands, dealer, players, rules):
    _reset(players)
    contract = phase_annonces(
        [hand[:] for hand in hands], dealer, players, rules, afficher=False
    )
    if contract is None:
        return [0, 0], None, False
    auctions = list(players[(dealer + 1) % 4].encheres)
    belote = equipe_belote(hands, contract["atout"])
    _reset(players)
    for player in players:
        player.encheres = auctions
    points, tricks, last_team = _jouer_manche_avec_der(
        [hand[:] for hand in hands],
        contract,
        (dealer + 1) % 4,
        players,
        rules,
        afficher=False,
    )
    scores, success = decompte(
        contract, points, tricks, belote, rules, der_equipe=last_team
    )
    return scores, contract, bool(success)


def _worker_deal(args):
    index, seed_base, rules = args
    hands = _deal(random.Random(seed_base + index))
    dealer = index % 4
    v10_capots = 0
    v10_capot_successes = 0

    scores1, contract1, success1 = _play_hand(
        hands, dealer,
        [_BOTS_V10[0], _BOTS_V9[0], _BOTS_V10[1], _BOTS_V9[1]],
        rules,
    )
    if contract1 and contract1.get("capot") and contract1["joueur"] % 2 == 0:
        v10_capots += 1
        v10_capot_successes += int(success1)

    scores2, contract2, success2 = _play_hand(
        hands, dealer,
        [_BOTS_V9[0], _BOTS_V10[0], _BOTS_V9[1], _BOTS_V10[1]],
        rules,
    )
    if contract2 and contract2.get("capot") and contract2["joueur"] % 2 == 1:
        v10_capots += 1
        v10_capot_successes += int(success2)

    duplicate_diff = (
        (scores1[0] - scores1[1]) + (scores2[1] - scores2[0])
    ) / 2.0
    was_coinched = any(
        contract is not None and contract.get("coinche", 0) > 0
        for contract in (contract1, contract2)
    )
    return duplicate_diff, was_coinched, v10_capots, v10_capot_successes


def _stats(values):
    count = len(values)
    if not count:
        return 0, 0.0, 0.0, 0, 0, 0, 1.0
    average = sum(values) / count
    variance = sum((value - average) ** 2 for value in values) / max(1, count - 1)
    standard_error = math.sqrt(variance / count) if count > 1 else 0.0
    confidence = 1.96 * standard_error
    z_score = abs(average) / standard_error if standard_error else 0.0
    p_value = math.erfc(z_score / math.sqrt(2.0))
    wins = sum(value > 0 for value in values)
    losses = sum(value < 0 for value in values)
    return count, average, confidence, wins, losses, count - wins - losses, p_value


def _targeted_tests():
    rules = dict(REGLES_STANDARD)
    bot = BotChampionV10()

    hand1 = [
        ("A", "♠"), ("R", "♠"), ("V", "♠"), ("9", "♠"),
        ("A", "♥"), ("10", "♥"), ("A", "♣"), ("A", "♦"),
    ]
    bot.encheres = [(0, "passe"), (1, "passe"), (2, "passe")]
    first_decision = bot.annoncer(hand1, 3, None, rules)
    print(
        "Test qualitatif 1 — Ouest, 3 passes:",
        first_decision,
        f"(taux Capot={bot._last_capot_rate})",
        flush=True,
    )
    if first_decision != (rules["valeur_capot"], "♠"):
        raise AssertionError(
            "La donne forte d'ouverture doit annoncer (250, '♠')."
        )

    hand2 = [
        ("A", "♠"), ("10", "♠"), ("V", "♠"), ("A", "♣"),
        ("9", "♣"), ("A", "♦"), ("10", "♦"), ("D", "♦"),
    ]
    contract2 = {
        "valeur": 120,
        "atout": "♥",
        "joueur": 0,
        "dernier_encherisseur": 0,
        "coinche": 0,
        "capot": False,
    }
    bot.encheres = [(0, (120, "♥")), (1, "passe")]
    second_decision = bot.annoncer(hand2, 2, contract2, rules)
    print(
        "Test qualitatif 2 — Sud sur 120♥:",
        second_decision,
        f"(taux Capot={bot._last_capot_rate})",
        flush=True,
    )

    hand3 = [
        ("10", "♦"), ("D", "♦"), ("7", "♠"), ("7", "♥"),
        ("8", "♥"), ("7", "♣"), ("8", "♣"), ("7", "♦"),
    ]
    contract3 = {
        "valeur": 130,
        "atout": "♦",
        "joueur": 0,
        "dernier_encherisseur": 0,
        "coinche": 0,
        "capot": False,
    }
    bot.encheres = [(3, (120, "♠")), (0, (130, "♦"))]
    third_decision = bot.annoncer(hand3, 1, contract3, rules)
    print(
        "Test qualitatif 3 — Est avec 10♦ D♦:",
        third_decision,
        flush=True,
    )
    if third_decision != "passe":
        raise AssertionError("Est doit passer, et ne pas coincher.")


def certify_rules(label, rules, nb_deals=300, seed_base=350000, workers=8):
    started = time.perf_counter()
    tasks = [(index, seed_base, rules) for index in range(nb_deals)]
    diffs = []
    coinched_diffs = []
    total_capots = 0
    successful_capots = 0
    worker_count = min(workers, os.cpu_count() or workers)
    with mp.Pool(worker_count, initializer=_init_worker) as pool:
        for completed, result in enumerate(
            pool.imap_unordered(_worker_deal, tasks), 1
        ):
            diff, coinched, capots, capot_successes = result
            diffs.append(diff)
            if coinched:
                coinched_diffs.append(diff)
            total_capots += capots
            successful_capots += capot_successes
            if completed % 50 == 0 or completed == nb_deals:
                _, average, ci, wins, losses, draws, _ = _stats(diffs)
                print(
                    f"[{label}] {completed}/{nb_deals} donnes | "
                    f"V10 net={average:+.2f} ± {ci:.2f} | "
                    f"W/L/D={wins}/{losses}/{draws}",
                    flush=True,
                )

    elapsed = time.perf_counter() - started
    count, average, ci, wins, losses, draws, p_value = _stats(diffs)
    capot_rate = (
        100.0 * successful_capots / total_capots if total_capots else 0.0
    )
    print(
        f"\n=== {label}: {count} donnes miroir / {count * 2} manches "
        f"({elapsed:.1f} s) ==="
    )
    print(
        f"Marque nette V10-V9: {average:+.2f} ± {ci:.2f} pt (IC95 %) | "
        f"W/L/D={wins}/{losses}/{draws} | p≈{p_value:.3e}"
    )
    print(
        f"Capots V10 annoncés: {total_capots}, "
        f"réussis: {successful_capots}/{total_capots} ({capot_rate:.1f} %)"
    )
    if coinched_diffs:
        _, coinched_mean, coinched_ci, cw, cl, cd, cp = _stats(coinched_diffs)
        print(
            f"Donnes coinchées ({len(coinched_diffs)}): "
            f"{coinched_mean:+.2f} ± {coinched_ci:.2f} pt | "
            f"W/L/D={cw}/{cl}/{cd} | p≈{cp:.3e}"
        )


def main():
    torch.set_num_threads(1)
    print("Pré-compilation du solveur C++17…", flush=True)
    SolveurExactCPP("♠", REGLES_STANDARD)
    _targeted_tests()
    certify_rules(
        "STANDARD", REGLES_STANDARD, nb_deals=300, seed_base=350000
    )
    certify_rules(
        "FFB", VARIANTE_POINTS_FAITS, nb_deals=300, seed_base=350000
    )


if __name__ == "__main__":
    main()
