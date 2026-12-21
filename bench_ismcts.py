"""Functional, timing and paired-match checks for BotISMCTS."""

import concurrent.futures
import math
import os
import random
import statistics
import time

from bench_clean import _distribuer
from ia_modele_v2 import JoueurIA_V2
from ismcts_cpp import BotISMCTS, _get_library
from moteur import cartes_jouables
from partie import jouer_donne
from regles import REGLES_STANDARD
from solveur_cpp import carte_vers_index, index_vers_carte


SEED_BASE = 6000
NB_DONNES = 300
NB_WORKERS = min(8, os.cpu_count() or 4)


def _reset_bot(bot):
    bot.historique = []
    bot.encheres = []
    bot.belote_declaree = None
    bot.last_ismcts = None
    if hasattr(bot, "decision_log"):
        bot.decision_log.clear()


def _margin(result, team):
    return 0 if result is None else result["scores"][team] - result["scores"][1 - team]


def _bot_config(pli_max, iterations=4000, worlds=50):
    return {
        "pli_max_ismcts": pli_max,
        "nb_mondes": worlds,
        "facteur_pool": 4,
        "nb_iterations": iterations,
        "c_uct": 0.7,
    }


def test_speed_and_legality():
    print("\n=== Test vitesse et légalité (20 décisions par pli) ===", flush=True)
    random.seed(20261204)
    bots = [BotISMCTS(**_bot_config(2)) for _ in range(4)]
    decisions = {1: [], 2: []}
    rng = random.Random(20261204)
    deal_index = 0
    while min(len(decisions[1]), len(decisions[2])) < 20 and deal_index < 100:
        hands = _distribuer(rng)
        for bot in bots:
            _reset_bot(bot)
        random.seed(80000 + deal_index)
        jouer_donne(deal_index % 4, bots, dict(REGLES_STANDARD), mains=hands)
        for bot in bots:
            for entry in bot.decision_log:
                phase = entry["pli"]
                if phase in decisions and len(decisions[phase]) < 20:
                    decisions[phase].append(entry)
        deal_index += 1

    for phase in (1, 2):
        entries = decisions[phase]
        if len(entries) < 20:
            raise RuntimeError(
                f"Seulement {len(entries)} décisions mesurées au pli {phase}."
            )
        cpp = statistics.mean(entry["cpp_ms"] for entry in entries[:20])
        generation = statistics.mean(
            entry["world_gen_ms"] for entry in entries[:20]
        )
        print(
            f"Pli {phase}: {len(entries[:20])} décisions, "
            f"génération Hybride v4 {generation:.2f} ms/décision, "
            f"C++ 4 000 itérations {cpp:.2f} ms/décision."
        )
        if any(entry["carte"] is None for entry in entries[:20]):
            raise AssertionError(f"Un coup est absent au pli {phase}.")
        if any(
            entry["carte"] not in entry["legaux"]
            for entry in entries[:20]
        ):
            raise AssertionError(f"Un coup ISMCTS est illégal au pli {phase}.")
    print("Décisions légales: 40/40 (100 %).")


def _case_data():
    return [
        {
            "number": 4,
            "player": 1,
            "main": [
                ("7", "♦"), ("R", "♦"), ("A", "♦"), ("10", "♠"),
                ("R", "♥"), ("A", "♥"), ("8", "♣"), ("A", "♣"),
            ],
            "contract": {
                "valeur": 120, "atout": "♦", "joueur": 2,
                "dernier_encherisseur": 0, "coinche": 1, "capot": False,
            },
            "auctions": [
                (1, "passe"), (2, (100, "♦")), (3, (110, "♣")),
                (0, (120, "♦")), (1, "coinche"),
            ],
        },
        {
            "number": 6,
            "player": 3,
            "main": [
                ("7", "♠"), ("R", "♠"), ("A", "♠"), ("7", "♥"),
                ("V", "♥"), ("V", "♦"), ("10", "♣"), ("A", "♣"),
            ],
            "contract": {
                "valeur": 130, "atout": "♠", "joueur": 2,
                "dernier_encherisseur": 0, "coinche": 1, "capot": False,
            },
            "auctions": [
                (3, "passe"), (0, "passe"), (1, (80, "♦")),
                (2, (110, "♠")), (3, (120, "♦")), (0, (130, "♠")),
                (1, "passe"), (2, "passe"), (3, "coinche"),
            ],
        },
    ]


def test_qualitative_cases():
    print("\n=== Inspection des cas d'audit 4 et 6 ===", flush=True)
    random.seed(64006)
    for case in _case_data():
        player = case["player"]
        main = case["main"]
        contract = case["contract"]
        auctions = list(case["auctions"])
        legal = cartes_jouables(
            main, [], contract["atout"], player, REGLES_STANDARD
        )
        v2 = JoueurIA_V2()
        v2.encheres = list(auctions)
        v2_choice = v2.jouer_carte(
            main, legal, [], contract, player, REGLES_STANDARD
        )

        bot = BotISMCTS(**_bot_config(1))
        bot.encheres = list(auctions)
        ismcts_choice = bot.jouer_carte(
            main, legal, [], contract, player, REGLES_STANDARD
        )
        if ismcts_choice not in legal:
            raise AssertionError(f"ISMCTS a joué illégalement dans le cas {case['number']}.")

        print(
            f"\nCas {case['number']} — J{player}, contrat {contract['valeur']} "
            f"{contract['atout']} coinché; choix V2: {v2_choice[0]}{v2_choice[1]}, "
            f"ISMCTS: {ismcts_choice[0]}{ismcts_choice[1]}"
        )
        print("  Coup candidat             visites     valeur moyenne")
        for entry in sorted(
            bot.last_ismcts["candidats"],
            key=lambda item: (-item["visites"], -item["valeur"]),
        ):
            card = entry["carte"]
            suffix = "  <- ISMCTS" if card == ismcts_choice else ""
            if card == v2_choice:
                suffix += "  <- V2"
            print(
                f"  {card[0]}{card[1]:<20}"
                f"{entry['visites']:>8d}       {entry['valeur']:+.4f}{suffix}"
            )


def _run_pair_chunk(args):
    indices, seed_base, config = args
    ismcts_a = [BotISMCTS(**config), BotISMCTS(**config)]
    v2_b = [JoueurIA_V2(), JoueurIA_V2()]
    results = []
    for index in indices:
        hands = _distribuer(random.Random(seed_base + index))
        donor = index % 4
        for bot in (*ismcts_a, *v2_b):
            _reset_bot(bot)
        random.seed(seed_base + 2 * index)
        aller = jouer_donne(
            donor,
            [ismcts_a[0], v2_b[0], ismcts_a[1], v2_b[1]],
            dict(REGLES_STANDARD),
            mains=hands,
        )
        margin_aller = _margin(aller, 0)

        for bot in (*ismcts_a, *v2_b):
            _reset_bot(bot)
        random.seed(seed_base + 2 * index + 1)
        retour = jouer_donne(
            donor,
            [v2_b[0], ismcts_a[0], v2_b[1], ismcts_a[1]],
            dict(REGLES_STANDARD),
            mains=hands,
        )
        margin_retour = _margin(retour, 1)
        results.append((margin_aller + margin_retour) / 2.0)
    return results


def _summarize(values, name, elapsed):
    mean = statistics.mean(values)
    stddev = statistics.stdev(values) if len(values) > 1 else 0.0
    ci95 = 1.96 * stddev / math.sqrt(len(values))
    wins = sum(value > 0 for value in values)
    losses = sum(value < 0 for value in values)
    draws = len(values) - wins - losses
    print(
        f"{name}: {mean:+.2f} ± {ci95:.2f} pts (IC95 %), "
        f"W/L/D {wins}/{losses}/{draws}, {elapsed:.1f} s",
        flush=True,
    )


def run_duel(pli_max):
    print(
        f"\n=== Duel miroir ISMCTS pli(s) 1–{pli_max}: "
        f"{NB_DONNES} donnes / {2 * NB_DONNES} manches ===",
        flush=True,
    )
    config = _bot_config(pli_max)
    indices = list(range(NB_DONNES))
    chunks = [indices[start:start + 5] for start in range(0, NB_DONNES, 5)]
    jobs = [(chunk, SEED_BASE, config) for chunk in chunks]
    started = time.perf_counter()
    values = []
    completed = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=NB_WORKERS, initializer=_worker_init
    ) as executor:
        futures = [executor.submit(_run_pair_chunk, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            values.extend(future.result())
            completed += 5
            if completed % 25 == 0 or completed >= NB_DONNES:
                print(
                    f"  Progression: {min(completed, NB_DONNES)}/{NB_DONNES}",
                    flush=True,
                )
    elapsed = time.perf_counter() - started
    if len(values) != NB_DONNES:
        raise RuntimeError(
            f"Résultats incomplets: {len(values)}/{NB_DONNES} donnes miroir."
        )
    _summarize(values, f"ISMCTS pli(s) 1–{pli_max} vs V2", elapsed)
    return values


def _worker_init():
    import torch

    torch.set_num_threads(1)


def smoke_test():
    print("\n=== Smoke test sur 2 donnes miroir ===", flush=True)
    started = time.perf_counter()
    values = _run_pair_chunk(
        ([0, 1], SEED_BASE, _bot_config(1, iterations=400, worlds=12))
    )
    _summarize(values, "Smoke ISMCTS (400 itérations, 12 mondes)", time.perf_counter() - started)


def main():
    import torch

    torch.set_num_threads(1)
    _get_library()
    test_speed_and_legality()
    test_qualitative_cases()
    smoke_test()
    run_duel(1)
    run_duel(2)


if __name__ == "__main__":
    main()
