"""Strict Python/C++ parity checks and a small exact-solver benchmark."""

import random
import time

from moteur import (
    COULEURS,
    RANGS,
    cartes_jouables,
    gagnant_pli,
)
from regles import REGLES_STANDARD
from solveur_cpp import SolveurExactCPP, carte_vers_index, index_vers_carte
from solveur_exact import SolveurExact


SEED = 20261202
WIDE_ALPHA = -100000
WIDE_BETA = 100000


class _NoTransposition(dict):
    def __contains__(self, _key):
        return False

    def __setitem__(self, _key, _value):
        pass


class SolveurExactSansCacheBug(SolveurExact):
    def __init__(self, atout, regles):
        super().__init__(atout, regles)
        self.transposition = _NoTransposition()


def _copy_position(hands, trick):
    return [list(hand) for hand in hands], list(trick)


def _deal(rng):
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    rng.shuffle(deck)
    return [deck[i * 8:(i + 1) * 8] for i in range(4)]


def _build_position(rng, depth, trick_length, rules, atout):
    hands = _deal(rng)
    leader = rng.randrange(4)

    for _ in range(8 - depth):
        trick = []
        for offset in range(4):
            player = (leader + offset) % 4
            legal = cartes_jouables(hands[player], trick, atout, player, rules)
            card = rng.choice(legal)
            hands[player].remove(card)
            trick.append((player, card))
        leader = gagnant_pli(trick, atout)[0]

    trick = []
    for offset in range(trick_length):
        player = (leader + offset) % 4
        legal = cartes_jouables(hands[player], trick, atout, player, rules)
        card = rng.choice(legal)
        hands[player].remove(card)
        trick.append((player, card))
    return hands, trick, leader


def _format_position(hands, trick, leader, metadata):
    return (
        f"leader={leader}, trick={trick}, "
        f"hands={hands}, metadata={metadata}"
    )


def _fail(kind, case_index, expected, actual, hands, trick, leader, metadata):
    message = (
        f"DIVERGENCE {kind}, cas {case_index}: Python={expected}, C++={actual}\n"
        + _format_position(hands, trick, leader, metadata)
    )
    print(message, flush=True)
    raise AssertionError(message)


def test_parity(case_count=500):
    rng = random.Random(SEED)
    for case_index in range(case_count):
        depth = rng.choice((3, 4, 5))
        trick_length = rng.randrange(4)
        atout = rng.choice(COULEURS)
        rules = dict(REGLES_STANDARD)
        rules["monter_si_partenaire_maitre"] = bool(rng.getrandbits(1))
        rules["couper_si_partenaire_maitre"] = bool(rng.getrandbits(1))
        hands, trick, leader = _build_position(
            rng, depth, trick_length, rules, atout
        )
        metadata = {
            "depth": depth,
            "atout": atout,
            "contrat": rng.randrange(80, 161, 10),
            "camp_att": rng.randrange(2),
            "pts_cumules_att": rng.randrange(163),
            "belote_att": bool(rng.getrandbits(1)),
            "monter": rules["monter_si_partenaire_maitre"],
            "couper": rules["couper_si_partenaire_maitre"],
        }

        reference = SolveurExactSansCacheBug(atout, rules)
        reference_contract = SolveurExact(atout, rules)
        actual = SolveurExactCPP(atout, rules)
        py_hands, py_trick = _copy_position(hands, trick)
        expected = reference.minimax(
            py_hands, py_trick, leader, WIDE_ALPHA, WIDE_BETA
        )
        cpp_hands, cpp_trick = _copy_position(hands, trick)
        received = actual.minimax(
            cpp_hands, cpp_trick, leader, WIDE_ALPHA, WIDE_BETA
        )
        if expected != received:
            _fail(
                "minimax", case_index, expected, received, hands, trick,
                leader, metadata,
            )

        py_hands, py_trick = _copy_position(hands, trick)
        expected = reference_contract.minimax_contrat(
            py_hands, py_trick, leader, WIDE_ALPHA, WIDE_BETA,
            metadata["contrat"], metadata["camp_att"],
            metadata["pts_cumules_att"], metadata["belote_att"],
        )
        cpp_hands, cpp_trick = _copy_position(hands, trick)
        received = actual.minimax_contrat(
            cpp_hands, cpp_trick, leader, WIDE_ALPHA, WIDE_BETA,
            metadata["contrat"], metadata["camp_att"],
            metadata["pts_cumules_att"], metadata["belote_att"],
            est_capot=False,
        )
        if expected != received:
            _fail(
                "minimax_contrat", case_index, expected, received, hands,
                trick, leader, metadata,
            )
        if case_index and case_index % 50 == 0:
            print(f"Parite stricte: {case_index}/{case_count}", flush=True)
    print(f"Parite stricte: {case_count}/{case_count} cas, 0 divergence.")


def test_batch():
    rng = random.Random(SEED + 1)
    atout = COULEURS[2]
    rules = dict(REGLES_STANDARD)
    rules["monter_si_partenaire_maitre"] = False
    rules["couper_si_partenaire_maitre"] = True
    player = 0
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    rng.shuffle(deck)
    active_hand = deck[:3]
    remaining = deck[3:]
    worlds = []
    for _ in range(10):
        cards = list(remaining)
        rng.shuffle(cards)
        worlds.append([
            list(active_hand),
            cards[0:3],
            cards[3:6],
            cards[6:9],
        ])

    candidates = cartes_jouables(active_hand, [], atout, player, rules)
    contract = 120
    camp_att = 1
    points_so_far = 37
    belote_by_world = [bool(rng.getrandbits(1)) for _ in worlds]
    cpp = SolveurExactCPP(atout, rules)
    received = cpp.evaluer_coups_mondes(
        worlds, [], player, player, candidates, contract, camp_att,
        points_so_far, 0, belote_by_world,
    )

    expected = []
    reference = SolveurExact(atout, rules)
    for candidate in candidates:
        candidate_scores = []
        for world, belote in zip(worlds, belote_by_world):
            hands = [list(hand) for hand in world]
            hands[player].remove(candidate)
            score = reference.minimax_contrat(
                hands, [(player, candidate)], player, WIDE_ALPHA, WIDE_BETA,
                contract, camp_att, points_so_far, belote,
            )
            candidate_scores.append(score if player % 2 == 0 else -score)
        expected.append(sum(candidate_scores) / len(candidate_scores))

    for index, (want, got) in enumerate(zip(expected, received)):
        if abs(want - got) > 1e-9:
            _fail(
                "evaluer_coups_mondes", index, want, got, worlds[0], [],
                player, {"candidate": candidates[index]},
            )
    print(
        f"Batch PIMC: 10 mondes x {len(candidates)} coups, "
        "moyennes identiques au solveur Python."
    )

    capot_world = [
        [("A", COULEURS[0])],
        [("7", COULEURS[0])],
        [("8", COULEURS[1])],
        [("7", COULEURS[1])],
    ]
    capot_solver = SolveurExactCPP(COULEURS[0], rules)
    capot_score = capot_solver.evaluer_coups_mondes(
        [capot_world], [], 0, 0, [capot_world[0][0]], 80, 0, 0, 7,
        [False], est_capot=True,
    )
    if capot_score != [1021.0]:
        _fail(
            "evaluer_coups_mondes capot", 0, [1021.0], capot_score,
            capot_world, [], 0, {"plis_cumules_att": 7},
        )
    print("Batch capot: cas singleton vérifié (score +1021).")


def benchmark():
    rng = random.Random(SEED + 2)
    atout = COULEURS[0]
    rules = dict(REGLES_STANDARD)
    sample_deals = [_deal(rng) for _ in range(10)]
    print("\nBenchmark minimax_contrat — moyenne de 10 donnes", flush=True)
    print("| Plis restants | Cartes | Python (ms) | C++ (ms) | Speedup |")
    print("|---:|---:|---:|---:|---:|")

    for tricks in (4, 5, 6):
        python_total = 0.0
        cpp_total = 0.0
        cpp_solver = SolveurExactCPP(atout, rules)
        for deal_index, full_deal in enumerate(sample_deals):
            hands = [list(hand[:tricks]) for hand in full_deal]
            contract = 120
            attacking_team = deal_index % 2
            points_so_far = (deal_index * 17) % 120
            belote = bool(deal_index & 1)
            leader = deal_index % 4

            python_solver = SolveurExact(atout, rules)
            started = time.perf_counter()
            python_score = python_solver.minimax_contrat(
                [list(hand) for hand in hands], [], leader,
                WIDE_ALPHA, WIDE_BETA, contract, attacking_team,
                points_so_far, belote,
            )
            python_total += time.perf_counter() - started

            started = time.perf_counter()
            cpp_score = cpp_solver.minimax_contrat(
                [list(hand) for hand in hands], [], leader,
                WIDE_ALPHA, WIDE_BETA, contract, attacking_team,
                points_so_far, belote,
            )
            cpp_total += time.perf_counter() - started
            if python_score != cpp_score:
                _fail(
                    "benchmark minimax_contrat", deal_index, python_score,
                    cpp_score, hands, [], leader,
                    {"atout": atout, "plis": tricks},
                )

        python_ms = python_total * 100.0
        cpp_ms = cpp_total * 100.0
        speedup = python_total / cpp_total if cpp_total else float("inf")
        print(
            f"| {tricks} | {tricks * 4} | {python_ms:.2f} | "
            f"{cpp_ms:.2f} | x{speedup:.2f} |",
            flush=True,
        )

    for tricks in (7, 8):
        cpp_total = 0.0
        cpp_solver = SolveurExactCPP(atout, rules)
        for deal_index, full_deal in enumerate(sample_deals):
            hands = [list(hand[:tricks]) for hand in full_deal]
            started = time.perf_counter()
            cpp_solver.minimax_contrat(
                [list(hand) for hand in hands], [], deal_index % 4,
                WIDE_ALPHA, WIDE_BETA, 120, deal_index % 2,
                (deal_index * 17) % 120, bool(deal_index & 1),
            )
            cpp_total += time.perf_counter() - started
        print(
            f"| {tricks} | {tricks * 4} | — | "
            f"{cpp_total * 100.0:.2f} | — |",
            flush=True,
        )

    print("\nBenchmark evaluer_coups_mondes — 20 mondes, tous les coups en entame")
    print("| Pli | Cartes restantes | Coups | Monde | Temps C++ (ms) |")
    print("|---:|---:|---:|---:|---:|")
    for tricks, trick_number in ((5, 4), (6, 3), (7, 2)):
        deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
        rng.shuffle(deck)
        active_hand = deck[:tricks]
        unknown = deck[tricks:]
        worlds = []
        for _ in range(20):
            available = list(unknown)
            rng.shuffle(available)
            worlds.append([
                list(active_hand),
                available[:tricks],
                available[tricks:2 * tricks],
                available[2 * tricks:3 * tricks],
            ])
        candidates = cartes_jouables(active_hand, [], atout, 0, rules)
        cpp_solver = SolveurExactCPP(atout, rules)
        belote_values = [bool(rng.getrandbits(1)) for _ in worlds]
        started = time.perf_counter()
        cpp_solver.evaluer_coups_mondes(
            worlds, [], 0, 0, candidates, 120, 0, 45, 8 - tricks,
            belote_values,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        print(
            f"| {trick_number} | {tricks * 4} | {len(candidates)} | "
            f"20 | {elapsed_ms:.2f} |",
            flush=True,
        )


def main():
    assert carte_vers_index("7", COULEURS[0]) == 0
    assert index_vers_carte(31) == ("A", COULEURS[3])
    test_parity()
    test_batch()
    benchmark()


if __name__ == "__main__":
    main()
