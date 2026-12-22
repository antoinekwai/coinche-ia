"""Preflight checks and paired mirror certification for BotChampionV8."""

import concurrent.futures
import math
import multiprocessing as mp
import os
import random
import statistics
import time
from pathlib import Path

import torch

from bot_champion_v8 import BotChampionV8
from bot_mc_ia_v6 import BotMCIAv6
from moteur import (
    COULEURS,
    RANGS,
    cartes_jouables,
    decompte,
    equipe_belote,
    gagnant_pli,
    points,
)
from partie import phase_annonces
from regles import REGLES_STANDARD, VARIANTE_POINTS_FAITS
from solveur_cpp import SolveurExactCPP


_ROOT = Path(__file__).resolve().parent
_SEED_BASE = 120_000
_NB_DEALS = 500
_CHUNK_SIZE = 25
_WORKERS = min(8, os.cpu_count() or 4)
_WORKER_BOTS = None
_WORKER_RULES = None


def _deal(rng):
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    rng.shuffle(deck)
    return [deck[index * 8:(index + 1) * 8] for index in range(4)]


def _reset_bot(bot):
    bot.historique = []
    bot.encheres = []
    bot.belote_declaree = None
    nested = getattr(bot, "ia_v2", None)
    if nested is not None:
        nested.historique = []
        nested.encheres = []
        nested.belote_declaree = None


def _auction_log(bots):
    logs = [
        list(getattr(bot, "encheres", []) or [])
        for bot in bots
    ]
    return max(logs, key=len, default=[])


def _play_deal(dealer, bots, dealt_hands, rules):
    hands = [list(hand) for hand in dealt_hands]
    contract = phase_annonces(
        hands, dealer, bots, dict(rules), afficher=False
    )
    auction = _auction_log(bots)
    if contract is None:
        return None, auction

    for bot in bots:
        bot.encheres = list(auction)

    atout = contract["atout"]
    belote_team = equipe_belote(dealt_hands, atout)
    points_by_team = [0, 0]
    tricks_by_team = [0, 0]
    history = []
    leader = (dealer + 1) % 4
    final_trick_team = None
    card_moves = 0

    for trick_number in range(1, 9):
        trick = []
        for offset in range(4):
            player = (leader + offset) % 4
            legal = cartes_jouables(
                hands[player], trick, atout, player, rules
            )
            bot = bots[player]
            bot.historique = list(history)
            bot.encheres = list(auction)
            card = bot.jouer_carte(
                hands[player], legal, trick, contract, player, rules
            )
            if card not in legal:
                raise AssertionError(
                    f"{bot.nom} a joué {card!r}, coup illégal parmi {legal!r}."
                )
            hands[player].remove(card)
            trick.append((player, card))
            history.append((player, card))
            card_moves += 1

        winner = gagnant_pli(trick, atout)[0]
        team = winner % 2
        tricks_by_team[team] += 1
        points_by_team[team] += sum(
            points(card, atout) for _, card in trick
        )
        if trick_number == 8:
            points_by_team[team] += rules["dix_de_der"]
            final_trick_team = team
        leader = winner

    final_scores, succeeded = decompte(
        contract,
        points_by_team,
        tricks_by_team,
        belote_team,
        rules,
        der_equipe=final_trick_team,
    )
    result = {
        "scores": final_scores,
        "contract": dict(contract),
        "points": points_by_team,
        "belote_team": belote_team,
        "succeeded": succeeded,
        "card_moves": card_moves,
    }
    return result, auction


def _preflight_legality():
    print("\n=== Pré-contrôle de légalité ===", flush=True)
    for rules, label in (
        (REGLES_STANDARD, "Standard"),
        (VARIANTE_POINTS_FAITS, "FFB"),
    ):
        active = 0
        bots = [
            BotChampionV8(),
            BotMCIAv6(),
            BotChampionV8(),
            BotMCIAv6(),
        ]
        for index in range(10):
            for bot in bots:
                _reset_bot(bot)
            seed = 12010 + index + (0 if label == "Standard" else 10_000)
            random.seed(seed)
            result, _ = _play_deal(
                index % 4,
                bots,
                _deal(random.Random(seed)),
                rules,
            )
            active += int(result is not None)
        print(
            f"{label}: légalité vérifiée sur 10 donnes "
            f"({active} contrats joués).",
            flush=True,
        )


def _qualitative_examples():
    from entrainer_pli1_pro import _case_data

    print(
        "\n=== Contrôle qualitatif — Exemples 4 et 6 ===",
        flush=True,
    )
    for case in _case_data():
        bot = BotChampionV8()
        _reset_bot(bot)
        bot.encheres = list(case["auctions"])
        legal = cartes_jouables(
            case["main"],
            [],
            case["contract"]["atout"],
            case["player"],
            REGLES_STANDARD,
        )
        chosen = bot.jouer_carte(
            case["main"],
            legal,
            [],
            case["contract"],
            case["player"],
            REGLES_STANDARD,
        )
        forbidden = ("R", case["contract"]["atout"])
        print(
            f"Exemple {case['number']} — "
            f"{case['contract']['valeur']}{case['contract']['atout']} "
            f"coinché : BotChampionV8 joue {chosen[0]}{chosen[1]}.",
            flush=True,
        )
        if chosen == forbidden:
            raise AssertionError(
                f"BotChampionV8 joue {forbidden!r} dans l'exemple "
                f"{case['number']}."
            )


def _latency_check(active_deals=20):
    print(
        f"\n=== Latence mono-thread — {active_deals} donnes actives ===",
        flush=True,
    )
    bots = [
        BotChampionV8(),
        BotMCIAv6(),
        BotChampionV8(),
        BotMCIAv6(),
    ]
    active = 0
    attempts = 0
    active_elapsed = 0.0
    total_moves = 0
    while active < active_deals:
        seed = 18_000 + attempts
        attempts += 1
        for bot in bots:
            _reset_bot(bot)
        random.seed(seed)
        started = time.perf_counter()
        result, _ = _play_deal(
            (attempts - 1) % 4,
            bots,
            _deal(random.Random(seed)),
            REGLES_STANDARD,
        )
        elapsed = time.perf_counter() - started
        if result is not None:
            active += 1
            active_elapsed += elapsed
            total_moves += result["card_moves"]
        if attempts >= active_deals * 5 and active < active_deals:
            raise RuntimeError(
                f"Seulement {active} donnes actives après {attempts} essais."
            )
    print(
        f"Temps moyen : {active_elapsed / active:.3f} s/manche; "
        f"{1000.0 * active_elapsed / total_moves:.2f} ms/coup "
        f"({active} manches actives, {attempts} essais).",
        flush=True,
    )


def _worker_init(rules):
    global _WORKER_BOTS, _WORKER_RULES
    torch.set_num_threads(1)
    _WORKER_BOTS = {
        "v8": [BotChampionV8(), BotChampionV8()],
        "v6": [BotMCIAv6(), BotMCIAv6()],
    }
    _WORKER_RULES = dict(rules)


def _margin(result, team):
    if result is None:
        return 0.0
    scores = result["scores"]
    return float(scores[team] - scores[1 - team])


def _points_for_pair(outbound, returned):
    v8_points = []
    v6_points = []
    for result, v8_team in ((outbound, 0), (returned, 1)):
        if result is None:
            continue
        v6_team = 1 - v8_team
        v8_raw = float(result["points"][v8_team])
        v6_raw = float(result["points"][v6_team])
        v8_belote = v8_raw
        v6_belote = v6_raw
        belote_team = result["belote_team"]
        if belote_team == v8_team:
            v8_belote += _WORKER_RULES["points_belote"]
        elif belote_team == v6_team:
            v6_belote += _WORKER_RULES["points_belote"]
        v8_points.append((v8_raw, v8_belote))
        v6_points.append((v6_raw, v6_belote))
    if not v8_points:
        return None, None
    return (
        tuple(statistics.mean(values[i] for values in v8_points) for i in range(2)),
        tuple(statistics.mean(values[i] for values in v6_points) for i in range(2)),
    )


def _play_mirror_chunk(bounds):
    if _WORKER_BOTS is None or _WORKER_RULES is None:
        raise RuntimeError("Worker de certification non initialisé.")
    start, stop, seed_base = bounds
    bots_v8 = _WORKER_BOTS["v8"]
    bots_v6 = _WORKER_BOTS["v6"]
    rows = []
    for index in range(start, stop):
        hands = _deal(random.Random(seed_base + index))
        dealer = index % 4
        for bot in (*bots_v8, *bots_v6):
            _reset_bot(bot)

        random.seed(seed_base + 2 * index)
        outbound, auction_out = _play_deal(
            dealer,
            [bots_v8[0], bots_v6[0], bots_v8[1], bots_v6[1]],
            hands,
            _WORKER_RULES,
        )
        margin_outbound = _margin(outbound, 0)

        for bot in (*bots_v8, *bots_v6):
            _reset_bot(bot)
        random.seed(seed_base + 2 * index + 1)
        returned, auction_return = _play_deal(
            dealer,
            [bots_v6[0], bots_v8[0], bots_v6[1], bots_v8[1]],
            hands,
            _WORKER_RULES,
        )
        margin_return = _margin(returned, 1)
        points_v8, points_v6 = _points_for_pair(outbound, returned)
        contracts = (
            None if outbound is None else dict(outbound["contract"]),
            None if returned is None else dict(returned["contract"]),
        )
        rows.append({
            "deal_id": index,
            "margin": (margin_outbound + margin_return) / 2.0,
            "contracts": contracts,
            "points_v8": points_v8,
            "points_v6": points_v6,
            "auctions_differ": (
                auction_out != auction_return
                or contracts[0] != contracts[1]
            ),
        })
    return rows


def _ci95(values):
    if len(values) < 2:
        return 0.0
    return 1.96 * statistics.stdev(values) / math.sqrt(len(values))


def _sign_test_p(wins, losses):
    count = wins + losses
    if not count:
        return 1.0
    z = max(0.0, (abs(wins - losses) - 1.0) / math.sqrt(count))
    return math.erfc(z / math.sqrt(2.0))


def _matches_contract(row, predicate):
    return any(
        contract is not None and predicate(contract)
        for contract in row["contracts"]
    )


def _summarize_net(reports, label, predicate):
    chosen = [
        row for row in reports
        if predicate is None or _matches_contract(row, predicate)
    ]
    margins = [row["margin"] for row in chosen]
    wins = sum(value > 0 for value in margins)
    losses = sum(value < 0 for value in margins)
    draws = len(margins) - wins - losses
    if not margins:
        print(f"| {label} | 0 | n/a | 0/0/0 | n/a |", flush=True)
        return
    print(
        f"| {label} | {len(margins):,} | "
        f"{statistics.mean(margins):+.2f} ± {_ci95(margins):.2f} pts | "
        f"{wins}/{losses}/{draws} | {_sign_test_p(wins, losses):.4f} |",
        flush=True,
    )


def _summarize_points(reports):
    chosen = [
        row for row in reports
        if row["points_v8"] is not None and row["points_v6"] is not None
    ]
    print(
        "\nPoints faits (incluant le Dix de Der) — moyenne par équipe et donne "
        "appariée; avec belote ajoute les points de belote au détenteur.",
        flush=True,
    )
    print(
        "| Mesure | n donnes | BotChampionV8 | BotMCIAv6 | "
        "Différence appariée ± IC95 % |"
    )
    print("|---|---:|---:|---:|---:|")
    if not chosen:
        print("| Aucun contrat joué | 0 | n/a | n/a | n/a |", flush=True)
        return
    for point_index, label in enumerate(("Hors belote", "Avec belote")):
        values_v8 = [row["points_v8"][point_index] for row in chosen]
        values_v6 = [row["points_v6"][point_index] for row in chosen]
        differences = [
            left - right for left, right in zip(values_v8, values_v6)
        ]
        print(
            f"| {label} | {len(chosen):,} | "
            f"{statistics.mean(values_v8):.2f} | "
            f"{statistics.mean(values_v6):.2f} | "
            f"{statistics.mean(differences):+.2f} ± {_ci95(differences):.2f} |",
            flush=True,
        )


def _certify(rules, label):
    jobs = [
        (start, min(start + _CHUNK_SIZE, _NB_DEALS), _SEED_BASE)
        for start in range(0, _NB_DEALS, _CHUNK_SIZE)
    ]
    reports = []
    started = time.perf_counter()
    completed = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=_WORKERS,
        mp_context=mp.get_context("spawn"),
        initializer=_worker_init,
        initargs=(dict(rules),),
    ) as executor:
        futures = [
            executor.submit(_play_mirror_chunk, job) for job in jobs
        ]
        for future in concurrent.futures.as_completed(futures):
            chunk = future.result()
            reports.extend(chunk)
            completed += len(chunk)
            print(
                f"{label}: {completed:,}/{_NB_DEALS:,} donnes "
                f"({time.perf_counter() - started:.1f} s)",
                flush=True,
            )

    reports.sort(key=lambda row: row["deal_id"])
    if len(reports) != _NB_DEALS:
        raise RuntimeError(
            f"Certification {label} incomplète: "
            f"{len(reports)}/{_NB_DEALS} donnes."
        )
    print(
        f"\n=== Certification BotChampionV8 vs BotMCIAv6 — {label} ===\n"
        f"{_NB_DEALS:,} donnes miroir, {_NB_DEALS * 2:,} manches, "
        f"seed_base={_SEED_BASE}, {_WORKERS} workers, "
        f"{time.perf_counter() - started:.1f} s",
        flush=True,
    )
    print(
        "\nA. Marque nette = score BotChampionV8 − score BotMCIAv6",
        flush=True,
    )
    print("| Segment | n | Marque nette ± IC95 % | W/L/D | p approx. |")
    print("|---|---:|---:|---:|---:|")
    _summarize_net(reports, "Global", None)
    _summarize_net(
        reports,
        "80–100 non coinchés",
        lambda contract: (
            80 <= contract["valeur"] <= 100
            and contract.get("coinche", 0) == 0
        ),
    )
    _summarize_net(
        reports,
        "≥110 ou coinchés",
        lambda contract: (
            contract["valeur"] >= 110
            or contract.get("coinche", 0) > 0
        ),
    )
    _summarize_net(
        reports,
        "Coinchés seuls",
        lambda contract: contract.get("coinche", 0) > 0,
    )
    different_auctions = sum(row["auctions_differ"] for row in reports)
    print(
        f"\nDonnes avec enchères ou contrat différents : "
        f"{different_auctions}/{len(reports)}.",
        flush=True,
    )
    _summarize_points(reports)
    return reports


def main():
    torch.set_num_threads(1)
    required = (
        _ROOT / "ia_pli1_pro.pt",
        _ROOT / "ia_pli2_pro.pt",
        _ROOT / "ia_belief_v2.pt",
        _ROOT / "ia_carte_v2_champion.pt",
        _ROOT / "solveur_rapide.cpp",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Ressources nécessaires absentes: " + ", ".join(missing)
        )

    print("Pré-compilation du solveur CPP…", flush=True)
    SolveurExactCPP("♠", REGLES_STANDARD)
    print("Solveur CPP prêt.", flush=True)

    _preflight_legality()
    _qualitative_examples()
    _latency_check(20)
    _certify(REGLES_STANDARD, "Standard")
    _certify(VARIANTE_POINTS_FAITS, "FFB (points faits + contrat)")


if __name__ == "__main__":
    main()
