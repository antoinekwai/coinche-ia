"""Mirror certification and preflight checks for BotChampionV7."""

import concurrent.futures
import math
import multiprocessing as mp
import os
import random
import statistics
import time
from pathlib import Path

import torch

from bot_champion_v7 import BotChampionV7
from bot_mc_ia_v6 import BotMCIAv6
from entrainer_pli1_pro import _case_data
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
from regles import REGLES_STANDARD
from solveur_cpp import SolveurExactCPP


_ROOT = Path(__file__).resolve().parent
_SEED_BASE = 30000
_NB_DEALS = 500
_CHUNK_SIZE = 50
_WORKERS = min(8, os.cpu_count() or 4)
_WORKER_BOTS = None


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


def _play_deal(dealer, bots, dealt_hands):
    hands = [list(hand) for hand in dealt_hands]
    contract = phase_annonces(
        hands, dealer, bots, dict(REGLES_STANDARD), afficher=False
    )
    if contract is None:
        return None

    auction = next(
        (list(bot.encheres) for bot in bots if getattr(bot, "encheres", None)),
        [],
    )
    for bot in bots:
        bot.encheres = list(auction)

    atout = contract["atout"]
    belote_team = equipe_belote(dealt_hands, atout)
    points_by_team = [0, 0]
    tricks_by_team = [0, 0]
    history = []
    leader = (dealer + 1) % 4
    final_trick_team = None

    for trick_number in range(1, 9):
        trick = []
        for offset in range(4):
            player = (leader + offset) % 4
            legal = cartes_jouables(
                hands[player], trick, atout, player, REGLES_STANDARD
            )
            bot = bots[player]
            bot.historique = list(history)
            bot.encheres = list(auction)
            chosen = bot.jouer_carte(
                hands[player], legal, trick, contract, player, REGLES_STANDARD
            )
            if chosen not in legal:
                raise AssertionError(
                    f"{bot.nom} a joué {chosen!r}, coup illégal parmi {legal!r}."
                )
            hands[player].remove(chosen)
            trick.append((player, chosen))
            history.append((player, chosen))

        winner = gagnant_pli(trick, atout)[0]
        team = winner % 2
        points_by_team[team] += sum(points(card, atout) for _, card in trick)
        tricks_by_team[team] += 1
        if trick_number == 8:
            points_by_team[team] += REGLES_STANDARD["dix_de_der"]
            final_trick_team = team
        leader = winner

    final_scores, succeeded = decompte(
        contract,
        points_by_team,
        tricks_by_team,
        belote_team,
        REGLES_STANDARD,
        der_equipe=final_trick_team,
    )
    return {
        "scores": final_scores,
        "contract": dict(contract),
        "points": points_by_team,
        "belote_team": belote_team,
        "succeeded": succeeded,
    }


def _classic_audit():
    print("\n=== Vérification qualitative des entames coinchées ===", flush=True)
    for case in _case_data():
        bot = BotChampionV7()
        _reset_bot(bot)
        bot.encheres = list(case["auctions"])
        legal = cartes_jouables(
            case["main"],
            [],
            case["contract"]["atout"],
            case["player"],
            REGLES_STANDARD,
        )
        choice = bot.jouer_carte(
            case["main"],
            legal,
            [],
            case["contract"],
            case["player"],
            REGLES_STANDARD,
        )
        print(
            f"Exemple {case['number']} — {case['contract']['valeur']}"
            f"{case['contract']['atout']} coinché : "
            f"BotChampionV7 joue {choice[0]}{choice[1]}",
            flush=True,
        )
        forbidden = ("R", case["contract"]["atout"])
        if choice == forbidden:
            raise AssertionError(
                f"Entame suicidaire {forbidden!r} dans l'exemple "
                f"{case['number']}."
            )


def _preflight_legality():
    bots = [BotChampionV7(), BotMCIAv6(), BotChampionV7(), BotMCIAv6()]
    active = 0
    for index in range(10):
        for bot in bots:
            _reset_bot(bot)
        random.seed(12000 + index)
        result = _play_deal(
            index % 4,
            bots,
            _deal(random.Random(12000 + index)),
        )
        active += int(result is not None)
    print(
        f"Légalité vérifiée sur 10 donnes complètes "
        f"({active} contrats joués; chaque coup a été contrôlé).",
        flush=True,
    )


def _latency_check(active_deals=20):
    bots = [BotChampionV7(), BotMCIAv6(), BotChampionV7(), BotMCIAv6()]
    active = 0
    attempts = 0
    elapsed = 0.0
    started = time.perf_counter()
    while active < active_deals:
        index = attempts
        attempts += 1
        for bot in bots:
            _reset_bot(bot)
        seed = 18000 + index
        random.seed(seed)
        result = _play_deal(
            index % 4, bots, _deal(random.Random(seed))
        )
        if result is not None:
            active += 1
            elapsed = time.perf_counter() - started
        if attempts >= active_deals * 5 and active < active_deals:
            raise RuntimeError(
                f"Seulement {active} donnes actives après {attempts} essais."
            )
    mean = elapsed / active_deals
    print(
        f"Latence mono-thread : {mean:.3f} s/manche "
        f"({active_deals} donnes actives, {attempts} essais).",
        flush=True,
    )


def _worker_init():
    global _WORKER_BOTS
    torch.set_num_threads(1)
    _WORKER_BOTS = {
        "v7": [BotChampionV7(), BotChampionV7()],
        "v6": [BotMCIAv6(), BotMCIAv6()],
    }


def _margin(result, team):
    if result is None:
        return 0.0
    return float(result["scores"][team] - result["scores"][1 - team])


def _play_mirror_chunk(bounds):
    if _WORKER_BOTS is None:
        raise RuntimeError("Worker non initialisé.")
    start, stop, seed_base = bounds
    bots_v7 = _WORKER_BOTS["v7"]
    bots_v6 = _WORKER_BOTS["v6"]
    rows = []
    for index in range(start, stop):
        hands = _deal(random.Random(seed_base + index))
        dealer = index % 4
        for bot in (*bots_v7, *bots_v6):
            _reset_bot(bot)

        random.seed(seed_base + 2 * index)
        outbound = _play_deal(
            dealer,
            [bots_v7[0], bots_v6[0], bots_v7[1], bots_v6[1]],
            hands,
        )
        margin_outbound = _margin(outbound, 0)

        for bot in (*bots_v7, *bots_v6):
            _reset_bot(bot)
        random.seed(seed_base + 2 * index + 1)
        returned = _play_deal(
            dealer,
            [bots_v6[0], bots_v7[0], bots_v6[1], bots_v7[1]],
            hands,
        )
        margin_return = _margin(returned, 1)

        selected = outbound if outbound is not None else returned
        points_v7 = []
        points_v6 = []
        for result, v7_team in ((outbound, 0), (returned, 1)):
            if result is None:
                continue
            v6_team = 1 - v7_team
            v7_points = float(result["points"][v7_team])
            v6_points = float(result["points"][v6_team])
            if result["belote_team"] == v7_team:
                v7_points_with_belote = (
                    v7_points + REGLES_STANDARD["points_belote"]
                )
                v6_points_with_belote = v6_points
            elif result["belote_team"] == v6_team:
                v7_points_with_belote = v7_points
                v6_points_with_belote = (
                    v6_points + REGLES_STANDARD["points_belote"]
                )
            else:
                v7_points_with_belote = v7_points
                v6_points_with_belote = v6_points
            points_v7.append((v7_points, v7_points_with_belote))
            points_v6.append((v6_points, v6_points_with_belote))

        if points_v7:
            average_v7 = tuple(
                statistics.mean(pair[index] for pair in points_v7)
                for index in range(2)
            )
            average_v6 = tuple(
                statistics.mean(pair[index] for pair in points_v6)
                for index in range(2)
            )
        else:
            average_v7 = average_v6 = None

        rows.append({
            "deal_id": index,
            "margin": (margin_outbound + margin_return) / 2.0,
            "contract": (
                None if selected is None else dict(selected["contract"])
            ),
            "points_v7": average_v7,
            "points_v6": average_v6,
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


def _summarize_net(reports, label, predicate):
    chosen = [row for row in reports if predicate(row["contract"])]
    margins = [row["margin"] for row in chosen]
    wins = sum(value > 0 for value in margins)
    losses = sum(value < 0 for value in margins)
    draws = len(margins) - wins - losses
    print(
        f"| {label} | {len(margins):,} | "
        f"{statistics.mean(margins):+.2f} ± {_ci95(margins):.2f} pts | "
        f"{wins}/{losses}/{draws} | "
        f"{_sign_test_p(wins, losses):.4f} |",
        flush=True,
    )


def _summarize_points(reports):
    chosen = [
        row for row in reports
        if row["points_v7"] is not None and row["points_v6"] is not None
    ]
    if not chosen:
        print("Aucune manche active pour le bilan des points faits.", flush=True)
        return

    print(
        "\nB. Points faits — moyenne par équipe et par manche active "
        "(le total inclut les points du Dix de Der). "
        "« Avec belote » ajoute 20 points au camp détenteur du Roi et de "
        "la Dame d'atout; ce bonus est distinct du score officiel.",
        flush=True,
    )
    print("| Mesure | n donnes | BotChampionV7 | BotMCIAv6 | Différence appariée ± IC95 % |")
    print("|---|---:|---:|---:|---:|")
    for index, label in enumerate(("Hors belote", "Avec belote")):
        values_v7 = [row["points_v7"][index] for row in chosen]
        values_v6 = [row["points_v6"][index] for row in chosen]
        differences = [left - right for left, right in zip(values_v7, values_v6)]
        print(
            f"| {label} | {len(chosen):,} | "
            f"{statistics.mean(values_v7):.2f} | "
            f"{statistics.mean(values_v6):.2f} | "
            f"{statistics.mean(differences):+.2f} ± {_ci95(differences):.2f} |",
            flush=True,
        )


def _certify():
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
    ) as executor:
        futures = [executor.submit(_play_mirror_chunk, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            chunk = future.result()
            reports.extend(chunk)
            completed += len(chunk)
            print(
                f"Certification: {completed:,}/{_NB_DEALS:,} donnes "
                f"({time.perf_counter() - started:.1f} s)",
                flush=True,
            )

    reports.sort(key=lambda row: row["deal_id"])
    if len(reports) != _NB_DEALS:
        raise RuntimeError(
            f"Certification incomplète: {len(reports)}/{_NB_DEALS} donnes."
        )
    elapsed = time.perf_counter() - started
    print(
        f"\n=== Certification miroir V7 vs V6: {_NB_DEALS:,} donnes, "
        f"{2 * _NB_DEALS:,} manches, seed_base={_SEED_BASE}, "
        f"{_WORKERS} workers; {elapsed:.1f} s ===",
        flush=True,
    )
    print("\nA. Marque nette A = score BotChampionV7 − score BotMCIAv6")
    print("| Segment | n | Marque nette A ± IC95 % | W/L/D | p approx. |")
    print("|---|---:|---:|---:|---:|")
    _summarize_net(reports, "Global", lambda _: True)
    _summarize_net(
        reports,
        "80–100 non coinchés",
        lambda contract: (
            contract is not None
            and 80 <= contract["valeur"] <= 100
            and contract.get("coinche", 0) == 0
        ),
    )
    _summarize_net(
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
    _summarize_net(
        reports,
        "Coinchés seuls",
        lambda contract: (
            contract is not None and contract.get("coinche", 0) > 0
        ),
    )
    _summarize_points(reports)


def main():
    torch.set_num_threads(1)
    required = (
        _ROOT / "ia_pli1_pro.pt",
        _ROOT / "ia_v4_ferme.pt",
        _ROOT / "ia_v4_plis1_2.pt",
        _ROOT / "ia_carte_v2_champion.pt",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Modèles nécessaires absents: " + ", ".join(missing)
        )

    print("Pré-compilation du solveur CPP…", flush=True)
    SolveurExactCPP("♠", REGLES_STANDARD)
    print("Solveur CPP prêt.", flush=True)

    _preflight_legality()
    _classic_audit()
    _latency_check()
    _certify()


if __name__ == "__main__":
    main()
