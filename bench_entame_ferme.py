"""Parallel mirror benchmark for the closed-information opening rollout."""

import math
import multiprocessing as mp
import os
import random
import statistics
import time

import torch

from bench_clean import _distribuer
from bot_entame_ferme import BotEntameFerme
from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2
from partie import jouer_donne
from regles import REGLES_STANDARD


_SEED_BASE = 5000
_N_DEALS = 400
_N_WORKERS = min(8, os.cpu_count() or 4)
_BOT_OPTIONS = {
    "nb_mondes": 40,
    "facteur_pool": 4,
    "seuil_valeur": 80,
    "seulement_coinche": False,
    "marge_bascule": 0.0,
}
_WORKER_BOTS_A = None
_WORKER_BOTS_B = None


def _init_worker():
    global _WORKER_BOTS_A, _WORKER_BOTS_B
    torch.set_num_threads(1)
    _WORKER_BOTS_A = [
        BotEntameFerme(**_BOT_OPTIONS) for _ in range(2)
    ]
    _WORKER_BOTS_B = [
        JoueurIA_V2(fichier=FICHIER_V2_DEFAUT) for _ in range(2)
    ]


def _reset_bot(bot):
    bot.historique = []
    bot.encheres = []
    bot.belote_declaree = None
    if isinstance(bot, BotEntameFerme):
        bot.reset_entame_stats()


def _play_leg(dealer, hands, bots, a_team, seed):
    for bot in bots:
        _reset_bot(bot)
    random.seed(seed)
    result = jouer_donne(
        dealer,
        bots,
        dict(REGLES_STANDARD),
        afficher=False,
        mains=hands,
    )
    if result is None:
        margin = 0.0
        contract = None
    else:
        scores = result["scores"]
        margin = float(scores[a_team] - scores[1 - a_team])
        contract = dict(result["contrat"])

    a_bots = [bot for bot in bots if isinstance(bot, BotEntameFerme)]
    triggered = sum(bot.entame_stats["triggered"] for bot in a_bots)
    changed = sum(bot.entame_stats["changed"] for bot in a_bots)
    return margin, contract, triggered, changed


def _is_small_contract(contract):
    return (
        contract is not None
        and contract.get("coinche", 0) == 0
        and 80 <= contract["valeur"] <= 100
    )


def _is_high_contract(contract):
    return contract is not None and (
        contract.get("coinche", 0) > 0 or contract["valeur"] >= 110
    )


def _is_rollout_contract(contract):
    return contract is not None and (
        contract.get("coinche", 0) > 0 or contract["valeur"] >= 80
    )


def _mirror_deal(index, seed_base, bots_a, bots_b):
    hands = _distribuer(random.Random(seed_base + index))
    dealer = index % 4
    outbound, contract_out, triggers_out, changes_out = _play_leg(
        dealer,
        hands,
        [bots_a[0], bots_b[0], bots_a[1], bots_b[1]],
        a_team=0,
        seed=seed_base + 2 * index,
    )
    inbound, contract_in, triggers_in, changes_in = _play_leg(
        dealer,
        hands,
        [bots_b[0], bots_a[0], bots_b[1], bots_a[1]],
        a_team=1,
        seed=seed_base + 2 * index + 1,
    )
    contracts = [contract_out, contract_in]
    return {
        "index": index,
        "difference": (outbound + inbound) / 2.0,
        "rollout_eligible": any(
            _is_rollout_contract(contract) for contract in contracts
        ),
        "small_contract": any(
            _is_small_contract(contract) for contract in contracts
        ),
        "high_contract": any(
            _is_high_contract(contract) for contract in contracts
        ),
        "coinched": any(
            contract is not None and contract.get("coinche", 0) > 0
            for contract in contracts
        ),
        "contracts": contracts,
        "triggered": triggers_out + triggers_in,
        "changed": changes_out + changes_in,
    }


def _mirror_worker(task):
    index, seed_base = task
    if _WORKER_BOTS_A is None or _WORKER_BOTS_B is None:
        _init_worker()
    return _mirror_deal(
        index, seed_base, _WORKER_BOTS_A, _WORKER_BOTS_B
    )


def _summarize(records, title):
    if not records:
        print(f"\n{title}: aucune donne dans ce sous-ensemble.")
        return None
    differences = [record["difference"] for record in records]
    mean = statistics.mean(differences)
    stddev = statistics.stdev(differences) if len(differences) > 1 else 0.0
    ci95 = 1.96 * stddev / math.sqrt(len(differences))
    wins = sum(value > 0 for value in differences)
    losses = sum(value < 0 for value in differences)
    draws = len(differences) - wins - losses
    print(
        f"\n{title} — {len(records)} donnes miroir\n"
        f"  Marque nette A : {mean:+.2f} ± {ci95:.2f} pts (IC95%, "
        f"écart-type {stddev:.2f})\n"
        f"  W/L/D          : {wins}/{losses}/{draws}\n"
        f"  Entames changées: "
        f"{sum(record['changed'] for record in records)} "
        f"(déclenchements: "
        f"{sum(record['triggered'] for record in records)})",
        flush=True,
    )
    return {
        "count": len(records),
        "mean": mean,
        "stddev": stddev,
        "ci95": ci95,
        "wins": wins,
        "losses": losses,
        "draws": draws,
    }


def _smoke_test():
    torch.set_num_threads(1)
    bots_a = [BotEntameFerme(**_BOT_OPTIONS) for _ in range(2)]
    bots_b = [
        JoueurIA_V2(fichier=FICHIER_V2_DEFAUT) for _ in range(2)
    ]
    started = time.perf_counter()
    records = [
        _mirror_deal(index, _SEED_BASE, bots_a, bots_b)
        for index in range(2)
    ]
    print(
        f"Smoke test réussi: 2 donnes miroir, "
        f"{sum(record['triggered'] for record in records)} déclenchements, "
        f"{sum(record['changed'] for record in records)} changements, "
        f"{time.perf_counter()-started:.2f} s.",
        flush=True,
    )


def run_benchmark():
    _smoke_test()
    started = time.perf_counter()
    context = mp.get_context("spawn")
    results = []
    with context.Pool(
        processes=_N_WORKERS, initializer=_init_worker
    ) as pool:
        tasks = [(index, _SEED_BASE) for index in range(_N_DEALS)]
        for index, record in enumerate(
            pool.imap_unordered(_mirror_worker, tasks, chunksize=1), start=1
        ):
            results.append(record)
            if index % 25 == 0 or index == _N_DEALS:
                print(
                    f"Donnes miroir: {index}/{_N_DEALS} "
                    f"({time.perf_counter()-started:.1f} s)",
                    flush=True,
                )
    results.sort(key=lambda item: item["index"])
    elapsed = time.perf_counter() - started

    _summarize(results, "Bilan global")
    small = [record for record in results if record["small_contract"]]
    _summarize(small, "Petits contrats (80–100 non coinchés)")
    high = [record for record in results if record["high_contract"]]
    _summarize(high, "Contrats hauts ou coinchés (≥110 ou coinchés)")
    coinched = [record for record in results if record["coinched"]]
    _summarize(coinched, "Contrats coinchés")
    print(
        f"\nTemps total benchmark 400 donnes miroir: {elapsed:.2f} s "
        f"({elapsed/_N_DEALS:.2f} s/donne miroir).",
        flush=True,
    )
    return {
        "global": results,
        "small": small,
        "high": high,
        "coinched": coinched,
        "elapsed_seconds": elapsed,
    }


if __name__ == "__main__":
    mp.freeze_support()
    run_benchmark()
