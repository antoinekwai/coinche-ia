"""Paired mirror benchmark of V8 and V6 auction policies using V2 card play."""

from __future__ import annotations

import math
import multiprocessing as mp
import random
import statistics
import time

from moteur import COULEURS, RANGS
from partie import jouer_donne
from regles import REGLES_STANDARD, VARIANTE_POINTS_FAITS
from bot_mc_ia_v6 import BotMCIAv6

NB_WORKERS = 8
SEED_BASE = 95000

_BOTS = None
_REGLES = None
_SEED = SEED_BASE


class BotEncheresV6Ref(BotMCIAv6):
    """V6's auction logic with its card decisions explicitly routed through V2."""

    nom = "Bot-MC-IA v6 ref + IA V2"

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(jouables) == 1:
            return jouables[0]
        self.ia_v2.historique = list(self.historique)
        self.ia_v2.encheres = list(self.encheres or [])
        self.ia_v2.belote_declaree = self.belote_declaree
        return self.ia_v2.jouer_carte(
            main, jouables, pli, contrat, joueur, regles
        )


def _distribuer(seed):
    cartes = [(rang, couleur) for couleur in COULEURS for rang in RANGS]
    random.Random(seed).shuffle(cartes)
    return [cartes[index * 8:(index + 1) * 8] for index in range(4)]


def _reset_bot(bot):
    bot.historique = []
    bot.encheres = []
    bot.belote_declaree = None
    ia_v2 = getattr(bot, "ia_v2", None)
    if ia_v2 is not None:
        ia_v2.historique = []
        ia_v2.encheres = []
        ia_v2.belote_declaree = None


def _init_worker(regles, flags, seed_base):
    global _BOTS, _REGLES, _SEED
    import torch

    torch.set_num_threads(1)
    from bot_encheres_v8 import BotEncheresV8

    _BOTS = [
        BotEncheresV8(**flags),
        BotEncheresV8(**flags),
        BotEncheresV6Ref(),
        BotEncheresV6Ref(),
    ]
    _REGLES = dict(regles)
    _SEED = seed_base


def _auction_log(bots):
    return list(max((getattr(bot, "encheres", []) for bot in bots), key=len))


def _play_one(donneur, mains, assignment, seed):
    for bot in _BOTS:
        _reset_bot(bot)
    random.seed(seed)
    joueurs = [assignment[0], assignment[1], assignment[2], assignment[3]]
    resultat = jouer_donne(
        donneur, joueurs, _REGLES, mains=[list(main) for main in mains]
    )
    return resultat, _auction_log(joueurs)


def _score_margin(resultat, team):
    if resultat is None:
        return 0
    scores = resultat["scores"]
    return scores[team] - scores[1 - team]


def _decision_category(auction, category):
    if category == "high":
        return tuple(
            (player, decision)
            for player, decision in auction
            if isinstance(decision, tuple) and decision[0] >= 130
        )
    if category == "coinche":
        return tuple((player, decision) for player, decision in auction if decision == "coinche")
    return ()


def _worker(index):
    mains = _distribuer(_SEED + index)
    donneur = index % 4
    outbound, auction_out = _play_one(
        donneur,
        mains,
        (_BOTS[0], _BOTS[2], _BOTS[1], _BOTS[3]),
        _SEED + 2 * index,
    )
    inbound, auction_in = _play_one(
        donneur,
        mains,
        (_BOTS[2], _BOTS[0], _BOTS[3], _BOTS[1]),
        _SEED + 2 * index + 1,
    )
    margin = (
        _score_margin(outbound, 0) + _score_margin(inbound, 1)
    ) / 2.0
    contract_out = outbound["contrat"] if outbound is not None else None
    contract_in = inbound["contrat"] if inbound is not None else None

    tags = set()
    if _decision_category(auction_out, "high") != _decision_category(auction_in, "high"):
        tags.add("high")
    if _decision_category(auction_out, "coinche") != _decision_category(auction_in, "coinche"):
        tags.add("coinche")
    if (
        ((contract_out or {}).get("coinche", 0) == 2)
        != ((contract_in or {}).get("coinche", 0) == 2)
    ):
        tags.add("surcoinche")
    if auction_out != auction_in or contract_out != contract_in:
        tags.add("any")
    return index, margin, tags


def _stats(values):
    count = len(values)
    if not count:
        return {
            "n": 0, "mean": 0.0, "ci95": 0.0,
            "wins": 0, "losses": 0, "draws": 0, "p": 1.0,
        }
    average = statistics.mean(values)
    stdev = statistics.stdev(values) if count > 1 else 0.0
    se = stdev / math.sqrt(count) if count > 1 else 0.0
    p_value = math.erfc(abs(average / se) / math.sqrt(2.0)) if se else (
        0.0 if average else 1.0
    )
    return {
        "n": count,
        "mean": average,
        "ci95": 1.96 * se,
        "wins": sum(value > 0 for value in values),
        "losses": sum(value < 0 for value in values),
        "draws": sum(value == 0 for value in values),
        "p": p_value,
    }


def benchmark(regles, nb_donnes, title, flags, seed_base=SEED_BASE):
    started = time.perf_counter()
    print(
        f"\nLancement: {title} — {nb_donnes} donnes miroir, "
        f"seed_base={seed_base}, {NB_WORKERS} workers",
        flush=True,
    )
    with mp.Pool(
        processes=NB_WORKERS,
        initializer=_init_worker,
        initargs=(dict(regles), dict(flags), seed_base),
    ) as pool:
        rows = []
        for completed, row in enumerate(
            pool.imap_unordered(_worker, range(nb_donnes), chunksize=1), 1
        ):
            rows.append(row)
            if completed % 250 == 0 or completed == nb_donnes:
                print(f"  Progression: {completed}/{nb_donnes}", flush=True)
    rows.sort(key=lambda row: row[0])

    values = [row[1] for row in rows]
    active = [margin for _, margin, tags in rows if "any" in tags]
    global_stats = _stats(values)
    active_stats = _stats(active)
    print(f"\n=== {title}: {nb_donnes} donnes miroir ({2 * nb_donnes} manches) ===")
    print(
        f"n global={global_stats['n']} | n enchères différentes={active_stats['n']}",
        flush=True,
    )
    print(
        f"Global : {global_stats['mean']:+.2f} ± {global_stats['ci95']:.2f} pts "
        f"(IC95 %) | W/L/D={global_stats['wins']}/{global_stats['losses']}/"
        f"{global_stats['draws']} | p≈{global_stats['p']:.4f}",
        flush=True,
    )
    print(
        f"Actives: {active_stats['mean']:+.2f} ± {active_stats['ci95']:.2f} pts "
        f"(IC95 %) | W/L/D={active_stats['wins']}/{active_stats['losses']}/"
        f"{active_stats['draws']} | p≈{active_stats['p']:.4f}",
        flush=True,
    )
    print(f"Temps: {time.perf_counter() - started:.1f} s", flush=True)
    return rows


def main():
    clean = {
        "activer_veto_coinche": False,
        "activer_coinche_opportuniste": False,
        "activer_130_capot": True,
        "activer_surcoinche": True,
    }
    veto_seul = {
        "activer_veto_coinche": True,
        "activer_coinche_opportuniste": False,
        "activer_130_capot": True,
        "activer_surcoinche": True,
    }
    opportuniste_seule = {
        "activer_veto_coinche": False,
        "activer_coinche_opportuniste": True,
        "activer_130_capot": True,
        "activer_surcoinche": True,
    }

    tests = (
        ("Test 1 — V8-Clean", 2500, clean),
        ("Test 2a — Veto Coinche seul", 1500, veto_seul),
        ("Test 2b — Coinche Opportuniste seule", 1500, opportuniste_seule),
    )
    baremes = (
        (REGLES_STANDARD, "Standard (contrat sec)"),
        (VARIANTE_POINTS_FAITS, "FFB (points faits + contrat)"),
    )
    for label, nb_donnes, flags in tests:
        for regles, bareme in baremes:
            benchmark(
                regles,
                nb_donnes,
                f"{label} vs BotEncheresV6Ref — {bareme}",
                flags,
                SEED_BASE,
            )


if __name__ == "__main__":
    main()
