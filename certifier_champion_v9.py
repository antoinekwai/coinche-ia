"""
certifier_champion_v9.py
Certification officielle en duplicate (300 donnes miroir = 600 manches par barème) :
BotChampionV9 vs BotChampionV8, en Standard et en Officiel FFB.
"""
import math
import multiprocessing as mp
import os
import random
import time

import torch

from bot_champion_v8 import BotChampionV8
from bot_champion_v9 import BotChampionV9
from moteur import COULEURS, RANGS, decompte, equipe_belote
from partie import _jouer_manche_avec_der, phase_annonces
from regles import REGLES_STANDARD, VARIANTE_POINTS_FAITS
from solveur_cpp import SolveurExactCPP

_BOTS_V9 = None
_BOTS_V8 = None


def _init_worker():
    global _BOTS_V9, _BOTS_V8
    torch.set_num_threads(1)
    _BOTS_V9 = [BotChampionV9(), BotChampionV9()]
    _BOTS_V8 = [BotChampionV8(), BotChampionV8()]


def _reset(joueurs):
    for j in joueurs:
        j.historique = []
        j.encheres = []
        j.belote_declaree = None


def _distribuer(rng):
    paquet = [(r, c) for c in COULEURS for r in RANGS]
    rng.shuffle(paquet)
    return [paquet[i * 8:(i + 1) * 8] for i in range(4)]


def _jouer_manche(mains, donneur, joueurs, regles):
    _reset(joueurs)
    contrat = phase_annonces([m[:] for m in mains], donneur, joueurs, regles, afficher=False)
    if contrat is None:
        return [0, 0], None, False
    encheres = list(joueurs[(donneur + 1) % 4].encheres)
    bel = equipe_belote(mains, contrat["atout"])
    _reset(joueurs)
    for j in joueurs:
        j.encheres = encheres
    pts, plis, der = _jouer_manche_avec_der(
        [m[:] for m in mains], contrat, (donneur + 1) % 4, joueurs, regles, afficher=False
    )
    scores, ok = decompte(contrat, pts, plis, bel, regles, der_equipe=der)
    return scores, contrat, ok


def _worker_deal(args):
    idx, seed_base, regles = args
    mains = _distribuer(random.Random(seed_base + idx))
    donneur = idx % 4

    # Aller : V9 en 0/2, V8 en 1/3
    s1, c1, _ = _jouer_manche(mains, donneur, [_BOTS_V9[0], _BOTS_V8[0], _BOTS_V9[1], _BOTS_V8[1]], regles)
    # Retour : V8 en 0/2, V9 en 1/3
    s2, c2, _ = _jouer_manche(mains, donneur, [_BOTS_V8[0], _BOTS_V9[0], _BOTS_V8[1], _BOTS_V9[1]], regles)

    diff = ((s1[0] - s1[1]) + (s2[1] - s2[0])) / 2.0
    coinchee = (c1 is not None and c1["coinche"] > 0) or (c2 is not None and c2["coinche"] > 0)
    return diff, coinchee


def _stats(vals):
    n = len(vals)
    if n == 0:
        return 0, 0.0, 0.0, 0, 0, 0, 1.0
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / max(1, n - 1)
    se = math.sqrt(var / n) if n > 1 else 0.0
    ci95 = 1.96 * se
    z = abs(mean) / se if se > 0 else 0.0
    pval = math.erfc(z / math.sqrt(2.0))
    w = sum(1 for x in vals if x > 0)
    l = sum(1 for x in vals if x < 0)
    return n, mean, ci95, w, l, n - w - l, pval


def certifier_bareme(nom, regles, nb_donnes=300, seed_base=210000):
    t0 = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    tasks = [(i, seed_base, regles) for i in range(nb_donnes)]

    diffs = []
    diffs_coinche = []
    with mp.Pool(n_workers, initializer=_init_worker) as pool:
        for k, (diff, coinchee) in enumerate(pool.imap_unordered(_worker_deal, tasks), 1):
            diffs.append(diff)
            if coinchee:
                diffs_coinche.append(diff)
            if k % 50 == 0 or k == nb_donnes:
                _, m, ci, w, l, d, _ = _stats(diffs)
                print(
                    f"  [{nom}] {k:3d}/{nb_donnes} donnes ({time.perf_counter()-t0:5.1f}s) | "
                    f"V9 vs V8 : {m:+6.2f} ± {ci:4.2f} pts | W/L/D {w}/{l}/{d}",
                    flush=True,
                )

    dt = time.perf_counter() - t0
    n, m, ci, w, l, d, p = _stats(diffs)
    nc, mc, cic, wc, lc, dc, pc = _stats(diffs_coinche)
    print(f"\n=== RÉSULTAT FINAL {nom} ({n} donnes miroir = {2*n} manches, {dt:.1f} s) ===")
    print(f"  Global         : {m:+.2f} ± {ci:.2f} pts | W/L/D = {w}/{l}/{d} | p = {p:.2e}")
    print(f"  Coinchées ({nc:3d}) : {mc:+.2f} ± {cic:.2f} pts | W/L/D = {wc}/{lc}/{dc} | p = {pc:.2e}\n")


if __name__ == "__main__":
    print("Pré-compilation du solveur C++17…", flush=True)
    SolveurExactCPP("♠", REGLES_STANDARD)
    certifier_bareme("STANDARD", REGLES_STANDARD, nb_donnes=300, seed_base=210000)
    certifier_bareme("FFB", VARIANTE_POINTS_FAITS, nb_donnes=300, seed_base=210000)
