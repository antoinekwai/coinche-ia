"""
autopsie_encheres_pro.py
Vérifie 0 bug et décompose d'où viennent les +17.2 pts (Std) et +32.4 pts (FFB)
de JoueurEncheresPro (marge=5) face au Système v2 sur 1 000 donnes miroir.
"""
import math
import random
import time
from collections import Counter

import torch

from ia_encheres_pro import JoueurEncheresPro
from ia_modele_v2 import JoueurIA_V2
from moteur import COULEURS, RANGS, decompte, equipe_belote
from partie import _jouer_manche_avec_der, phase_annonces
from regles import REGLES_STANDARD, VARIANTE_POINTS_FAITS


def _distribuer(rng):
    paquet = [(r, c) for c in COULEURS for r in RANGS]
    rng.shuffle(paquet)
    return [paquet[i * 8:(i + 1) * 8] for i in range(4)]


def _jouer(mains, donneur, joueurs, regles):
    for j in joueurs:
        j.historique = []
        j.encheres = []
        j.belote_declaree = None
    contrat = phase_annonces([m[:] for m in mains], donneur, joueurs, regles, afficher=False)
    encheres = list(joueurs[(donneur + 1) % 4].encheres)
    if contrat is None:
        return [0, 0], None, False, encheres
    bel = equipe_belote(mains, contrat["atout"])
    pts, plis, der = _jouer_manche_avec_der(
        [m[:] for m in mains], contrat, (donneur + 1) % 4, joueurs, regles, afficher=False
    )
    scores, ok = decompte(contrat, pts, plis, bel, regles, der_equipe=der)
    return scores, contrat, ok, encheres


def analyser(nom, regles, nb_donnes=1000, seed_base=190000):
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    bots_a = [JoueurEncheresPro(marge_derogation_pts=5.0) for _ in range(2)]
    bots_b = [JoueurIA_V2() for _ in range(2)]

    diffs = []
    stats_a = Counter()
    stats_b = Counter()
    exemples = []

    for i in range(nb_donnes):
        mains = _distribuer(random.Random(seed_base + i))
        donneur = i % 4
        s1, c1, r1, e1 = _jouer(mains, donneur, [bots_a[0], bots_b[0], bots_a[1], bots_b[1]], regles)
        s2, c2, r2, e2 = _jouer(mains, donneur, [bots_b[0], bots_a[0], bots_b[1], bots_a[1]], regles)

        # Statistiques de contrats pris et coinches par camp
        for c, r, camp_a in ((c1, r1, 0), (c2, r2, 1)):
            if c is None:
                continue
            if c["joueur"] % 2 == camp_a:
                stats_a["contrats_pris"] += 1
                stats_a["contrats_reussis"] += int(r)
                stats_a["somme_paliers"] += c["valeur"]
                if c["coinche"] == 1:
                    stats_a["subit_coinche"] += 1
                    stats_a["subit_coinche_chute"] += int(not r)
                elif c["coinche"] == 2:
                    stats_a["surcoinches"] += 1
                    stats_a["surcoinches_reussies"] += int(r)
            else:
                stats_b["contrats_pris"] += 1
                stats_b["contrats_reussis"] += int(r)
                stats_b["somme_paliers"] += c["valeur"]
                if c["coinche"] == 1:
                    stats_a["coinches_infligees"] += 1
                    stats_a["coinches_infligees_chute"] += int(not r)
                elif c["coinche"] == 2:
                    stats_b["surcoinches"] += 1
                    stats_b["surcoinches_reussies"] += int(r)

        diff = ((s1[0] - s1[1]) + (s2[1] - s2[0])) / 2.0
        diffs.append(diff)
        if abs(diff) >= 160 and len(exemples) < 6:
            exemples.append((i, diff, c1, r1, e1, c2, r2, e2))

    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    ci95 = 1.96 * math.sqrt(var / n)

    print(f"\n================ AUTOPSIE {nom} ({n} donnes miroir, {time.perf_counter()-t0:.1f} s) ================")
    print(f"Marque nette EncheresPro : {mean:+.2f} ± {ci95:.2f} pts")
    print(f"  Contrats pris par Pro : {stats_a['contrats_pris']} "
          f"(réussis {100*stats_a['contrats_reussis']/max(1,stats_a['contrats_pris']):.1f} %, "
          f"palier moy {stats_a['somme_paliers']/max(1,stats_a['contrats_pris']):.1f})")
    print(f"  Contrats pris par V2  : {stats_b['contrats_pris']} "
          f"(réussis {100*stats_b['contrats_reussis']/max(1,stats_b['contrats_pris']):.1f} %, "
          f"palier moy {stats_b['somme_paliers']/max(1,stats_b['contrats_pris']):.1f})")
    print(f"  Coinches posées par Pro : {stats_a['coinches_infligees']} "
          f"(chutes {100*stats_a['coinches_infligees_chute']/max(1,stats_a['coinches_infligees']):.1f} %)")
    print(f"  Coinches posées par V2  : {stats_a['subit_coinche']} "
          f"(chutes {100*stats_a['subit_coinche_chute']/max(1,stats_a['subit_coinche']):.1f} %)")
    print(f"  Surcoinches Pro : {stats_a['surcoinches']} (réussies {stats_a['surcoinches_reussies']}) "
          f"| V2 : {stats_b['surcoinches']} (réussies {stats_b['surcoinches_reussies']})")

    print("\n--- 4 exemples de gros écarts ---")
    for idx, diff, c1, r1, e1, c2, r2, e2 in exemples[:4]:
        print(f"  Donne #{idx} (Δ={diff:+.0f} pts) :")
        print(f"    Aller (Pro=0/2) : {c1['valeur'] if c1 else 'Passe'} {c1['atout'] if c1 else ''} "
              f"coinche={c1['coinche'] if c1 else 0} ok={r1} | {e1}")
        print(f"    Retour(V2 =0/2) : {c2['valeur'] if c2 else 'Passe'} {c2['atout'] if c2 else ''} "
              f"coinche={c2['coinche'] if c2 else 0} ok={r2} | {e2}")


if __name__ == "__main__":
    analyser("STANDARD", REGLES_STANDARD)
    analyser("FFB", VARIANTE_POINTS_FAITS)
