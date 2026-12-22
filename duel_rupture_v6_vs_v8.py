"""
DUEL DE RUPTURE SCIENTIFIQUE :
Bot-MC-IA v6.1 (Champion actuel) vs Bot-MC-IA v8 (Solveur Minimax DDS aux Plis 5-8).
Format : 50 donnes en miroir parfait (100 manches), Barème Standard.
"""
import random
import time
import numpy as np
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from bot_mc_ia_v6 import BotMCIAv6
from bot_mc_ia_v8_dds import BotMCIAv8DDS

NB_DONNES = 500
SIMULS = 20  # 20 mondes résolus par Minimax par coup (~3-4 min sur M1 Pro)
GRAINE_BASE = 888_000

def jouer_manche_duel(mains_depart, contrat, donneur, bots, regles):
    atout = contrat["atout"]
    mains = [list(m) for m in mains_depart]
    p_eq = [0, 0]
    pl_eq = [0, 0]
    hist = []
    prem = (donneur + 1) % 4
    for num_pli in range(1, 9):
        pli = []
        for k in range(4):
            j = (prem + k) % 4
            jbs = cartes_jouables(mains[j], pli, atout, j, regles)
            bots[j].historique = list(hist)
            bots[j].encheres = []
            c = bots[j].jouer_carte(mains[j], jbs, pli, contrat, j, regles)
            if c not in jbs: c = jbs[0]
            mains[j].remove(c)
            pli.append((j, c))
            hist.append((j, c))
        g = gagnant_pli(pli, atout)[0]
        prem = g
        pts = sum(points(c, atout) for _, c in pli)
        if num_pli == 8: pts += regles["dix_de_der"]
        p_eq[g % 2] += pts
        pl_eq[g % 2] += 1
    return p_eq, pl_eq

def evaluer_match(mains, donneur, bot_ns, bot_eo, regles):
    bots = [bot_ns, bot_eo, bot_ns, bot_eo]
    contrat = phase_annonces(mains, donneur, bots, regles, afficher=False)
    if contrat is None: return 0
    bel = equipe_belote(mains, contrat["atout"])
    p_eq, pl_eq = jouer_manche_duel(mains, contrat, donneur, bots, regles)
    scores, reussi = decompte(contrat, p_eq, pl_eq, bel, regles)
    return scores[0] - scores[1]

print("=" * 80)
print(f"DUEL DE RUPTURE : CHAMPION V6.1 vs CANDIDAT V8 (MINIMAX DDS PLIS 5-8)")
print(f"Format : Miroir parfait | Donnes : {NB_DONNES} ({NB_DONNES*2} manches)")
print("=" * 80)

v6 = BotMCIAv6(nb_simulations=SIMULS)
v8 = BotMCIAv8DDS(nb_simulations=SIMULS)

gains_v8_vs_v6 = []
t0 = time.time()

for num in range(1, NB_DONNES + 1):
    graine = GRAINE_BASE + num * 10 + 7
    random.seed(graine)
    mains_brutes = distribuer()
    donneur = num % 4

    # ALLER : V8 en Nord/Sud, V6 en Est/Ouest
    m1 = [list(m) for m in mains_brutes]
    mq_aller = evaluer_match(m1, donneur, v8, v6, REGLES_STANDARD)

    # RETOUR : V6 en Nord/Sud, V8 en Est/Ouest
    m2 = [list(m) for m in mains_brutes]
    mq_retour = evaluer_match(m2, donneur, v6, v8, REGLES_STANDARD)

    gain_net = mq_aller - mq_retour
    gains_v8_vs_v6.append(gain_net)

    if num % 10 == 0:
        elapsed = time.time() - t0
        m_cumul = np.mean(gains_v8_vs_v6)
        print(f"  [{num:2d}/{NB_DONNES}] {elapsed/60:4.1f} min | Gain net moyen V8 vs V6.1 : {m_cumul:+5.1f} pts/donne", flush=True)

arr = np.array(gains_v8_vs_v6, dtype=float)
marge = 1.96 * arr.std(ddof=1) / np.sqrt(len(arr))

print("\n" + "=" * 80)
print("VERDICT DU DUEL DE RUPTURE (V8 DDS vs V6.1) :")
print(f"Écart moyen V8 vs V6.1 : {arr.mean():+5.1f} ± {marge:4.1f} points de marque par donne")
print(f"Victoires V8 : {sum(1 for g in arr if g > 0)} | Nuls : {sum(1 for g in arr if g == 0)} | Victoires V6.1 : {sum(1 for g in arr if g < 0)}")
print("=" * 80)
