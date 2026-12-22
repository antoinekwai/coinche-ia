"""
DUEL DE QUALIFICATION OFFICIEL :
Champion V2 (ia_carte_v2_champion.pt) vs Prétendant V3-TD (ia_carte_v3_td.pt)
Format : 200 donnes en miroir parfait (400 manches complètes), Barème Standard.
"""
import random
import time
import numpy as np
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from bot_mc_ia_v6 import BotMCIAv6

NB_DONNES = 200
SIMULS_MC = 20  # 20 simuls pour un match vif (~6-7 min sur M1 Pro)
GRAINE_BASE = 920_000
regles = REGLES_STANDARD

FICHIER_V2 = "ia_carte_v2_champion.pt"
FICHIER_V3 = "ia_carte_v3_td.pt"

class BotV6_V2(BotMCIAv6):
    nom = "V6_Réseau_V2"
    def __init__(self):
        super().__init__(nb_simulations=SIMULS_MC, fichier_reseau=FICHIER_V2)

class BotV6_V3_TD(BotMCIAv6):
    nom = "V6_Réseau_V3_TD"
    def __init__(self):
        super().__init__(nb_simulations=SIMULS_MC, fichier_reseau=FICHIER_V3)

def jouer_manche_duel(mains_depart, contrat, donneur, bots):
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

def evaluer_match(mains, donneur, bot_ns, bot_eo):
    bots = [bot_ns, bot_eo, bot_ns, bot_eo]
    contrat = phase_annonces(mains, donneur, bots, regles, afficher=False)
    if contrat is None: return 0
    bel = equipe_belote(mains, contrat["atout"])
    p_eq, pl_eq = jouer_manche_duel(mains, contrat, donneur, bots)
    scores, reussi = decompte(contrat, p_eq, pl_eq, bel, regles)
    return scores[0] - scores[1]

print("=" * 80)
print(f"DUEL DE QUALIFICATION OFFICIEL : V2 CHAMPION vs V3-TD ({NB_DONNES} DONNES EN MIROIR)")
print("Format : 400 manches complètes | Indicateur suprême : MARQUE NETTE")
print("=" * 80)

gains_v3_vs_v2 = []
t0 = time.time()
donnes_jouees = 0

for num in range(1, NB_DONNES * 2):
    if donnes_jouees >= NB_DONNES:
        break
    graine = GRAINE_BASE + num * 10 + 7
    random.seed(graine)
    mains_brutes = distribuer()
    donneur = num % 4

    bot_v2 = BotV6_V2()
    bot_v3 = BotV6_V3_TD()

    # ALLER : V3-TD en Nord/Sud, V2 en Est/Ouest
    m1 = [list(m) for m in mains_brutes]
    mq_aller = evaluer_match(m1, donneur, bot_v3, bot_v2)

    # RETOUR : V2 en Nord/Sud, V3-TD en Est/Ouest
    m2 = [list(m) for m in mains_brutes]
    mq_retour = evaluer_match(m2, donneur, bot_v2, bot_v3)

    donnes_jouees += 1
    gain = mq_aller - mq_retour
    gains_v3_vs_v2.append(gain)

    if donnes_jouees % 25 == 0:
        elapsed = time.time() - t0
        m_cumul = np.mean(gains_v3_vs_v2)
        print(f"  [{donnes_jouees:3d}/{NB_DONNES}] {elapsed/60:4.1f} min | Gain net moyen V3-TD vs V2 : {m_cumul:+5.1f} pts/donne", flush=True)

arr = np.array(gains_v3_vs_v2, dtype=float)
marge = 1.96 * arr.std(ddof=1) / np.sqrt(len(arr))
moyenne = arr.mean()

print("\n" + "=" * 80)
print("VERDICT DU DUEL DE QUALIFICATION :")
print("=" * 80)
print(f"Écart moyen V3-TD vs V2 Champion : {moyenne:+5.1f} ± {marge:4.1f} points de marque par donne")
print(f"Détail : V3-TD gagne {sum(1 for g in arr if g > 0)} | Nuls {sum(1 for g in arr if g == 0)} | V2 gagne {sum(1 for g in arr if g < 0)}")
print("-" * 80)

if moyenne > 2.0 and (moyenne - marge) > 0:
    print("🏆 SACRE HISTORIQUE : Le Réseau V3-TD détrône officiellement le Réseau V2 !")
else:
    print("🤝 RÉSULTAT : Le Réseau V3-TD fait jeu égal avec V2 (pas de supériorité prouvée).")
print("=" * 80)
