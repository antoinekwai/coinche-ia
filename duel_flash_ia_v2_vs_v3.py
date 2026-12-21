"""
DUEL FLASH PUR (Version avec Enchères transmises) :
IA V2 (324) vs IA V3 (341) — 500 donnes en miroir parfait (1 000 manches).
V3 reçoit enfin l'historique complet des enchères pour sa matrice de croyance !
"""
import random
import time
import numpy as np
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from ia_modele_v2 import JoueurIA_V2
from ia_modele_v3 import JoueurIA_V3

NB_DONNES = 5000
GRAINE_BASE = 123_000
regles = REGLES_STANDARD

def jouer_manche_pure(mains_depart, contrat, donneur, bots, encheres):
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
            bots[j].encheres = list(encheres)  # <--- V3 PEUT ENFIN LIRE LES ENCHÈRES !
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

print("=" * 80)
print(f"DUEL FLASH PUR : RÉSEAU V2 (324) vs RÉSEAU V3 (341)")
print(f"Format : {NB_DONNES} donnes en miroir (1 000 manches) | Enchères transmises")
print("=" * 80)

gains_v3_vs_v2 = []
t0 = time.time()

bot_v2 = JoueurIA_V2(fichier="ia_carte_v2_champion.pt")
bot_v3 = JoueurIA_V3(fichier="ia_carte_v3_contraste.pt")


for num in range(1, NB_DONNES + 1):
    graine = GRAINE_BASE + num * 10 + 7
    random.seed(graine)
    mains_brutes = distribuer()
    donneur = num % 4

    # Enchères Aller (V3 en NS, V2 en EO)
    bots_aller = [bot_v3, bot_v2, bot_v3, bot_v2]
    c1 = phase_annonces(mains_brutes, donneur, bots_aller, regles, afficher=False)
    if not c1: continue
    prem_parle = (donneur + 1) % 4
    ench_aller = list(bots_aller[prem_parle].encheres)
    bel1 = equipe_belote(mains_brutes, c1["atout"])
    m1 = [list(m) for m in mains_brutes]
    p1, pl1 = jouer_manche_pure(m1, c1, donneur, bots_aller, ench_aller)
    sc1, _ = decompte(c1, p1, pl1, bel1, regles)

    # Enchères Retour (V2 en NS, V3 en EO)
    bots_retour = [bot_v2, bot_v3, bot_v2, bot_v3]
    c2 = phase_annonces(mains_brutes, donneur, bots_retour, regles, afficher=False)
    if not c2: continue
    ench_retour = list(bots_retour[prem_parle].encheres)
    bel2 = equipe_belote(mains_brutes, c2["atout"])
    m2 = [list(m) for m in mains_brutes]
    p2, pl2 = jouer_manche_pure(m2, c2, donneur, bots_retour, ench_retour)
    sc2, _ = decompte(c2, p2, pl2, bel2, regles)

    # Gain net de V3 : Marque NS Aller (où V3 est NS) - Marque NS Retour (où V2 est NS)
    gain = (sc1[0] - sc1[1]) - (sc2[0] - sc2[1])
    gains_v3_vs_v2.append(gain)

arr = np.array(gains_v3_vs_v2, dtype=float)
marge = 1.96 * arr.std(ddof=1) / np.sqrt(len(arr))
moyenne = arr.mean()
duree = time.time() - t0

print(f"Temps de calcul : {duree:.2f} secondes ({duree/len(arr)*1000:.1f} ms / donne miroir)")
print("-" * 80)
print("VERDICT DUEL FLASH (SUR LA MARQUE NETTE) :")
print(f"Écart moyen Réseau V3 vs Réseau V2 : {moyenne:+5.2f} ± {marge:4.2f} points de marque par donne")
print(f"Détail : V3 gagne {sum(1 for g in arr if g > 0)} | Nuls {sum(1 for g in arr if g == 0)} | V2 gagne {sum(1 for g in arr if g < 0)}")
print("=" * 80)
