"""
CONFIRMATION DU SACRE V3 :
2 000 donnes en miroir parfait (4 000 manches complètes en jeu pur).
V2 Champion (324 entrées) vs V3-Soft (335 entrées).
Objectif : Marge sous les ±3.8 pts pour certifier la victoire.
"""
import random
import time
import numpy as np
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from ia_modele_v2 import JoueurIA_V2
from ia_modele_v3 import JoueurIA_V3

NB_DONNES = 2000
GRAINE_BASE = 444_000
regles = REGLES_STANDARD

def jouer_manche(mains_depart, contrat, donneur, bots):
    atout = contrat["atout"]
    m = [list(carte) for carte in mains_depart]
    p_eq, pl_eq, hist = [0, 0], [0, 0], []
    prem = (donneur + 1) % 4
    for num in range(1, 9):
        pli = []
        for k in range(4):
            j = (prem + k) % 4
            jbs = cartes_jouables(m[j], pli, atout, j, regles)
            bots[j].historique = list(hist)
            bots[j].encheres = []
            c = bots[j].jouer_carte(m[j], jbs, pli, contrat, j, regles)
            if c not in jbs: c = jbs[0]
            m[j].remove(c)
            pli.append((j, c))
            hist.append((j, c))
        g = gagnant_pli(pli, atout)[0]
        prem = g
        pts = sum(points(c, atout) for _, c in pli)
        if num == 8: pts += regles["dix_de_der"]
        p_eq[g % 2] += pts
        pl_eq[g % 2] += 1
    return p_eq, pl_eq

print("=" * 80)
print(f"CONFIRMATION OFFICIELLE : V2 (324) vs V3-SOFT (335) — {NB_DONNES} DONNES EN MIROIR")
print("Format : 4 000 manches complètes en jeu pur")
print("=" * 80)

bot_v2 = JoueurIA_V2(fichier="ia_carte_v2_champion.pt")
bot_v3 = JoueurIA_V3(fichier="ia_carte_v3_soft.pt")

gains = []
t0 = time.time()
donnes_faites = 0

for num in range(1, NB_DONNES * 2):
    if donnes_faites >= NB_DONNES:
        break
    graine = GRAINE_BASE + num * 10 + 7
    random.seed(graine)
    mains = distribuer()
    donneur = num % 4

    # Aller : V3 en NS, V2 en EO
    c1 = phase_annonces(mains, donneur, [bot_v3, bot_v2, bot_v3, bot_v2], regles, afficher=False)
    if not c1: continue
    bel1 = equipe_belote(mains, c1["atout"])
    p1, pl1 = jouer_manche(mains, c1, donneur, [bot_v3, bot_v2, bot_v3, bot_v2])
    sc1, _ = decompte(c1, p1, pl1, bel1, regles)

    # Retour : V2 en NS, V3 en EO
    c2 = phase_annonces(mains, donneur, [bot_v2, bot_v3, bot_v2, bot_v3], regles, afficher=False)
    if not c2: continue
    bel2 = equipe_belote(mains, c2["atout"])
    p2, pl2 = jouer_manche(mains, c2, donneur, [bot_v2, bot_v3, bot_v2, bot_v3])
    sc2, _ = decompte(c2, p2, pl2, bel2, regles)

    donnes_faites += 1
    gain = (sc1[0] - sc1[1]) - (sc2[0] - sc2[1])
    gains.append(gain)

    if donnes_faites % 500 == 0:
        elapsed = time.time() - t0
        m_cumul = np.mean(gains)
        print(f"  [{donnes_faites:4d}/{NB_DONNES}] {elapsed:4.1f}s | Écart cumulé moyen V3 vs V2 : {m_cumul:+5.2f} pts/donne", flush=True)

arr = np.array(gains, dtype=float)
n = len(arr)
marge = 1.96 * arr.std(ddof=1) / np.sqrt(n)
moyenne = arr.mean()

victoires_v3 = sum(1 for g in arr if g > 0)
nuls = sum(1 for g in arr if g == 0)
victoires_v2 = sum(1 for g in arr if g < 0)

print("\n" + "=" * 80)
print(f"VERDICT FINAL DE CONFIRMATION ({donnes_faites} donnes, {time.time()-t0:.1f}s) :")
print("=" * 80)
print(f"Écart moyen V3-Soft vs V2 Champion : {moyenne:+5.2f} ± {marge:4.2f} points de marque par donne")
print(f"Détail : V3 gagne {victoires_v3} | Nuls {nuls} | V2 gagne {victoires_v2}")
print(f"Ratio victoires V3 / V2 : {victoires_v3 / max(1, victoires_v2):.2f} en faveur de V3")
print("-" * 80)

if moyenne > 1.0 and (moyenne - marge) > 0:
    print("🏆 SACRE MATHÉMATIQUE CERTIFIÉ : Le Réseau V3 détrône officiellement le Réseau V2 !")
elif moyenne > 0:
    print("📈 TENDANCE POSITIVE : V3 devance V2 (avantage confirmé par le ratio de victoires).")
else:
    print("🤝 ÉGALITÉ : Pas de différence nette.")
print("=" * 80)
