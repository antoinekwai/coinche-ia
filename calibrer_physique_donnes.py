"""
CALIBRATION DES LOIS PHYSIQUES DE LA COINCHE :
Simule 20 000 donnes complètes jouées par notre IA pour extraire
la distribution empirique exacte des scores selon le palier et le barème.
"""
import random
import time
import json
import numpy as np
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from regles import REGLES_STANDARD
from ia_modele_v2 import JoueurIA_V2
from partie import phase_annonces
from ia_joueur import JoueurIA

NB_DONNES = 1500  # 1500 donnes réelles jouées pli par pli par l'IA V2 (~35s sur M1 Pro)
GRAINE = 42_000

print("=" * 75)
print(f"CALIBRATION PHYSIQUE SUR {NB_DONNES} DONNES COMPLÈTES (IA V2)")
print("=" * 75)

ia = JoueurIA_V2()
bots_ench = [JoueurIA() for _ in range(4)]
t0 = time.time()

donnees_brutes = []

for g in range(GRAINE, GRAINE + NB_DONNES):
    random.seed(g)
    mains = distribuer()
    donneur = g % 4

    contrat = phase_annonces(mains, donneur, bots_ench, REGLES_STANDARD, afficher=False)
    if not contrat:
        continue

    atout = contrat["atout"]
    prem = (donneur + 1) % 4
    pli = []
    hist = []
    p_eq = [0, 0]
    pl_eq = [0, 0]
    m_jeu = [list(m) for m in mains]

    for num_pli in range(1, 9):
        pli = []
        for k in range(4):
            j = (prem + k) % 4
            jbs = cartes_jouables(m_jeu[j], pli, atout, j, REGLES_STANDARD)
            ia.historique = list(hist)
            ia.encheres = list(bots_ench[prem].encheres)
            c = ia.jouer_carte(m_jeu[j], jbs, pli, contrat, j, REGLES_STANDARD)
            m_jeu[j].remove(c)
            pli.append((j, c))
            hist.append((j, c))
        g = gagnant_pli(pli, atout)[0]
        prem = g
        pts = sum(points(c, atout) for _, c in pli)
        if num_pli == 8: pts += REGLES_STANDARD["dix_de_der"]
        p_eq[g % 2] += pts
        pl_eq[g % 2] += 1

    bel = equipe_belote(mains, atout)
    cp = contrat["joueur"] % 2

    # Score sous Barème 1 : Contrat sec
    sc_sec, reussi_sec = decompte(contrat, p_eq, pl_eq, bel, REGLES_STANDARD)

    # Score sous Barème 2 : FFB
    regles_ffb = dict(REGLES_STANDARD, mode_score="ffb")
    sc_ffb, reussi_ffb = decompte(contrat, p_eq, pl_eq, bel, regles_ffb)

    rec = {
        "valeur": contrat["valeur"],
        "coinche": contrat.get("coinche", 0),
        "pts_att": p_eq[cp],
        "pts_def": p_eq[1 - cp],
        "reussi": reussi_sec,
        # Gains nets pour l'équipe preneuse (Attaque)
        "gain_sec_att": sc_sec[cp] - sc_sec[1 - cp],
        "gain_ffb_att": sc_ffb[cp] - sc_ffb[1 - cp],
        "delta_points_sec": (sc_sec[0], sc_sec[1]),
        "delta_points_ffb": (sc_ffb[0], sc_ffb[1]),
        "camp_preneur": cp
    }
    donnees_brutes.append(rec)

    if len(donnees_brutes) % 250 == 0:
        print(f"  {len(donnees_brutes)} donnes simulées ({time.time()-t0:.1f}s)...", flush=True)

# Sauvegarde de la base de calibration
with open("distributions_physiques.json", "w", encoding="utf-8") as f:
    json.dump(donnees_brutes, f)

print(f"\n✅ {len(donnees_brutes)} donnes calibrées enregistrées dans distributions_physiques.json ({time.time()-t0:.1f}s) !")

# Analyse par palier
print("\n" + "=" * 75)
print("PROFIL COMPARÉ DES DEUX BARÈMES SELON LE PALIER DU CONTRAT :")
print("=" * 75)
print(f"{'Palier':<10} | {'Nb':>4} | {'Succès':>7} | {'Gain Net SEC (Moy)':>18} | {'Gain Net FFB (Moy)':>18}")
print("-" * 75)

for v in [80, 90, 100, 110, 120, 130, 140]:
    sous_ens = [r for r in donnees_brutes if r["valeur"] == v and r["coinche"] == 0]
    if sous_ens:
        taux = 100 * np.mean([r["reussi"] for r in sous_ens])
        g_sec = np.mean([r["gain_sec_att"] for r in sous_ens])
        g_ffb = np.mean([r["gain_ffb_att"] for r in sous_ens])
        print(f"{v:<10} | {len(sous_ens):4d} | {taux:6.1f}% | {g_sec:+18.1f} | {g_ffb:+18.1f}")

print("=" * 75)
