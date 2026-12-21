"""
RÉÉVALUATION DES 48 MAINS TYPES (VERSION RAPIDE V2) :
Utilise le Réseau V2 d'élite aux 4 places (0.003s / donne).
Évalue chaque main sous les DEUX BARÈMES (Sec et FFB).
Durée totale : ~60 à 80 secondes pour les 48 mains sur M1 Pro !
"""
import random
import time
import csv
import numpy as np
from regles import REGLES_STANDARD
from moteur import COULEURS, RANGS, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from mains_types import MAINS_TYPES, generer_main, ATOUT
from ia_modele_v2 import JoueurIA_V2

DONNES_PAR_MAIN = 150  # 150 donnes par main = 7 200 donnes réelles (très haute précision !)
PALIERS = [80, 90, 100, 110, 120, 130, 140]

regles_sec = REGLES_STANDARD
regles_ffb = dict(REGLES_STANDARD, mode_score="ffb")

print("=" * 80)
print(f"RÉÉVALUATION OFFICIELLE DES 48 MAINS TYPES (Réseau V2 d'Élite)")
print(f"48 Mains x {DONNES_PAR_MAIN} donnes = {48 * DONNES_PAR_MAIN} donnes complètes")
print("=" * 80)

ia = JoueurIA_V2()
t_global = time.time()
resultats_csv = []

for idx_main, (nom_main, spec) in enumerate(MAINS_TYPES, 1):
    t_main = time.time()
    pts_faits_liste = []
    
    succes_palier = {p: 0 for p in PALIERS}
    gains_sec_palier = {p: [] for p in PALIERS}
    gains_ffb_palier = {p: [] for p in PALIERS}

    for d in range(DONNES_PAR_MAIN):
        graine = idx_main * 100_000 + d * 10 + 7
        random.seed(graine)
        
        main_sud = generer_main(spec)
        cartes_prises = set(main_sud)
        reste_paquet = [(r, c) for c in COULEURS for r in RANGS if (r, c) not in cartes_prises]
        random.shuffle(reste_paquet)
        
        mains = [
            list(main_sud),
            reste_paquet[0:8],
            reste_paquet[8:16],
            reste_paquet[16:24]
        ]
        
        contrat_base = {"valeur": 80, "atout": ATOUT, "joueur": 0, "coinche": 0, "capot": False}
        p_eq = [0, 0]
        pl_eq = [0, 0]
        hist = []
        prem = 1  # Ouest entame

        for num_pli in range(1, 9):
            pli = []
            for k in range(4):
                j = (prem + k) % 4
                jbs = cartes_jouables(mains[j], pli, ATOUT, j, regles_sec)
                ia.historique = list(hist)
                ia.encheres = [(0, (80, ATOUT))]
                c = ia.jouer_carte(mains[j], jbs, pli, contrat_base, j, regles_sec)
                if c not in jbs: c = jbs[0]
                mains[j].remove(c)
                pli.append((j, c))
                hist.append((j, c))
            g = gagnant_pli(pli, ATOUT)[0]
            prem = g
            pts = sum(points(c, ATOUT) for _, c in pli)
            if num_pli == 8: pts += regles_sec["dix_de_der"]
            p_eq[g % 2] += pts
            pl_eq[g % 2] += 1

        pts_sud = p_eq[0]
        pts_faits_liste.append(pts_sud)
        bel = equipe_belote([main_sud, [], [], []], ATOUT)

        for p in PALIERS:
            pts_avec_belote = pts_sud + (20 if bel == 0 else 0)
            reussi = (pts_avec_belote >= p)
            if reussi:
                succes_palier[p] += 1

            c_test = {"valeur": p, "atout": ATOUT, "joueur": 0, "coinche": 0, "capot": False}
            sc_sec, _ = decompte(c_test, p_eq, pl_eq, bel, regles_sec)
            gains_sec_palier[p].append(sc_sec[0] - sc_sec[1])

            sc_ffb, _ = decompte(c_test, p_eq, pl_eq, bel, regles_ffb)
            gains_ffb_palier[p].append(sc_ffb[0] - sc_ffb[1])

    pts_moyens = round(float(np.mean(pts_faits_liste)), 1)
    taux_succes = {p: round(100.0 * succes_palier[p] / DONNES_PAR_MAIN, 1) for p in PALIERS}
    
    palier_4_5 = "Passe"
    for p in PALIERS:
        if taux_succes[p] >= 80.0:
            palier_4_5 = str(p)

    esp_sec = {p: float(np.mean(gains_sec_palier[p])) for p in PALIERS}
    meilleur_p_sec = max(esp_sec, key=esp_sec.get)
    reco_sec = str(meilleur_p_sec) if esp_sec[meilleur_p_sec] > 0 else "Passe"

    esp_ffb = {p: float(np.mean(gains_ffb_palier[p])) for p in PALIERS}
    meilleur_p_ffb = max(esp_ffb, key=esp_ffb.get)
    reco_ffb = str(meilleur_p_ffb) if esp_ffb[meilleur_p_ffb] > 0 else "Passe"

    row = {
        "Main": nom_main,
        "Pts_Moyens": pts_moyens,
        "P80": taux_succes[80],
        "P90": taux_succes[90],
        "P100": taux_succes[100],
        "P110": taux_succes[110],
        "P120": taux_succes[120],
        "P130": taux_succes[130],
        "P140": taux_succes[140],
        "Palier_4_5": palier_4_5,
        "Reco_SEC": reco_sec,
        "Gain_SEC": round(esp_sec[meilleur_p_sec], 1),
        "Reco_FFB": reco_ffb,
        "Gain_FFB": round(esp_ffb[meilleur_p_ffb], 1),
    }
    resultats_csv.append(row)

    dt = time.time() - t_main
    print(f"[{idx_main:2d}/48] {nom_main:<34} | Pts:{pts_moyens:5.1f} | 80%:{palier_4_5:<5} | Opt_SEC:{reco_sec:<5} | Opt_FFB:{reco_ffb:<5} ({dt:4.1f}s)", flush=True)

champs = ["Main", "Pts_Moyens", "P80", "P90", "P100", "P110", "P120", "P130", "P140", "Palier_4_5", "Reco_SEC", "Gain_SEC", "Reco_FFB", "Gain_FFB"]
with open("nouveau_tableau_48_mains.csv", "w", newline="", encoding="utf-8") as f_csv:
    writer = csv.DictWriter(f_csv, fieldnames=champs, delimiter=";")
    writer.writeheader()
    writer.writerows(resultats_csv)

print("\n" + "=" * 80)
print(f"RÉÉVALUATION COMPLÈTE TERMINÉE EN {(time.time()-t_global):.1f} SECONDES !")
print("Résultats complets enregistrés dans : nouveau_tableau_48_mains.csv")
print("=" * 80)
