"""
generer_dataset_v3_soft.py
GÉNÉRATION DU DATASET V3 PAR CIBLES CONTINUES (SOFT-TARGETS) :
- Évalue chaque carte légale par Monte-Carlo léger (12 simuls) avec le champion V6.1.
- Calcule la cible continue douce : (score - min_score) / (max_score - min_score) in [0.0, 1.0].
- Encodage V3 complet à 341 entrées (matrice de croyance + thermomètre de contrat).
Sortie : donnees_v3_soft_341.npz
"""
import os
import time
import random
import numpy as np
import torch
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points
from partie import phase_annonces
from ia_joueur import JoueurIA
from bot_mc_ia_v6 import BotMCIAv6
from ia_encodage_v3 import encoder_situation_v3, encoder_carte_v3
from detective_v3 import imaginer_v3
from montecarlo import belote_imaginee, contrat_reussi

NB_DONNES = int(os.environ.get("NB_DONNES", 2500))
FICHIER_SORTIE = "donnees_v3_soft_341.npz"
GRAINE_BASE = 55_000_000
SIMULS_EVAL = 15  # 15 simulations par décision pour une estimation continue rapide et fine
regles = REGLES_STANDARD

print("=" * 80)
print(f"GÉNÉRATION DU DATASET V3 EN CIBLES CONTINUES (SOFT-TARGETS) : {NB_DONNES:,} DONNES")
print(f"341 entrées certifiées | Évaluation continue par Monte-Carlo")
print(f"Fichier cible : {FICHIER_SORTIE}")
print("=" * 80)

X_list = []
Y_list = []

t_debut = time.time()
donnes_faites = 0
total_exemples = 0

bot_moteur = BotMCIAv6(nb_simulations=SIMULS_EVAL)

for g in range(GRAINE_BASE, GRAINE_BASE + NB_DONNES * 3):
    if donnes_faites >= NB_DONNES:
        break

    random.seed(g); np.random.seed(g % 2**32); torch.manual_seed(g)
    mains_init = distribuer()
    donneur = g % 4
    joueurs_ench = [JoueurIA() for _ in range(4)]
    contrat = phase_annonces(mains_init, donneur, joueurs_ench, regles, afficher=False)
    if contrat is None:
        continue

    donnes_faites += 1
    premier_parle = (donneur + 1) % 4
    encheres = list(joueurs_ench[premier_parle].encheres)
    atout = contrat["atout"]
    val_c = contrat["valeur"]
    attaque = contrat["joueur"] % 2

    mains = [list(m) for m in mains_init]
    hist = []
    prem = (donneur + 1) % 4

    while len(hist) < 32:
        pli = []
        for step in range(4):
            j = (prem + step) % 4
            jbs = cartes_jouables(mains[j], pli, atout, j, regles)

            eq = j % 2

            # Si le joueur a au moins 2 cartes légales : évaluation continue par Monte-Carlo
            if len(jbs) >= 2:
                # 1. Tirage de mondes cohérents
                mains_ech = [imaginer_v3(mains[j], j, hist, encheres, atout, regles) for _ in range(SIMULS_EVAL)]
                scores_mc = {c: 0.0 for c in jbs}

                for m_sim in mains_ech:
                    bel = belote_imaginee(m_sim, hist, atout)
                    for c in jbs:
                        pts_t, pl_t = bot_moteur.simuler_avec_ia_v2(m_sim, pli, atout, contrat, j, c, regles)
                        reussi = contrat_reussi(contrat, pts_t[attaque], pl_t[attaque], bel == attaque, regles)
                        gagne = reussi if (eq == attaque) else not reussi
                        score_coup = (1000.0 if gagne else -1000.0) + (pts_t[eq] - pts_t[1 - eq])
                        scores_mc[c] += score_coup

                # 2. Normalisation des scores en cibles douces continues in [0.05, 0.95]
                max_s = max(scores_mc.values())
                min_s = min(scores_mc.values())
                etendue = max(1.0, max_s - min_s)

                # Meilleure carte choisie pour jouer la donne
                c_choisie = max(jbs, key=scores_mc.get)

                sit_v3 = encoder_situation_v3(
                    mains[j], pli, hist, contrat, j, regles, encheres,
                    belote_declaree=getattr(bot_moteur, 'belote_declaree', None)
                )
                def_purgee = bool(sit_v3[282] == 1.0)

                for cand in jbs:
                    vec_c = encoder_carte_v3(cand, atout, mains[j], hist, pli, def_purgee)
                    x_complet = np.concatenate([sit_v3, vec_c])
                    
                    # Cible continue douce : 0.05 pour la pire, 0.95 pour la meilleure, étalée entre les deux !
                    norm_01 = (scores_mc[cand] - min_s) / etendue
                    cible_douce = float(np.clip(0.05 + 0.90 * norm_01, 0.05, 0.95))

                    X_list.append(x_complet)
                    Y_list.append(cible_douce)
                    total_exemples += 1
            else:
                c_choisie = jbs[0]

            mains[j].remove(c_choisie)
            pli.append((j, c_choisie))
            hist.append((j, c_choisie))

        gagnant = gagnant_pli(pli, atout)[0]
        prem = gagnant

    if donnes_faites % 100 == 0:
        ecoule = time.time() - t_debut
        vitesse = donnes_faites / max(1e-5, ecoule)
        reste = (NB_DONNES - donnes_faites) / vitesse
        print(f"  [{donnes_faites:5d}/{NB_DONNES}] {total_exemples:7d} exemples continus | {ecoule/60:4.1f} min | reste ≈ {reste/60:4.1f} min", flush=True)

print("\nCompression des matrices en format .npz...")
X_arr = np.array(X_list, dtype=np.float32)
Y_arr = np.array(Y_list, dtype=np.float32)

np.savez_compressed(FICHIER_SORTIE, X=X_arr, Y=Y_arr)
duree = time.time() - t_debut
taille_mo = os.path.getsize(FICHIER_SORTIE) / (1024 * 1024)

print("=" * 80)
print(f"✅ DATASET CONTINU V3 TERMINÉ EN {duree/60:.1f} MINUTES !")
print(f"   • Donnes jouées           : {donnes_faites:,}")
print(f"   • Exemples d'entraînement : {total_exemples:,}")
print(f"   • Matrice X               : {X_arr.shape} (341 entrées certifiées !)")
print(f"   • Cibles Y continues      : min={Y_arr.min():.3f}, moy={Y_arr.mean():.3f}, max={Y_arr.max():.3f}")
print(f"   • Fichier compressé       : {FICHIER_SORTIE} ({taille_mo:.1f} Mo)")
print("=" * 80)
