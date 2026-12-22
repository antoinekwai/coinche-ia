"""
generer_dataset_v3.py
GÉNÉRATION DU DATASET D'ÉLITE V3 (335 ENTRÉES) :
- 4 000 donnes complètes disputées par le champion BotMCIAv6 (avec bilan_passe réparé).
- Encodage systématique V3 (300 situation + 35 carte = 335 descripteurs).
Sortie : donnees_v3_elite_335.npz (~320 000 exemples d'entraînement).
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
from ia_encodage_v3 import (
    encoder_situation_v3, encoder_carte_v3,
    TAILLE_SITUATION_V3, TAILLE_CARTE_V3
)

NB_DONNES = int(os.environ.get("NB_DONNES", 4000))
FICHIER_SORTIE = "donnees_v3_elite_335.npz"
GRAINE_BASE = 15_000_000
SIMULS_MC = 20  # 20 simulations par décision de champion

print("=" * 80)
print(f"GÉNÉRATION DU DATASET D'ÉLITE V3 (335 ENTRÉES) : {NB_DONNES:,} DONNES")
print(f"Moteur générateur : Bot-MC-IA v6.1 (avec bilan_passe + détection Belote)")
print(f"Fichier cible : {FICHIER_SORTIE}")
print("=" * 80)

X_list = []
Y_list = []

t_debut = time.time()
donnes_faites = 0
total_exemples = 0

for g in range(GRAINE_BASE, GRAINE_BASE + NB_DONNES * 3):
    if donnes_faites >= NB_DONNES:
        break

    random.seed(g); np.random.seed(g % 2**32); torch.manual_seed(g)
    mains = distribuer()
    donneur = g % 4
    joueurs_ench = [JoueurIA() for _ in range(4)]
    contrat = phase_annonces(mains, donneur, joueurs_ench, REGLES_STANDARD, afficher=False)
    if contrat is None:
        continue

    donnes_faites += 1
    premier_parle = (donneur + 1) % 4
    encheres = list(joueurs_ench[premier_parle].encheres)
    atout = contrat["atout"]

    bots = [BotMCIAv6(nb_simulations=SIMULS_MC) for _ in range(4)]
    mains_courantes = [list(m) for m in mains]
    historique = []
    premier = (donneur + 1) % 4

    while len(historique) < 32:
        pli = []
        for step in range(4):
            j = (premier + step) % 4
            jbs = cartes_jouables(mains_courantes[j], pli, atout, j, REGLES_STANDARD)

            bot = bots[j]
            bot.historique = list(historique)
            bot.encheres = list(encheres)
            c_choisie = bot.jouer_carte(mains_courantes[j], jbs, pli, contrat, j, REGLES_STANDARD)
            if c_choisie not in jbs: c_choisie = jbs[0]

            # Enregistrer la décision si le bot avait un vrai choix tactique (au moins 2 cartes)
            if len(jbs) >= 2:
                sit = encoder_situation_v3(
                    mains_courantes[j], pli, historique, contrat, j,
                    REGLES_STANDARD, encheres, belote_declaree=getattr(bot, 'belote_declaree', None)
                )
                def_purgee = bool(sit[282] == 1.0)

                for cand in jbs:
                    vec_c = encoder_carte_v3(cand, atout, mains_courantes[j], historique, pli, def_purgee)
                    x_complet = np.concatenate([sit, vec_c])
                    cible = 1.0 if (cand == c_choisie) else -1.0
                    X_list.append(x_complet)
                    Y_list.append(cible)
                    total_exemples += 1

            mains_courantes[j].remove(c_choisie)
            pli.append((j, c_choisie))
            historique.append((j, c_choisie))

        gagnant = gagnant_pli(pli, atout)[0]
        premier = gagnant

    if donnes_faites % 250 == 0:
        ecoule = time.time() - t_debut
        vitesse = donnes_faites / max(1e-5, ecoule)
        reste = (NB_DONNES - donnes_faites) / vitesse
        print(f"  [{donnes_faites:5d}/{NB_DONNES}] {total_exemples:7d} exemples | écoulé {ecoule/60:4.1f} min | reste ≈ {reste/60:4.1f} min", flush=True)

print("\nCompression des matrices en format .npz...")
X_arr = np.array(X_list, dtype=np.float32)
Y_arr = np.array(Y_list, dtype=np.float32)

np.savez_compressed(FICHIER_SORTIE, X=X_arr, Y=Y_arr)
duree = time.time() - t_debut
taille_mo = os.path.getsize(FICHIER_SORTIE) / (1024 * 1024)

print("=" * 80)
print(f"✅ GÉNÉRATION V3 TERMINÉE EN {duree/60:.1f} MINUTES !")
print(f"   • Donnes jouées           : {donnes_faites:,}")
print(f"   • Exemples d'entraînement : {total_exemples:,}")
print(f"   • Matrice X               : {X_arr.shape} (335 entrées certifiées !)")
print(f"   • Fichier compressé       : {FICHIER_SORTIE} ({taille_mo:.1f} Mo)")
print("=" * 80)
