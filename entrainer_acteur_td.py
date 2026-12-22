"""
entrainer_acteur_td.py
ENTRAÎNEMENT DE L'ACTEUR PAR DIFFÉRENCE TEMPORELLE (TD-ACTOR-CRITIC) :
1. Le Critique V(s) (ia_critique_valeur.pt) évalue la valeur de chaque transition.
2. L'Acteur (324 entrées) est mis à jour par descente de gradient sur l'Avantage Temporel :
   Target = delta = V(s_{t+1}) - V(s_t)
Sortie : ia_carte_v3_td.pt
"""
import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from ia_joueur import JoueurIA
from bot_mc_ia_v6 import BotMCIAv6
from ia_modele_v2 import creer_reseau_v2, charger_v2, FICHIER_V2_DEFAUT
from ia_encodage_v2 import encoder_situation_v2, encoder_carte_v2, TAILLE_SITUATION_V2

# 1. Architecture du Critique
def creer_reseau_critique():
    return nn.Sequential(
        nn.Linear(TAILLE_SITUATION_V2, 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(),
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, 1),
        nn.Tanh()
    )

NB_DONNES = int(os.environ.get("NB_DONNES_TD", 1200))  # 1200 donnes avec calcul d'avantage (~10-12 min)
FICHIER_SORTIE = "ia_carte_v3_td.pt"
GRAINE_BASE = 950_000
regles = REGLES_STANDARD

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("=" * 80)
print(f"ENTRAÎNEMENT TD-ACTOR-CRITIC : {NB_DONNES} DONNES")
print(f"Périphérique : {device}")
print("=" * 80)

# Charger le Critique de Valeur
critique = creer_reseau_critique()
critique.load_state_dict(torch.load("ia_critique_valeur.pt", map_location="cpu"))
critique.to(device)
critique.eval()

X_td_list = []
Y_td_list = []

t0 = time.time()
donnes_faites = 0
total_transitions = 0

for g in range(GRAINE_BASE, GRAINE_BASE + NB_DONNES * 2):
    if donnes_faites >= NB_DONNES:
        break
    random.seed(g); np.random.seed(g % 2**32); torch.manual_seed(g)
    mains_init = distribuer()
    donneur = g % 4
    bots_ench = [JoueurIA() for _ in range(4)]
    contrat = phase_annonces(mains_init, donneur, bots_ench, regles, afficher=False)
    if not contrat:
        continue

    donnes_faites += 1
    premier_parle = (donneur + 1) % 4
    encheres = list(bots_ench[premier_parle].encheres)
    atout = contrat["atout"]

    bot_jeu = BotMCIAv6(nb_simulations=15)
    mains = [list(m) for m in mains_init]
    hist = []
    prem = (donneur + 1) % 4

    for num_pli in range(1, 9):
        pli = []
        for k in range(4):
            j = (prem + k) % 4
            jbs = cartes_jouables(mains[j], pli, atout, j, regles)

            sit_avant = encoder_situation_v2(mains[j], pli, hist, contrat, j, regles, encheres)
            
            # Évaluation de la valeur V(s_t) du point de vue de ce joueur
            with torch.no_grad():
                v_avant = critique(torch.from_numpy(sit_avant).unsqueeze(0).to(device)).item()

            bot_jeu.historique = list(hist)
            bot_jeu.encheres = list(encheres)
            c_choisie = bot_jeu.jouer_carte(mains[j], jbs, pli, contrat, j, regles)
            if c_choisie not in jbs: c_choisie = jbs[0]

            # Si le joueur avait un vrai choix : calculer l'avantage pour les cartes
            if len(jbs) >= 2:
                def_purgee = bool(sit_avant[282] == 1.0)
                
                # Pour chaque carte candidate, estimer la transition
                for cand in jbs:
                    vec_c = encoder_carte_v2(cand, atout, mains[j], hist, pli, def_purgee)
                    x_complet = np.concatenate([sit_avant, vec_c])
                    
                    # Simulation légère de l'état suivant
                    m_virt = [c for c in mains[j] if c != cand]
                    pli_virt = list(pli) + [(j, cand)]
                    sit_apres = encoder_situation_v2(m_virt, pli_virt, hist, contrat, j, regles, encheres)
                    
                    with torch.no_grad():
                        v_apres = critique(torch.from_numpy(sit_apres).unsqueeze(0).to(device)).item()

                    # L'AVANTAGE TEMPOREL PUR : delta = V(s') - V(s)
                    # Si c'est la carte choisie par le champion, on y ajoute son bonus de sélection
                    delta = (v_apres - v_avant)
                    cible_td = np.clip(delta * 2.0 + (0.5 if cand == c_choisie else -0.5), -1.0, 1.0)
                    
                    X_td_list.append(x_complet)
                    Y_td_list.append(cible_td)
                    total_transitions += 1

            mains[j].remove(c_choisie)
            pli.append((j, c_choisie))
            hist.append((j, c_choisie))

        g = gagnant_pli(pli, atout)[0]
        prem = g

    if donnes_faites % 100 == 0:
        elapsed = time.time() - t0
        print(f"  [{donnes_faites:4d}/{NB_DONNES}] {total_transitions:6d} transitions TD calculées ({elapsed/60:4.1f} min)...", flush=True)

X_arr = np.array(X_td_list, dtype=np.float32)
Y_arr = np.array(Y_td_list, dtype=np.float32).reshape(-1, 1)

print(f"\n✅ {len(X_arr):,} transitions TD collectées en {(time.time()-t0)/60:.1f} min !")

# =========================================================================
# ENTRAÎNEMENT PYTORCH DE L'ACTEUR SUR L'AVANTAGE
# =========================================================================
print("\n" + "=" * 80)
print(f"MISE À JOUR DE L'ACTEUR PAR GRADIENT D'AVANTAGE -> {FICHIER_SORTIE}")
print("=" * 80)

n_total = len(X_arr)
n_val = int(0.12 * n_total)
n_train = n_total - n_val

idx_perm = np.random.RandomState(42).permutation(n_total)
X_tr, Y_tr = torch.from_numpy(X_arr[idx_perm[:n_train]]).to(device), torch.from_numpy(Y_arr[idx_perm[:n_train]]).to(device)
X_va, Y_va = torch.from_numpy(X_arr[idx_perm[n_train:]]).to(device), torch.from_numpy(Y_arr[idx_perm[n_train:]]).to(device)

train_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=512, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_va, Y_va), batch_size=512, shuffle=False)

acteur = creer_reseau_v2().to(device)
# Warm start depuis V2 champion !
acteur.load_state_dict(torch.load("ia_carte_v2_champion.pt", map_location=device))
print("Démarrage à chaud depuis ia_carte_v2_champion.pt !")

criterion = nn.MSELoss()
# Learning rate doux pour ne pas détruire les réflexes existants (Policy Fine-Tuning)
optimizer = torch.optim.AdamW(acteur.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8)

meilleure_loss = float("inf")
t_train = time.time()

for ep in range(1, 9):
    acteur.train()
    tr_loss = 0.0
    for bx, by in train_loader:
        optimizer.zero_grad()
        pred = acteur(bx)
        loss = criterion(pred, by)
        loss.backward()
        optimizer.step()
        tr_loss += loss.item() * len(bx)
    scheduler.step()
    tr_loss /= n_train

    acteur.eval()
    va_loss = 0.0
    with torch.no_grad():
        for bx, by in val_loader:
            pred = acteur(bx)
            va_loss += criterion(pred, by).item() * len(bx)
    va_loss /= n_val

    is_b = ""
    if va_loss < meilleure_loss:
        meilleure_loss = va_loss
        # Sauvegarde CPU propre
        torch.save({k: v.cpu() for k, v in acteur.state_dict().items()}, FICHIER_SORTIE)
        is_b = " ⭐ (Modèle TD sauvegardé)"

    print(f"Époque {ep:2d}/8 | Loss Train: {tr_loss:.4f} | Loss Val: {va_loss:.4f}{is_b}", flush=True)

print(f"\n🎉 ACTEUR V3-TD ENTRAÎNÉ AVEC SUCCÈS : {FICHIER_SORTIE} en {(time.time()-t_train)/60:.1f} min !")
