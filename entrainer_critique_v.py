"""
entrainer_critique_v.py
ENTRAÎNEMENT DU RÉSEAU CRITIQUE DE VALEUR V(s) (AlphaZero / DouZero) :
1. Génère 2 000 donnes jouées par le champion V6.1.
2. Enregistre chaque situation intermédiaire (290 floats) étiquetée par le résultat final.
3. Entraîne le réseau MLP de valeur sur GPU M1 (mps).
Sortie : ia_critique_valeur.pt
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
from ia_encodage_v2 import encoder_situation_v2, TAILLE_SITUATION_V2

NB_DONNES = 2000
FICHIER_MODELE_V = "ia_critique_valeur.pt"
GRAINE_BASE = 800_000
regles = REGLES_STANDARD

# Architecture du Critique de Valeur V(s)
def creer_reseau_critique():
    return nn.Sequential(
        nn.Linear(TAILLE_SITUATION_V2, 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(),
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, 1),
        nn.Tanh()  # Sortie bornée entre -1.0 (défaite certaine) et +1.0 (victoire certaine)
    )

print("=" * 80)
print(f"ÉTAPE 1 : GÉNÉRATION DU DATASET DE VALEUR PAR V6.1 ({NB_DONNES} donnes)")
print("=" * 80)

situations_list = []
cibles_valeur = []

t0 = time.time()
donnes_faites = 0

for g in range(GRAINE_BASE, GRAINE_BASE + NB_DONNES * 2):
    if donnes_faites >= NB_DONNES:
        break
    random.seed(g); np.random.seed(g % 2**32); torch.manual_seed(g)
    mains_init = distribuer()
    donneur = g % 4
    joueurs_ench = [JoueurIA() for _ in range(4)]
    contrat = phase_annonces(mains_init, donneur, joueurs_ench, regles, afficher=False)
    if not contrat:
        continue

    donnes_faites += 1
    premier_parle = (donneur + 1) % 4
    encheres = list(joueurs_ench[premier_parle].encheres)
    atout = contrat["atout"]
    camp_preneur = contrat["joueur"] % 2

    bot = BotMCIAv6(nb_simulations=15)
    mains = [list(m) for m in mains_init]
    hist = []
    p_eq = [0, 0]
    pl_eq = [0, 0]
    prem = (donneur + 1) % 4

    etats_manche = []  # Mémorise (joueur, situation_290)

    for num_pli in range(1, 9):
        pli = []
        for k in range(4):
            j = (prem + k) % 4
            jbs = cartes_jouables(mains[j], pli, atout, j, regles)

            sit_290 = encoder_situation_v2(mains[j], pli, hist, contrat, j, regles, encheres)
            etats_manche.append((j, sit_290))

            bot.historique = list(hist)
            bot.encheres = list(encheres)
            c = bot.jouer_carte(mains[j], jbs, pli, contrat, j, regles)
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

    bel = equipe_belote(mains_init, atout)
    scores, reussi = decompte(contrat, p_eq, pl_eq, bel, regles)

    # Étiquetage rétroactif : chaque état intermédiaire reçoit le verdict final de son camp !
    for (j, sit_290) in etats_manche:
        camp_j = j % 2
        # +1.0 si le camp de ce joueur a gagné (contrat réussi pour attaque, ou chute pour défense)
        gagne_j = reussi if (camp_j == camp_preneur) else not reussi
        cible = 1.0 if gagne_j else -1.0
        situations_list.append(sit_290)
        cibles_valeur.append(cible)

    if donnes_faites % 250 == 0:
        elapsed = time.time() - t0
        print(f"  [{donnes_faites:4d}/{NB_DONNES}] {len(situations_list):6d} états collectés ({elapsed:4.1f}s)...", flush=True)

X_val = np.array(situations_list, dtype=np.float32)
Y_val = np.array(cibles_valeur, dtype=np.float32).reshape(-1, 1)

print(f"\n✅ {len(X_val):,} états de jeu collectés en {time.time()-t0:.1f}s !")

# =========================================================================
# ENTRAÎNEMENT PYTORCH DU CRITIQUE SUR GPU M1 (MPS)
# =========================================================================
print("\n" + "=" * 80)
print(f"ÉTAPE 2 : ENTRAÎNEMENT DU CRITIQUE SUR GPU APPLE SILICON")
print("=" * 80)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Périphérique d'entraînement : {device}")

n_total = len(X_val)
n_val = int(0.15 * n_total)
n_train = n_total - n_val

idx_perm = np.random.RandomState(42).permutation(n_total)
X_tr, Y_tr = torch.from_numpy(X_val[idx_perm[:n_train]]).to(device), torch.from_numpy(Y_val[idx_perm[:n_train]]).to(device)
X_va, Y_va = torch.from_numpy(X_val[idx_perm[n_train:]]).to(device), torch.from_numpy(Y_val[idx_perm[n_train:]]).to(device)

train_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=512, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_va, Y_va), batch_size=512, shuffle=False)

critique = creer_reseau_critique().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(critique.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

meilleure_loss = float("inf")
t_train = time.time()

for ep in range(1, 11):
    critique.train()
    tr_loss = 0.0
    for bx, by in train_loader:
        optimizer.zero_grad()
        pred = critique(bx)
        loss = criterion(pred, by)
        loss.backward()
        optimizer.step()
        tr_loss += loss.item() * len(bx)
    scheduler.step()
    tr_loss /= n_train

    critique.eval()
    va_loss = 0.0
    with torch.no_grad():
        for bx, by in val_loader:
            pred = critique(bx)
            va_loss += criterion(pred, by).item() * len(bx)
    va_loss /= n_val

    is_b = ""
    if va_loss < meilleure_loss:
        meilleure_loss = va_loss
        # Sauvegarde CPU
        torch.save({k: v.cpu() for k, v in critique.state_dict().items()}, FICHIER_MODELE_V)
        is_b = " ⭐ (Modèle sauvegardé)"

    print(f"Époque {ep:2d}/10 | Loss Train: {tr_loss:.4f} | Loss Val: {va_loss:.4f}{is_b}", flush=True)

print(f"\n✅ Réseau Critique de Valeur V(s) entraîné avec succès : {FICHIER_MODELE_V} (Loss: {meilleure_loss:.4f}) !")
