"""
entrainer_v3.py
ENTRAÎNEMENT OFFICIEL DU RÉSEAU V3 (335 ENTRÉES) SUR GPU APPLE SILICON (MPS) :
- Charge donnees_v3_elite_335.npz (~330 000 exemples d'élite).
- Warm-Start par transplantation depuis ia_carte_v2_champion.pt.
- Optimiseur AdamW (lr=2e-4) + Cosine Annealing.
Sortie : ia_carte_v3_champion.pt
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from ia_modele_v3 import creer_reseau_v3, charger_v3

FICHIER_NPZ = "donnees_v3_elite_335.npz"
MODELE_BASE_V2 = "ia_carte_v2_champion.pt"
MODELE_SORTIE_V3 = "ia_carte_v3_champion.pt"
EPOQUES = 12
BATCH_SIZE = 1024

print("=" * 80)
print(f"ENTRAÎNEMENT DU NOUVEAU CHAMPION RÉSEAU V3 (335 ENTRÉES)")
print(f"Dataset : {FICHIER_NPZ}")
print("=" * 80)

if not os.path.exists(FICHIER_NPZ):
    raise FileNotFoundError(f"Fichier {FICHIER_NPZ} introuvable ! Lancez generer_dataset_v3.py d'abord.")

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Périphérique d'entraînement : {device}")

# 1. Chargement des données
t0 = time.time()
data = np.load(FICHIER_NPZ)
X_arr = data["X"]
Y_arr = data["Y"]
n_total = len(X_arr)

print(f"Exemples chargés : {n_total:,} (Matrice X : {X_arr.shape})")

# Découpage 90 % Train / 10 % Validation
n_val = int(0.10 * n_total)
n_train = n_total - n_val
indices = np.random.RandomState(42).permutation(n_total)

X_tr = torch.from_numpy(X_arr[indices[:n_train]]).to(device)
Y_tr = torch.from_numpy(Y_arr[indices[:n_train]]).unsqueeze(1).to(device)
X_va = torch.from_numpy(X_arr[indices[n_train:]]).to(device)
Y_va = torch.from_numpy(Y_arr[indices[n_train:]]).unsqueeze(1).to(device)

train_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_va, Y_va), batch_size=BATCH_SIZE, shuffle=False)

# 2. Création du modèle V3 avec transplantation depuis V2
modele = creer_reseau_v3().to(device)

if os.path.exists(MODELE_BASE_V2):
    poids_v2 = torch.load(MODELE_BASE_V2, map_location="cpu")
    with torch.no_grad():
        # 1. Poids de la situation existante (0 à 289)
        modele[0].weight[:, :290] = poids_v2["0.weight"][:, :290]

        # 2. Les 10 nouveaux descripteurs de situation (290 à 299) démarrent à zéro
        modele[0].weight[:, 290:300] = 0.0

        # 3. Poids de la carte candidate existante (290 à 323 de V2 -> 300 à 333 de V3 !)
        modele[0].weight[:, 300:334] = poids_v2["0.weight"][:, 290:324]

        # 4. Le nouveau bit d'honneur second (indice 334) démarre à zéro
        modele[0].weight[:, 334] = 0.0

        modele[0].bias.copy_(poids_v2["0.bias"])
        modele[2].load_state_dict({"weight": poids_v2["2.weight"], "bias": poids_v2["2.bias"]})
        modele[4].load_state_dict({"weight": poids_v2["4.weight"], "bias": poids_v2["4.bias"]})
        modele[6].load_state_dict({"weight": poids_v2["6.weight"], "bias": poids_v2["6.bias"]})
    print(f"✅ VRAIE transplantation chirurgicale réussie (zéro décalage de carte) !")

else:
    print("Démarrage de zéro.")

criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(modele.parameters(), lr=2e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOQUES)

# 3. Boucle d'entraînement
meilleure_loss = float("inf")
t_train = time.time()

for ep in range(1, EPOQUES + 1):
    t_ep = time.time()
    modele.train()
    tr_loss = 0.0
    for bx, by in train_loader:
        optimizer.zero_grad()
        pred = modele(bx)
        loss = criterion(pred, by)
        loss.backward()
        optimizer.step()
        tr_loss += loss.item() * len(bx)
    scheduler.step()
    tr_loss /= n_train

    modele.eval()
    va_loss = 0.0
    with torch.no_grad():
        for bx, by in val_loader:
            pred = modele(bx)
            va_loss += criterion(pred, by).item() * len(bx)
    va_loss /= n_val

    is_best = ""
    if va_loss < meilleure_loss:
        meilleure_loss = va_loss
        modele_cpu = {k: v.cpu() for k, v in modele.state_dict().items()}
        torch.save(modele_cpu, MODELE_SORTIE_V3)
        is_best = " ⭐ (Modèle sauvegardé)"

    print(f"Époque {ep:2d}/{EPOQUES} [{time.time()-t_ep:4.1f}s] | Loss Train: {tr_loss:.4f} | Loss Val: {va_loss:.4f}{is_best}", flush=True)

print("\n" + "=" * 80)
print(f"🎉 RÉSEAU V3 ENTRAÎNÉ AVEC SUCCÈS en {(time.time()-t_train)/60:.1f} minutes !")
print(f"Modèle d'élite sauvegardé : {MODELE_SORTIE_V3} (Loss: {meilleure_loss:.4f})")
print("=" * 80)
