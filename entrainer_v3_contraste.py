"""
entrainer_v3_contraste.py
ENTRAÎNEMENT DU RÉSEAU V3 AVEC CIBLES CONTRASTÉES PAR TEMPÉRATURE (341 ENTRÉES) :
- Charge donnees_v3_soft_341.npz (189 528 exemples réels).
- Contraste thermique gamma = 3.5 pour séparer nettement les cartes d'élite des fausses pistes.
- Transplantation chirurgicale depuis ia_carte_v2_champion.pt.
Sortie : ia_carte_v3_contraste.pt
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from ia_modele_v3 import creer_reseau_v3

FICHIER_NPZ = "donnees_v3_soft_341.npz"
MODELE_BASE_V2 = "ia_carte_v2_champion.pt"
FICHIER_SORTIE = "ia_carte_v3_contraste.pt"
BATCH_SIZE = 1024
EPOQUES = 10
GAMMA = 3.5  # Facteur de contraste thermique

print("=" * 80)
print(f"ENTRAÎNEMENT RÉSEAU V3 SUR CIBLES CONTRASTÉES (GAMMA = {GAMMA})")
print(f"Dataset : {FICHIER_NPZ} (341 dimensions)")
print("=" * 80)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Périphérique d'entraînement : {device}")

data = np.load(FICHIER_NPZ)
X_arr = data["X"]
Y_brut = data["Y"].astype(np.float32)
n_total = len(X_arr)

# APPLICATION DU CONTRASTE THERMIQUE (Softmax sharpener)
# Normalise par rapport au max et applique la puissance gamma
Y_norm = np.clip(Y_brut / 0.95, 0.0, 1.0)
Y_contraste = (Y_norm ** GAMMA).astype(np.float32)

print(f"Exemples chargés : {n_total:,} (Matrice X : {X_arr.shape})")
print(f"Cibles brutes    : min={Y_brut.min():.3f}, moy={Y_brut.mean():.3f}, max={Y_brut.max():.3f}")
print(f"Cibles contrastées : min={Y_contraste.min():.3f}, moy={Y_contraste.mean():.3f}, max={Y_contraste.max():.3f}")

n_val = int(0.10 * n_total)
n_train = n_total - n_val
indices = np.random.RandomState(42).permutation(n_total)

X_tr = torch.from_numpy(X_arr[indices[:n_train]]).to(device)
Y_tr = torch.from_numpy(Y_contraste[indices[:n_train]]).unsqueeze(1).to(device)
X_va = torch.from_numpy(X_arr[indices[n_train:]]).to(device)
Y_va = torch.from_numpy(Y_contraste[indices[n_train:]]).unsqueeze(1).to(device)

train_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_va, Y_va), batch_size=BATCH_SIZE, shuffle=False)

modele = creer_reseau_v3().to(device)

if os.path.exists(MODELE_BASE_V2):
    poids_v2 = torch.load(MODELE_BASE_V2, map_location="cpu")
    with torch.no_grad():
        modele[0].weight[:, :290] = poids_v2["0.weight"][:, :290]
        modele[0].weight[:, 290:307] = 0.0
        modele[0].weight[:, 307:341] = poids_v2["0.weight"][:, 290:324]
        modele[0].bias.copy_(poids_v2["0.bias"])
        modele[2].load_state_dict({"weight": poids_v2["2.weight"], "bias": poids_v2["2.bias"]})
        modele[4].load_state_dict({"weight": poids_v2["4.weight"], "bias": poids_v2["4.bias"]})
        modele[6].load_state_dict({"weight": poids_v2["6.weight"], "bias": poids_v2["6.bias"]})
    print(f"✅ Transplantation chirurgicale réussie depuis {MODELE_BASE_V2} !")

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(modele.parameters(), lr=2e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOQUES)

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
        torch.save(modele_cpu, FICHIER_SORTIE)
        is_best = " ⭐ (Modèle sauvegardé)"

    print(f"Époque {ep:2d}/{EPOQUES} [{time.time()-t_ep:4.1f}s] | Loss Train: {tr_loss:.4f} | Loss Val: {va_loss:.4f}{is_best}", flush=True)

print(f"\n🎉 ENTRAÎNEMENT CONTRASTÉ TERMINÉ en {(time.time()-t_train)/60:.1f} minutes !")
print(f"Modèle sauvegardé : {FICHIER_SORTIE} (Loss: {meilleure_loss:.4f})")
