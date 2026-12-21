"""
entrainer_v3_deep.py
ENTRAÎNEMENT APPROFONDI DU RÉSEAU V3 (335 ENTRÉES) SUR GPU APPLE SILICON (MPS) :
- 298 998 exemples d'élite issus de BotMCIAv6 (avec bilan_passe réparé).
- 20 époques complètes avec planning de convergence Cosine Annealing.
- Label Smoothing optimisé (0.95 / 0.05).
Sortie : ia_carte_v3_deep.pt
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from ia_modele_v3 import creer_reseau_v3

FICHIER_NPZ = "donnees_v3_elite_335.npz"
MODELE_BASE = "ia_carte_v3_soft.pt"  # Démarrage à chaud depuis notre modèle à parité parfaite !
FICHIER_SORTIE = "ia_carte_v3_deep.pt"
BATCH_SIZE = 1024
EPOQUES = 20

print("=" * 80)
print(f"ENTRAÎNEMENT APPROFONDI DU RÉSEAU V3 (335 ENTRÉES) — {EPOQUES} ÉPOQUES")
print(f"Dataset : {FICHIER_NPZ}")
print("=" * 80)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Périphérique d'entraînement : {device}")

# 1. Chargement des données
data = np.load(FICHIER_NPZ)
X_arr = data["X"]
Y_brut = data["Y"]
n_total = len(X_arr)

# Label smoothing fin : 0.95 pour la carte choisie, 0.05 pour les autres
Y_smooth = np.where(Y_brut > 0, 0.95, 0.05).astype(np.float32)

n_val = int(0.10 * n_total)
n_train = n_total - n_val
indices = np.random.RandomState(42).permutation(n_total)

X_tr = torch.from_numpy(X_arr[indices[:n_train]]).to(device)
Y_tr = torch.from_numpy(Y_smooth[indices[:n_train]]).unsqueeze(1).to(device)
X_va = torch.from_numpy(X_arr[indices[n_train:]]).to(device)
Y_va = torch.from_numpy(Y_smooth[indices[n_train:]]).unsqueeze(1).to(device)

train_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_va, Y_va), batch_size=BATCH_SIZE, shuffle=False)

# 2. Modèle V3 avec démarrage à chaud depuis notre modèle sain
modele = creer_reseau_v3().to(device)
modele.load_state_dict(torch.load(MODELE_BASE, map_location=device))
print(f"✅ Démarrage à chaud depuis {MODELE_BASE} (modèle sain à parité 1.00) !")

criterion = nn.BCEWithLogitsLoss()
# Taux d'apprentissage calibré pour 20 époques
optimizer = torch.optim.AdamW(modele.parameters(), lr=2.5e-4, weight_decay=2e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOQUES, eta_min=1e-5)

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
        is_best = " ⭐ (Nouveau record validé)"

    current_lr = scheduler.get_last_lr()[0]
    print(f"Époque {ep:2d}/{EPOQUES} [{time.time()-t_ep:4.1f}s] | Loss Train: {tr_loss:.4f} | Loss Val: {va_loss:.4f} | LR: {current_lr:.1e}{is_best}", flush=True)

print("\n" + "=" * 80)
print(f"🎉 ENTRAÎNEMENT APPROFONDI TERMINÉ en {(time.time()-t_train)/60:.1f} minutes !")
print(f"Modèle d'élite sauvegardé : {FICHIER_SORTIE} (Loss: {meilleure_loss:.4f})")
print("=" * 80)
