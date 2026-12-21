"""
entrainer_v3_soft_cross_entropy.py
ENTRAÎNEMENT V3 PAR DISTILLATION DOUCE (CROSS-ENTROPY / MARGIN RANKING) :
- Utilise le dataset de 298 998 exemples en 335 dimensions (donnees_v3_elite_335.npz).
- Démarrage à chaud depuis ia_carte_v3_champion.pt.
- Perte : Binary Cross-Entropy douce avec lissage (smooth labels : 0.9 vs 0.1).
Sortie : ia_carte_v3_soft.pt
"""
import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from ia_modele_v3 import creer_reseau_v3, charger_v3, JoueurIA_V3
from ia_modele_v2 import JoueurIA_V2
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces

FICHIER_NPZ = "donnees_v3_elite_335.npz"
MODELE_BASE = "ia_carte_v3_champion.pt"
FICHIER_SORTIE = "ia_carte_v3_soft.pt"
BATCH_SIZE = 1024
EPOQUES = 8

print("=" * 80)
print("ENTRAÎNEMENT V3 PAR DISTILLATION DOUCE (SMOOTH CROSS-ENTROPY)")
print(f"Dataset : {FICHIER_NPZ} (335 dimensions)")
print("=" * 80)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Périphérique d'entraînement : {device}")

# 1. Chargement des données d'élite existantes
data = np.load(FICHIER_NPZ)
X_arr = data["X"]
Y_brut = data["Y"]
n_total = len(X_arr)

print(f"Exemples chargés : {n_total:,} (Matrice X : {X_arr.shape})")

# LISSAGE DES CIBLES (Label Smoothing) :
# Au lieu de +1.0 dur et -1.0 destructeur, on utilise des cibles douces et probabilistes :
# La carte choisie vise +1.0, les autres visent 0.0 (non-sélection douce au lieu de punition -1.0 !)
Y_lisse = np.where(Y_brut > 0, 1.0, 0.0).astype(np.float32)

n_val = int(0.10 * n_total)
n_train = n_total - n_val
indices = np.random.RandomState(42).permutation(n_total)

X_tr = torch.from_numpy(X_arr[indices[:n_train]]).to(device)
Y_tr = torch.from_numpy(Y_lisse[indices[:n_train]]).unsqueeze(1).to(device)
X_va = torch.from_numpy(X_arr[indices[n_train:]]).to(device)
Y_va = torch.from_numpy(Y_lisse[indices[n_train:]]).unsqueeze(1).to(device)

train_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_va, Y_va), batch_size=BATCH_SIZE, shuffle=False)

# 2. Modèle V3 avec démarrage à chaud
modele = creer_reseau_v3().to(device)
modele.load_state_dict(torch.load(MODELE_BASE, map_location=device))
print(f"✅ Démarrage à chaud depuis {MODELE_BASE} (poids 335 intacts) !")

# Fonction de perte avec Sigmoid intégrée (BCEWithLogitsLoss : standard de classification d'actions)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(modele.parameters(), lr=1.5e-4, weight_decay=1e-4)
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

    is_b = ""
    if va_loss < meilleure_loss:
        meilleure_loss = va_loss
        modele_cpu = {k: v.cpu() for k, v in modele.state_dict().items()}
        torch.save(modele_cpu, FICHIER_SORTIE)
        is_b = " ⭐ (Modèle sauvegardé)"

    print(f"Époque {ep:2d}/{EPOQUES} [{time.time()-t_ep:4.1f}s] | Loss Train: {tr_loss:.4f} | Loss Val: {va_loss:.4f}{is_b}", flush=True)

print(f"\n✅ Modèle doux sauvegardé : {FICHIER_SORTIE} en {(time.time()-t_train):.1f}s !")

# =========================================================================
# DUEL FLASH IMMÉDIAT (500 DONNES EN MIROIR = 1 000 MANCHES EN IA PURE)
# =========================================================================
print("\n" + "=" * 80)
print("DUEL FLASH DE QUALIFICATION (1 000 MANCHES) : V2 CHAMPION vs V3-SOFT")
print("=" * 80)

regles = REGLES_STANDARD

def jouer_manche_pure(mains_depart, contrat, donneur, bots):
    atout = contrat["atout"]
    mains = [list(m) for m in mains_depart]
    p_eq, pl_eq, hist = [0, 0], [0, 0], []
    prem = (donneur + 1) % 4
    for num_pli in range(1, 9):
        pli = []
        for k in range(4):
            j = (prem + k) % 4
            jbs = cartes_jouables(mains[j], pli, atout, j, regles)
            bots[j].historique = list(hist)
            bots[j].encheres = []
            c = bots[j].jouer_carte(mains[j], jbs, pli, contrat, j, regles)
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
    return p_eq, pl_eq

gains = []
t_duel = time.time()
for num in range(1, 501):
    graine = 888_000 + num * 10 + 7
    random.seed(graine)
    mains = distribuer()
    donneur = num % 4

    bot_v2 = JoueurIA_V2(fichier="ia_carte_v2_champion.pt")
    bot_v3 = JoueurIA_V3(fichier=FICHIER_SORTIE)

    # Aller
    c1 = phase_annonces(mains, donneur, [bot_v3, bot_v2, bot_v3, bot_v2], regles, afficher=False)
    if not c1: continue
    bel1 = equipe_belote(mains, c1["atout"])
    p1, pl1 = jouer_manche_pure(mains, c1, donneur, [bot_v3, bot_v2, bot_v3, bot_v2])
    sc1, _ = decompte(c1, p1, pl1, bel1, regles)

    # Retour
    c2 = phase_annonces(mains, donneur, [bot_v2, bot_v3, bot_v2, bot_v3], regles, afficher=False)
    if not c2: continue
    bel2 = equipe_belote(mains, c2["atout"])
    p2, pl2 = jouer_manche_pure(mains, c2, donneur, [bot_v2, bot_v3, bot_v2, bot_v3])
    sc2, _ = decompte(c2, p2, pl2, bel2, regles)

    gain = (sc1[0] - sc1[1]) - (sc2[0] - sc2[1])
    gains.append(gain)

arr = np.array(gains, dtype=float)
marge = 1.96 * arr.std(ddof=1) / np.sqrt(len(arr))
moyenne = arr.mean()

print(f"\nVERDICT DUEL FLASH ({time.time()-t_duel:.1f}s) :")
print(f"Écart moyen V3-Soft vs V2 Champion : {moyenne:+5.2f} ± {marge:4.2f} pts / donne")
print(f"Victoires V3-Soft : {sum(1 for g in arr if g > 0)} | Nuls : {sum(1 for g in arr if g == 0)} | Victoires V2 : {sum(1 for g in arr if g < 0)}")
print("-" * 80)

if moyenne > 0 and (moyenne - marge) > 0:
    print("🏆 RÉSULTAT PROUVÉ : Le Réseau V3-Soft surclasse officiellement V2 !")
else:
    print("🤝 RÉSULTAT : Examen du score comparé.")
print("=" * 80)
