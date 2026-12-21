"""
radiographie_cerveau_v2.py
AUTOPSIE DU CERVEAU DU CHAMPION V2 (ia_carte_v2_champion.pt) :
Mesure l'importance réelle de chaque descripteur par Permutation Feature Importance.
Détermine quels neurones ont le plus d'influence sur le choix des cartes !
"""
import time
import numpy as np
import torch
from ia_modele_v2 import charger_v2, FICHIER_V2_DEFAUT

print("=" * 80)
print("RADIOGRAPHIE DU RÉSEAU V2 : QUELS DESCRIPTEURS DIRIGENT LE JEU ?")
print("=" * 80)

# 1. Charger un échantillon de 20 000 exemples réels
fichier_dataset = "donnees_v6_distillation.npz"
data = np.load(fichier_dataset)
X_total = data["X"]

# Prendre 25 000 décisions pour une mesure ultra-précise
N_SAMPLE = min(25000, len(X_total))
np.random.seed(42)
idx_sample = np.random.choice(len(X_total), N_SAMPLE, replace=False)
X_base = X_total[idx_sample, :324] # Exactement les 324 entrées de V2

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
reseau = charger_v2(FICHIER_V2_DEFAUT).to(device)
reseau.eval()

t0 = time.time()
with torch.no_grad():
    preds_base = reseau(torch.from_numpy(X_base).to(device)).squeeze(1).cpu().numpy()

# 2. Définition des groupes de descripteurs clés de V2
GROUPES_DESCRIPTEURS = {
    "Carte : Maître Absolu (ne craint pas la coupe)": [323],
    "Carte : Maître de Couleur": [322],
    "Carte : Identité (One-hot 32 cartes)": list(range(290, 322)),
    "Situation : Défense purgée d'atouts (bit 282)": [282],
    "Situation : Nombre d'atouts inconnus dehors (case 281)": [281],
    "Situation : Pli garanti à notre camp (case 288)": [288],
    "Situation : Pli actuellement à nous (case 287)": [287],
    "Situation : Points en jeu sur le pli (case 289)": [289],
    "Situation : Couleur demandée au pli (cases 283-286)": list(range(283, 287)),
    "Situation : Coupes avérées / Manques adverses (cases 224-235)": list(range(224, 236)),
    "Situation : Main restante du joueur (cases 0-31)": list(range(0, 32)),
    "Situation : Cartes déjà tombées dans l'historique (cases 32-127)": list(range(32, 128)),
    "Situation : Cartes sur le tapis du pli (cases 128-223)": list(range(128, 224)),
    "Situation : Rôle (Preneur / Partenaire / Défense) (case 236)": [236],
    "Situation : Valeur du contrat (case 237)": [237],
    "Situation : Points déjà marqués par notre camp (case 240)": [240],
    "Situation : Enchères passées (cases 249-280)": list(range(249, 281)),
}

print(f"Calcul de sensibilité sur {N_SAMPLE:,} situations réelles...")
impacts = []

for nom_groupe, indices in GROUPES_DESCRIPTEURS.items():
    X_perm = np.copy(X_base)
    # Permutation aléatoire des colonnes cibles pour détruire leur signal
    for col in indices:
        X_perm[:, col] = np.random.permutation(X_perm[:, col])

    with torch.no_grad():
        preds_perm = reseau(torch.from_numpy(X_perm).to(device)).squeeze(1).cpu().numpy()

    # Mesure de l'impact : Écart quadratique moyen induit par la perte de ce descripteur
    impact_rmse = np.sqrt(np.mean((preds_base - preds_perm) ** 2))
    impacts.append((nom_groupe, impact_rmse))

# Trier par ordre d'importance décroissante
impacts.sort(key=lambda x: x[1], reverse=True)
impact_max = impacts[0][1]

print("\n" + "=" * 80)
print("CLASSEMENT OFFICIEL DE L'INFLUENCE DES DESCRIPTEURS SUR LE CHAMPION V2 :")
print("=" * 80)
print(f"{'Rang':<4} | {'Descripteur / Famille':<56} | {'Impact (RMSE)':>12} | {'Poids Relatif'}")

print("-" * 80)

for rang, (nom, imp) in enumerate(impacts, 1):
    pct = (imp / impact_max) * 100.0
    barre = "█" * int(pct / 4)
    print(f"#{rang:2d} | {nom:<56} | {imp:12.4f} | {barre} ({pct:4.1f}%)")

print("=" * 80)
print(f"Analyse terminée en {time.time()-t0:.2f} secondes !")
