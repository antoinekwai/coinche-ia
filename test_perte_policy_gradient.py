"""
Test unitaire de la fonction de perte Policy Gradient avec Avantage :
Vérifie qu'un avantage positif fait monter la carte, et qu'un avantage négatif l'écrase.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

print("=" * 70)
print("TEST UNITAIRE : FONCTION DE PERTE POLICY GRADIENT (A2C / DOUZERO)")
print("=" * 70)

# Supposons 3 cartes légales [C0, C1, C2]
# Scores logits initiaux sortis par le réseau : [1.0, 1.0, 1.0] (parité parfaite 33.3% chacune)
logits = nn.Parameter(torch.tensor([1.0, 1.0, 1.0], requires_grad=True))
opt = torch.optim.SGD([logits], lr=0.5)

# CAS A : Le joueur a joué C0 et ce coup était GÉNIAL (delta = +1.5)
probs_avant = F.softmax(logits, dim=0)
print(f"Probabilités avant entraînement : C0={probs_avant[0]:.3f}, C1={probs_avant[1]:.3f}, C2={probs_avant[2]:.3f}")

delta_positif = 1.5
log_probs = F.log_softmax(logits, dim=0)
loss_positive = -delta_positif * log_probs[0] # Carte 0 jouée

opt.zero_grad()
loss_positive.backward()
opt.step()

probs_apres_positif = F.softmax(logits, dim=0)
print(f"Après coup génial (delta=+1.5)  : C0={probs_apres_positif[0]:.3f} 📈, C1={probs_apres_positif[1]:.3f} 📉, C2={probs_apres_positif[2]:.3f} 📉")
assert probs_apres_positif[0] > probs_avant[0], "Erreur : la probabilité de C0 devait monter !"
assert probs_apres_positif[1] < probs_avant[1], "Erreur : C1 devait baisser !"

# CAS B : Maintenant, testons l'inverse sur un nouveau jeu de logits
# Le joueur a joué C0 et a fait une GROSSE BÊTE (delta = -2.0)
logits_b = nn.Parameter(torch.tensor([1.0, 1.0, 1.0], requires_grad=True))
opt_b = torch.optim.SGD([logits_b], lr=0.5)

delta_negatif = -2.0
log_probs_b = F.log_softmax(logits_b, dim=0)
loss_negative = -delta_negatif * log_probs_b[0] # Carte 0 jouée

opt_b.zero_grad()
loss_negative.backward()
opt_b.step()

probs_apres_negatif = F.softmax(logits_b, dim=0)
print(f"Après gaffe (delta=-2.0)        : C0={probs_apres_negatif[0]:.3f} 📉, C1={probs_apres_negatif[1]:.3f} 📈, C2={probs_apres_negatif[2]:.3f} 📈")
assert probs_apres_negatif[0] < probs_avant[0], "Erreur : la probabilité de C0 devait s'effondrer !"
assert probs_apres_negatif[1] > probs_avant[1], "Erreur : les alternatives devaient remonter !"

print("\n🎉 TOUTES LES PROPRIÉTÉS MATHÉMATIQUES DU POLICY GRADIENT SONT CERTIFIÉES !")
print("=" * 70)
