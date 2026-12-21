"""Test de validation : le Critique V(s) sait-il évaluer une position en cours de donne ?"""
import torch
import torch.nn as nn
import numpy as np
from ia_encodage_v2 import encoder_situation_v2, TAILLE_SITUATION_V2
from regles import REGLES_STANDARD

# Architecture autonome du Critique
def creer_reseau_critique():
    return nn.Sequential(
        nn.Linear(TAILLE_SITUATION_V2, 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(),
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, 1),
        nn.Tanh()
    )

critique = creer_reseau_critique()
critique.load_state_dict(torch.load("ia_critique_valeur.pt", map_location="cpu"))
critique.eval()

contrat = {"valeur": 80, "atout": "♠", "joueur": 0, "coinche": 0, "capot": False}

# 1. POSITION EN OR : Sud (preneur, J0) a les cartes maîtresses
main_forte = [("V", "♠"), ("9", "♠"), ("A", "♥"), ("10", "♥")]
sit_forte = encoder_situation_v2(main_forte, [], [], contrat, 0, REGLES_STANDARD)

with torch.no_grad():
    val_forte = critique(torch.from_numpy(sit_forte).unsqueeze(0)).item()

# 2. POSITION FAIBLE : Sud n'a que des petites cartes démunies d'atout
main_faible = [("7", "♦"), ("8", "♦"), ("7", "♣"), ("8", "♣")]
sit_faible = encoder_situation_v2(main_faible, [], [], contrat, 0, REGLES_STANDARD)

with torch.no_grad():
    val_faible = critique(torch.from_numpy(sit_faible).unsqueeze(0)).item()

print("=" * 60)
print("TEST DE PERCEPTION DU RÉSEAU CRITIQUE V(s)")
print("=" * 60)
print(f"Évaluation Position Forte  : {val_forte:+6.3f} (Attendu : très positif proche de +1.0)")
print(f"Évaluation Position Faible : {val_faible:+6.3f} (Attendu : très négatif proche de -1.0)")
print("=" * 60)

if val_forte > 0.4 and val_faible < -0.4:
    print("✅ LE CRITIQUE DISTINGUE PARFAITEMENT LE BIEN DU MAL !")
