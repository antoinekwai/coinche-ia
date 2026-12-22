"""Autopsie : Pourquoi Nord a-t-il joué 8♥ au Pli 2 au lieu de jouer atout (R♦) ?"""
import numpy as np
import torch
from ia_modele_v2 import JoueurIA_V2, charger_v2, FICHIER_V2_DEFAUT
from ia_encodage_v2 import encoder_situation_v2, encoder_carte_v2
from regles import REGLES_STANDARD

# Contrat : 120 ♦ par Sud (joueur 0)
contrat = {"valeur": 120, "atout": "♦", "joueur": 0, "coinche": 0, "capot": False}
regles = REGLES_STANDARD
encheres = [(1, "passe"), (2, (80, "♥")), (0, (100, "♦")), (1, (110, "♥")), (2, (120, "♦")), (3, "passe"), (0, "passe"), (1, "passe")]

# Pli 1 joué : Nord entame A♥, Est met 10♥, Sud met 7♥, Ouest met 9♥ -> Nord gagne (+21 pts)
historique = [
    (2, ("A", "♥")), (3, ("10", "♥")), (0, ("7", "♥")), (1, ("9", "♥"))
]
pli_en_cours = []  # Pli 2 vide, c'est à Nord d'entamer !

# Main de Nord (joueur 2) au Pli 2 :
main_nord = [("R", "♠"), ("7", "♠"), ("D", "♥"), ("8", "♥"), ("V", "♣"), ("R", "♦"), ("D", "♦")]
jouables = list(main_nord)

print("=" * 65)
print("AUTOPSIE : NOTES DU RÉSEAU V2 POUR NORD AU PLI 2")
print("=" * 65)

reseau = charger_v2(FICHIER_V2_DEFAUT)
s = encoder_situation_v2(main_nord, pli_en_cours, historique, contrat, 2, regles, encheres)
def_purgee = bool(s[282] == 1.0)

vec_cartes = np.stack([
    encoder_carte_v2(c, "♦", main_nord, historique, pli_en_cours, def_purgee)
    for c in jouables
])
s_rep = np.repeat(s[None, :], len(jouables), axis=0)
x = np.concatenate([s_rep, vec_cartes], axis=1)

with torch.no_grad():
    notes = reseau(torch.from_numpy(x)).squeeze(1).numpy()

classement = sorted(zip(jouables, notes), key=lambda x: x[1], reverse=True)

for (r, c), note in classement:
    print(f"  • Carte {r}{c:<2} : Note réseau = {note:+8.4f}")

top_c = classement[0][0]
print(f"\n==> CARTE CHOISIE PAR LE RÉSEAU : {top_c[0]}{top_c[1]}")
