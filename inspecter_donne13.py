"""
Inspecte la décision de J2 au Pli 1 de la Donne 13 :
Compare les notes de V2 (324) et V3 (341) sur chaque carte candidate.
"""
import random
import torch
import numpy as np
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables
from partie import phase_annonces
from ia_modele_v2 import JoueurIA_V2, charger_v2
from ia_modele_v3 import JoueurIA_V3, charger_v3
from ia_encodage_v2 import encoder_situation_v2, encoder_carte_v2
from ia_encodage_v3 import encoder_situation_v3, encoder_carte_v3

GRAINE_BASE = 123_000
regles = REGLES_STANDARD

# Reconstituer la Donne 13 exacte
num = 13
graine = GRAINE_BASE + num * 10 + 7
random.seed(graine)
mains = distribuer()
donneur = num % 4

bot_v2 = JoueurIA_V2(fichier="ia_carte_v2_champion.pt")
contrat = phase_annonces(mains, donneur, [bot_v2]*4, regles, afficher=False)
ench = list(bot_v2.encheres)

atout = contrat["atout"]
joueur = (donneur + 1) % 4 # J2 a l'entame
main_j2 = mains[joueur]
jouables = cartes_jouables(main_j2, [], atout, joueur, regles)

print("=" * 70)
print(f"DONNE 13 : Contrat {contrat['valeur']} {atout} par J{contrat['joueur']}")
print(f"Joueur à l'entame : J{joueur} (Preneur = {contrat['joueur'] == joueur})")
print("Main de J2 : " + " ".join(f"{r}{c}" for r, c in main_j2))
print("=" * 70)

# 1. Évaluation par V2
s_v2 = encoder_situation_v2(main_j2, [], [], contrat, joueur, regles, ench)
vecs_v2 = np.stack([encoder_carte_v2(c, atout, main_j2, [], [], False) for c in jouables])
x_v2 = np.concatenate([np.repeat(s_v2[None, :], len(jouables), axis=0), vecs_v2], axis=1)

with torch.no_grad():
    notes_v2 = charger_v2("ia_carte_v2_champion.pt")(torch.from_numpy(x_v2)).squeeze(1).numpy()

# 2. Évaluation par V3
s_v3 = encoder_situation_v3(main_j2, [], [], contrat, joueur, regles, ench)
vecs_v3 = np.stack([encoder_carte_v3(c, atout, main_j2, [], [], False) for c in jouables])
x_v3 = np.concatenate([np.repeat(s_v3[None, :], len(jouables), axis=0), vecs_v3], axis=1)

with torch.no_grad():
    notes_v3 = charger_v3("ia_carte_v3_soft_champion.pt")(torch.from_numpy(x_v3)).squeeze(1).numpy()

print(f"{'Carte':<8} | {'Note V2 (324)':>15} | {'Note V3 (341)':>15}")
print("-" * 45)
for i, c in enumerate(jouables):
    c_str = f"{c[0]}{c[1]}"
    is_top_v2 = " 🌟" if notes_v2[i] == max(notes_v2) else ""
    is_top_v3 = " 🌟" if notes_v3[i] == max(notes_v3) else ""
    print(f"{c_str:<8} | {notes_v2[i]:+13.4f}{is_top_v2:<2} | {notes_v3[i]:+13.4f}{is_top_v3:<2}")

print("=" * 70)
print("\nInspectons les 17 nouveaux descripteurs de V3 (cases 290 à 306) :")
print(f"Case 290 (pts manquants normalisés) : {s_v3[290]:.4f}")
print(f"Cases 291-294 (Matrice Atout ♠)      : {[round(float(p), 2) for p in s_v3[291:295]]}")
print(f"Cases 295-298 (Matrice Coul 1)       : {[round(float(p), 2) for p in s_v3[295:299]]}")
print(f"Cases 299-302 (Matrice Coul 2)       : {[round(float(p), 2) for p in s_v3[299:303]]}")
print(f"Cases 303-306 (Matrice Coul 3)       : {[round(float(p), 2) for p in s_v3[303:307]]}")
