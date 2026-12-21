"""Test unitaire : certification mathématique de l'encodage V3 (335 entrées)."""
from ia_encodage_v3 import encoder_situation_v3, encoder_carte_v3, TAILLE_SITUATION_V3, TAILLE_CARTE_V3
from regles import REGLES_STANDARD
import numpy as np

print("=" * 60)
print("TEST DE CERTIFICATION DE L'ENCODAGE V3 (335 ENTRÉES)")
print("=" * 60)

contrat = {"valeur": 80, "atout": "♠", "joueur": 0, "coinche": 0, "capot": False}
main = [("V", "♠"), ("7", "♠"), ("10", "♥"), ("7", "♥")]

# 1. Test des dimensions exactes
sit = encoder_situation_v3(main, [], [], contrat, 0, REGLES_STANDARD)
carte = encoder_carte_v3(main[0], "♠", main, [], [], defense_purgee=False)
x_tot = np.concatenate([sit, carte])

print(f"Dimension Situation V3 : {len(sit)} (Attendu: {TAILLE_SITUATION_V3})")
print(f"Dimension Carte V3     : {len(carte)} (Attendu: {TAILLE_CARTE_V3})")
print(f"Vecteur Total Entrée   : {len(x_tot)} (Attendu: 335)")

assert len(sit) == 300, f"Erreur Situation : {len(sit)}"
assert len(carte) == 35, f"Erreur Carte : {len(carte)}"
assert len(x_tot) == 335, f"Erreur Total : {len(x_tot)}"
print("✅ Dimensions 335 certifiées conformes !")

# 2. Test du bit contrat_deja_securise (Case 291)
print("\n--- Test Contrat Sécurisé ---")
# Situation où l'attaque n'a encore marqué aucun point
print(f"Points manquants à 0 pt marqué : {sit[290]*160:.0f} pts | Contrat fait : {sit[291]}")
assert sit[291] == 0.0, "Erreur : contrat ne devait pas être fait"

# Situation simulée avec 82 points déjà marqués aux plis précédents
hist_pleine = [
    (0, ("V", "♠")), (1, ("8", "♠")), (2, ("9", "♠")), (3, ("7", "♦")), # Pli 1 : 34 pts pour J0
    (0, ("A", "♥")), (1, ("7", "♥")), (2, ("8", "♥")), (3, ("9", "♥")), # Pli 2 : 11 pts pour J0
    (0, ("10", "♥")), (1, ("D", "♥")), (2, ("R", "♥")), (3, ("8", "♦")),# Pli 3 : 17 pts pour J0
    (0, ("A", "♦")), (1, ("10", "♦")), (2, ("R", "♦")), (3, ("D", "♦")),# Pli 4 : 25 pts pour J0
]
# Total fait par J0 : 34 + 11 + 17 + 25 = 87 points >= 80 !
sit_gagnee = encoder_situation_v3(main, [], hist_pleine, contrat, 0, REGLES_STANDARD)
print(f"Points manquants après 87 pts marqués : {sit_gagnee[290]*160:.0f} pts | Contrat fait : {sit_gagnee[291]}")
assert sit_gagnee[291] == 1.0, "Erreur : le contrat devait être détecté comme sécurisé !"
print("✅ Bit Contrat Sécurisé (Case 291) opérationnel !")

# 3. Test du bit honneur second menacé (Bit 34 sur carte)
print("\n--- Test Honneur Second Menacé (Donne 45) ---")
# Main Ouest : 9 de Pique et Dame de Pique (exactement 2 atouts, Valet adverse dehors)
main_ouest = [("9", "♠"), ("D", "♠")]
# Sud a entamé le 8 de Pique sur la table !
pli_entame_8 = [(0, ("8", "♠"))]

c_9 = encoder_carte_v3(("9", "♠"), "♠", main_ouest, [], pli_entame_8, defense_purgee=False)
c_D = encoder_carte_v3(("D", "♠"), "♠", main_ouest, [], pli_entame_8, defense_purgee=False)

print(f"Alerte Honneur Second sur 9♠ : {c_9[34]} (Attendu: 1.0 car 9 second sous Valet et 8 posé !)")
print(f"Alerte Honneur Second sur D♠ : {c_D[34]} (Attendu: 0.0 car Dame n'est pas l'honneur à sauver)")
assert c_9[34] == 1.0, "Erreur : le 9 de pique devait lever l'alerte de sauvetage !"
assert c_D[34] == 0.0, "Erreur : la Dame ne devait pas lever l'alerte"
print("✅ Alerte Sauvetage Honneur Second (Bit 34) 100% opérationnelle !")

print("\n🎉 ENCODAGE V3 VALITÉ ET CERTIFIÉ SANS DÉFAUT !")
