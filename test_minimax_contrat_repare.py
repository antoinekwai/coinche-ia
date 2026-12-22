"""Test de validation : intégrité mathématique de minimax_contrat."""
from solveur_exact import SolveurExact
from regles import REGLES_STANDARD

solveur = SolveurExact(atout="♠", regles=REGLES_STANDARD)

# Situation simulée au Pli 8 (1 seule carte par joueur)
# Contrat : 80 ♠ par Sud (camp_att = 0). Points déjà faits = 75.
# Sud joue As de Pique (maître, fait 11 pts + 10 de der = +21 pts -> total = 96 >= 80 -> RÉUSSI !)
mains = [
    [("A", "♠")],  # Sud (J0)
    [("7", "♠")],  # Ouest (J1)
    [("8", "♠")],  # Nord (J2)
    [("10", "♠")]  # Est (J3)
]

score_reussi = solveur.minimax_contrat(
    mains, [], premier=0, alpha=-99999, beta=99999,
    val_contrat=80, camp_att=0, pts_cumules_att=75, belote_att=False
)

print(f"Score renvoyé si contrat réussi (75 + 21 = 96 >= 80) : {score_reussi}")
assert score_reussi >= 1000, f"Erreur : attendu >= 1000, obtenu {score_reussi}"

# Situation où Sud n'avait que 40 points (40 + 21 = 61 < 80 -> CHUTÉ !)
score_chute = solveur.minimax_contrat(
    mains, [], premier=0, alpha=-99999, beta=99999,
    val_contrat=80, camp_att=0, pts_cumules_att=40, belote_att=False
)

print(f"Score renvoyé si contrat chuté (40 + 21 = 61 < 80) : {score_chute}")
assert score_chute <= -500, f"Erreur : attendu <= -500, obtenu {score_chute}"
assert (score_reussi - score_chute) == 2000, f"Erreur d'écart : attendu 2000, obtenu {score_reussi - score_chute}"

print("\n✅ TEST D'INTÉGRITÉ MINIMAX 100% VALIDE !")
