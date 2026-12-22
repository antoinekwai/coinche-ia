"""
SOLVEUR DE BELLMAN — MATCH PLAY COINCHE :
Calcule par programmation dynamique la matrice complète des probabilités
de victoire V(s1, s2) de 0 à 1000 points, pour les DEUX BARÈMES (Sec et FFB).
"""
import json
import numpy as np
import time

OBJECTIF = 1000
PAS = 20  # Grille de 0 à 1000 par pas de 20 points (51 x 51 = 2601 états)
ETATS = list(range(0, OBJECTIF + PAS, PAS))
N = len(ETATS)

# Charger les données empiriques réelles
with open("distributions_physiques.json", "r", encoding="utf-8") as f:
    donnees = json.load(f)

# Séparer les transitions (delta_s1, delta_s2) pour chaque barème
transitions_sec = []
transitions_ffb = []

for d in donnees:
    # Camp 0 est Nous, Camp 1 est Eux
    d_sec = d["delta_points_sec"]
    d_ffb = d["delta_points_ffb"]
    transitions_sec.append(d_sec)
    transitions_ffb.append(d_ffb)

# Symétriser pour neutraliser le camp (une donne jouée par Nous = donne jouée par Eux)
transitions_sec += [(d2, d1) for (d1, d2) in transitions_sec]
transitions_ffb += [(d2, d1) for (d1, d2) in transitions_ffb]

def resoudre_bellman(transitions, nom_bareme):
    print(f"\nRésolution de Bellman pour : {nom_bareme}...")
    t0 = time.time()
    
    # V[i, j] = probabilité de gain de l'équipe 1 au score (ETATS[i], ETATS[j])
    V = np.zeros((N, N), dtype=float)
    
    # Conditions aux limites terminales
    for i, s1 in enumerate(ETATS):
        for j, s2 in enumerate(ETATS):
            if s1 >= OBJECTIF and s1 > s2:
                V[i, j] = 1.0
            elif s2 >= OBJECTIF and s2 > s1:
                V[i, j] = 0.0
            elif s1 == s2 and s1 >= OBJECTIF:
                V[i, j] = 0.5
            else:
                # Initialisation heuristique : ratio des scores
                V[i, j] = 0.5 + (s1 - s2) / (2.0 * OBJECTIF)

    # Itération de valeur (Value Iteration) jusqu'à convergence
    for iteration in range(1, 40):
        V_new = np.copy(V)
        max_diff = 0.0

        for i, s1 in enumerate(ETATS):
            for j, s2 in enumerate(ETATS):
                # Si l'un des deux a déjà gagné, l'état est figé
                if s1 >= OBJECTIF or s2 >= OBJECTIF:
                    continue

                # Calcul de l'espérance sur les transitions réelles
                probas_futures = []
                for ds1, ds2 in transitions:
                    next_s1 = min(OBJECTIF, s1 + ds1)
                    next_s2 = min(OBJECTIF, s2 + ds2)
                    
                    # Trouver les indices dans la grille (arrondi au plus proche pas)
                    idx1 = min(N - 1, int(round(next_s1 / PAS)))
                    idx2 = min(N - 1, int(round(next_s2 / PAS)))
                    probas_futures.append(V[idx1, idx2])

                val = np.mean(probas_futures)
                diff = abs(val - V[i, j])
                if diff > max_diff:
                    max_diff = diff
                V_new[i, j] = val

        V = V_new
        if max_diff < 1e-4:
            print(f"  Converge en {iteration} itérations ({time.time()-t0:.2f}s) ! Max diff: {max_diff:.6f}")
            break
            
    return V

V_sec = resoudre_bellman(transitions_sec, "Barème STANDARD (Contrat sec)")
V_ffb = resoudre_bellman(transitions_ffb, "Barème OFFICIEL FFB (Points faits + Contrat)")

# Sauvegarde des matrices
np.save("matrice_match_equity_sec.npy", V_sec)
np.save("matrice_match_equity_ffb.npy", V_ffb)
print("\n✅ Matrices de Match Equity sauvegardées (.npy) !")

# Tableau comparatif des probabilités de victoire
print("\n" + "=" * 80)
print("PROBABILITÉ MATHÉMATIQUE DE GAGNER LE MATCH SELON LE SCORE ET LE BARÈME :")
print("=" * 80)
print(f"{'Score (NOUS — EUX)':<25} | {'P(Victoire) SEC':>18} | {'P(Victoire) FFB':>18} | {'Écart FFB - SEC':>15}")
print("-" * 80)

scores_test = [
    (500, 500),  # Égalité parfaite
    (600, 400),  # Avance +200
    (800, 500),  # Avance +300
    (900, 700),  # Fin de manche en tête
    (940, 900),  # Fin de manche tendue
    (400, 600),  # Retard -200
    (300, 800),  # Retard -500 (Grave)
    (200, 900),  # Au bord du gouffre
    (960, 400),  # Ligne d'arrivée
]

for s1, s2 in scores_test:
    i1 = int(round(s1 / PAS))
    i2 = int(round(s2 / PAS))
    p_sec = V_sec[i1, i2] * 100.0
    p_ffb = V_ffb[i1, i2] * 100.0
    diff = p_ffb - p_sec
    print(f"{f'{s1} — {s2}':<25} | {p_sec:17.1f}% | {p_ffb:17.1f}% | {diff:+14.1f}%")

print("=" * 80)
