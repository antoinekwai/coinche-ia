"""
CARTOGRAPHIE FINE DU PASSAGER CLANDESTIN EN FFB (Objectif 1 500 pts) :
Détermine par pur calcul d'équité Bellman les seuils exacts :
1. Distance au but (combien de points manquent).
2. Matelas d'avance requis.
3. Comportement optimal : Disputer / Refuser le combat / Passe absolu.
"""
import numpy as np

# Re-calibrage de la matrice d'équité pour 1 500 points
# La dynamique relative (ratios S1/Obj et S2/Obj) est invariante d'échelle
V_ffb = np.load("matrice_match_equity_ffb.npy")
N = V_ffb.shape[0]

def P_win_ffb(s1, s2, obj=1500):
    if s1 >= obj and s1 > s2: return 1.0
    if s2 >= obj and s2 > s1: return 0.0
    # Normalisation 0-1000 vers 0-1500
    x = min(N - 1.0, max(0.0, (s1 / obj) * 1000.0 / 20.0))
    y = min(N - 1.0, max(0.0, (s2 / obj) * 1000.0 / 20.0))
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    x1, y1 = min(N - 1, x0 + 1), min(N - 1, y0 + 1)
    dx, dy = x - x0, y - y0
    val = (V_ffb[x0, y0] * (1 - dx) * (1 - dy) +
           V_ffb[x1, y0] * dx * (1 - dy) +
           V_ffb[x0, y1] * (1 - dx) * dy +
           V_ffb[x1, y1] * dx * dy)
    return float(np.clip(val, 0.0, 1.0))

print("=" * 80)
print("CARTOGRAPHIE FINE : LES SEUILS EXACTS DU PASSAGER CLANDESTIN (FFB 1 500)")
print("=" * 80)

# 1. ÉTUDE : À partir de quel matelas d'avance le PASSE d'entrée bat une ouverture à 80 ?
# Main testée : 80 classique avec 82 % de succès (18 % de chute)
# - Si ouvre 80 : 82 % gagne (+180 pts), 18 % chute (-240 pts pour nous, +240 pour eux)
# - Si passe : adv prend à 80, gagne à 75 % (nous +60, eux +180) ou chute à 25 % (nous +240)

distances_au_but = [40, 60, 80, 100, 150]  # Points manquant pour atteindre 1 500

print("\n--- SEUIL DU PASSE ABSOLU (Ouvrir 80 vs Passer d'entrée) ---")
print(f"{'Pts manquants':<15} | {'Score NOUS':<12} | {'Avance requise pour PASSER':<30} | {'Score EUX max':<15}")
print("-" * 80)

for d in distances_au_but:
    s_nous = 1500 - d
    avance_trouvee = None
    
    # Tester des scores adverses de plus en plus bas (avance de plus en plus grande)
    for s_eux in range(s_nous - 10, 0, -20):
        # Équité si OUVRE 80
        p_ouvre = 0.82 * P_win_ffb(s_nous + 180, s_eux) + 0.18 * P_win_ffb(s_nous, s_eux + 240)
        # Équité si PASSE
        p_passe = 0.75 * P_win_ffb(s_nous + 60, s_eux + 180) + 0.25 * P_win_ffb(s_nous + 240, s_eux)

        if p_passe >= p_ouvre:
            avance_trouvee = s_nous - s_eux
            score_eux_max = s_eux
            break

    if avance_trouvee:
        print(f"Manque {d:3d} pts    | {s_nous:<12} | Avance >= +{avance_trouvee:3d} pts               | Eux <= {score_eux_max}")
    else:
        print(f"Manque {d:3d} pts    | {s_nous:<12} | Jamais (toujours ouvrir)       | -")

# 2. ÉTUDE : À partir de quel matelas refuse-t-on tout combat (surenchère à 100 sur 90 adv) ?
print("\n--- SEUIL DE REFUS DU COMBAT (Surenchérir à 100 vs Laisser jouer à 90) ---")
print(f"{'Score NOUS':<12} | {'Score EUX':<12} | {'Équité si COMBAT (100)':<24} | {'Équité si DÉFENSE (90)':<24} | {'Choix'}")
print("-" * 80)

situations_combat = [
    (1100, 1000),  # Écart +100
    (1200, 1000),  # Écart +200
    (1300, 1000),  # Écart +300
    (1350, 1000),  # Écart +350
    (1400, 1000),  # Écart +400
]

for s1, s2 in situations_combat:
    # Surenchère 100 : 80 % succès (nous +200, eux +60), 20 % chute (nous 0, eux +260)
    p_combat = 0.80 * P_win_ffb(s1 + 200, s2 + 60) + 0.20 * P_win_ffb(s1, s2 + 260)
    # Défense sur 90 : adv fait 90 à 75 % (eux +190, nous +60), chute à 25 % (nous +250)
    p_defense = 0.75 * P_win_ffb(s1 + 60, s2 + 190) + 0.25 * P_win_ffb(s1 + 250, s2)

    diff = (p_defense - p_combat) * 100.0
    choix = "REFUSER COMBAT (Défense)" if p_defense > p_combat else "DISPUTER (Surenchérir)"
    print(f"{s1:<12} | {s2:<12} | {p_combat*100:20.2f} % | {p_defense*100:20.2f} % | {choix} ({diff:+.1f}%)")

print("=" * 80)
