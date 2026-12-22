"""
ARBITRAGE DES POLITIQUES OPTIMALES DE MATCH PLAY :
Utilise les matrices de Bellman pour répondre aux grandes questions stratégiques :
1. Barrage à 100 vs ouverture à 80 quand on approche des 1000 pts.
2. Déclenchement optimal du All-in de coinche en grand retard.
"""
import numpy as np

OBJECTIF = 1000
PAS = 20

V_sec = np.load("matrice_match_equity_sec.npy")
V_ffb = np.load("matrice_match_equity_ffb.npy")
N = V_sec.shape[0]

def P_win(s1, s2, mode="sec"):
    V = V_sec if mode == "sec" else V_ffb
    i1 = min(N - 1, max(0, int(round(s1 / PAS))))
    i2 = min(N - 1, max(0, int(round(s2 / PAS))))
    return V[i1, i2]

print("=" * 80)
print("ÉTUDE 1 : FAUT-IL OUVRIR À 80 OU BARRER À 100 QUAND ON EST À 920 POINTS ?")
print("(Besoin de 80 points pour clore le match. Main valant 100.)")
print("=" * 80)

# Modélisation des deux choix pour une main de valeur 100 :
# Option A (Ouvrir à 80) :
#   - Réussite très haute (88 %) -> marque +80 (ou +170 en FFB)
#   - Chute rare (12 %) -> perte -80 (ou -240 en FFB)
#   - MAIS risque de surenchère adverse (vol de contrat ou guerre) : 25 % du temps l'adversaire intervient à 90
# Option B (Barrer à 100) :
#   - Réussite solide (82 %) -> marque +100 (ou +190 en FFB)
#   - Chute (18 %) -> perte -100 (ou -260 en FFB)
#   - Barrage efficace : l'adversaire n'intervient que 8 % du temps

scores_avance = [
    (920, 400),  # Large avance (+520)
    (920, 700),  # Avance moyenne (+220)
    (920, 850),  # Avance courte (+70)
    (920, 920),  # Égalité parfaite à la fin
]

for mode_nom, mode_key in [("BARÈME SEC", "sec"), ("BARÈME OFFICIEL FFB", "ffb")]:
    print(f"\n--- {mode_nom} ---")
    print(f"{'Score (NOUS — EUX)':<22} | {'P(Win) si 80':>15} | {'P(Win) si 100 (Barrage)':>25} | {'Choix Optimal':>16}")
    print("-" * 80)

    for s1, s2 in scores_avance:
        # Équité si Choix 80 :
        # En Sec : si gagne -> s1 + 80 = 1000 (Pwin = 1.0). Si chute -> s2 + 80
        # En FFB : si gagne -> s1 + 170 = 1000 (Pwin = 1.0). Si chute -> s2 + 240
        if mode_key == "sec":
            p_80 = 0.88 * 1.0 + 0.12 * P_win(s1, s2 + 80, mode_key)
            p_100 = 0.82 * 1.0 + 0.18 * P_win(s1, s2 + 100, mode_key)
        else:
            p_80 = 0.88 * 1.0 + 0.12 * P_win(s1, s2 + 240, mode_key)
            p_100 = 0.82 * 1.0 + 0.18 * P_win(s1, s2 + 260, mode_key)

        opt = "OUVRIR 80" if p_80 >= p_100 else "BARRER 100"
        diff = abs(p_80 - p_100) * 100.0
        print(f"{f'{s1} — {s2}':<22} | {p_80*100:14.2f}% | {p_100*100:24.2f}% | {opt} (+{diff:.1f}%)")

print("\n" + "=" * 80)
print("ÉTUDE 2 : À QUEL RETARD LA COINCHE DÉSESPÉRÉE DEVIENT-ELLE OBLIGATOIRE ?")
print("(Adversaire ouvre à 80. Main avec force de coinche marginale = Seuil 2.5.)")
print("=" * 80)

# Seuil 2.5 : contre 80, fait chuter le contrat dans seulement 42 % des cas (58 % de réussite adverse)
# - Si on PASSE : l'adversaire réussit dans 75 % des cas normaux
# - Si on COINCHE : si on réussit la chute, énorme gain ; si on rate, pénalité x2

retards = [
    (600, 700),  # Retard léger (-100)
    (500, 800),  # Retard moyen (-300)
    (400, 900),  # Retard critique (-500, adversaire à 900)
    (200, 920),  # Gouffre mortel (adversaire à 80 pts de la victoire)
]

for mode_nom, mode_key in [("BARÈME SEC", "sec"), ("BARÈME OFFICIEL FFB", "ffb")]:
    print(f"\n--- {mode_nom} ---")
    print(f"{'Score (NOUS — EUX)':<22} | {'P(Win) si PASSE':>16} | {'P(Win) si COINCHE':>18} | {'Décision Rationnelle':>22}")
    print("-" * 80)

    for s1, s2 in retards:
        if mode_key == "sec":
            # Si passe : adv marque +80 à 75 %
            p_passe = 0.25 * P_win(s1 + 80, s2, mode_key) + 0.75 * P_win(s1, s2 + 80, mode_key)
            # Si coinche au seuil 2.5 (42 % chute adv, 58 % réussite adv)
            p_coinche = 0.42 * P_win(s1 + 160, s2, mode_key) + 0.58 * P_win(s1, s2 + 160, mode_key)
        else:
            p_passe = 0.25 * P_win(s1 + 240, s2, mode_key) + 0.75 * P_win(s1 + 60, s2 + 170, mode_key)
            p_coinche = 0.42 * P_win(s1 + 500, s2, mode_key) + 0.58 * P_win(s1, s2 + 500, mode_key)

        choix = "COINCHER (All-in)" if p_coinche > p_passe else "PASSER (Sagesse)"
        ecart = (p_coinche - p_passe) * 100.0
        print(f"{f'{s1} — {s2}':<22} | {p_passe*100:15.2f}% | {p_coinche*100:17.2f}% | {choix} ({ecart:+.1f}%)")

print("=" * 80)
