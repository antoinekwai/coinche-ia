"""
Test ultra-rapide des Soft-Scores Continus avec le champion V6.1 :
Calcule les vraies espérances continues de chaque carte en 0.5s !
"""
import time
from bot_mc_ia_v6 import BotMCIAv6
from regles import REGLES_STANDARD

contrat = {"valeur": 80, "atout": "♠", "joueur": 0, "coinche": 0, "capot": False}
main = [("V", "♠"), ("9", "♠"), ("A", "♥"), ("7", "♥"), ("A", "♦"), ("8", "♦"), ("10", "♣"), ("7", "♣")]
jouables = list(main)

bot = BotMCIAv6(nb_simulations=15)
bot.historique = []
bot.encheres = [(0, (80, "♠"))]

print("=" * 70)
print("ÉVALUATION CONTINUE PAR V6.1 (SOFT-TARGETS) EN TEMPS RÉEL")
print("=" * 70)

t0 = time.time()
# Simulation des scores pour chaque carte légale
from detective_v3 import imaginer_v3
from montecarlo import belote_imaginee, contrat_reussi

mains_ech = [imaginer_v3(main, 0, [], bot.encheres, "♠", REGLES_STANDARD) for _ in range(15)]
scores = {c: 0.0 for c in jouables}
victoires = {c: 0 for c in jouables}

for m in mains_ech:
    bel = belote_imaginee(m, [], "♠")
    for c in jouables:
        pts, pl = bot.simuler_avec_ia_v2(m, [], "♠", contrat, 0, c, REGLES_STANDARD)
        reussi = contrat_reussi(contrat, pts[0], pl[0], bel == 0, REGLES_STANDARD)
        if reussi: victoires[c] += 1
        scores[c] += (1000.0 if reussi else -1000.0) + (pts[0] - pts[1])

duree = time.time() - t0

# Normalisation des scores continus
max_s = max(scores.values())
min_s = min(scores.values())
etendue = max(1.0, max_s - min_s)

print(f"Calcul terminé en {duree:.2f} seconde(s) !\n")
print(f"{'Carte':<8} | {'Taux Victoire':>14} | {'Score Brut':>12} | {'Cible Continue Soft':>20}")
print("-" * 65)

for c in sorted(jouables, key=scores.get, reverse=True):
    # Cible douce continue normalisée entre 0.0 et 1.0 (Soft target)
    cible_douce = round((scores[c] - min_s) / etendue, 3)
    pct_vic = (victoires[c] / 15) * 100.0
    print(f"{c[0]}{c[1]:<8} | {pct_vic:13.1f}% | {scores[c]:12.1f} | {cible_douce:19.3f}")

print("=" * 70)
