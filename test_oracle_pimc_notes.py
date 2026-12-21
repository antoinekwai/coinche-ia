"""
test_oracle_pimc_notes.py
Évaluation des cartes candidates par l'Oracle Minimax Moyenné (PIMC Oracle) :
Pour chaque carte jouable, calcule l'espérance exacte en points et en taux de succès
sur N mondes simulés à cartes ouvertes.
"""
import time
import random
import numpy as np
from regles import REGLES_STANDARD
from moteur import cartes_jouables, points, gagnant_pli
from solveur_exact import SolveurExact
from detective_v3 import imaginer_v3
from montecarlo import belote_imaginee

N_MONDES = 10  # 10 mondes pour un premier aperçu rapide (~10-15s)
regles = REGLES_STANDARD
atout = "♠"
contrat = {"valeur": 80, "atout": atout, "joueur": 0, "coinche": 0, "capot": False}

# Main de Sud (preneur) à l'entame du Pli 1 :
# V♠ (atout maître), 8♠ (petit atout), A♥ (As franc), 7♥ (petite), A♦ (As franc), 8♦, 10♣, 7♣
main_sud = [
    ("V", "♠"), ("8", "♠"),
    ("A", "♥"), ("7", "♥"),
    ("A", "♦"), ("8", "♦"),
    ("10", "♣"), ("7", "♣")
]

# Séquence : Sud ouvre à 80♠, tout le monde passe
encheres = [(0, (80, "♠")), (1, "passe"), (2, "passe"), (3, "passe")]
jouables = list(main_sud)

print("=" * 80)
print("TEST DE L'ORACLE PIMC : NOTES CONTINUES DES CARTES CANDIDATES À L'ENTAME")
print("Contrat : 80 ♠ par Sud | Main : " + " ".join(f"{r}{c}" for r, c in main_sud))
print(f"Échantillonnage : {N_MONDES} mondes cohérents résolus par l'Oracle Minimax")
print("=" * 80)

# 1. Tirage de N mondes cohérents avec le Détective v3
print(f"Génération de {N_MONDES} mondes plausibles avec le Détective v3...")
t0 = time.time()
random.seed(42)
mondes = [
    imaginer_v3(main_sud, 0, [], encheres, atout, regles)
    for _ in range(N_MONDES)
]
print(f"Mondes prêts en {time.time()-t0:.2f}s !\n")

# 2. Évaluation de chaque carte candidate par l'Oracle
solveur = SolveurExact(atout, regles)
resultats = {}

t_eval = time.time()
for idx_c, c in enumerate(jouables, 1):
    pts_par_monde = []
    reussites = 0

    for m_sim in mondes:
        m_copie = [list(mm) for mm in m_sim]
        m_copie[0].remove(c)
        pli = [(0, c)]

        # Résolution exacte à cartes ouvertes depuis le coup présent
        solveur.transposition.clear()
        
        # Si la méthode minimax_contrat existe, l'utiliser, sinon minimax standard
        if hasattr(solveur, "minimax_contrat"):
            score_net_02 = solveur.minimax_contrat(
                m_copie, pli, premier=0, alpha=-99999, beta=99999,
                val_contrat=80, camp_att=0, pts_cumules_att=0, belote_att=False
            )
            # Retrouver les points nets de 0/2
            pts_net = score_net_02 - (1000 if score_net_02 >= 0 else -1000)
            reussi = (score_net_02 >= 0)
        else:
            score_net_02 = solveur.minimax(m_copie, pli, premier=0, alpha=-999, beta=999)
            # pts(0/2) + pts(1/3) = 162 => pts(0/2) = (162 + score_net) // 2
            pts_02 = (162 + score_net_02) // 2
            pts_net = pts_02
            reussi = (pts_02 >= 80)

        # Calcul des points faits par Sud/Nord
        pts_sud_nord = (162 + pts_net) // 2 if not hasattr(solveur, "minimax_contrat") else (162 + pts_net) // 2
        pts_par_monde.append(pts_sud_nord)
        if reussi:
            reussites += 1

    moy_pts = float(np.mean(pts_par_monde))
    pct_succes = (reussites / N_MONDES) * 100.0

    # Score continu combiné : succès du contrat + points de surlevées
    score_continu = round(pct_succes * 1.5 + moy_pts * 0.5, 1)
    resultats[c] = (moy_pts, pct_succes, score_continu)
    print(f"  [{idx_c}/{len(jouables)}] Carte {c[0]}{c[1]:<2} -> Succès: {pct_succes:5.1f}% | Pts moyens: {moy_pts:5.1f} | Score PIMC: {score_continu:5.1f}")

print("\n" + "=" * 80)
print("CLASSEMENT FINAL DES CARTES PAR L'ORACLE PIMC (Le Vrai Savoir Continu) :")
print("=" * 80)
print(f"{'Rang':<5} | {'Carte':<8} | {'Taux Succès':>12} | {'Pts Moyens':>12} | {'Score Continu PIMC':>20} | {'Verdict'}")
print("-" * 80)

classement = sorted(resultats.items(), key=lambda x: x[1][2], reverse=True)
top_score = classement[0][1][2]

for r, (c, (pts_m, suc_m, sc)) in enumerate(classement, 1):
    diff = sc - top_score
    verdict = "🌟 OPTIMAL" if r == 1 else (f"{diff:+5.1f} pts" if diff < 0 else "Équivalent")
    print(f"#{r:<4} | {c[0]}{c[1]:<8} | {suc_m:11.1f}% | {pts_m:11.1f} | {sc:19.1f} | {verdict}")

print("=" * 80)
print(f"Évaluation terminée en {time.time()-t_eval:.1f} secondes !")
