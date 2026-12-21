"""
BENCHMARK HAUTE PRÉCISION FFB :
Test 2 : Réponse du partenaire avec 0 atout (3 000 donnes en miroir = 6 000 manches).
Option A : Standard v2 (remonte de +10 si >= 2 As).
Option B : Prudence FFB (Passe strict si 0 atout).
"""
import random
import time
import numpy as np
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from ia_modele_v2 import JoueurIA_V2
from systeme import nb_atouts

NB_DONNES = 3000
GRAINE_BASE = 600_000
regles_ffb = dict(REGLES_STANDARD, mode_score="ffb")

class BotFFB_ReponseStd(JoueurIA_V2):
    nom = "Reponse_Std"

class BotFFB_PasseZeroAtout(JoueurIA_V2):
    nom = "Passe_ZeroAtout"
    def reponse(self, main, ouverture, a):
        if nb_atouts(main, a) == 0:
            return 0
        return super().reponse(main, ouverture, a)

def jouer_manche_rapide(mains_depart, contrat, donneur, bots, regles):
    atout = contrat["atout"]
    mains = [list(m) for m in mains_depart]
    p_eq = [0, 0]
    pl_eq = [0, 0]
    hist = []
    prem = (donneur + 1) % 4
    for num_pli in range(1, 9):
        pli = []
        for k in range(4):
            j = (prem + k) % 4
            jbs = cartes_jouables(mains[j], pli, atout, j, regles)
            bots[j].historique = list(hist)
            bots[j].encheres = []
            c = bots[j].jouer_carte(mains[j], jbs, pli, contrat, j, regles)
            if c not in jbs: c = jbs[0]
            mains[j].remove(c)
            pli.append((j, c))
            hist.append((j, c))
        g = gagnant_pli(pli, atout)[0]
        prem = g
        pts = sum(points(c, atout) for _, c in pli)
        if num_pli == 8: pts += regles["dix_de_der"]
        p_eq[g % 2] += pts
        pl_eq[g % 2] += 1
    return p_eq, pl_eq

def evaluer_match_ffb(mains, donneur, bot_ns, bot_eo):
    bots = [bot_ns, bot_eo, bot_ns, bot_eo]
    contrat = phase_annonces(mains, donneur, bots, regles_ffb, afficher=False)
    if contrat is None: return 0, None
    bel = equipe_belote(mains, contrat["atout"])
    p_eq, pl_eq = jouer_manche_rapide(mains, contrat, donneur, bots, regles_ffb)
    scores, reussi = decompte(contrat, p_eq, pl_eq, bel, regles_ffb)
    return scores[0] - scores[1], contrat

print("=" * 80)
print(f"BENCHMARK FFB HAUTE PRÉCISION : RÉPONSE 0 ATOUT ({NB_DONNES} DONNES EN MIROIR)")
print("=" * 80)

gains_tous = []
gains_actifs = []
t0 = time.time()
donnes_jouees = 0

for num in range(1, NB_DONNES * 2):
    if donnes_jouees >= NB_DONNES: break
    graine = GRAINE_BASE + num * 10 + 7
    random.seed(graine)
    mains_brutes = distribuer()
    donneur = num % 4

    bot_std = BotFFB_ReponseStd()
    bot_pas = BotFFB_PasseZeroAtout()

    m1 = [list(m) for m in mains_brutes]
    mq_aller, c_aller = evaluer_match_ffb(m1, donneur, bot_pas, bot_std)

    m2 = [list(m) for m in mains_brutes]
    mq_retour, c_retour = evaluer_match_ffb(m2, donneur, bot_std, bot_pas)

    if c_aller is None and c_retour is None: continue

    donnes_jouees += 1
    gain = mq_aller - mq_retour
    gains_tous.append(gain)

    if c_aller != c_retour or gain != 0:
        gains_actifs.append(gain)

    if donnes_jouees % 500 == 0:
        elapsed = time.time() - t0
        m_cumul = np.mean(gains_tous)
        m_act = np.mean(gains_actifs) if gains_actifs else 0
        pct_act = 100 * len(gains_actifs) / donnes_jouees
        print(f"  [{donnes_jouees:4d}/{NB_DONNES}] {elapsed:4.1f}s | Global : {m_cumul:+5.2f} pts | Actives ({pct_act:4.1f}%) : {m_act:+5.2f} pts", flush=True)

arr_tous = np.array(gains_tous, dtype=float)
marge = 1.96 * arr_tous.std(ddof=1) / np.sqrt(len(arr_tous))
moyenne = arr_tous.mean()

arr_act = np.array(gains_actifs, dtype=float)
m_act = arr_act.mean() if len(arr_act) > 0 else 0
marge_act = 1.96 * arr_act.std(ddof=1) / np.sqrt(len(arr_act)) if len(arr_act) > 1 else 0

print("\n" + "=" * 80)
print(f"VERDICT HAUTE PRÉCISION TEST 2 (RÉPONSE 0 ATOUT, {time.time()-t0:.1f}s) :")
print("=" * 80)
print(f"1. Global (3 000 donnes) : {moyenne:+5.2f} ± {marge:4.2f} pts / donne")
print(f"2. Actives ({len(gains_actifs)} donnes, {100*len(gains_actifs)/len(arr_tous):.1f}%) : {m_act:+5.2f} ± {marge_act:4.2f} pts / donne active")
print(f"Détail : Passe gagne {sum(1 for g in arr_tous if g > 0)} | Nuls {sum(1 for g in arr_tous if g == 0)} | Standard gagne {sum(1 for g in arr_tous if g < 0)}")
print("=" * 80)
