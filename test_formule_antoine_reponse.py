"""
BENCHMARK : Formule Antoine (Déficit d'atout : nas-2 si 0 atout, nas-1 si 1 atout)
vs Ancienne formule sur 300 donnes en miroir (600 manches).
"""
import random
import time
import numpy as np
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from ia_modele_v2 import JoueurIA_V2
from systeme import nb_atouts, nb_as

NB_DONNES = 300
regles = REGLES_STANDARD

# BOT A : Ancienne formule
class Bot_Ancien(JoueurIA_V2):
    nom = "Ancien"
    def reponse(self, main, ouverture, a):
        n, nas = nb_atouts(main, a), nb_as(main, a)
        bonus = 10 * (("V", a) in main) + 10 * (("9", a) in main)
        if ouverture == 80:
            if n >= 2: return 10 * nas + bonus
            return max(0, 10 * (nas - 1)) + bonus
        return super().reponse(main, ouverture, a)

# BOT B : Formule Antoine (pénalité de 2 si 0 atout, 1 si 1 atout)
class Bot_Antoine(JoueurIA_V2):
    nom = "Formule_Antoine"
    def reponse(self, main, ouverture, a):
        n, nas = nb_atouts(main, a), nb_as(main, a)
        bonus = 10 * (("V", a) in main) + 10 * (("9", a) in main)
        if ouverture in (80, 90):
            penalite = max(0, 2 - n)
            inc_as = 10 * max(0, nas - penalite)
            return inc_as + bonus
        return super().reponse(main, ouverture, a)

def jouer_manche(mains_init, contrat, donneur, bots):
    atout = contrat["atout"]
    m = [list(carte) for carte in mains_init]
    p_eq, pl_eq, hist = [0, 0], [0, 0], []
    prem = (donneur + 1) % 4
    for num in range(1, 9):
        pli = []
        for k in range(4):
            j = (prem + k) % 4
            jbs = cartes_jouables(m[j], pli, atout, j, regles)
            bots[j].historique = list(hist)
            bots[j].encheres = []
            c = bots[j].jouer_carte(m[j], jbs, pli, contrat, j, regles)
            if c not in jbs: c = jbs[0]
            m[j].remove(c)
            pli.append((j, c))
            hist.append((j, c))
        g = gagnant_pli(pli, atout)[0]
        prem = g
        pts = sum(points(c, atout) for _, c in pli)
        if num == 8: pts += regles["dix_de_der"]
        p_eq[g % 2] += pts
        pl_eq[g % 2] += 1
    bel = equipe_belote(mains_init, atout)
    sc, _ = decompte(contrat, p_eq, pl_eq, bel, regles)
    return sc[0] - sc[1]

print(f"=== TEST FORMULE ANTOINE vs ANCIENNE ({NB_DONNES} donnes en miroir) ===")
gains = []
t0 = time.time()

for num in range(1, NB_DONNES + 1):
    graine = 999_000 + num * 10 + 7
    random.seed(graine)
    mains = distribuer()
    donneur = num % 4

    bot_anc = Bot_Ancien()
    bot_ant = Bot_Antoine()

    # Aller : Antoine en NS, Ancien en EO
    c_aller = phase_annonces(mains, donneur, [bot_ant, bot_anc, bot_ant, bot_anc], regles, afficher=False)
    mq_aller = jouer_manche(mains, c_aller, donneur, [bot_ant, bot_anc, bot_ant, bot_anc]) if c_aller else 0

    # Retour : Ancien en NS, Antoine en EO
    c_retour = phase_annonces(mains, donneur, [bot_anc, bot_ant, bot_anc, bot_ant], regles, afficher=False)
    mq_retour = jouer_manche(mains, c_retour, donneur, [bot_anc, bot_ant, bot_anc, bot_ant]) if c_retour else 0

    gains.append(mq_aller - mq_retour)

arr = np.array(gains, dtype=float)
marge = 1.96 * arr.std(ddof=1) / np.sqrt(len(arr))
print(f"Écart moyen Formule Antoine vs Ancien : {arr.mean():+5.2f} ± {marge:4.2f} pts / donne ({time.time()-t0:.1f}s)")
print(f"Victoires Antoine : {sum(1 for g in arr if g > 0)} | Nuls : {sum(1 for g in arr if g == 0)} | Victoires Ancien : {sum(1 for g in arr if g < 0)}")
