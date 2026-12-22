"""
BENCHMARK SCIENTIFIQUE FFB :
Test 1 : Décote d'ouverture de -10 pts vs Grille Standard v2.
Format : 300 donnes en miroir parfait (600 manches), Barème Officiel FFB.
"""
import random
import time
import numpy as np
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces, annonce_valide
from systeme_v2 import SysV2, niveau_v2
from ia_modele_v2 import JoueurIA_V2

NB_DONNES = 300
GRAINE_BASE = 200_000
regles_ffb = dict(REGLES_STANDARD, mode_score="ffb")

# 1. BOT A : Standard (hérite déjà de SysV2 et du Réseau V2)
class BotFFB_Standard(JoueurIA_V2):
    nom = "Standard_v2"

# 2. BOT B : Décoté (-10 pts à l'ouverture sur les mains >= 90)
class BotFFB_Decote(JoueurIA_V2):
    nom = "Decote_10"

    def niveau(self, main, a):
        niv_base = niveau_v2(main, a)
        if niv_base >= 90:
            return max(80, niv_base - 10)
        return niv_base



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
    if contrat is None:
        return 0, None, False  # Passe générale
    bel = equipe_belote(mains, contrat["atout"])
    p_eq, pl_eq = jouer_manche_rapide(mains, contrat, donneur, bots, regles_ffb)
    scores, reussi = decompte(contrat, p_eq, pl_eq, bel, regles_ffb)
    marque_ns = scores[0] - scores[1]
    return marque_ns, contrat, reussi

print("=" * 80)
print(f"BENCHMARK SCIENTIFIQUE FFB : DÉCOTE -10 vs STANDARD ({NB_DONNES} DONNES EN MIROIR)")
print("Barème : Officiel FFB (points faits arrondis + contrat, chute à 160+contrat)")
print("=" * 80)

gains_decote_vs_standard = []
contrats_standard_pris = []
contrats_decote_pris = []

t0 = time.time()
donnes_jouees = 0

for num in range(1, NB_DONNES * 2):
    if donnes_jouees >= NB_DONNES:
        break
    graine = GRAINE_BASE + num * 10 + 7
    random.seed(graine)
    mains_brutes = distribuer()
    donneur = num % 4

    bot_std = BotFFB_Standard()
    bot_dec = BotFFB_Decote()

    # MATCH ALLER : Décoté en Nord/Sud (Camp 0), Standard en Est/Ouest (Camp 1)
    m1 = [list(m) for m in mains_brutes]
    mq_aller, c_aller, r_aller = evaluer_match_ffb(m1, donneur, bot_dec, bot_std)

    # MATCH RETOUR : Standard en Nord/Sud (Camp 0), Décoté en Est/Ouest (Camp 1)
    m2 = [list(m) for m in mains_brutes]
    mq_retour, c_retour, r_retour = evaluer_match_ffb(m2, donneur, bot_std, bot_dec)

    if c_aller is None and c_retour is None:
        continue  # Passe générale dans les deux sens

    donnes_jouees += 1

    # Gain net de la Décote sur la donne complète
    gain_net = mq_aller - mq_retour
    gains_decote_vs_standard.append(gain_net)

    if donnes_jouees % 50 == 0:
        elapsed = time.time() - t0
        m_cumul = np.mean(gains_decote_vs_standard)
        print(f"  [{donnes_jouees:3d}/{NB_DONNES}] {elapsed:4.1f}s | Gain net moyen Décoté vs Standard : {m_cumul:+5.1f} pts/donne", flush=True)

print("\n" + "=" * 80)
print("VERDICT DU TEST SCIENTIFIQUE FFB (SUR LA MARQUE NETTE FFB) :")
print("=" * 80)

arr = np.array(gains_decote_vs_standard, dtype=float)
n = len(arr)
marge = 1.96 * arr.std(ddof=1) / np.sqrt(n)
moyenne = arr.mean()

nb_decote_gagne = sum(1 for g in arr if g > 0)
nb_nuls = sum(1 for g in arr if g == 0)
nb_std_gagne = sum(1 for g in arr if g < 0)

print(f"Écart moyen de la Décote vs Standard : {moyenne:+5.1f} ± {marge:4.1f} points FFB par donne")
print(f"Détail des 300 donnes : Décoté gagne {nb_decote_gagne} | Nuls {nb_nuls} | Standard gagne {nb_std_gagne}")
print("-" * 80)

if moyenne > 0 and (moyenne - marge) > 0:
    print("🏆 RÉSULTAT PROUVÉ : La décote de -10 points surpasse significativement la grille standard en FFB !")
elif moyenne < 0 and (moyenne + marge) < 0:
    print("🏆 RÉSULTAT PROUVÉ : La grille standard surpasse la décote en FFB ! Il ne faut PAS décoter.")
else:
    print("🤝 ÉGALITÉ STATISTIQUE : La décote n'apporte aucun avantage prouvé face au signal standard.")
print("=" * 80)
