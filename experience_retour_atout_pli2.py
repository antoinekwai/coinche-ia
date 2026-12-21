"""
EXPÉRIENCE A/B APPARIÉE :
Impact de forcer le retour atout au Pli 2 par le partenaire du preneur.
Mesure sur 100 donnes cibles réelles où Nord prend la main au Pli 2.
"""
import random
import time
import numpy as np
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from ia_joueur import JoueurIA
from bot_mc_ia_v6 import BotMCIAv6

NB_DONNES_CIBLES = 100
SIMULS = 25  # ~6-8 min sur M1 Pro
regles = REGLES_STANDARD

def jouer_fin_de_donne(mains_init, contrat, donneur, force_atout_pli2):
    atout = contrat["atout"]
    mains = [list(m) for m in mains_init]
    bot = BotMCIAv6(nb_simulations=SIMULS)
    p_eq = [0, 0]
    pl_eq = [0, 0]
    hist = []
    prem = (donneur + 1) % 4

    for num_pli in range(1, 9):
        pli = []
        for k in range(4):
            j = (prem + k) % 4
            jbs = cartes_jouables(mains[j], pli, atout, j, regles)

            bot.historique = list(hist)
            bot.encheres = []

            # CONDITION DU TEST AU PLI 2 :
            partenaire_preneur = (contrat["joueur"] + 2) % 4
            est_entame_pli2 = (num_pli == 2 and len(pli) == 0 and j == partenaire_preneur)

            if est_entame_pli2 and force_atout_pli2:
                atouts_j = [c for c in jbs if c[1] == atout]
                if atouts_j:
                    # Forcer le bot à choisir parmi ses atouts
                    c = bot.jouer_carte(mains[j], atouts_j, pli, contrat, j, regles)
                else:
                    c = bot.jouer_carte(mains[j], jbs, pli, contrat, j, regles)
            else:
                c = bot.jouer_carte(mains[j], jbs, pli, contrat, j, regles)

            if c not in jbs:
                c = jbs[0]
            mains[j].remove(c)
            pli.append((j, c))
            hist.append((j, c))

        g = gagnant_pli(pli, atout)[0]
        prem = g
        pts = sum(points(c, atout) for _, c in pli)
        if num_pli == 8: pts += regles["dix_de_der"]
        p_eq[g % 2] += pts
        pl_eq[g % 2] += 1

    bel = equipe_belote(mains_init, atout)
    scores, reussi = decompte(contrat, p_eq, pl_eq, bel, regles)
    camp = contrat["joueur"] % 2
    marque_camp = scores[camp] - scores[1 - camp]
    return marque_camp, reussi, p_eq[camp]

print("=" * 75)
print(f"EXPÉRIENCE A/B : FORCER L'ATOUT AU PLI 2 vs IA LIBRE")
print(f"Objectif : {NB_DONNES_CIBLES} situations où le partenaire du preneur a la main au Pli 2")
print("=" * 75)

donnes_trouvees = 0
ecarts_marque = []
reussites_libre = []
reussites_force = []
pts_libre = []
pts_force = []

graine = 50_000
t0 = time.time()

while donnes_trouvees < NB_DONNES_CIBLES:
    graine += 1
    random.seed(graine)
    mains_depart = distribuer()
    donneur = graine % 4

    bots_ench = [JoueurIA() for _ in range(4)]
    contrat = phase_annonces(mains_depart, donneur, bots_ench, regles, afficher=False)
    if not contrat:
        continue

    # Simuler le pli 1 pour vérifier si le partenaire du preneur gagne le Pli 1
    atout = contrat["atout"]
    prem = (donneur + 1) % 4
    pli1 = []
    m_test = [list(m) for m in mains_depart]
    bot_test = BotMCIAv6(nb_simulations=1)

    for k in range(4):
        j = (prem + k) % 4
        jbs = cartes_jouables(m_test[j], pli1, atout, j, regles)
        bot_test.historique = list(pli1)
        c = bot_test.jouer_carte(m_test[j], jbs, pli1, contrat, j, regles)
        m_test[j].remove(c)
        pli1.append((j, c))

    gagnant1 = gagnant_pli(pli1, atout)[0]
    partenaire = (contrat["joueur"] + 2) % 4

    # CONDITION STRICTE : Le partenaire du preneur doit avoir fait le pli 1
    # et avoir au moins 1 atout ET au moins 1 autre carte pour avoir un vrai choix !
    if gagnant1 != partenaire:
        continue
    atouts_part = [c for c in m_test[partenaire] if c[1] == atout]
    if not atouts_part or len(atouts_part) == len(m_test[partenaire]):
        continue

    donnes_trouvees += 1

    # BRANCHE A : IA LIBRE (Décision normale du réseau V2)
    random.seed(graine * 10 + 7)
    m1 = [list(m) for m in mains_depart]
    mq_libre, reussi_libre, p_lib = jouer_fin_de_donne(m1, contrat, donneur, force_atout_pli2=False)

    # BRANCHE B : ATOUT FORCÉ AU PLI 2
    random.seed(graine * 10 + 7)
    m2 = [list(m) for m in mains_depart]
    mq_force, reussi_force, p_frc = jouer_fin_de_donne(m2, contrat, donneur, force_atout_pli2=True)

    diff = mq_force - mq_libre
    ecarts_marque.append(diff)
    reussites_libre.append(reussi_libre)
    reussites_force.append(reussi_force)
    pts_libre.append(p_lib)
    pts_force.append(p_frc)

    if donnes_trouvees % 10 == 0:
        elapsed = time.time() - t0
        m_diff = np.mean(ecarts_marque)
        taux_lib = 100 * np.mean(reussites_libre)
        taux_frc = 100 * np.mean(reussites_force)
        print(f"  [{donnes_trouvees:2d}/{NB_DONNES_CIBLES}] {elapsed/60:4.1f} min | Succès Libre: {taux_lib:4.1f}% vs Forcé: {taux_frc:4.1f}% | Écart moyen marque : {m_diff:+5.1f} pts", flush=True)

print("\n" + "=" * 75)
print("VERDICT DU TEST A/B APPARIÉ :")
print("=" * 75)
arr_diff = np.array(ecarts_marque, dtype=float)
marge = 1.96 * arr_diff.std(ddof=1) / np.sqrt(len(arr_diff))

print(f"Taux de succès du contrat :")
print(f"  • IA Libre (réseau V2 standard) : {100*np.mean(reussites_libre):.1f} %")
print(f"  • Atout Forcé au Pli 2           : {100*np.mean(reussites_force):.1f} %")
print(f"\nPoints moyens faits par le camp :")
print(f"  • IA Libre : {np.mean(pts_libre):.1f} pts")
print(f"  • Atout Forcé : {np.mean(pts_force):.1f} pts")
print(f"\nÉcart de marque moyen (Forcé vs Libre) : {arr_diff.mean():+5.1f} ± {marge:4.1f} points/donne")

if arr_diff.mean() > 5.0 and (arr_diff.mean() - marge) > 0:
    print("🏆 VICTOIRE DOCTRINALE : Forcer l'atout au Pli 2 améliore significativement le score !")
elif arr_diff.mean() < -5.0 and (arr_diff.mean() + marge) < 0:
    print("⚠️ DÉFAITE : Forcer l'atout dégrade le jeu ! L'IA libre avait raison.")
else:
    print("🤝 ÉGALITÉ : Pas de différence nette démontrée.")
print("=" * 75)
