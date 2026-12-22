"""
AUDIT STATISTIQUE : Le réseau V2 joue-t-il atout au Pli 2 vers son preneur ?
Mesure sur 300 situations réelles où le partenaire est preneur à >= 100.
"""
import random
import numpy as np
import torch
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points
from partie import phase_annonces
from ia_joueur import JoueurIA
from ia_modele_v2 import JoueurIA_V2

NB_CAS_CIBLES = 300
regles = REGLES_STANDARD
ia_v2 = JoueurIA_V2()

print("=" * 70)
print(f"AUDIT STATISTIQUE : COMPORTEMENT DU RÉSEAU V2 AU PLI 2")
print(f"Cible : {NB_CAS_CIBLES} situations où le partenaire est preneur (>= 100)")
print("=" * 70)

stats = {
    "total": 0,
    "joue_atout": 0,
    "joue_couleur_pli1": 0,
    "joue_autre_couleur": 0,
    # Décomposition selon la tenue d'atout de Nord :
    "avec_V_ou_9": {"total": 0, "atout": 0},
    "avec_R_ou_D_sans_V9": {"total": 0, "atout": 0},
    "avec_petits_seuls": {"total": 0, "atout": 0},
}

graine = 1000
while stats["total"] < NB_CAS_CIBLES:
    graine += 1
    random.seed(graine)
    mains = distribuer()
    donneur = graine % 4

    # Enchères
    bots_ench = [JoueurIA() for _ in range(4)]
    contrat = phase_annonces(mains, donneur, bots_ench, regles, afficher=False)
    if not contrat or contrat["valeur"] < 100:
        continue

    preneur = contrat["joueur"]
    partenaire = (preneur + 2) % 4
    atout = contrat["atout"]

    # Simuler le Pli 1 : l'entameur est (donneur + 1) % 4
    prem = (donneur + 1) % 4
    pli1 = []
    mains_jeu = [list(m) for m in mains]
    for k in range(4):
        j = (prem + k) % 4
        jbs = cartes_jouables(mains_jeu[j], pli1, atout, j, regles)
        # Jouer via IA V2
        ia_v2.historique = []
        ia_v2.encheres = list(bots_ench[prem].encheres)
        c = ia_v2.jouer_carte(mains_jeu[j], jbs, pli1, contrat, j, regles)
        mains_jeu[j].remove(c)
        pli1.append((j, c))

    gagnant1, c_gag1 = gagnant_pli(pli1, atout)

    # Condition cible : le PARTENAIRE du preneur remporte le Pli 1 et a la main au Pli 2 !
    if gagnant1 != partenaire:
        continue

    main_part = list(mains_jeu[partenaire])
    atouts_en_main = [c for c in main_part if c[1] == atout]
    # Nord doit avoir au moins 1 atout ET au moins 1 non-atout pour avoir un vrai choix
    if not atouts_en_main or len(atouts_en_main) == len(main_part):
        continue

    jbs2 = cartes_jouables(main_part, [], atout, partenaire, regles)
    ia_v2.historique = list(pli1)
    ia_v2.encheres = list(bots_ench[prem].encheres)
    carte_choisie = ia_v2.jouer_carte(main_part, jbs2, [], contrat, partenaire, regles)

    stats["total"] += 1
    couleur_pli1 = pli1[0][1][1]
    rangs_atout = [c[0] for c in atouts_en_main]

    a_joue_atout = (carte_choisie[1] == atout)
    if a_joue_atout:
        stats["joue_atout"] += 1
    elif carte_choisie[1] == couleur_pli1:
        stats["joue_couleur_pli1"] += 1
    else:
        stats["joue_autre_couleur"] += 1

    # Profil d'atouts en main
    if "V" in rangs_atout or "9" in rangs_atout:
        cat = "avec_V_ou_9"
    elif "R" in rangs_atout or "D" in rangs_atout:
        cat = "avec_R_ou_D_sans_V9"
    else:
        cat = "avec_petits_seuls"

    stats[cat]["total"] += 1
    if a_joue_atout:
        stats[cat]["atout"] += 1

    if stats["total"] % 50 == 0:
        pct = 100.0 * stats["joue_atout"] / stats["total"]
        print(f"  {stats['total']:3d}/{NB_CAS_CIBLES} situations | Taux retour atout : {pct:4.1f}%")

print("\n" + "=" * 70)
print("RÉSULTATS DE L'AUDIT SUR 300 SITUATIONS AU PLI 2 :")
print("=" * 70)

tot = stats["total"]
pct_atout = 100.0 * stats["joue_atout"] / tot
pct_pli1 = 100.0 * stats["joue_couleur_pli1"] / tot
pct_autre = 100.0 * stats["joue_autre_couleur"] / tot

print(f"Décision globale de Nord au Pli 2 :")
print(f"  • Joue ATOUT vers le preneur : {stats['joue_atout']:3d} / {tot} ({pct_atout:4.1f}%)")
print(f"  • Insiste dans la couleur du Pli 1 : {stats['joue_couleur_pli1']:3d} / {tot} ({pct_pli1:4.1f}%)")
print(f"  • Joue une autre couleur franche : {stats['joue_autre_couleur']:3d} / {tot} ({pct_autre:4.1f}%)")

print("\nDécomposition selon la tenue d'atout en main :")
for cat, label in [
    ("avec_V_ou_9", "Avec Valet ou 9 d'atout"),
    ("avec_R_ou_D_sans_V9", "Avec Roi ou Dame (sans V ni 9) — [Cas de ta donne]"),
    ("avec_petits_seuls", "Avec petits atouts seuls (7, 8, 10)")
]:
    sub_tot = stats[cat]["total"]
    if sub_tot > 0:
        sub_pct = 100.0 * stats[cat]["atout"] / sub_tot
        print(f"  • {label:<48} : {stats[cat]['atout']:2d} / {sub_tot:2d} ({sub_pct:4.1f}% retour atout)")
    else:
        print(f"  • {label:<48} : 0 cas")
print("=" * 70)
