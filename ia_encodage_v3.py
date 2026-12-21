"""
ia_encodage_v3.py
Encodage Bayésien V3 pour le réseau de neurones (341 entrées) :
- Reprend la base éprouvée de V2 (290 situation + 34 carte candidate).
- AJOUTE 17 descripteurs experts de haute précision :
  1. points_manquants_camp / 160.0 (1 float : thermomètre universel de contrat)
  2. Matrice de Croyance des 4 Patrons Vivants (16 floats : 4 couleurs x 4 joueurs, somme par couleur = 1.0)
     - Atout : calibré sur les annonces du Système v2 (80% à 80, 95% à 100+).
     - Hors-atout : distribution des cartes restantes pondérée par les As promis.

Total :
  TAILLE_SITUATION_V3 = 307
  TAILLE_CARTE_V3     = 34
  ENTRÉE TOTALE       = 341 neurones
"""
import numpy as np
from moteur import COULEURS, RANGS, points, gagnant_pli
from montecarlo import manques, bilan_passe

TAILLE_CARTE_V3 = 34
TAILLE_SITUATION_V3 = 307

ORDRE_RANGS_ATOUT = ["V", "9", "A", "10", "R", "D", "8", "7"]
ORDRE_RANGS_COULEUR = ["A", "10", "R", "D", "V", "9", "8", "7"]


def ordre_couleurs(atout):
    """L'atout toujours en premier, puis ordre fixe des autres couleurs."""
    return [atout] + [c for c in COULEURS if c != atout]


def indice(carte, ordre):
    """Indice de la carte (0 à 31) dans le référentiel centré sur l'atout."""
    rang, couleur = carte
    rangs = ORDRE_RANGS_ATOUT if couleur == ordre[0] else ORDRE_RANGS_COULEUR
    return 8 * ordre.index(couleur) + rangs.index(rang)


def cartes_sont_vivantes_superieures(carte, atout, cartes_vues):
    """Vérifie s'il reste dans la nature une carte qui bat `carte` dans la même couleur."""
    rang, couleur = carte
    ordre_rangs = ORDRE_RANGS_ATOUT if couleur == atout else ORDRE_RANGS_COULEUR
    idx = ordre_rangs.index(rang)
    for r_sup in ordre_rangs[:idx]:
        if (r_sup, couleur) not in cartes_vues:
            return True
    return False


def patron_actuel_couleur(couleur, atout, cartes_tombees):
    """Trouve la carte patronne vivante (la plus haute non encore jouée)."""
    ordre = ORDRE_RANGS_ATOUT if couleur == atout else ORDRE_RANGS_COULEUR
    for r in ordre:
        c = (r, couleur)
        if c not in cartes_tombees:
            return c
    return None


def calculer_matrice_croyance_patrons(main_joueur, joueur, historique, pli, contrat, encheres, regles):
    """
    Calcule la matrice de croyance 4x4 (16 floats) :
    Pour chaque couleur c (dans l'ordre centré sur l'atout) :
    [P(Moi), P(Gauche), P(Partenaire), P(Droite)] avec somme = 1.0.
    """
    atout = contrat["atout"]
    ordre_coul = ordre_couleurs(atout)
    joueurs_relatifs = [joueur, (joueur + 1) % 4, (joueur + 2) % 4, (joueur + 3) % 4]

    cartes_tombees = {c for _, c in historique} | {c for _, c in pli}
    coupes = manques(historique, atout, regles)

    cartes_en_main = {}
    for j in range(4):
        jouees = sum(1 for j_h, _ in historique if j_h == j) + sum(1 for j_p, _ in pli if j_p == j)
        cartes_en_main[j] = max(0, 8 - jouees)

    preneur = contrat["joueur"]
    val_contrat = contrat["valeur"]
    partenaire_preneur = (preneur + 2) % 4

    partenaire_a_remonte = False
    for j_e, act in (encheres or []):
        if j_e == partenaire_preneur and isinstance(act, tuple):
            partenaire_a_remonte = True

    promesse_as = {j: 1.0 for j in range(4)}
    if val_contrat >= 110:
        promesse_as[preneur] = 2.2
    elif val_contrat >= 90:
        promesse_as[preneur] = 1.6
    else:
        promesse_as[preneur] = 1.3

    if partenaire_a_remonte:
        promesse_as[partenaire_preneur] = 1.8

    joueurs_actifs = {j_e for j_e, act in (encheres or []) if isinstance(act, tuple)}
    for j in range(4):
        if j not in joueurs_actifs:
            promesse_as[j] = 0.75

    matrice_16 = []

    for coul in ordre_coul:
        patron = patron_actuel_couleur(coul, atout, cartes_tombees)
        if patron is None:
            matrice_16.extend([0.25, 0.25, 0.25, 0.25])
            continue

        if patron in main_joueur:
            matrice_16.extend([1.0, 0.0, 0.0, 0.0])
            continue

        poids = [0.0, 0.0, 0.0, 0.0]

        if coul == atout:
            for idx_rel, j_abs in enumerate(joueurs_relatifs[1:], start=1):
                if atout in coupes[j_abs] or cartes_en_main[j_abs] == 0:
                    poids[idx_rel] = 0.0
                elif j_abs == preneur:
                    poids[idx_rel] = 9.5 if val_contrat >= 100 else 8.0
                elif j_abs == partenaire_preneur and partenaire_a_remonte:
                    poids[idx_rel] = 1.5
                else:
                    poids[idx_rel] = 0.5 * (cartes_en_main[j_abs] / 8.0)
        else:
            for idx_rel, j_abs in enumerate(joueurs_relatifs[1:], start=1):
                if coul in coupes[j_abs] or cartes_en_main[j_abs] == 0:
                    poids[idx_rel] = 0.0
                else:
                    poids[idx_rel] = cartes_en_main[j_abs] * promesse_as[j_abs]

        total = sum(poids)
        if total > 0:
            probas = [p / total for p in poids]
        else:
            probas = [0.0, 0.3333, 0.3333, 0.3333]

        matrice_16.extend(probas)

    return matrice_16


def encoder_carte_v3(carte, atout, main, historique, pli, defense_purgee):
    """Encode la carte candidate (34 bits, inchangé par rapport à V2)."""
    v = np.zeros(TAILLE_CARTE_V3, dtype=np.float32)
    ordre = ordre_couleurs(atout)
    v[indice(carte, ordre)] = 1.0

    cartes_connues = {c for _, c in historique} | {c for _, c in pli} | set(main)

    est_maitre_coul = not cartes_sont_vivantes_superieures(carte, atout, cartes_connues)
    v[32] = 1.0 if est_maitre_coul else 0.0

    est_maitre_abs = est_maitre_coul and ((carte[1] == atout) or defense_purgee)
    v[33] = 1.0 if est_maitre_abs else 0.0

    return v


def encoder_encheres(encheres, joueur, atout):
    """Encode les enchères du point de vue du joueur (32 bits)."""
    v = np.zeros(32, dtype=np.float32)
    personne_avant = True
    for j, d in encheres:
        k = 8 * ((j - joueur) % 4)
        if isinstance(d, tuple):
            valeur, couleur = d
            if v[k] == 0:
                v[k] = 1.0
                v[k + 1] = valeur / 250.0
            v[k + 2] = valeur / 250.0
            v[k + 3] += 0.25
            if couleur == atout:
                v[k + 4] = 1.0
            else:
                v[k + 5] = 1.0
            personne_avant = False
        elif d == "coinche":
            v[k + 6] = 1.0
        elif d == "passe" and personne_avant:
            v[k + 7] = 1.0
    return v


def encoder_situation_v3(main, pli, historique, contrat, joueur, regles, encheres=None, belote_declaree=None):
    """Encode la situation de jeu V3 (307 floats)."""
    atout = contrat["atout"]
    ordre = ordre_couleurs(atout)
    autres = [(joueur + k) % 4 for k in (1, 2, 3)]
    x = np.zeros(TAILLE_SITUATION_V3, dtype=np.float32)

    # 1. Ma main (32 bits : 0 à 31)
    for c in main:
        x[indice(c, ordre)] = 1.0

    # 2. Historique des autres (96 bits : 32 à 127)
    for j, c in historique:
        if j != joueur:
            x[32 + 32 * autres.index(j) + indice(c, ordre)] = 1.0

    # 3. Pli en cours (96 bits : 128 à 223)
    for j, c in pli:
        if j != joueur:
            x[128 + 32 * autres.index(j) + indice(c, ordre)] = 1.0

    # 4. Couleurs manquantes / coupes avérées (12 bits : 224 à 235)
    manque = manques(historique, atout, regles)
    for k, j in enumerate(autres):
        for couleur in manque[j]:
            x[224 + 4 * k + ordre.index(couleur)] = 1.0

    # 5. Rôle, contrat, scores (13 bits : 236 à 248)
    eq = joueur % 2
    camp_attaque = contrat["joueur"] % 2
    pts, plis = bilan_passe(historique, atout)

    if contrat["joueur"] == joueur:
        x[236] = 1.0
    elif contrat["joueur"] % 2 == eq:
        x[236] = 0.5
    else:
        x[236] = 0.0

    val_contrat = contrat["valeur"]
    x[237] = val_contrat / 160.0
    x[238] = 1.0 if contrat["capot"] else 0.0
    x[239] = contrat.get("coinche", 0) / 2.0
    x[240] = pts[eq] / 162.0
    x[241] = pts[1 - eq] / 162.0
    x[242] = plis[eq] / 8.0
    x[243] = plis[1 - eq] / 8.0
    if pli and gagnant_pli(pli, atout)[0] == (joueur + 2) % 4:
        x[244] = 1.0
    x[245 + len(pli)] = 1.0

    # 6. Enchères (32 bits : 249 à 280)
    x[249:281] = encoder_encheres(encheres or [], joueur, atout)

    # 7. Descripteurs experts V2 (9 bits : 281 à 289)
    cartes_deja_tombees = {c for _, c in historique} | {c for _, c in pli}
    atouts_vus_ou_en_main = sum(1 for c in cartes_deja_tombees if c[1] == atout) + sum(1 for c in main if c[1] == atout)
    atouts_inconnus = 8 - atouts_vus_ou_en_main
    x[281] = max(0.0, atouts_inconnus / 8.0)

    # B. Statut defense_purgee
    adv_gauche = (joueur + 1) % 4
    adv_droite = (joueur + 3) % 4
    defense_sans_atout = (atout in manque[adv_gauche] and atout in manque[adv_droite]) or (atouts_inconnus == 0)

    if belote_declaree is not None:
        j_bel, etape_bel = belote_declaree
        if etape_bel == 1:
            if j_bel % 2 == eq:
                if atouts_inconnus - 1 <= 0:
                    defense_sans_atout = True
            else:
                defense_sans_atout = False

    defense_purgee_bool = bool(defense_sans_atout)
    x[282] = 1.0 if defense_purgee_bool else 0.0

    # C. Contexte du pli en cours (cases 283 à 289)
    if pli:
        coul_demandee = pli[0][1][1]
        x[283 + ordre.index(coul_demandee)] = 1.0
        gagnant_actuel, c_gag = gagnant_pli(pli, atout)
        pli_actuel_a_nous = (gagnant_actuel % 2 == eq)
        x[287] = 1.0 if pli_actuel_a_nous else 0.0

        cartes_connues = cartes_deja_tombees | set(main)
        c_gag_est_maitre = not cartes_sont_vivantes_superieures(c_gag, atout, cartes_connues)
        c_gag_imparable = c_gag_est_maitre and ((c_gag[1] == atout) or defense_purgee_bool)
        garanti = (len(pli) == 3 and pli_actuel_a_nous) or (pli_actuel_a_nous and c_gag_imparable)
        x[288] = 1.0 if garanti else 0.0

        pts_pli = sum(points(c, atout) for _, c in pli)
        x[289] = min(1.0, pts_pli / 45.0)

    # =========================================================================
    # NOUVEAUX DESCRIPTEURS EXPERTS V3 (17 floats : cases 290 à 306)
    # =========================================================================
    # 1. Le Thermomètre de Contrat Universel (Case 290)
    # Calcule les points manquants pour le camp du joueur qui parle :
    # - Si attaque : seuil = val_contrat
    # - Si défense : seuil = 163 - val_contrat
    bonus_belote = 0
    a_la_belote_en_main = (("R", atout) in main and ("D", atout) in main)
    if a_la_belote_en_main or (belote_declaree and belote_declaree[0] % 2 == eq):
        bonus_belote = regles.get("points_belote", 20)

    pts_mon_camp = pts[eq] + bonus_belote
    seuil_camp = val_contrat if (eq == camp_attaque) else max(1, 163 - val_contrat)
    pts_manquants = max(0, seuil_camp - pts_mon_camp)
    x[290] = min(1.0, pts_manquants / 160.0)

    # 2. La Matrice de Croyance des 4 Patrons Vivants (Cases 291 à 306 : 16 floats)
    matrice_patrons = calculer_matrice_croyance_patrons(
        main, joueur, historique, pli, contrat, encheres, regles
    )
    x[291:307] = matrice_patrons

    return x
