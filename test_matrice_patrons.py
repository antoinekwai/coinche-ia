"""
Test de la Matrice de Patrons Raffinée :
- Atout : directement calibré sur les paliers du Système v2 (80% à 80, 95% à 100+).
- Hors-atout : distribution des cartes restantes pondérée par les As promis aux enchères.
"""
from moteur import COULEURS, RANGS
from montecarlo import manques
from regles import REGLES_STANDARD

ORDRE_RANGS_ATOUT = ["V", "9", "A", "10", "R", "D", "8", "7"]
ORDRE_RANGS_COULEUR = ["A", "10", "R", "D", "V", "9", "8", "7"]

def patron_actuel_couleur(couleur, atout, cartes_tombees):
    ordre = ORDRE_RANGS_ATOUT if couleur == atout else ORDRE_RANGS_COULEUR
    for r in ordre:
        c = (r, couleur)
        if c not in cartes_tombees:
            return c
    return None

def calculer_croyance_patrons_affine(main_joueur, joueur, historique, pli, contrat, encheres, regles):
    atout = contrat["atout"]
    ordre_coul = [atout] + [c for c in COULEURS if c != atout]
    joueurs_relatifs = [joueur, (joueur + 1) % 4, (joueur + 2) % 4, (joueur + 3) % 4]

    cartes_tombees = {c for _, c in historique} | {c for _, c in pli}
    coupes = manques(historique, atout, regles)

    cartes_en_main = {}
    for j in range(4):
        jouees = sum(1 for j_h, _ in historique if j_h == j) + sum(1 for j_p, _ in pli if j_p == j)
        cartes_en_main[j] = max(0, 8 - jouees)

    # Analyse des rôles aux enchères
    preneur = contrat["joueur"]
    val_contrat = contrat["valeur"]
    partenaire_preneur = (preneur + 2) % 4

    partenaire_a_remonte = False
    for j_e, act in (encheres or []):
        if j_e == partenaire_preneur and isinstance(act, tuple):
            partenaire_a_remonte = True

    # Détection des As promis hors-atout par joueur
    # Ouvreur >= 110 ou répondant promettent des As
    promesse_as = {j: 1.0 for j in range(4)}
    if val_contrat >= 110:
        promesse_as[preneur] = 2.2
    elif val_contrat >= 90:
        promesse_as[preneur] = 1.6
    else:
        promesse_as[preneur] = 1.3

    if partenaire_a_remonte:
        promesse_as[partenaire_preneur] = 1.8

    # Joueurs ayant passé tout le temps : probabilité d'As légèrement atténuée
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

        # CAS 1 : Le patron est dans ma propre main
        if patron in main_joueur:
            matrice_16.extend([1.0, 0.0, 0.0, 0.0])
            continue

        poids = [0.0, 0.0, 0.0, 0.0]  # [Moi, Gauche, Partenaire, Droite]

        # CAS 2A : COULEUR D'ATOUT (Le patron est le Valet, le 9...)
        if coul == atout:
            for idx_rel, j_abs in enumerate(joueurs_relatifs[1:], start=1):
                if atout in coupes[j_abs] or cartes_en_main[j_abs] == 0:
                    poids[idx_rel] = 0.0
                elif j_abs == preneur:
                    # Preneur : 95% si >= 100, 80% si 80-90
                    poids[idx_rel] = 9.5 if val_contrat >= 100 else 8.0
                elif j_abs == partenaire_preneur and partenaire_a_remonte:
                    # Partenaire du preneur qui a soutenu : récupère le résidu
                    poids[idx_rel] = 1.5
                else:
                    # Défenseur silencieux
                    poids[idx_rel] = 0.5 * (cartes_en_main[j_abs] / 8.0)

        # CAS 2B : HORS-ATOUT (Le patron est l'As, le 10...)
        else:
            for idx_rel, j_abs in enumerate(joueurs_relatifs[1:], start=1):
                if coul in coupes[j_abs] or cartes_en_main[j_abs] == 0:
                    poids[idx_rel] = 0.0
                else:
                    # Proba naturelle basée sur les cartes restantes * facteur d'As promis
                    poids[idx_rel] = cartes_en_main[j_abs] * promesse_as[j_abs]

        total = sum(poids)
        if total > 0:
            probas = [round(p / total, 3) for p in poids]
        else:
            probas = [0.0, 0.333, 0.333, 0.333]

        matrice_16.extend(probas)

    return matrice_16

# =========================================================================
# TEST : Situation au Pli 1
# Sud (J0) est défenseur. Ouest (J1) a ouvert à 110 ♠. Nord (J2) et Est (J3) ont passé.
# Sud a : petit Pique, petit Cœur, As de Carreau, petit Trèfle
# =========================================================================
contrat_test = {"valeur": 110, "atout": "♠", "joueur": 1, "coinche": 0, "capot": False}
encheres_test = [(1, (110, "♠")), (2, "passe"), (3, "passe"), (0, "passe")]
main_sud = [("7", "♠"), ("8", "♥"), ("A", "♦"), ("7", "♣")]

m16 = calculer_croyance_patrons_affine(main_sud, 0, [], [], contrat_test, encheres_test, REGLES_STANDARD)

noms_coul = ["Atout (♠)", "Cœur (♥)", "Carreau (♦)", "Trèfle (♣)"]
print("=" * 75)
print("MATRICE AFFINÉE : Ouest preneur à 110 ♠, Sud a As de Carreau")
print("=" * 75)
print(f"{'Couleur':<14} | {'Moi (J0)':>9} | {'Gauche=Preneur (J1)':>20} | {'Partenaire (J2)':>16} | {'Droite (J3)':>12}")
print("-" * 75)
for i in range(4):
    l = m16[i*4 : i*4+4]
    print(f"{noms_coul[i]:<14} | {l[0]*100:8.1f}% | {l[1]*100:19.1f}% | {l[2]*100:15.1f}% | {l[3]*100:11.1f}%")
print("=" * 75)
