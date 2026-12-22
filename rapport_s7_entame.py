"""
rapport_s7_entame.py
Doctrine complète de l'entame au Pli 1 — Version 3.1 (couverture 100,0 % vérifiée).
"""
from rapport_outils import encadre, paragraphe, tableau, titre


def section_entame_pli1(doc):
    titre(doc, "5.1. La doctrine complète de l'entame au Pli 1", 2)
    paragraphe(
        doc,
        "Ces résultats s'appuient sur des audits de **30 000 donnes actives** et un audit ciblé "
        "par palier de **60 000 donnes**. Les découpages ci-dessous couvrent **100,0 %** des mains "
        "pour chaque rôle, et toutes les comparaisons sont effectuées **a priori** (sans connaître "
        "les cartes cachées)."
    )

    titre(doc, "Tableau 1 — Le Preneur entame (n = 11 165)", 3)
    tableau(
        doc,
        ["Profil d'atouts", "Part", "Doctrine observée"],
        [
            ["V + 9 + au moins 1 autre atout", "30,5 %",
             "Valet d'atout (96,9 %) ; bat l'As extérieur de +8,0 ± 5,0 pts."],
            ["9 sans le Valet", "20,6 %",
             "Petit atout (94,7 %) ; le 9 n'est joué que dans 0,6 % des cas."],
            ["Valet sans le 9", "44,8 %",
             "Dépend du contrat : atout dans 72,9 % des cas à 110+ non coinché "
             "(+3,94 ± 4,12 pts) ; hors atout dans 67,1 % des cas à 110+ coinché. "
             "À 80–100, la décision reste nuancée."],
            ["V + 9 secs (2 atouts)", "3,6 %",
             "Atout V/9 majoritaire (57,7 %, et 77,9 % avec au moins 2 As extérieurs). "
             "Même avec au plus 1 As extérieur, V/9 devance le hors-atout de +16,2 ± 15,8 pts."],
            ["Ni Valet ni 9", "0,4 %", "Petit atout (70,5 %)."],
        ],
        largeurs=[4.5, 1.8, 10.3],
        taille=9,
    )

    titre(doc, "Tableau 2 — Le Partenaire du preneur entame (n = 4 498)", 3)
    tableau(
        doc,
        ["Profil du partenaire", "Part", "Doctrine observée"],
        [
            ["Petits atouts uniquement (ni V ni 9)", "66,8 %",
             "Effet majeur du palier : à 80 non coinché, décision nuancée (+3,05 ± 6,20 pts ; "
             "gagne +11,6 pts si le preneur a V sans 9, perd −10,3 pts s'il a 9 sans V). "
             "À 90–100 : petit atout à 81,7 % (+4,46 ± 4,28 pts). "
             "À 110+ : petit atout impératif à 88,2 % (+14,01 ± 7,18 pts vs As extérieur)."],
            ["9 sans le Valet", "17,3 %",
             "Avec petit(s) atout(s) : petit atout (87,2 % ; +29,09 ± 15,07 pts vs As à 110+). "
             "Avec le 9 sec : hors atout (74,1 %)."],
            ["Possède le Valet", "6,4 %",
             "Valet sec : Valet d'atout (73,8 %). Valet + petit(s) : zone nuancée (56,5 % Valet)."],
            ["0 atout + au moins 1 As extérieur", "6,3 %",
             "Tirer l'As extérieur (93,7 %)."],
            ["0 atout, sans As extérieur", "3,2 %",
             "Entamer une couleur longue d'au moins 3 cartes (76,2 %)."],
        ],
        largeurs=[4.5, 1.8, 10.3],
        taille=9,
    )

    titre(doc, "Tableau 3 — Un Défenseur entame (n = 14 337)", 3)
    tableau(
        doc,
        ["Profil défensif", "Part", "Doctrine observée"],
        [
            ["≥ 1 As extérieur, avec ≤ 2 atouts", "~48 %",
             "Tirer l'As extérieur (71,3 % à 80–90 ; 85,3 % à 120–130 ; 88,1 % à 140/Capot). "
             "Sur contrat coinché, encaisser son As rapporte +18,64 ± 11,24 pts."],
            ["≥ 1 As extérieur, avec ≥ 3 atouts", "~8 %",
             "Exception majeure : hors coinche, tirer l'As perd −10,65 ± 8,34 pts. "
             "Avec 3+ atouts, la défense retient son As dans 55 à 71 % des cas pour garder ses reprises."],
            ["Sans As extérieur", "~44 %",
             "Priorité 1 : couleur nommée par le partenaire (65,3 % ; +2,6 à +3,2 pts). "
             "Priorité 2 : couleur longue d'au moins 3 cartes (52 à 72 %)."],
            ["Cas de la singlette hors atout", "—",
             "Perdante sur 80–110 (−0,7 à −3,4 pts ; −9,14 pts sans longue) et sur contrat coinché (−4,68 pts). "
             "Exception prouvée : contre 120–130, elle rapporte +6,50 ± 5,87 pts."],
        ],
        largeurs=[4.5, 1.8, 10.3],
        taille=9,
    )

    titre(doc, "Tableau 4 — Les modificateurs d'enchère", 3)
    tableau(
        doc,
        ["Contexte d'enchère", "Conséquence sur l'entame"],
        [
            ["Attaque : l'adversaire a nommé une couleur",
             "Interdit tactique : tirer un As dans cette couleur coûte −10,52 ± 6,00 pts face à l'atout."],
            ["Défense : contrat coinché",
             "Interdit absolu : entamer atout coûte −21,9 à −22,5 pts face à une autre couleur ou un As."],
            ["Défense : le partenaire a nommé une couleur",
             "Priorité à sa couleur (+2,6 à +3,2 pts ; concerne 15,5 % des donnes)."],
            ["Contrat haut (110+) du partenaire",
             "Avec de petits atouts, rendre atout devient impératif (+14,01 ± 7,18 pts vs As extérieur)."],
        ],
        largeurs=[5.5, 11.1],
        taille=9,
    )
