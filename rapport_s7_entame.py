"""
rapport_s7_entame.py
Doctrine de l'entame au Pli 1 (Version 2.2)
"""
from rapport_outils import titre, paragraphe, tableau, encadre


def section_entame_pli1(doc):
    titre(doc, "La doctrine complète de l'entame au Pli 1", 2)
    paragraphe(
        doc,
        "Ces résultats s'appuient sur les audits d'entames de **30 000 donnes actives** "
        "et l'audit ciblé par palier de **60 000 donnes**. Les découpages ci-dessous "
        "couvrent **100,0 %** des mains pour chaque rôle. "
        "Les comparaisons d'entames sont faites **a priori** : dans chaque catégorie, "
        "la carte représentative est choisie avant de connaître le résultat de la donne."
    )

    titre(doc, "Tableau 1 — Le Preneur entame (n = 11 165)", 3)
    tableau(doc, ["Profil d'atouts", "Part", "Doctrine observée"], [
        ["V + 9 + au moins 1 autre atout", "30,5 %",
         "Valet d'atout (96,9 %) ; avantage de +8,0 ± 5,0 pts sur l'As extérieur."],
        ["9 sans le Valet", "20,6 %",
         "Petit atout (94,7 %) ; le 9 n'est choisi que dans 0,6 % des cas."],
        ["Valet sans le 9", "44,8 %",
         "Dépend du contrat : atout dans 72,9 % des cas à 110+ non coinché "
         "(+3,94 ± 4,12 pts) ; hors atout dans 67,1 % des cas à 110+ coinché. "
         "À 80–100, la zone reste nuancée."],
        ["V + 9 secs (2 atouts)", "3,6 %",
         "Atout V/9 majoritaire (57,7 % ; 77,9 % avec au moins 2 As extérieurs). "
         "Même avec au plus 1 As extérieur, V/9 devance le hors-atout de "
         "+16,2 ± 15,8 pts."],
        ["Ni Valet ni 9", "0,4 %", "Petit atout (70,5 %)."],
    ], taille=9)

    titre(doc, "Tableau 2 — Le Partenaire du preneur entame", 3)
    paragraphe(
        doc,
        "Couverture : **100 %** des profils du partenaire (n = 4 498 dans le tableau "
        "général ; complété par l'audit ciblé de 60 000 donnes). Le palier et la "
        "composition exacte des atouts changent fortement la décision."
    )
    tableau(doc, ["Profil du partenaire", "Part du rôle", "Résultat observé"], [
        ["Petits atouts uniquement (ni V ni 9)", "66,8 %",
         "À 80 non coinché : décision nuancée (52,9 % petit atout ; "
         "+3,05 ± 6,20 pts vs autre couleur). Si le preneur a V sans 9 : "
         "+11,58 ± 9,09 pts ; s'il a 9 sans V : −10,28 ± 14,32 pts. "
         "À 90–100 : petit atout choisi à 81,7 %, +4,46 ± 4,28 pts vs autre couleur. "
         "À 110+ : 88,2 %, avantage de +14,01 ± 7,18 pts sur l'As extérieur "
         "et +14,09 ± 6,03 pts sur les autres couleurs."],
        ["9 sans le Valet", "—",
         "Avec un ou plusieurs petits atouts : petit atout (87,2 %) ; à 110+, "
         "+29,09 ± 15,07 pts vs As extérieur. Avec le 9 sec : hors-atout (74,1 %)."],
        ["Possède le Valet", "—",
         "V sec : Valet d'atout (73,8 %). V avec petit(s) atout(s) : choix nuancé "
         "(56,5 % Valet contre petit atout)."],
        ["0 atout + au moins 1 As extérieur", "6,3 %",
         "Tirer l'As extérieur (93,7 %)."],
        ["0 atout, sans As extérieur", "3,2 %",
         "Entamer une couleur longue d'au moins 3 cartes (76,2 %)."],
    ], taille=9)

    titre(doc, "Tableau 3 — Un Défenseur entame", 3)
    paragraphe(
        doc,
        "Couverture : **100 %** des entames défense (n = 14 337, complété par "
        "l'audit ciblé par palier). Les résultats ci-dessous distinguent la "
        "présence d'un As extérieur et la longueur d'atouts."
    )
    tableau(doc, ["Profil défensif", "Doctrine observée"], [
        ["Au moins 1 As extérieur (environ 56 %)",
         "Avec au plus 2 atouts, tirer l'As extérieur est choisi dans 71,3 % des cas "
         "à 80–90, 85,3 % à 120–130 et 88,1 % à 140/Capot. Sur contrat coinché, "
         "encaisser son As rapporte +18,64 ± 11,24 pts."],
        ["As extérieur et au moins 3 atouts",
         "Exception importante : hors coinche, tirer l'As perd en moyenne "
         "−10,65 ± 8,34 pts. Selon le palier, le défenseur retient son As dans "
         "55 à 71 % des cas, préservant ses reprises de main et la longueur d'atouts."],
        ["Sans As extérieur (environ 44 %)",
         "Priorité à la couleur nommée par le partenaire (65,3 % des choix ; "
         "+2,6 à +3,2 pts), puis à une couleur longue (au moins 3 cartes), choisie "
         "dans 52 à 72 % des cas selon le palier."],
        ["Singlette hors atout",
         "Résultat négatif sur les contrats 80–110 (−0,7 à −3,4 pts, et −9,14 pts "
         "sans couleur longue) ainsi que sur contrat coinché (−4,68 pts). "
         "Exception : à 120–130, elle rapporte +6,50 ± 5,87 pts ; l'intervalle "
         "à 95 % reste au-dessus de zéro."],
    ], taille=9)

    titre(doc, "Tableau 4 — Les modificateurs d'enchère", 3)
    tableau(doc, ["Contexte d'enchère", "Conséquence sur l'entame"], [
        ["Attaque : l'adversaire a nommé une couleur",
         "Jouer un As dans cette couleur coûte −10,52 ± 6,00 pts face à l'atout ; "
         "ce choix ne représente que 0,5 % des entames."],
        ["Défense : contrat coinché",
         "Entamer atout coûte de −21,9 à −22,5 pts face à une autre couleur ou "
         "à un As extérieur : l'atout est à éviter."],
        ["Défense : le partenaire a nommé une couleur",
         "La couleur du partenaire apporte +2,6 à +3,2 pts ; cette situation "
         "concerne 15,5 % des donnes."],
        ["Contrat haut (110+) du partenaire",
         "Avec uniquement de petits atouts, l'entame atout devient dominante : "
         "88,2 % de choix, avec +14,01 ± 7,18 pts vs As extérieur."],
    ], taille=9)

    encadre(
        doc,
        "**À retenir** : une doctrine d'entame n'est pas une règle unique par rôle. "
        "La tenue d'atouts, le palier, la coinche et les couleurs annoncées modifient "
        "la meilleure décision ; les zones nuancées doivent rester nuancées."
    )
