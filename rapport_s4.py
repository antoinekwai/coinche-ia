"""
rapport_s4.py
Chapitre Les annonces — Version 3.1 (sans jargon technique).
"""
from fiche_ouvertures import OUVERTURES
from rapport_outils import encadre, paragraphe, puces, tableau, titre


def section_annonces(doc):
    titre(doc, "2. Les annonces")
    paragraphe(
        doc,
        "Avec un barème où l'on marque ou l'on chute la valeur du contrat, les annonces "
        "constituent le principal levier de performance. En partant d'un système classique de "
        "joueur expérimenté, nous avons calibré chaque palier d'ouverture et de réponse sur "
        "des centaines de milliers de donnes en duplicate."
    )
    paragraphe(
        doc,
        "Le résultat est le **système recommandé**, résumé dans la fiche mémo en annexe. "
        "Il reste volontairement simple et lisible pour le partenaire, tout en intégrant les "
        "corrections majeures révélées par les tableaux de la section précédente."
    )

    titre(doc, "Le bon niveau d'audace", 2)
    paragraphe(
        doc,
        "En faisant varier le niveau d'audace d'une même équipe (le décalage appliqué à son "
        "estimation avant d'annoncer), une courbe très nette apparaît :"
    )
    puces(doc, [
        "**Trop prudent**, on laisse les adversaires jouer des donnes que l'on aurait gagnées.",
        "**Trop audacieux**, les chutes et les coinches coûtent plus cher que les contrats gagnés.",
        "**L'optimum** : annoncer le palier le plus haut que l'on réussit **environ 4 fois sur 5 (80 %)**. "
        "À 1 chance sur 2, on perd plus de 20 points par donne ; à 9 chances sur 10, on est trop timide.",
    ])
    paragraphe(doc, "Avec ce barème, **une chute coûte plus cher qu'une occasion manquée**.")

    titre(doc, "Les ouvertures (personne n'a parlé)", 2)
    tableau(doc, ["Annonce", "Main de l'ouvreur (atout)"], OUVERTURES, largeurs=[2.2, 14.3])

    titre(doc, "Les réponses du partenaire (adversaires silencieux)", 2)
    tableau(
        doc,
        ["Ouverture", "Le partenaire remonte de…"],
        [
            ["80", "+10 pour le V, +10 pour le 9. Par As extérieur : +10 par As avec ≥ 2 atouts ; "
                   "+10 pour 2 As avec 1 atout. Avec 0 atout : Passe strict en FFB (et en Sec sauf 3 As)."],
            ["90", "Avec ≥ 2 atouts : +10 par As extérieur. Avec 1 atout : +10 pour 2 As. "
                   "Avec 0 atout : Passe strict en FFB (et en Sec sauf 3 As)."],
            ["100, 110, 120", "+10 par As extérieur"],
            ["130 et plus", "Passe systématique"],
        ],
        largeurs=[3.5, 13.0],
    )
    paragraphe(
        doc,
        "L'ouvreur annonce **sa propre main**, et le partenaire complète selon son soutien "
        "et ses cartes maîtresses."
    )

    paragraphe(
        doc,
        "**Un partenaire court à l'atout reste prudent sur 80 et 90** : avec 0 ou 1 atout, un As "
        "seul ne justifie pas de remonter. L'ouvreur, qui n'a souvent que 3 atouts, affronterait "
        "sinon trop d'atouts adverses et verrait les As du partenaire coupés."
    )

    titre(doc, "Ce que rapportent les corrections", 2)
    tableau(
        doc,
        ["Comparaison (en duplicate, à jeu de la carte identique)", "Écart par donne"],
        [
            ["Système recommandé complet vs Système d'origine", "+13,2 ± 1,6 pts (prouvé)"],
            ["Premier calibrage des ouvertures vs Système d'origine", "+7,4 ± 2,8 pts"],
            ["Alignement fin sur les 48 mains types (grille recommandée)", "+1,5 ± 1,1 pts"],
            ["Réponse prudente sur 80 (0 ou 1 atout) vs réponse habituelle", "+2,1 ± 1,6 pts"],
        ],
        largeurs=[11.5, 5.0],
    )
    paragraphe(
        doc,
        "Les principales corrections retenues : ne plus ouvrir au 9 sans le Valet avec un seul As, "
        "valoriser la longueur d'atout ou la Belote au même titre qu'un As extérieur, et annoncer "
        "plus haut d'entrée avec les belles mains."
    )

    titre(doc, "Les enchères disputées et la Loi des Levées Totales", 2)
    paragraphe(
        doc,
        "Quand les adversaires interviennent dans une couleur concurrente, la donne bascule dans "
        "un duel bicolore. En faisant jouer **2 500 donnes réelles disputées dans les deux sens** "
        "(chaque camp jouant successivement dans son atout sur exactement les mêmes cartes), "
        "cinq lois mécaniques ressortent nettement :"
    )
    puces(doc, [
        "**L'avantage massif de choisir l'atout** : sur exactement les mêmes 4 mains, "
        "une équipe réalise en moyenne **113,2 points** quand on joue dans son atout, "
        "et l'adversaire **115,2 points** quand on joue dans le sien ! Autrement dit, dans un duel "
        "bicolore, les deux camps ont souvent de quoi gagner un contrat à 100 chez eux. "
        "Abandonner et laisser l'adversaire jouer à 80 ou 90 le laisse réussir ~9 fois sur 10, "
        "ce qui coûte en moyenne **−67 à −77 points de marque** en défense.",

        "**Le mur du palier 110 avec 3 atouts** : un preneur détenant 3 atouts dont le partenaire "
        "a passé ne réussit à 110 que dans **23,0 % des cas** (chute plus de 3 fois sur 4). "
        "Surenchérir seul à 110 avec 3 atouts est une faute lourde.",
        "**Le saut qualitatif du 5e atout** : passer de 3 à 4 atouts ne rapporte que +3,7 points ; "
        "en revanche, **passer de 4 à 5 atouts fait bondir le score de +12,4 points** (de 113,6 à "
        "126,0 pts) et porte le taux de réussite à 110 à **77,6 %**.",
        "**La chicane franche rapporte presque deux fois plus qu'un As** : un As extérieur apporte "
        "+6,8 points en duel disputé, contre **+11,7 points** pour une chicane franche.",
        "**La Belote en main (+20 points inaliénables)** : avec 3 atouts sans Belote, la réussite "
        "à 110 est de 23 % ; avec la Belote, elle bondit à **68,5 %**.",
    ])

    encadre(
        doc,
        "**Les 4 critères de sécurité pour surenchérir à 110+ en combat** :\n"
        "Pour disputer un contrat au palier 110 ou au-delà face à l'adversaire, il faut détenir "
        "au moins l'un de ces 4 appuis :\n"
        "  1. **Au moins 5 atouts** dans sa couleur (77,6 % de succès d'office).\n"
        "  2. **4 atouts ET une chicane franche** (+11,7 pts de coupe).\n"
        "  3. **La Belote en main** (Roi et Dame d'atout : +20 pts garantis).\n"
        "  4. **Un soutien explicite du partenaire** (promettant au moins 2 atouts).\n"
        "Sans l'un de ces quatre critères, le Passe est obligatoire."
    )
