"""
rapport_s5.py
Chapitres La coinche et Le capot — Version 3.5 (doctrine coinche recalibrée face à des joueurs forts).
"""
from rapport_outils import encadre, paragraphe, puces, tableau, titre


def section_coinche(doc):
    titre(doc, "3. La coinche et la surcoinche")
    paragraphe(
        doc,
        "Pour décider de coincher face à de bons joueurs (qui annoncent avec discipline et jouent "
        "proprement la carte), nous avons traduit en formule simple la **force défensive** d'une "
        "main dans l'atout adverse :"
    )
    tableau(
        doc,
        ["Élément en main (dans l'atout adverse)", "Force"],
        [
            ["Valet d'atout", "+2"],
            ["9 d'atout, avec au moins 3 atouts", "+1"],
            ["Chaque atout au-delà du 2e", "+1"],
            ["Roi ou Dame d'atout (prive l'adversaire de la belote)", "+1"],
        ],
        largeurs=[11.5, 3.0],
    )
    paragraphe(
        doc,
        "**Règle de base (face à de bons joueurs)** : on coinche dès que la force atteint "
        "**5 contre un contrat à 80–90**, **4 contre 100–110** et **3 contre 120 et plus** "
        "(avec un interdit strict contre 120+ : **jamais sans Valet ni 9** si l'on n'a que 3 atouts "
        "ou moins). Exemples contre 80–90 : V + 9 + deux petits atouts (2 + 1 + 2 = 5), ou "
        "V + 9 + R (2 + 1 + 1 + 1 = 5). En barème Officiel FFB, un **As extérieur** sur une main "
        "limite fait basculer la décision."
    )

    titre(doc, "Ce que pèse chaque carte sur la coinche (audit 12 000 situations)", 2)
    paragraphe(
        doc,
        "En évaluant 6 000 situations réelles en barème Standard et 6 000 en barème Officiel FFB "
        "face à un jeu de la carte de très haut niveau, la régression mesure l'impact marginal "
        "de chaque élément sur le gain net de la coinche (COINCHE − PASSE) :"
    )
    tableau(
        doc,
        ["Critère défensif", "Impact Standard (Sec)", "Impact Officiel FFB"],
        [
            ["Valet d'atout", "+36,8 ± 14,0 pts", "+85,3 ± 31,2 pts"],
            ["9 d'atout (avec ≥ 3 atouts)", "+60,6 ± 18,7 pts", "+74,8 ± 39,8 pts"],
            ["Chaque atout supplémentaire", "+12,6 ± 6,6 pts", "+41,7 ± 14,0 pts"],
            ["Roi ou Dame d'atout (par honneur)", "+17,0 ± 7,6 pts", "+23,7 ± 16,3 pts"],
            ["As extérieur (par As)", "+6,7 ± 6,5 pts (faible)", "+44,5 ± 14,3 pts (majeur)"],
            ["10 deuxième+ sans As (par 10)", "+7,9 ± 7,1 pts (faible)", "+27,9 ± 15,3 pts (utile)"],
            ["Palier (+10 pts d'enchère)", "+8,6 ± 3,0 pts", "+20,0 ± 6,5 pts"],
        ],
        largeurs=[6.5, 4.0, 4.0],
    )
    puces(doc, [
        "**Pourquoi le seuil est plus exigeant qu'à 50 %** : en partie réelle, coincher révèle vos "
        "atouts au preneur (qui adapte son entame) et lui offre l'option asymétrique de surcoincher "
        "(×3) quand sa main est blindée. Une coinche n'est réellement rentable qu'au-delà de "
        "**55 à 60 % de chute en Standard**, et **au-delà de 60 % en FFB** (où coincher fait "
        "perdre les points de défense si le contrat réussit).",
        "**Le 9 troisième vaut autant que le Valet** : gardé par deux petits atouts, le 9 est une "
        "arme défensive majeure (+61 pts en Sec, +75 pts en FFB) ; en revanche, un Valet second "
        "tout nu ou 3 petits atouts sans Valet ni 9 contre 120 sont nettement perdants.",
        "**Différence majeure entre Sec et FFB sur les As extérieurs** : en contrat sec, les As "
        "extérieurs pèsent peu (+6,7 pts) ; en **Officiel FFB**, un As extérieur (+44,5 pts) vaut "
        "autant qu'un atout supplémentaire (+41,7 pts). Sans As extérieur, une coinche limite en "
        "FFB est perdante (−71,6 pts en moyenne).",
        "**La surcoinche (×3)** : passer de ×2 à ×3 expose à une chute massive. Elle n'est "
        "rentable que lorsque la réussite du contrat reste quasi certaine malgré la coinche adverse "
        "(plus de 80 % de chances de gagner, par exemple avec un jeu très long et les atouts maîtres). "
        "Dans le doute, s'abstenir de surcoincher reste plus sûr.",
    ])

    encadre(
        doc,
        "**À retenir** : face à de bons joueurs, coinchez exigeant (**seuil 5 contre 80–90, "
        "4 contre 100–110, 3 contre 120+**, jamais sans Valet ni 9 avec ≤ 3 atouts). En FFB, "
        "valorisez les As extérieurs et exigez-en au moins un sur les cas limites."
    )


def section_capot(doc):
    titre(doc, "4. Le capot")
    paragraphe(
        doc,
        "Le capot rapporte 250 points (ou 410 en FFB), mais une chute coûte tout autant à la "
        "défense. Il n'est mathématiquement rentable que s'il réussit **au moins 3 à 4 fois sur 5** "
        "(environ 80 % en barème sec, et plus de 85 % en FFB) ; en dessous, assurer 120, 130 ou 140 "
        "rapporte davantage en moyenne."
    )

    titre(doc, "Un gisement réel, mais piégeux", 2)
    paragraphe(
        doc,
        "Sur un audit de **10 000 donnes actives**, près de **4,9 %** des manches se terminent par "
        "un capot non annoncé, et **3,6 %** restent des capots solides même lorsque la défense est "
        "prévenue et joue uniquement pour sauver un pli. Fait notable : **63 % de ces capots cachés** "
        "surviennent sur des contrats déjà hauts (120, 130 ou 140)."
    )

    titre(doc, "Pourquoi compter ses plis ne suffit pas", 2)
    paragraphe(
        doc,
        "Annoncer capot en additionnant simplement ses cartes maîtresses et les As promis par le "
        "partenaire mène à l'échec (entre 20 % et 32 % de réussite seulement lors de nos tests). "
        "Trois pièges expliquent ces chutes :"
    )
    puces(doc, [
        "**Les coupes adverses** : As-10-Roi d'une couleur ne font pas 3 plis si un adversaire "
        "coupe au 2e tour.",
        "**La communication** : l'As du partenaire ne couvre une perdante que si l'on peut lui "
        "donner la main dans la bonne couleur.",
        "**La mauvaise répartition d'atouts** : un 4e atout adverse peut casser un plan qui semblait "
        "imparable sur le papier.",
    ])

    titre(doc, "Les conseils pour la table", 2)
    puces(doc, [
        "**Compter ses perdantes**, et vérifier que chacune est couverte par une carte maîtresse "
        "du partenaire dans une couleur accessible.",
        "**Garder un pli de marge**, surtout lorsque l'adversaire a l'entame.",
        "**La forme de la main compte plus que le nombre d'As** : avec 5 atouts V-9 et As-10 "
        "troisième (deux couleurs absentes), on réussit 2 capots sur 3, contre 2 sur 5 avec deux As secs.",
    ])
    encadre(
        doc,
        "**À retenir** : on n'annonce jamais un capot sur un compte de plis théorique. "
        "On se demande : « chaque carte perdante de ma main est-elle réellement couverte, "
        "même si la défense attaque mon point faible dès le Pli 1 ? »"
    )
