"""
rapport_s5.py
Chapitres La coinche et Le capot — Version 3.1 (100 % joueur, contradictions levées).
"""
from rapport_outils import encadre, paragraphe, puces, tableau, titre


def section_coinche(doc):
    titre(doc, "3. La coinche et la surcoinche")
    paragraphe(
        doc,
        "Pour décider de coincher sans tomber dans l'excès ni la timidité, nous avons traduit "
        "en formule simple la **force défensive** d'une main dans l'atout adverse :"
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
        "**Règle de base** : on coinche dès que la force atteint **4 contre un contrat à 80**, "
        "avec 1 point de moins tous les 20 points d'enchère (3 contre un 100, 2 contre un 120). "
        "Exemples contre 80 : V + 9 + un petit atout (2 + 1 + 1 = 4), ou V + R + deux petits "
        "atouts (2 + 1 + 1 = 4)."
    )

    titre(doc, "Validation du seuil 4", 2)
    tableau(
        doc,
        ["Seuil de force (contre un 80)", "Écart contre le seuil 4"],
        [
            ["3 (plus agressif)", "−4,7 ± 1,7 pts"],
            ["4", "référence"],
            ["5 (plus prudent)", "−5,9 ± 1,2 pts"],
            ["6", "−9,2 ± 1,3 pts"],
        ],
        largeurs=[8.5, 6.0],
    )
    puces(doc, [
        "**Cette coinche rapporte +8,7 ± 1,2 points par donne** par rapport à une coinche très rare.",
        "**3 contrats coinchés sur 4 chutent (77 %)** : une coinche est rentable dès que plus de "
        "la moitié des contrats coinchés chutent.",
        "**Attention aux As seuls** : intégrer les As extérieurs dans la formule de coinche "
        "n'apporte aucun gain (0,0 ± 1,6 pt). Les As se font couper ; ce sont les atouts qui "
        "font chuter les contrats.",
        "**La surcoinche (×3)** : passer de ×2 à ×3 expose à une chute massive. Elle n'est "
        "rentable que lorsque la réussite du contrat reste quasi certaine malgré la coinche adverse "
        "(plus de 80 % de chances de gagner, par exemple avec un jeu très long et les atouts maîtres). "
        "Dans le doute, s'abstenir de surcoincher reste plus sûr.",
    ])

    encadre(
        doc,
        "**À retenir** : on coinche sur les atouts, pas sur les As (seuil 4 contre 80, 3 contre 100, "
        "2 contre 120). On ne surcoinche que sur une quasi-certitude de gain."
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
