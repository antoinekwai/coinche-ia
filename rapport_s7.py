"""
rapport_s7.py
Chapitre Jeu de la carte — Version 3.1 (ordre chronologique : Pli 1 puis Plis suivants).
"""
from rapport_outils import encadre, paragraphe, puces, tableau, titre


def section_carte_intro(doc):
    titre(doc, "5. Le jeu de la carte et les conventions")
    paragraphe(
        doc,
        "En barème « contrat sec », bien jouer la carte vise un objectif unique : **faire basculer "
        "l'issue du contrat**. Faire 115 points au lieu de 90 sur un 80 ne rapporte rien de plus, "
        "alors que faire 81 points au lieu de 80 renverse totalement la marque. En barème FFB, "
        "chaque dizaine compte aussi, mais la chute reste l'événement dominant."
    )


def section_carte_suite(doc):
    titre(doc, "5.2. Les plis suivants : où se perdent réellement les contrats ?", 2)
    paragraphe(
        doc,
        "En comparant le jeu de haut niveau à cartes fermées face au jeu parfait à cartes ouvertes, "
        "nous avons mesuré à quel pli précis survient la première erreur fatale qui rend un contrat "
        "définitivement infaisable :"
    )

    tableau(
        doc,
        ["Moment du premier décrochage fatal", "Part des donnes perdues", "Coût moyen de l'erreur"],
        [
            ["Pli 1 (Entame de la donne)", "41,7 %", "−14,1 points"],
            ["Pli 2 (Premier retour / Deuxième pli)", "20,0 %", "−18,2 points (la plus chère)"],
            ["Pli 3", "13,3 %", "−11,8 points"],
            ["Pli 4", "8,3 %", "−11,0 points"],
            ["Plis 5 à 7", "1,7 %", "quasi zéro divergence"],
            ["Égalité jusqu'au bout (départage au dix de der)", "15,0 %", "0 point (aucune faute)"],

        ],
        largeurs=[6.8, 4.4, 5.4],
    )
    encadre(
        doc,
        "**Enseignement capital pour la table** : **62 % du sort d'une donne se joue aux "
        "Plis 1 et 2**. Contrairement à une idée reçue, les fautes décisives ne se produisent "
        "pas en fin de manche, mais dès l'entame et le premier retour de main."
    )
    paragraphe(
        doc,
        "**Prudence de lecture :** cette comparaison est mesurée contre un jeu parfait à **cartes "
        "ouvertes** (l'Oracle, qui voit les 4 mains). Une fraction de ces décrochages correspond donc "
        "à des coups impossibles à deviner sans voir les 4 mains : le chiffre mesure l'écart avec "
        "la perfection, pas une faute évitable par un joueur attentif."
    )

    titre(doc, "Le mythe de la purge aveugle au Pli 2", 2)
    paragraphe(
        doc,
        "Forcer systématiquement le camp d'attaque à rejouer atout au Pli 2 tant que la défense "
        "n'est pas purgée détruit le score : **la marque s'effondre de −53,7 points par donne** "
        "(taux de succès divisé par deux, de 46 % à 26 %). Le jeu d'élite ne purge au Pli 2 que "
        "dans environ **59 % des cas** ; dans les 41 % restants, affranchir une couleur extérieure "
        "ou conserver son contrôle d'atout est supérieur."
    )

    titre(doc, "Conventions utiles à la table", 2)
    puces(doc, [
        "**Départage de séquence maîtresse (As-10)** : en attaque, sur une défausse où le pli "
        "est garanti à notre camp, défausser impérativement **la plus haute carte** d'une séquence "
        "maîtresse (l'As depuis As-10, ou le 10 depuis 10-Roi si l'As est tombé). Cela garantit "
        "au preneur que la carte suivante est affranchie, à coût nul. En défense sur pli perdu, "
        "jeter la plus basse pour sauver 1 point.",
        "**Déduction légale de la Belote** : dès qu'un joueur annonce Belote en posant le Roi ou "
        "la Dame d'atout, son deuxième honneur est garanti. Compter cet atout connu permet souvent "
        "de savoir avec 1 à 2 plis d'avance que la défense est purgée.",
        "**Signaux de défausse forcés** : à 8 cartes par main, sacrifier une garde uniquement pour "
        "appeler une couleur coûte en moyenne −1,5 ± 1,6 pt. Mieux vaut privilégier la protection "
        "de sa main et réserver les appels aux choix sans coût.",
    ])
