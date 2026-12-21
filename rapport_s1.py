"""
rapport_s1.py
Page de titre et Préambule (règles étudiées & mode d'emploi) — Version 3.3.
"""
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor

from rapport_outils import BLEU, encadre, paragraphe, puces, tableau, titre


def page_titre(doc):
    for _ in range(5):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("La coinche au banc d'essai")
    r.bold = True
    r.font.size = Pt(28)
    r.font.color.rgb = BLEU

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run(
        "Ce que des centaines de milliers de donnes simulées nous apprennent\n"
        "sur les annonces, la coinche, l'entame, le jeu de la carte et la gestion du score"
    )
    r2.italic = True
    r2.font.size = Pt(13)

    for _ in range(7):
        doc.add_paragraph()

    p3 = doc.add_paragraph()
    p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r3 = p3.add_run("Kwai")
    r3.bold = True
    r3.font.size = Pt(13)

    p4 = doc.add_paragraph()
    p4.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r4 = p4.add_run("Guide stratégique & coulisses scientifiques — Version 3.3")
    r4.font.size = Pt(10)
    r4.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    doc.add_page_break()


def section_preambule(doc):
    titre(doc, "Préambule : règles étudiées et mode d'emploi")
    paragraphe(
        doc,
        "La belote coinchée connaît de nombreuses variantes de table. Pour que chaque chiffre "
        "de ce document soit sans ambiguïté, le tableau ci-dessous fixe le **cadre exact des "
        "règles** sur lequel reposent toutes nos analyses."
    )

    tableau(
        doc,
        ["Paramètre", "Règle appliquée dans cette étude"],
        [
            ["Jeu et couleurs", "32 cartes, 4 couleurs d'atout uniquement (pas de Tout-Atout ni de Sans-Atout)."],
            ["Enchères", "De 80 à 160 par paliers de 10, Capot à 250. Coinche (×2) et Surcoinche (×3)."],
            ["Jeu à l'atout", "Obligation de fournir et de monter à l'atout, même si le partenaire est maître ; si l'on ne peut pas monter, on fournit un atout plus faible."],
            ["Coupe sur couleur demandée", "Si l'adversaire est maître, obligation de couper (et de surcouper si possible ; sous-coupe obligatoire sinon). Si le partenaire est maître, aucune obligation de couper."],
            ["Belote-Rebelote", "20 points (Roi + Dame d'atout), qui comptent pour atteindre le contrat."],
            ["Dix de Der", "10 points attribués au camp qui remporte le 8e et dernier pli (total de 162 pts)."],
            ["Barème Standard (« Contrat sec »)", "Partie en 1 000 pts. Si le contrat réussit, l'attaque marque sa valeur ; s'il chute, la défense marque la valeur du contrat (×2 si coinché, ×3 si surcoinché)."],
            ["Barème Officiel FFB", "Partie en 1 500 pts. Points de cartes arrondis à la dizaine (somme = 160, le Dix de Der tranche les scores en 5) + contrat si réussi ; 160 + contrat à la défense en cas de chute."],
        ],
        largeurs=[4.8, 11.8],
        taille=9,
    )

    titre(doc, "Comment lire ce document", 2)
    puces(doc, [
        "**Partie I — Le guide stratégique du joueur** : tout ce qui s'applique directement à la "
        "table, dans l'ordre naturel d'une donne (valeur d'une main, annonces, coinche, capot, "
        "entame au Pli 1, plis suivants, barème FFB et gestion du score en fin de match).",
        "**Partie II — Dans les coulisses de l'IA** : le protocole scientifique (donnes en duplicate), "
        "la construction de notre champion virtuel, les pistes testées qui ont échoué et le simulateur en ligne.",
        "**Annexe** : une fiche mémo détachable de 2 pages regroupant les grilles et règles de table.",
    ])

    encadre(
        doc,
        "**Lire un écart statistique** : les gains sont exprimés en **points de marque nette par donne**, "
        "suivis de leur marge d'erreur à 95 % (exemple : **+8,7 ± 1,2 pts**). Tant que la marge ne "
        "recouvre pas zéro, l'avantage est statistiquement établi. En ordre de grandeur, un match en "
        "1 000 pts dure environ 10 donnes (+10 pts/donne ≈ +100 pts par match)."
    )
    doc.add_page_break()
