"""
rapport.py
Générateur du rapport Word officiel 'La coinche au banc d'essai' (Version 3.3)
Structure étanche :
  - Préambule (règles étudiées & mode d'emploi)
  - PARTIE I  : Guide stratégique du joueur (ordre chronologique d'une donne, zéro jargon IA)
  - PARTIE II : Dans les coulisses de l'IA (architecture autoporteuse V10, validation, échecs, web)
  - ANNEXE    : Fiche mémo de table détachable
"""
import re

from rapport_annexe import annexe_fiche
from rapport_ia import (
    banniere_partie,
    section_architecture_v10,
    section_echecs_et_lecons,
    section_limites_et_simulateur,
    section_methode_et_genese,
)
from rapport_outils import nouveau_document
from rapport_s1 import page_titre, section_preambule
from rapport_s3 import section_mains
from rapport_s4 import section_annonces
from rapport_s5 import section_capot, section_coinche
from rapport_s7 import section_carte_intro, section_carte_suite
from rapport_s7_entame import section_entame_pli1
from rapport_s9 import section_bareme
from rapport_s10_match_play import section_match_play


def _renumeroter_chapitres(doc):
    """Renumérote automatiquement tous les titres de niveau 1 (1., 2., 3., ...)."""
    numero = 0
    for p in doc.paragraphs:
        if p.style and p.style.name == "Heading 1":
            match = re.match(r"^\s*\d+\.\s+(.*)$", p.text)
            if match:
                numero += 1
                p.text = f"{numero}. {match.group(1)}"


if __name__ == "__main__":
    doc = nouveau_document()
    page_titre(doc)
    section_preambule(doc)

    # =========================================================================
    # PARTIE I — LE GUIDE STRATÉGIQUE DU JOUEUR
    # =========================================================================
    section_mains(doc)             # 1. Ce que vaut une main
    section_annonces(doc)          # 2. Les annonces
    section_coinche(doc)           # 3. La coinche et la surcoinche
    section_capot(doc)             # 4. Le capot
    section_carte_intro(doc)       # 5. Le jeu de la carte et les conventions
    section_entame_pli1(doc)       #    5.1. Entame au Pli 1
    section_carte_suite(doc)       #    5.2. Plis suivants et conventions
    section_bareme(doc)            # 6. L'influence du barème (Sec vs FFB)
    section_match_play(doc)        # 7. La stratégie de Match Play (Bellman)

    # =========================================================================
    # PARTIE II — DANS LES COULISSES DE L'IA
    # =========================================================================
    banniere_partie(
        doc,
        "PARTIE II — DANS LES COULISSES DE L'IA",
        "Architecture autoporteuse de BotChampionV10, validation scientifique, pistes réfutées et simulateur",
    )
    section_architecture_v10(doc)       # 8. Architecture complète de BotChampionV10
    section_methode_et_genese(doc)      # 9. Méthodologie, genèse et certifications
    section_echecs_et_lecons(doc)       # 10. Pistes explorées et réfutées
    section_limites_et_simulateur(doc)  # 11. Limites actuelles et simulateur en ligne

    # =========================================================================
    # ANNEXE — FICHE MÉMO DE TABLE
    # =========================================================================
    doc.add_page_break()
    annexe_fiche(doc)

    _renumeroter_chapitres(doc)
    doc.save("rapport_coinche.docx")
    print("✅ rapport_coinche.docx créé avec succès (Version 3.3 — BotChampionV10) !")
