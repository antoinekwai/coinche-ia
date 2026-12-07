"""
rapport_ia.py
Partie II — Dans les coulisses de l'IA (Version 3.1).
Zéro syntaxe Markdown non supportée : uniquement du texte propre et **gras**.
"""
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor

from rapport_outils import BLEU, encadre, paragraphe, puces, tableau, titre


def banniere_partie(doc, numero_partie, sous_titre):
    doc.add_page_break()
    for _ in range(2):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(numero_partie)
    r.bold = True
    r.font.size = Pt(20)
    r.font.color.rgb = BLEU

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run(sous_titre)
    r2.italic = True
    r2.font.size = Pt(12)
    r2.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    doc.add_paragraph()


def section_methode_v3(doc):
    titre(doc, "8. Méthodologie scientifique : le duplicate")
    paragraphe(
        doc,
        "À la coinche, la chance de la distribution pèse lourdement. Pour comparer rigoureusement "
        "deux stratégies ou deux moteurs de jeu, chaque donne est jouée **deux fois en miroir "
        "parfait** (méthode du duplicate de bridge) : l'équipe A reçoit les cartes Nord/Sud à "
        "l'aller, puis l'équipe B reçoit exactement les mêmes cartes au retour. Le hasard de la "
        "donne s'annule mathématiquement ; seul le niveau de décision subsiste."
    )
    puces(doc, [
        "**Indicateur de vérité** : la **Marque Nette par donne** (+contrat si réussi, −contrat "
        "si chuté, ×2 si coinché, ×3 si surcoinché ; ou décompte complet FFB).",
        "**Exigence statistique** : chaque comparaison porte sur 500 à 10 000 donnes miroirs "
        "neuves, accompagnée de son intervalle de confiance à 95 % (IC95 %).",
    ])


def section_construction_v8(doc):
    titre(doc, "9. Construction et certification de BotChampionV8")
    paragraphe(
        doc,
        "Construire une IA performante à la coinche (jeu en équipe à information imparfaite avec "
        "enchères asymétriques) a nécessité plusieurs générations successives, chacune certifiée "
        "en duplicate contre la précédente :"
    )

    tableau(
        doc,
        ["Génération", "Architecture et rôle dans l'étude"],
        [
            ["Aléatoire & Règles", "Repères initiaux : coups légaux au hasard, puis heuristiques manuelles."],
            ["MC-Enchères", "Système v2 + Monte-Carlo 20 simulations dès le Pli 1 (niveau club moyen)."],
            ["IA Réseau V2", "Réseau MLP PyTorch (324 → 512 → 256 → 128 → 1). Jeu instantané en ~11 ms ; "
             "bon instinct d'entame, mais limité sur les fins de manche complexes."],
            ["Bot-MC-IA v6.1", "Ancien champion hybride à 2 étages : Plis 1–3 en IA V2 pure, puis Plis 4–8 "
             "en Monte-Carlo 40 simulations (Détective v3 + simulateur V2 avec mémoire du score)."],
            ["BotChampionV7", "Saut jeu de la carte à 3 étages : Pli 1 (Pli1Pro + garde-fou), Pli 2 (V4 fermé), "
             "Plis 3–8 (Hybride v4 + Solveur Exact C++17). +6,40 ± 5,25 pts nets et +3,21 pts faits vs v6.1."],
            ["BotChampionV8 (Champion officiel)", "Architecture complète : Pli 1 (Pli1Pro + garde-fou v2), "
             "Pli 2 (Pli2Pro sur 250k donnes), Plis 3–8 (Détective Hybride v5 / Belief v2 + Solveur Exact C++17 Bitboard) "
             "et enchères compétitives V8 (130+/Capot sécurisé, Surcoinche, Veto Coinche)."],
            ["Oracle exact", "Solveur minimax rétrograde à cartes ouvertes. Plafond théorique absolu."],
        ],
        largeurs=[4.3, 12.3],
        taille=9,
    )

    titre(doc, "Les 4 briques techniques de BotChampionV8", 2)
    puces(doc, [
        "**1. Solveur Exact C++17 Bitboard (×654 plus rapide)** : chaque main de 32 cartes est codée "
        "dans un entier 32 bits. Combiné à une table de transposition Zobrist (avec bornes exactes, "
        "inférieures et supérieures), à l'élagage des cartes équivalentes et au partage du cache "
        "entre coups d'un même monde, il valide **1 000/1 000 tests de parité** et résout 6 plis "
        "(Pli 3, 24 cartes) en **3,16 ms** contre 2,07 s en Python.",
        "**2. Détective Hybride v5 (Réseau Bayésien Belief v2 + Condition de Hall)** : un générateur "
        "sous contraintes exactes (Condition de Hall à 3 joueurs : **100,0 % de légalité** sur 8 000 "
        "mondes) est guidé par le réseau Belief v2 (entraîné sur 120 000 donnes avec atout canonisé, "
        "historique par joueur et défausses), puis filtré par cohérence d'enchères.",
        "**3. Deux réseaux dédiés aux Plis 1 et 2 (Pli1Pro et Pli2Pro)** : entraînés chacun sur "
        "**250 000 donnes actives** par apprentissage à cartes fermées sur la **Marque Nette pure**. "
        "Deux astuces clés assurent la convergence : la **canonisation de l'atout** (l'atout est "
        "toujours placé en couleur 0, ce qui multiplie par 4 les données utiles) et la perte "
        "d'**Avantage Centré** (on soustrait la moyenne des coups d'une même donne pour annuler "
        "le bruit de la chance au tirage). Pli1Pro inclut un garde-fou léger (+8 pts) ; Pli2Pro "
        "bat statistiquement V4 fermé de **+1,21 ± 1,13 pts** sur 5 000 donnes.",
        "**4. Enchères compétitives V8 (conventions 80–120 préservées)** : les ouvertures et réponses "
        "de base restent 100 % lisibles pour le partenaire humain. Les décisions extrêmes sont évaluées "
        "sur 40 mondes Hybride v5 à cartes fermées : **Veto Coinche** (bloque les coinches à < 58 % "
        "de chute : **+1,79 ± 1,39 pts** en Sec, **+3,69 ± 3,10 pts** en FFB), validation **130+ / "
        "Surcoinche** (**+0,81 ± 0,74 pts** en Sec) et **promotion Capot sécurisée** (exige ≥ 82 % "
        "de réussite simulée et +15 pts nets de gain).",
    ])

    titre(doc, "Évolution du Détective au Pli 3 (300 donnes actives)", 2)
    tableau(
        doc,
        ["Méthode", "Valet d'atout", "9 d'atout", "As hors atout", "MAE atouts", "Légalité", "10 mondes"],
        [
            ["Uniforme + Contraintes", "32,6 %", "37,7 %", "34,8 %", "1,222", "100,0 %", "4,2 ms"],
            ["Détective v3 (rejeu seul)", "65,5 %", "57,0 %", "46,3 %", "0,528", "99,8 %", "68,0 ms"],
            ["Belief v1 (neuronal seul)", "73,1 %", "57,6 %", "42,6 %", "0,752", "100,0 %", "4,6 ms"],
            ["Hybride v4 (Belief v1)", "77,1 %", "61,6 %", "47,7 %", "0,600", "100,0 %", "33,8 ms"],
            ["**Hybride v5 (Belief v2)**", "**81,8 %**", "**68,4 %**", "**51,4 %**", "**0,475**", "**100,0 %**", "**34,1 ms**"],
        ],
        largeurs=[4.0, 2.1, 1.9, 2.2, 2.0, 2.0, 2.4],
        taille=9,
    )
    paragraphe(
        doc,
        "Note méthodologique : Détective v3 et Belief v1 ont été mesurés sur un premier échantillon "
        "de 300 donnes actives (jeu V2), puis Hybride v4 et Hybride v5 comparés à jeu aligné sur "
        "300 donnes actives (Pli1Pro + Pli2Pro)."
    )


    titre(doc, "Contribution isolée de chaque brique (études d'ablation)", 2)
    tableau(
        doc,
        ["Brique isolée (vs référence précédente)", "Échantillon", "Gain mesuré (Marque Nette)"],
        [
            ["Pli1Pro Résiduel (Pli 1 vs V2)", "10 000 donnes", "+0,82 ± 0,77 pts (+1,85 sur ≥110/coinché)"],
            ["Assouplissement Garde-Fou v2 (Déf. As + ≥3 atouts)", "10 000 donnes", "+9,12 ± 8,28 pts sur donnes actives"],
            ["Pli2Pro (Pli 2 vs V4 fermé)", "5 000 donnes", "+1,21 ± 1,13 pts (219 V / 175 D)"],
            ["Jeu de la carte complet V7 (Pli 1–8 vs v6.1)", "500 donnes", "+6,40 ± 5,25 pts (+3,21 pts faits)"],
            ["Enchères — Veto Coinche (< 58 % chute)", "1 500 donnes", "+1,79 ± 1,39 pts (Sec) / +3,69 ± 3,10 (FFB)"],
            ["Enchères — 130+ réparé & Surcoinche (V8-Clean)", "2 500 donnes", "+0,81 ± 0,74 pts (Sec) / +1,41 ± 1,52 (FFB)"],
        ],
        largeurs=[6.8, 3.0, 6.8],
        taille=9,
    )


    titre(doc, "Certification officielle : BotChampionV8 vs Bot-MC-IA v6.1", 2)
    paragraphe(
        doc,
        "Sur **500 donnes miroir neuves (1 000 manches) par barème**, BotChampionV8 surclasse "
        "statistiquement l'ancien champion v6.1 sur **tous les segments** (p ≤ 0,0046 partout), "
        "pour une latence moyenne mesurée de **~90 ms par coup** :"
    )
    tableau(
        doc,
        ["Barème et segment", "n", "Marque nette V8 ± IC95 %", "W / L / D", "Certitude (p)"],
        [
            ["**Standard — Global**", "500", "**+7,88 ± 4,73 pts**", "74 / 36 / 390", "0,0004"],
            ["Standard — 80–100 calmes", "221", "+9,73 ± 5,76 pts", "35 / 13 / 173", "0,0024"],
            ["Standard — ≥ 110 ou coinchés", "274", "+10,40 ± 7,83 pts", "52 / 26 / 196", "0,0046"],
            ["Standard — Coinchés seuls", "85", "**+25,82 ± 20,33 pts**", "35 / 13 / 37", "0,0024"],
            ["**FFB — Global**", "500", "**+18,89 ± 10,51 pts**", "180 / 105 / 215", "< 0,0001"],
            ["FFB — 80–100 calmes", "221", "+23,62 ± 13,25 pts", "97 / 53 / 71", "0,0004"],
            ["FFB — ≥ 110 ou coinchés", "274", "+25,05 ± 17,36 pts", "96 / 55 / 123", "0,0011"],
            ["FFB — Coinchés seuls", "85", "**+61,65 ± 46,52 pts**", "38 / 15 / 32", "0,0025"],
        ],
        largeurs=[4.8, 1.3, 4.4, 3.3, 2.8],
        taille=9,
    )


def section_echecs_et_lecons(doc):
    titre(doc, "10. Ce que nous avons testé et qui a échoué")
    paragraphe(
        doc,
        "En recherche expérimentale, les pistes réfutées sont aussi instructives que les succès : "
        "elles écartent les fausses bonnes idées et éclairent la physique réelle du jeu."
    )
    tableau(
        doc,
        ["Piste testée", "Résultat mesuré", "Leçon scientifique"],
        [
            ["Superviser les Plis 1–2 par l'Oracle cartes ouvertes",
             "−1,74 ± 3,13 pts (pur)\n−1,11 ± 2,52 pts (résiduel)",
             "**Piège de la Strategy Fusion** : même lorsque le regret baisse face à l'Oracle, "
             "le réseau apprend des coups « télépathiques » qui échouent à cartes fermées."],
            ["SO-ISMCTS en C++ pur au Pli 1 (4 000 itérations, 6,5 ms)",
             "−7,03 ± 6,34 pts vs V2",
             "Corrige les bévues évidentes, mais des playouts heuristiques rapides restent trop "
             "rustiques face à un réseau entraîné sur des centaines de milliers de donnes."],
            ["Convention Capot à l'ouverture (110 = As opposés, 120 = As même couleur)",
             "−1,47 ± 1,11 pts (Sec)\n−2,50 ± 2,12 pts (FFB)",
             "Seulement 8/25 capots réussis (32 %) : savoir que le partenaire a l'As manquant "
             "ne garantit ni l'absence de coupe ni la communication, tout en déplaçant 8,5 % "
             "d'ouvertures naturelles à 110."],
            ["Signaux de défausse forcés (non concertés)",
             "−1,5 ± 1,6 pts",
             "À 8 cartes par main, sacrifier une garde pour envoyer un signal coûte plus cher "
             "que l'information transmise."],
        ],
        largeurs=[4.8, 3.6, 8.2],
        taille=9,
    )


def section_limites_et_simulateur(doc):
    titre(doc, "11. Limites de l'étude et simulateur en ligne")
    puces(doc, [
        "**Adversaires hors système** : le Détective Hybride v5 suppose une table annonçant "
        "rationnellement (Système v2) ; des bluffs extrêmes peuvent temporairement biaiser ses estimations.",
        "**Psychologie de table** : les simulations optimisent l'espérance mathématique pure, sans "
        "modéliser les hésitations humaines ni l'adaptation à un adversaire donné.",
        "**Variantes locales** : le Tout-Atout, le Sans-Atout et les variantes de coupe ne sont "
        "pas couverts par cette version.",
    ])

    encadre(
        doc,
        "**Simulateur en ligne gratuit : https://coinche-ia.onrender.com**\n"
        "Affrontez **IA Rapide** (réseau V2 instantané) ou **Grand Maître (V8)** (Pli1Pro + Pli2Pro + "
        "Hybride v5 + C++17 Bitboard + Enchères V8) en barème Standard (1 000 pts) ou Officiel FFB "
        "(1 500 pts), avec **Mode Professeur aligné sur V8**, conseils de Match Play et revue pli par pli.\n"
        "(Hébergement gratuit : réveil en ~30 secondes lors de la première visite.)"
    )
