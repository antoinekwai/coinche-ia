"""
rapport_ia.py
Partie II — Dans les coulisses de l'IA (Version 3.2 — BotChampionV9).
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
        "**Exigence statistique** : chaque comparaison porte sur 300 à 10 000 donnes miroirs "
        "neuves, accompagnée de son intervalle de confiance à 95 % (IC95 %).",
    ])


def section_construction_v8(doc):
    titre(doc, "9. Construction et certification de notre champion (V9)")
    paragraphe(
        doc,
        "Construire une IA performante à la coinche (jeu en équipe à information imparfaite avec "
        "enchères asymétriques) a demandé huit générations successives, chacune certifiée en "
        "duplicate contre la précédente :"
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
            ["BotChampionV8", "Jeu de la carte finalisé (Pli1Pro + garde-fou v2, Pli2Pro sur 250k donnes, "
             "Détective Hybride v5 / Belief v2 + Solveur C++17) et enchères simulées (Veto Coinche, 130+). "
             "+7,88 ± 4,73 pts (Sec) et +18,89 ± 10,51 pts (FFB) vs v6.1."],
            ["BotChampionV9 (Champion officiel)", "Jeu de la carte V8 + réseau dédié IA Enchères Pro "
             "(Double-Tête Standard/FFB, 150 000 décisions contrefactuelles, 0,3 ms/décision) sur les "
             "combats, 2e/3e tours, coinches et surcoinches, tout en conservant les ouvertures et "
             "1res réponses calmes (80–120) 100 % fidèles au Système v2."],
            ["Oracle exact", "Solveur minimax rétrograde à cartes ouvertes. Plafond théorique absolu."],
        ],
        largeurs=[4.3, 12.3],
        taille=9,
    )

    titre(doc, "Les quatre briques techniques de BotChampionV9", 2)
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
        "Deux principes clés assurent la convergence : la **canonisation de l'atout** (l'atout est "
        "toujours en couleur 0, multipliant par 4 les données utiles) et la perte d'**Avantage Centré** "
        "(on soustrait la moyenne des coups d'une même donne pour annuler la chance au tirage).",
        "**4. IA Enchères Pro (Double-Tête Standard / FFB en 0,3 ms)** : les ouvertures et 1res réponses "
        "calmes restent 100 % lisibles pour le partenaire humain (Système v2). Sur tous les combats, "
        "interventions, 2e/3e tours, coinches et surcoinches, un réseau entraîné sur **150 000 décisions "
        "contrefactuelles complètes** (anticipant les réactions et coinches adverses) choisit l'action "
        "maximisant la Marque Nette du barème actif (avec une marge de sécurité de +5 pts).",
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
            ["Garde-Fou v2 (Déf. As + ≥3 atouts)", "10 000 donnes", "+9,12 ± 8,28 pts sur donnes actives"],
            ["Pli2Pro (Pli 2 vs V4 fermé)", "5 000 donnes", "+1,21 ± 1,13 pts (219 V / 175 D)"],
            ["Jeu de la carte complet V7 (Pli 1–8 vs v6.1)", "500 donnes", "+6,40 ± 5,25 pts (+3,21 pts faits)"],
            ["IA Enchères Pro (marge 5 pts vs Système v2)", "3 000 donnes", "+17,23 ± 3,08 (Sec) / +32,40 ± 6,17 (FFB)"],
        ],
        largeurs=[6.8, 3.0, 6.8],
        taille=9,
    )

    titre(doc, "Certifications officielles : V8 vs v6.1, puis V9 vs V8", 2)
    tableau(
        doc,
        ["Duel certifié en duplicate", "Donnes", "Marque nette ± IC95 %", "W / L / D", "Certitude (p)"],
        [
            ["V8 vs v6.1 — Standard (Global)", "500", "+7,88 ± 4,73 pts", "74 / 36 / 390", "0,0004"],
            ["V8 vs v6.1 — FFB (Global)", "500", "+18,89 ± 10,51 pts", "180 / 105 / 215", "< 0,0001"],
            ["**V9 vs V8 — Standard (Global)**", "300", "**+19,40 ± 9,18 pts**", "117 / 91 / 92", "3,4 × 10⁻⁵"],
            ["**V9 vs V8 — FFB (Global)**", "300", "**+47,63 ± 20,09 pts**", "125 / 101 / 74", "3,4 × 10⁻⁶"],
            ["V9 vs V8 — FFB (Coinchées seules)", "77", "+84,61 ± 64,31 pts", "46 / 27 / 4", "0,0099"],
        ],
        largeurs=[5.6, 1.5, 3.8, 3.1, 2.6],
        taille=9,
    )
    paragraphe(
        doc,
        "Nuance scientifique : IA Enchères Pro ayant été entraîné face à des adversaires jouant le "
        "Système v2, une partie de son avance massive sur V8 provient de sa capacité à exploiter "
        "les rigidités de ce système en combat. Contre des adversaires humains adaptatifs, l'écart "
        "réel est plus modéré, mais sa supériorité sur les interventions, les coinches (~65 % de "
        "chutes pour 2× plus de coinches) et la discipline FFB (74,5 % de réussite) reste nette."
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
             "En version audacieuse, seuls 8/25 capots réussissent (32 %). En version stricte "
             "(85,7 % de réussite), la convention devient statistiquement neutre (−0,03 pt Sec, "
             "+0,34 pt FFB), la taxe sur les ouvertures naturelles à 110 compensant le gain."],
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
        "**Adversaires hors système** : le Détective Hybride v5 et IA Enchères Pro reposent sur "
        "des enchères de base rationnelles (Système v2) ; des bluffs extrêmes peuvent temporairement "
        "biaiser leurs estimations.",
        "**Psychologie de table** : les simulations optimisent l'espérance mathématique pure, sans "
        "modéliser les hésitations humaines ni l'adaptation à un adversaire donné.",
        "**Variantes locales** : le Tout-Atout, le Sans-Atout et les variantes de coupe ne sont "
        "pas couverts par cette version.",
    ])

    encadre(
        doc,
        "**Simulateur en ligne gratuit : https://coinche-ia.onrender.com**\n"
        "Affrontez **IA Rapide** (réseau V2 instantané) ou **Grand Maître (V9)** (IA Enchères Pro + "
        "Pli1Pro + Pli2Pro + Hybride v5 + C++17 Bitboard) en barème Standard (1 000 pts) ou Officiel FFB "
        "(1 500 pts), avec **Mode Professeur aligné**, conseils de Match Play et revue pli par pli.\n"
        "(Hébergement gratuit : réveil en ~30 secondes lors de la première visite.)"
    )
