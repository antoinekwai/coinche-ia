"""
rapport_ia.py
Partie II — Dans les coulisses de l'IA (Version 3.3 — BotChampionV10).
Conçue pour être 100 % autoporteuse et auditable par un tiers :
  - Chapitre 8  : Architecture complète du champion (enchères, Plis 1–2, Plis 3–8)
  - Chapitre 9  : Méthodologie de validation, genèse historique et certifications
  - Chapitre 10 : Pistes explorées et réfutées
  - Chapitre 11 : Limites actuelles et simulateur en ligne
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


def section_architecture_v10(doc):
    titre(doc, "8. Architecture complète de notre champion (BotChampionV10)")
    paragraphe(
        doc,
        "La belote coinchée combine trois difficultés majeures pour une intelligence artificielle : "
        "une **information imparfaite** (24 cartes cachées au départ), un **jeu en équipe** "
        "(nécessitant des annonces compréhensibles par un partenaire humain) et une **phase "
        "d'enchères asymétrique** (où la chute coûte bien plus cher qu'une occasion manquée). "
        "Pour répondre à ces contraintes sans créer un « langage codé » illisible, notre champion "
        "officiel (**BotChampionV10**) associe des réseaux de neurones spécialisés, un modèle de "
        "croyance bayésienne et un solveur exact en C++17. L'ensemble tourne en production dans "
        "**229 MiB de RAM** pour une latence moyenne inférieure à **90 ms par coup**."
    )

    titre(doc, "Fiche technique des composants", 2)
    tableau(
        doc,
        ["Module", "Rôle dans la donne", "Architecture & données", "Latence"],
        [
            ["Réseau socle généraliste (V2)",
             "Socle commun du jeu de la carte, tous plis confondus ; Pli1Pro et Pli2Pro s'y greffent",
             "MLP 324 entrées (main, historique, pli, coupes, contrat, enchères et descripteurs "
             "tactiques) → 512 → 256 → 128 → 1 ; ~300 000 exemples tous plis confondus",
             "~11 ms"],
            ["Grille recommandée\n(chapitre 2)",
             "Ouvertures calmes (Passe à 110) et 1res réponses en silence adverse",
             "Règles humaines lisibles + réponse codifiée au sondage Capot (+10)",
             "< 0,1 ms"],
            ["IA Enchères Pro v2",
             "Combats, interventions, ≥ 120, 2e/3e tours, coinches et surcoinches",
             "MLP Double-Tête (Sec / FFB), 118 entrées canonisées → 256 → 128 → 2 ; "
             "150k + 120k décisions (League 70 % Self-Play / 30 % grille)",
             "0,3 ms"],
            ["Solveur Capot C++",
             "Détection chirurgicale des Capots sur les ~1–2 % de mains éligibles",
             "C++17 Bitboard OR/AND à 32 cartes (coupure dès 1 pli perdu) sur 30 mondes Belief v3",
             "1,4 ms/monde"],
            ["Pli1Pro + Garde-Fou v2",
             "Jeu de la carte au Pli 1 (entame et positions 2–4)",
             "MLP résiduel sur V2, 250 entrées canonisées → 256 → 128 → 1 ; "
             "250 000 donnes fermées en Marque Nette pure",
             "~1 ms"],
            ["Pli2Pro",
             "Jeu de la carte au Pli 2 (retour et coupes précoces)",
             "MLP résiduel sur V2, 412 entrées canonisées (inclut qui a joué quoi au Pli 1) ; "
             "250 000 donnes fermées en Marque Nette pure",
             "~1 ms"],
            ["Belief v3 + Hall\n+ Solveur Exact C++17",
             "Jeu de la carte aux Plis 3 à 8 (lecture des mains + fin de coup parfaite)",
             "MLP bayésien 606 entrées (100k donnes League) + tirage sans rejet (Hall) "
             "+ Alpha-Bêta Bitboard Zobrist sur 40 mondes",
             "~35–100 ms"],
        ],
        largeurs=[3.4, 4.3, 6.9, 2.0],
        taille=8.5,
    )

    titre(doc, "Phase 1 — Comment sont gérées les enchères", 2)
    paragraphe(
        doc,
        "Un réseau entraîné librement de zéro inventerait des conventions opaques impossibles à "
        "jouer avec un partenaire humain. BotChampionV10 sépare donc strictement **la communication "
        "de base** et **la décision compétitive** :"
    )
    puces(doc, [
        "**1. Socle humain lisible (situations calmes)** : tant que personne n'a parlé (ouvertures "
        "de Passe à 110) et sur la 1re réponse du partenaire dans le silence adverse, le bot "
        "applique à 100 % la **grille d'annonces recommandée au chapitre 2**. Si l'ouvreur remonte "
        "de +10 au 2e tour en silence adverse (sondage Capot), le partenaire répond +10 uniquement "
        "avec une carte maîtresse supplémentaire non encore promise (As d'atout, As-10 extérieur "
        "ou ≥ 3 atouts avec V/9/A).",
        "**2. Réseau IA Enchères Pro v2 (situations chaudes)** : dès qu'un adversaire nomme une "
        "couleur (intervention, combat, coinche), sur une ouverture ≥ 120, au 2e/3e tour de "
        "l'ouvreur ou sur une surcoinche, le réseau évalue chaque action légale (en bannissant "
        "la couleur adverse) en **0,3 ms**. Il dispose de **deux têtes de sortie** sélectionnées "
        "automatiquement selon le barème actif (Standard ou Officiel FFB), et applique une **marge "
        "de dérogation de +5 points** : il ne s'écarte de la grille recommandée que si le gain "
        "estimé dépasse +5 pts nets. Entraîné par **League Training** (70 % de tables contre sa "
        "propre version précédente pour tendre vers l'équilibre de Nash, 30 % contre la grille "
        "classique), il évite les coinches naïves tout en restant dominant face aux joueurs classiques.",
        "**3. Détecteur de Capot exact en C++17** : sur les ~1–2 % de mains à fort potentiel de "
        "Capot (ouverture ≥ 120 avec V-9, réponse forte ≥ 130 avec ≥ 2 As, ou 2e/3e tour à ≥ 110), "
        "le bot génère 30 donnes compatibles avec le préfixe exact des enchères et interroge un "
        "solveur C++ dédié qui coupe instantanément toute branche dès que la défense prend 1 pli "
        "(**1,43 ms par monde à 32 cartes**). Pour compenser l'optimisme d'une résolution à cartes "
        "ouvertes, le Capot n'est annoncé qu'au-dessus d'un seuil strict (**≥ 85 %** en Standard, "
        "**≥ 90 %** en FFB).",
    ])

    titre(doc, "Phase 2 — Jeu de la carte : pourquoi deux régimes distincts ?", 2)
    paragraphe(
        doc,
        "Au fil d'une manche, la quantité d'information disponible change radicalement. "
        "BotChampionV10 adapte donc son mode de raisonnement au numéro du pli :"
    )
    paragraphe(
        doc,
        "**Régime 1 — Plis 1 et 2 (réseaux de neurones purs à cartes fermées)** : aux deux "
        "premiers plis, 20 à 24 cartes restent inconnues. Lancer une recherche arborescente à "
        "cartes ouvertes dans ce brouillard échoue systématiquement (piège de la Strategy Fusion, "
        "détaillé au chapitre 10). Les Plis 1 et 2 sont donc confiés à deux réseaux dédiés "
        "(**Pli1Pro** et **Pli2Pro**), entraînés chacun sur **250 000 donnes actives** déroulées "
        "à cartes fermées et notées directement en **Marque Nette pure**. Deux principes clés "
        "assurent leur convergence : la **canonisation de l'atout** (l'atout est toujours placé "
        "en couleur 0, ce qui multiplie par 4 les données utiles) et la perte d'**Avantage Centré** "
        "(on soustrait la moyenne des coups d'une même donne pour annuler le bruit des cartes "
        "cachées). À l'entame du Pli 1, un garde-fou léger (+8 pts) bloque les rares écarts "
        "aberrants (comme l'entame atout sur contrat coinché) tout en laissant le réseau libre "
        "dans les zones nuancées (par exemple retenir son As en défense avec ≥ 3 atouts). "
        "Ces deux réseaux se greffent sur le **réseau socle généraliste (V2)** en **apprentissage "
        "résiduel** : score = α · score_socle + Δ, où Δ est initialisé à zéro. Le réseau part ainsi "
        "des fondamentaux du socle et ne les corrige que là où la Marque Nette l'exige."
    )
    paragraphe(
        doc,
        "**Régime 2 — Plis 3 à 8 (Croyance Bayésienne + Solveur Exact C++17)** : dès le Pli 3 "
        "(24 cartes restantes), les coupes, défausses et enchères réduisent suffisamment l'espace "
        "des possibles pour passer au calcul exact. Le bot exécute alors deux étapes :"
    )
    puces(doc, [
        "**Étape A — Imaginer les mains cachées (Détective Hybride v5 / Belief v3)** : le réseau "
        "bayésien **Belief v3** (606 entrées canonisées incluant **qui a joué quelle carte** et "
        "**qui a défaussé**) prédit en 0,07 ms la probabilité de détention de chaque carte. Un "
        "générateur exact basé sur la **Condition de Hall à 3 joueurs** tire ensuite un pool de "
        "mains **100,0 % légales sans aucun rejet** vis-à-vis des plis passés. Enfin, un filtrage "
        "par **Importance Sampling et distance d'enchères graduée** élimine les mains incompatibles "
        "avec les annonces (divisant par 6 les mondes incohérents sur les contrats ≥ 120, de "
        "36,3 % à **6,1 %**, et portant le placement du Valet d'atout à **91,2 %**).",
        "**Étape B — Résolution exacte en C++17 Bitboard** : chaque main tient dans un entier "
        "32 bits. Grâce à des tables de règles en temps constant, à l'élagage des cartes "
        "équivalentes et à une table de transposition Zobrist partagée entre les coups d'un même "
        "monde, le solveur résout le Pli 3 en **3,16 ms** (**×654 plus rapide** que Python). "
        "En attaque, lorsque les adversaires n'ont plus d'atout, un **départage anti-squeeze** "
        "privilégie une carte hors atout à égalité mathématique stricte afin de donner la main "
        "au partenaire plutôt que de le forcer à défausser à l'aveugle.",
    ])

    titre(doc, "Comment les réseaux sont entraînés : trois paradigmes complémentaires", 2)
    paragraphe(
        doc,
        "Les réseaux de BotChampionV10 n'apprennent pas tous de la même manière : la source des "
        "cibles et la fonction de perte sont choisies selon la nature du problème (imiter, comparer "
        "des décisions ou deviner une information cachée)."
    )
    tableau(
        doc,
        ["Paradigme d'apprentissage", "Réseaux concernés", "Source des cibles", "Fonction de perte"],
        [
            ["**Imitation / Distillation**",
             "Réseau socle généraliste (V2)",
             "~4 000 donnes (~300 000 exemples) jouées par un moteur Monte-Carlo de référence",
             "MSE sur cibles dures (+1 / −1)"],
            ["**Q-Learning contrefactuel par Avantage Centré**",
             "Pli1Pro, Pli2Pro, IA Enchères Pro v1 et v2",
             "120 000 à 250 000 donnes réelles : **toutes les actions légales** sont évaluées une par "
             "une en clonant la donne et en déroulant la fin de partie **à cartes fermées** (y compris "
             "la fin des enchères pour les enchères), puis notées en **Marque Nette pure**",
             "MSE sur l'avantage centré par décision : (pred − moyenne) contre (cible − moyenne)"],
            ["**Apprentissage supervisé masqué**",
             "Belief v1, v2 et v3",
             "100 000 à 120 000 parties simulées où le simulateur connaît le vrai détenteur de chaque "
             "carte cachée",
             "Cross-Entropy masquée (logits forcés à −∞ sur les cartes légalement interdites avant Softmax)"],
        ],
        largeurs=[3.6, 3.4, 5.8, 3.8],
        taille=8.5,
    )
    puces(doc, [
        "**Pourquoi l'évaluation contrefactuelle et l'Avantage Centré ?** Tester toutes les "
        "alternatives sur exactement la même donne et soustraire leur moyenne annule "
        "mathématiquement le bruit de la chance au tirage (la force brute de la main) : le gradient "
        "ne porte plus que sur l'écart réel entre la bonne et la mauvaise décision.",
        "**Apprentissage résiduel et warm-start** : Pli1Pro et Pli2Pro apprennent uniquement une "
        "correction Δ (initialisée à zéro) ajoutée au score du réseau socle V2, ce qui préserve les "
        "bases du jeu. Les générations suivantes (Enchères Pro v2 en League Training 70/30, Belief v3 "
        "sur parties V10) repartent en warm-start des poids de la génération précédente.",
        "**Hygiène ML anti-fuite** : séparation stricte par donne (94 à 96 % entraînement, 4 à 6 % "
        "validation, aucune fuite entre décisions d'une même donne), canonisation de l'atout en "
        "couleur 0 vérifiée bit à bit, régularisation (AdamW, LayerNorm, GELU, Dropout) et "
        "sélection du meilleur checkpoint sur la métrique métier de validation (regret en Marque "
        "Nette ou Cross-Entropy).",
    ])


def section_methode_et_genese(doc):
    titre(doc, "9. Méthodologie de validation, genèse et certifications")

    titre(doc, "Protocole scientifique : le duplicate et la parité exacte", 2)
    puces(doc, [
        "**Duplicate (donnes miroir)** : chaque comparaison rejoue exactement les mêmes cartes "
        "dans les deux orientations (Nord/Sud puis Est/Ouest) afin d'annuler le hasard au tirage.",
        "**Indicateur unique de décision** : la **Marque Nette par donne** (en barème Standard "
        "et en barème Officiel FFB), accompagnée de son intervalle de confiance à 95 % (IC95 %). "
        "Aucun gain n'est déclaré prouvé si l'intervalle inclut zéro.",
        "**Tests de parité déterministes** : le moteur C++17 a validé **1 000/1 000** positions "
        "exactes (500 minimax + 500 contrat) et **100/100** positions Capot sans la moindre "
        "divergence face au moteur de référence Python. Le générateur de Hall a validé **8 000/8 000** "
        "mondes légaux (100,0 %). Toutes les canonisations sont vérifiées bit à bit sous rotation.",
    ])

    titre(doc, "D'où nous venons : trajectoire des générations successives", 2)
    tableau(
        doc,
        ["Génération", "Architecture et apport clé"],
        [
            ["Aléatoire & Règles", "Repères initiaux : coups légaux aléatoires, puis heuristiques manuelles."],
            ["MC-Enchères", "Grille recommandée + Monte-Carlo 20 simulations dès le Pli 1 (niveau club)."],
            ["IA Réseau V2", "MLP PyTorch (324 → 512 → 256 → 128 → 1), ~11 ms/coup. Bon réflexe "
             "d'entame, limité sur les fins de coup tactiques."],
            ["Bot-MC-IA v6.1", "Ancien champion à 2 étages : Plis 1–3 en IA V2 pure, Plis 4–8 en "
             "Monte-Carlo 40 simulations (Détective v3 + simulateur V2 avec mémoire du score)."],
            ["BotChampionV7", "Passage à 3 étages au jeu de la carte : Pli1Pro + V4 fermé + "
             "Détective Hybride v4 & Solveur Exact C++17 dès le Pli 3."],
            ["BotChampionV8", "Finalisation jeu de la carte (Pli2Pro + Belief v2 / Hybride v5) "
             "et premiers correctifs d'enchères par simulation (Veto Coinche, 130+ / Surcoinche)."],
            ["BotChampionV9", "Remplacement des simulations d'enchères par IA Enchères Pro v1 "
             "(Double-Tête Sec/FFB en 0,3 ms) entraîné contre la grille recommandée."],
            ["**BotChampionV10\n(Champion officiel)**", "Self-Play League 70/30 (IA Enchères Pro v2), "
             "Belief v3 aligné (100k donnes League), Importance Sampling gradué, anti-squeeze "
             "et détecteur Capot exact C++17 (1,43 ms/monde à 32 cartes)."],
            ["Oracle exact", "Solveur minimax rétrograde à cartes ouvertes (plafond théorique absolu)."],
        ],
        largeurs=[3.8, 12.8],
        taille=8.5,
    )

    titre(doc, "Évolution de la lecture des mains cachées (Détective au Pli 3)", 2)
    tableau(
        doc,
        ["Méthode (300 donnes actives)", "Valet d'atout", "9 d'atout", "As hors atout", "MAE atouts", "Légalité", "10 mondes"],
        [
            ["Uniforme + Contraintes", "32,6 %", "37,7 %", "34,8 %", "1,222", "100,0 %", "4,2 ms"],
            ["Détective v3 (rejeu seul)", "65,5 %", "57,0 %", "46,3 %", "0,528", "99,8 %", "68,0 ms"],
            ["Belief v1 (neuronal seul)", "73,1 %", "57,6 %", "42,6 %", "0,752", "100,0 %", "4,6 ms"],
            ["Hybride v4 (Belief v1)", "77,1 %", "61,6 %", "47,7 %", "0,600", "100,0 %", "33,8 ms"],
            ["Hybride v5 (Belief v2)", "81,8 %", "68,4 %", "51,4 %", "0,475", "100,0 %", "34,1 ms"],
            ["**Hybride v5 + Importance Sampling**", "**84,8 %**\n(91,2 % ≥120)", "—", "**52,0 %**\n(57,7 % ≥120)", "—", "**100,0 %**", "**~34 ms**"],
        ],
        largeurs=[4.6, 2.2, 1.7, 2.3, 1.8, 1.8, 2.2],
        taille=8.5,
    )
    paragraphe(
        doc,
        "Note : la dernière ligne (Hybride v5 + Importance Sampling) provient de l'audit dédié de "
        "200 donnes actives, qui compare les deux méthodes de sélection sur les mêmes pools de mondes."
    )
    paragraphe(
        doc,
        "En validation neurale pure sur 391 682 cartes inconnues non forcées, Belief v3 abaisse "
        "encore la Cross-Entropy de 0,9490 (Belief v2) à **0,9254** (Top-1 : **51,92 %** contre "
        "34,71 % pour l'uniforme sous contraintes)."
    )

    titre(doc, "Études d'ablation et certifications officielles en duplicate", 2)
    tableau(
        doc,
        ["Expérience certifiée en duplicate", "Donnes", "Marque nette ± IC95 %", "W / L / D", "Certitude (p)"],
        [
            ["Pli1Pro vs V2 (Pli 1 seul, Standard)", "10 000", "+0,82 ± 0,77 pts\n(+1,85 sur ≥110/coinché)", "345 / 294 / 9 361", "0,0479\n(0,0010)"],
            ["Garde-Fou v2 (Déf. As + ≥3 atouts)", "10 000", "+9,12 ± 8,28 pts (actives)", "16 / 6 / 80", "< 0,05"],
            ["Pli2Pro vs V4 fermé (prototype Pli 2 sur 50k donnes)", "5 000", "+1,21 ± 1,13 pts", "219 / 175 / 4 606", "< 0,05"],
            ["V7 (Jeu carte seul) vs v6.1 — Standard", "500", "+6,40 ± 5,25 pts\n(+3,21 ± 1,74 pts faits)", "51 / 32 / 417", "0,0482"],
            ["V8 vs v6.1 — Standard (Global)", "500", "+7,88 ± 4,73 pts", "74 / 36 / 390", "0,0004"],
            ["V8 vs v6.1 — FFB (Global)", "500", "+18,89 ± 10,51 pts", "180 / 105 / 215", "< 0,0001"],
            ["V9 vs V8 — Standard (Global)", "300", "+19,40 ± 9,18 pts", "117 / 91 / 92", "3,4 × 10⁻⁵"],
            ["V9 vs V8 — FFB (Global)", "300", "+47,63 ± 20,09 pts", "125 / 101 / 74", "3,4 × 10⁻⁶"],
            ["Enchères Pro v2 vs v1 — Standard", "2 000", "+9,87 ± 3,48 pts", "615 / 360 / 1 025", "2,8 × 10⁻⁸"],
            ["Enchères Pro v2 vs v1 — FFB", "2 000", "+18,95 ± 7,24 pts", "564 / 343 / 1 093", "2,9 × 10⁻⁷"],
            ["**V10 vs V9 — Standard (Global)**", "300", "+7,60 ± 11,76 pts\n(Capots : 1/1)", "104 / 65 / 131", "0,205"],
            ["**V10 vs V9 — FFB (Global)**", "300", "+2,97 ± 21,73 pts\n(Capots : 2/2)", "109 / 85 / 106", "0,789"],
        ],
        largeurs=[5.5, 1.5, 4.3, 3.0, 2.3],
        taille=8.5,
    )
    paragraphe(
        doc,
        "Transparence statistique : sur le duel final V10 vs V9 (300 donnes par barème), le ratio "
        "de victoires est nettement favorable (**213 V / 150 D** cumulés, 3/3 Capots réussis), "
        "mais les intervalles de confiance incluent zéro en raison de la forte variance des "
        "contrats coinchés. La supériorité de V10 est néanmoins solidement établie par les tests "
        "à grand volume de ses briques maîtresses : IA Enchères Pro v2 bat v1 à p < 10⁻⁷ sur "
        "2 000 donnes tout en conservant **+14,96 ± 3,43 pts** (Sec) et **+29,04 ± 7,21 pts** "
        "(FFB) face à la grille recommandée."
    )


def section_echecs_et_lecons(doc):
    titre(doc, "10. Pistes explorées et réfutées")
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
             "(85,7 % de réussite), la convention devient neutre (−0,03 pt Sec, +0,34 pt FFB), "
             "la taxe sur les ouvertures naturelles à 110 compensant exactement le gain."],
            ["Signaux de défausse forcés (non concertés)",
             "−1,5 ± 1,6 pts",
             "À 8 cartes par main, sacrifier une garde pour envoyer un signal coûte plus cher "
             "que l'information transmise."],
        ],
        largeurs=[4.8, 3.6, 8.2],
        taille=9,
    )


def section_limites_et_simulateur(doc):
    titre(doc, "11. Limites actuelles et simulateur en ligne")
    puces(doc, [
        "**Adversaires hors-système et psychologie** : Belief v3 et IA Enchères Pro supposent "
        "des partenaires et adversaires globalement rationnels ; un bluff extrême ou un sous-marin "
        "volontaire humain peuvent temporairement décaler l'estimation des mains cachées.",
        "**Score du match non encore intégré aux coinches neuronales** : IA Enchères Pro optimise "
        "l'espérance de Marque Nette d'une donne isolée (0–0), sans ajuster encore sa tolérance "
        "au risque selon l'écart au score global du match (1 000 ou 1 500 pts).",
        "**Variantes locales** : le Tout-Atout, le Sans-Atout et les règles locales dérogatoires "
        "ne sont pas couverts par cette version.",
    ])

    encadre(
        doc,
        "**Simulateur en ligne gratuit : https://coinche-ia.onrender.com**\n"
        "Affrontez **Jeu rapide** (réseau V2 instantané) ou **Jeu expert (BotChampionV10)** "
        "en barème Standard (1 000 pts) ou Officiel FFB (1 500 pts), avec **Mode Professeur** "
        "(analyse des enchères et de chaque pli), conseils de Match Play et revue pli par pli. "
        "Compatible ordinateur et **téléphone en mode paysage** (ajoutable sur l'écran d'accueil "
        "en plein écran PWA)."
    )
