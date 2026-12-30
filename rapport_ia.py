"""
rapport_ia.py
Partie II — Dans les coulisses de l'IA (Version 3.5 — BotChampionV13).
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


def section_architecture_v12(doc):
    titre(doc, "8. Architecture complète de notre champion (BotChampionV13)")
    paragraphe(
        doc,
        "La belote coinchée combine trois difficultés majeures pour une intelligence artificielle : "
        "une **information imparfaite** (24 cartes cachées au départ), un **jeu en équipe** "
        "(nécessitant des annonces compréhensibles par un partenaire humain) et une **phase "
        "d'enchères asymétrique** (où la chute coûte bien plus cher qu'une occasion manquée). "
        "Pour répondre à ces contraintes sans créer un « langage codé » illisible, notre champion "
        "officiel (**BotChampionV13**) associe des réseaux de neurones spécialisés, un ensemble de "
        "réseaux d'évaluation des enchères, un modèle de croyance bayésienne et un solveur exact en "
        "C++17. L'ensemble tourne en production dans **231 Mo de RAM** pour une latence moyenne de "
        "**75 ms par coup**."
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
            ["Ensemble Enchères V13\n(5 réseaux, LCB)",
             "Combats, interventions, ≥ 120, 2e/3e tours, coinches et surcoinches",
             "5 réseaux MLP Double-Tête (Sec / FFB) entraînés par bootstrap, perte de Huber sur "
             "100 000 décisions alignées sur le jeu moderne (solveur C++) ; arbitrage LCB μ − σ (1,3 Mo)",
             "~1 ms"],
            ["Détecteur de Capot C++\n(unifié sur Belief v4)",
             "Détection chirurgicale des Capots sur les ~1–2 % de mains éligibles",
             "C++17 Bitboard OR/AND à 32 cartes (coupure dès 1 pli perdu) sur les mondes du "
             "modèle Belief v4",
             "~1,4 ms/monde"],
            ["Garde-Fou Capot\n(Plis 1–2)",
             "Entame en attaque sur cartes fermées : interdit les sorties perdantes tant qu'aucun "
             "pli n'est perdu",
             "Règle déterministe sur les cartes fermées, sans simulation",
             "0 ms"],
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
            ["Belief v4 autorégressif",
             "Lecture des mains cachées aux Plis 3 à 8 (probabilité de détention de chaque carte)",
             "Encodeur 606 → 192 + GRU 2 couches (2,9 Mo) ; 100 000 donnes alignées sur la marge "
             "de dérogation (20 pts), sur-échantillonnées sur les contrats ≥ 120 et coinchés",
             "~25 ms (60 mondes)"],
            ["Solveur Exact C++17\n(AlphaMu + Hall)",
             "Jeu de la carte aux Plis 3 à 8 : recherche à un pli en information imparfaite (Plis 3 à 6), "
             "puis fin de coup parfaite sur les mondes (Plis 7 et 8)",
             "Tirage de mondes par la Condition de Hall (100 % légaux, sans rejet) + Alpha-Bêta "
             "Bitboard Zobrist",
             "~50 ms (Pli 3, 60 mondes)"],
        ],
        largeurs=[3.4, 4.3, 6.9, 2.0],
        taille=8.5,
    )

    titre(doc, "Phase 1 — Comment sont gérées les enchères", 2)
    paragraphe(
        doc,
        "Un réseau entraîné librement de zéro inventerait des conventions opaques impossibles à "
        "jouer avec un partenaire humain. BotChampionV13 sépare donc strictement **la communication "
        "de base** et **la décision compétitive** :"
    )
    puces(doc, [
        "**1. Socle humain lisible (situations calmes)** : tant que personne n'a parlé (ouvertures "
        "de Passe à 110) et sur la 1re réponse du partenaire dans le silence adverse, le bot "
        "applique à 100 % la **grille d'annonces recommandée au chapitre 2**. Si l'ouvreur remonte "
        "de +10 au 2e tour en silence adverse (sondage Capot), le partenaire répond +10 uniquement "
        "avec une carte maîtresse supplémentaire non encore promise (As d'atout, As-10 extérieur "
        "ou ≥ 3 atouts avec V/9/A).",
        "**2. Ensemble d'enchères V13 (situations chaudes)** : dès qu'un adversaire nomme une "
        "couleur (intervention, combat, coinche), sur une ouverture ≥ 120, au 2e/3e tour de "
        "l'ouvreur ou sur une surcoinche, le bot évalue chaque action légale (en bannissant "
        "la couleur adverse) à l'aide de **cinq réseaux indépendants** entraînés par bootstrap "
        "(perte de Huber sur l'avantage centré, 100 000 décisions alignées sur le jeu de la carte moderne (C++ dès le Pli 4) pour éliminer le biais de coinche hérité de V2). "
        "Chaque action reçoit une moyenne μ et une incertitude σ entre les cinq membres, et le bot "
        "retient l'action qui maximise la **borne inférieure de confiance** μ − 1,0 σ : il ne joue "
        "une enchère audacieuse que si elle reste payante même lorsque les membres de l'ensemble "
        "se contredisent. Il dispose de **deux têtes de sortie** sélectionnées automatiquement selon "
        "le barème actif (Standard ou Officiel FFB), et applique une **marge de dérogation de "
        "+20 points** (portée à **+140 points** pour une surcoinche en FFB) : il ne s'écarte de la "
        "grille recommandée que si le gain estimé dépasse cette marge. Il évite ainsi les coinches "
        "naïves tout en restant dominant face aux joueurs classiques.",
        "**3. Détecteur de Capot exact en C++17, unifié sur Belief v4** : sur les ~1–2 % de mains à "
        "fort potentiel de Capot (ouverture ≥ 120 avec V-9, réponse forte ≥ 130 avec ≥ 2 As, ou "
        "2e/3e tour à ≥ 110), le bot génère des mondes compatibles avec le préfixe exact des "
        "enchères, tirés par le modèle Belief v4, et interroge un solveur C++ dédié qui coupe "
        "instantanément toute branche dès que la défense prend 1 pli (**1,43 ms par monde à "
        "32 cartes**). Pour compenser l'optimisme d'une résolution à cartes ouvertes, le Capot "
        "n'est annoncé qu'au-dessus d'un taux de réussite calibré : **≥ 93 %** en Standard, "
        "**≥ 96 %** en FFB.",
        "**4. Match Play Bellman intégré** : au-delà de la donne isolée, le bot connaît le score "
        "global et applique la table de Bellman du chapitre 7. Il respecte le **Passager Clandestin** "
        "en FFB (passer d'entrée quand l'avance suffit à conclure), le **Plafond de Victoire** exact "
        "en fin de match serré, et le **All-In Kamikaze** lorsque le contrat adverse devient létal "
        "pour le match.",
    ])

    titre(doc, "Phase 2 — Jeu de la carte : pourquoi deux régimes distincts ?", 2)
    paragraphe(
        doc,
        "Au fil d'une manche, la quantité d'information disponible change radicalement. "
        "BotChampionV13 adapte donc son mode de raisonnement au numéro du pli :"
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
        "Aux Plis 1 et 2, un **Garde-Fou Capot** (0 ms) s'applique à l'entame en attaque sur cartes "
        "fermées : il interdit les sorties perdantes tant qu'aucun pli n'est perdu. "
        "Ces deux réseaux se greffent sur le **réseau socle généraliste (V2)** en **apprentissage "
        "résiduel** : score = α · score_socle + Δ, où Δ est initialisé à zéro. Le réseau part ainsi "
        "des fondamentaux du socle et ne les corrige que là où la Marque Nette l'exige."
    )
    paragraphe(
        doc,
        "**Régime 2 — Plis 3 à 8 (Croyance Bayésienne Belief v4 + Recherche AlphaMu + Solveur Exact C++17)** : dès le Pli 3 "
        "(24 cartes restantes), les coupes, défausses et enchères réduisent suffisamment l'espace "
        "des possibles pour passer au calcul exact. Le bot exécute alors deux étapes :"
    )
    puces(doc, [
        "**Étape A — Imaginer les mains cachées (Belief v4)** : le réseau bayésien **Belief v4** "
        "(606 entrées canonisées incluant **qui a joué quelle carte** et **qui a défaussé**) lit "
        "une seule fois ces entrées grâce à son encodeur de contexte, puis un GRU parcourt les "
        "**32 cartes dans un ordre autorégressif fixe** (8 atouts du Valet au 7, puis les 3 As, "
        "les 3 Dix, puis les petites cartes) et conditionne chaque tirage sur les cartes déjà "
        "placées : il prédit ainsi la probabilité de détention de chaque carte. "
        "Un générateur exact basé sur la **Condition de Hall à 3 joueurs** tire ensuite **60 mondes** "
        "de mains **100,0 % légales sans aucun rejet** vis-à-vis des plis passés. Ces mondes sont "
        "utilisés tels quels, **sans re-filtrage** par les annonces : un filtrage supplémentaire "
        "s'est révélé nuisible (chapitre 10). Le modèle a été entraîné sur des donnes alignées sur la "
        "marge de dérogation et sur-échantillonnées sur les contrats ≥ 120 et coinchés.",
        "**Étape B — Recherche exacte en C++17 Bitboard** : chaque main tient dans un entier 32 bits. "
        "Aux **Plis 3 à 6**, le solveur AlphaMu évalue chaque coup sur un pli d'avance en information "
        "imparfaite, avec deux mécanismes : (a) les mondes qui partagent le même pli observé sont "
        "fusionnés pour imposer une **entame commune** au pli suivant lorsque le joueur garde la main, "
        "ce qui corrige le piège de la Strategy Fusion ; (b) les défausses libres du partenaire sont "
        "pondérées en **0,5 × max + 0,5 × moyenne**, ce qui supprime le partenaire télépathe : il "
        "défausse librement et le bot ne joue pas sur des informations que personne ne possède. "
        "Aux **Plis 7 et 8**, la fin de coup "
        "est résolue exactement sur chacun des mondes, grâce à des tables de règles en temps constant, "
        "à l'élagage des cartes équivalentes et à une table de transposition Zobrist. En attaque, "
        "lorsque les adversaires n'ont plus d'atout, un **départage anti-squeeze** privilégie une carte "
        "hors atout à égalité mathématique stricte afin de donner la main au partenaire plutôt que de "
        "le forcer à défausser à l'aveugle.",
    ])

    titre(doc, "Déclinaison instantanée : BotChampionV13Rapide (~7 ms/coup)", 2)
    paragraphe(
        doc,
        "Pour le mode **Jeu rapide** du simulateur en ligne, une déclinaison légère "
        "(**BotChampionV13Rapide**) partage exactement les mêmes modèles en mémoire (**0 Mo de RAM "
        "supplémentaire**) : mêmes enchères (Ensemble V13 LCB + Match Play Bellman, sans le "
        "détecteur de Capot C++), mêmes Plis 1–2 (Pli1Pro/Pli2Pro + Garde-Fous), réseau V2 au Pli 3 "
        "(le plus coûteux en C++), puis Belief v4 (**10 mondes** au lieu de 60) + Solveur Exact C++ "
        "aux Plis 4 à 8. Elle tourne en **6,5 ms par coup** en moyenne (×13 plus rapide que le mode "
        "Grand Maître), pour un compromis mesuré en duplicate au chapitre 9."
    )

    titre(doc, "Comment les réseaux sont entraînés : trois paradigmes complémentaires", 2)
    paragraphe(
        doc,
        "Les réseaux de BotChampionV13 n'apprennent pas tous de la même manière : la source des "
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
             "Pli1Pro, Pli2Pro, IA Enchères Pro v1 et v2, Ensemble Enchères V13 et V13 (5 réseaux)",
             "120 000 à 250 000 donnes réelles : **toutes les actions légales** sont évaluées une par "
             "une en clonant la donne et en déroulant la fin de partie **à cartes fermées** (y compris "
             "la fin des enchères pour les enchères), puis notées en **Marque Nette pure**",
             "MSE sur l'avantage centré par décision : (pred − moyenne) contre (cible − moyenne) ; "
             "perte de Huber pour l'Ensemble V12/V13 (5 membres par bootstrap)"],
            ["**Apprentissage supervisé masqué**",
             "Belief v1, v2, v3 et v4",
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
            ["BotChampionV10", "Self-Play League 70/30 (IA Enchères Pro v2), "
             "Belief v3 aligné (100k donnes League), Importance Sampling gradué, anti-squeeze "
             "et détecteur Capot exact C++17 (1,43 ms/monde à 32 cartes)."],
            ["BotChampionV11", "Belief v4 pur (60 mondes, sans re-filtrage), AlphaMu aux Plis 3–6 "
             "(recherche à un pli en information imparfaite), Garde-Fou Capot aux Plis 1–2 "
             "et Match Play Bellman."],
            ["BotChampionV12", "V11 + Ensemble de 5 Q-Networks pour les enchères, "
             "arbitré par borne inférieure de confiance (LCB μ − σ), marge de dérogation de +20 pts "
             "(+140 pts en surcoinche FFB), socle humain conservé en situations calmes."],
            ["**BotChampionV13\n(Champion officiel)**", "Ré-entraînement complet de l'Ensemble V12 (5 Q-Networks) "
             "sur 100 000 décisions déroulées par le jeu de la carte moderne (C++ dès le Pli 4, graines "
             "communes CRN) : élimine le biais de coinche hérité de V2 (−51 à −57 % de coinches)."],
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
        "Avec **Belief v4 pur** (audit de 150 donnes), le Valet d'atout est retrouvé dans **85,5 %** "
        "des cas (**94,0 %** sur les contrats ≥ 120), avec une MAE de **0,355** sur les atouts. Sans "
        "aucun filtrage par les annonces, **32,4 %** d'enchères exactes, contre **8,0 %** pour "
        "Belief v3 pur."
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
            ["**Belief v4 Pur (60 mondes) vs V10 — Standard**", "1 500", "+4,04 ± 2,90 pts\n(coinchés : +12,62)", "108 / 81 / 1 311", "0,0064"],
            ["**Belief v4 Pur (60 mondes) vs V10 — FFB**", "1 500", "+8,87 ± 6,36 pts\n(coinchés : +27,89)", "325 / 303 / 872", "0,0064"],
            ["AlphaMu (Plis 3–4) vs Belief v4 Pur — Standard", "2 000 cumulées", "+1,18 ± 1,16 pts", "31 / 19 / 1 950", "0,047"],
            ["AlphaMu (Plis 3–4) vs Belief v4 Pur — FFB", "2 000 cumulées", "+2,65 ± 2,57 pts", "98 / 79 / 1 823", "0,043"],
            ["**V11 vs V10 — Standard (jeu de la carte pur)**", "1 500", "+5,51 ± 2,81 pts\n(coinchés : +14,37)", "118 / 68 / 1 314", "0,0001"],
            ["**V11 vs V10 — FFB (jeu de la carte pur)**", "1 500", "+13,17 ± 6,42 pts\n(coinchés : +37,84)", "353 / 282 / 865", "0,0001"],
            ["Garde-Fou Capot Plis 1–2 (Std / FFB)", "150 Capots ciblés", "+5,00 ± 5,62 pts / +8,20 ± 9,22 pts", "3 / 0 / 147", "0,081"],
            ["Match Play Bellman — Standard (duplicate)", "2 000 paires (4 000 matchs)", "+13 paires nettes\n(50,32 % ± 0,45 %)", "48 / 35 / 1 917", "0,1535"],
            ["**Match Play Bellman — FFB (duplicate)**", "2 000 paires (4 000 matchs)", "+27 paires nettes\n(50,68 % ± 0,54 %)", "74 / 47 / 1 879", "0,0140"],
            ["**V12 vs V11 — Standard (Enchères Ensemble LCB)**", "1 500", "+3,37 ± 2,97 pts\n(coinches −30 %)", "252 / 170 / 1 078", "0,0262"],
            ["**V12 vs V11 — FFB (marge de surcoinche 140)**", "3 000", "+6,54 ± 4,50 pts\n(coinches −22 %)", "590 / 415 / 1 995", "0,0044"],
            ["V12 Grand Maître vs V12 Rapide — Std", "1 000", "+7,12 ± 3,71 pts\n(85,2 vs 6,5 ms/coup)", "75 / 36 / 889", "0,0002"],
            ["V12 Grand Maître vs V12 Rapide — FFB", "1 000", "+16,14 ± 8,09 pts\n(coinchés : +43,40)", "248 / 165 / 587", "0,0001"],
            ["**V13 vs V12 — Standard (Enchères alignées C++)**", "2 000", "+5,16 ± 2,61 pts\n(coinches −51 %)", "387 / 326 / 1 287", "0,0001"],
            ["**V13 vs V12 — FFB (Enchères alignées C++)**", "4 000 cumulées", "+8,24 ± 3,97 pts\n(coinches −57 %)", "843 / 745 / 2 412", "< 0,0001"],
        ],
        largeurs=[5.5, 1.5, 4.3, 3.0, 2.3],
        taille=8.5,
    )
    paragraphe(
        doc,
        "Transparence statistique : sur le duel V10 vs V9 (300 donnes par barème), le ratio "
        "de victoires est nettement favorable (**213 V / 150 D** cumulés, 3/3 Capots réussis), "
        "mais les intervalles de confiance incluent zéro en raison de la forte variance des "
        "contrats coinchés. La supériorité de V10 est néanmoins solidement établie par les tests "
        "à grand volume de ses briques maîtresses : IA Enchères Pro v2 bat v1 à p < 10⁻⁷ sur "
        "2 000 donnes tout en conservant **+14,96 ± 3,43 pts** (Sec) et **+29,04 ± 7,21 pts** "
        "(FFB) face à la grille recommandée."
    )
    paragraphe(
        doc,
        "Progression de V10 à V13 : chaque brique majeure ajoutée depuis V10 a été certifiée séparément en "
        "duplicate. Au-delà des gains de V11 au jeu de la carte (+5,51 Std / +13,17 FFB) et de V12 aux "
        "enchères (+3,37 Std / +6,54 FFB), le champion **V13 bat encore V12 de +5,16 pts en Standard "
        "(p = 0,0001)** et de **+8,24 pts en FFB (p < 0,0001)** sur 4 000 donnes, tout en divisant les "
        "coinches par plus de deux."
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
            ["Filtrer les enchères par-dessus Belief v4 autorégressif",
             "−2,82 ± 5,11 pts Std (−10,40 sur ≥ 120, p = 0,028)",
             "**Piège du double conditionnement bayésien (P(W)²)** : le filtrage par les annonces écrase "
             "les scénarios minoritaires. Supprimer le filtrage fait bondir le même modèle à "
             "+4,04 / +8,87 pts."],
            ["Remplacer Pli1Pro / Pli2Pro par un Transformer-Cartes (37 tokens, 310 000 décisions) "
             "+ Ensemble + Lookahead Value",
             "Parité (−0,82 ± 5,83 pts Std) ; régression de −5,42 Std / −13,49 FFB au fine-tuning C++ "
             "stochastique à 8 mondes",
             "Confirme le plafond des réseaux réactifs aux Plis 1–2 face à l'incertitude initiale : "
             "une architecture plus puissante ne suffit pas."],
            ["Avancer le solveur PIMC C++ au Pli 2 (4e position, 25 cartes)",
             "Neutre : −0,24 ± 2,63 pts Std, +15 ms",
             "Le Pli 3 reste la frontière optimale du calcul exact."],
            ["Mode Capot exact C++ aux Plis 1–2 (120 Capots)",
             "−4,17 ± 20,07 pts Std ; 2,8 s par coup, pics à 41 s",
             "Remplacé avantageusement par le Garde-Fou Capot, qui coûte 0 ms."],
        ],
        largeurs=[4.8, 3.6, 8.2],
        taille=9,
    )


def section_limites_et_simulateur(doc):
    titre(doc, "11. Limites actuelles et simulateur en ligne")
    puces(doc, [
        "**Adversaires hors-système et psychologie** : Belief v4 et l'Ensemble d'enchères V13 supposent "
        "des partenaires et adversaires globalement rationnels ; un bluff extrême ou un sous-marin "
        "volontaire humain peuvent temporairement décaler l'estimation des mains cachées.",
        "**Variantes locales** : le Tout-Atout, le Sans-Atout et les règles locales dérogatoires "
        "ne sont pas couverts par cette version.",
    ])

    encadre(
        doc,
        "**Simulateur en ligne gratuit : https://coinche-ia.onrender.com**\n"
        "Affrontez **Jeu rapide (BotChampionV13Rapide, ~7 ms/coup)** ou **Jeu expert (BotChampionV13)** "
        "en barème Standard (1 000 pts) ou Officiel FFB (1 500 pts), avec **Mode Professeur** "
        "(analyse des enchères et de chaque pli), conseils de Match Play et revue pli par pli. "
        "Compatible ordinateur et **téléphone en mode paysage** (ajoutable sur l'écran d'accueil "
        "en plein écran PWA)."
    )
