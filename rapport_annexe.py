"""
rapport_annexe.py
Annexe : Fiche mémo pour la table (Version 3.1).
"""
from rapport_outils import encadre, paragraphe, tableau, titre


def annexe_fiche(doc):
    titre(doc, "Annexe : fiche mémo pour la table")
    paragraphe(
        doc,
        "Barème : Standard (« contrat sec », 1 000 pts) ou Officiel FFB (points faits + contrat, "
        "1 500 pts). Principe directeur : **ouvrir au palier que l'on réussit environ 4 fois sur 5 (80 %)**."
    )

    titre(doc, "Les ouvertures (grille recommandée)", 2)
    tableau(
        doc,
        ["Ouverture", "Main de l'ouvreur (atout)"],
        [
            ["Capot", "Toutes les cartes maîtresses"],
            ["140", "V 9 cinquièmes + 2 as ; V 9 sixièmes + 1 as ; V 9 cinquièmes + A 10 x"],
            ["130", "Une main qui assure 130 seule (le partenaire passe)"],
            ["120", "V 9 cinquièmes + 1 as ; V 9 quatrièmes + 2 as ; V 9 sixièmes"],
            ["110", "V 9 quatrièmes + 1 as ; V 9 cinquièmes ; V 9 troisièmes + 2 as ; V quatrième + 2 as ; V cinquième + 1 as"],
            ["100", "V A R D ; V 9 quatrièmes (90 avec un 10 sec) ; V 9 secs + 3 as ; V quatrième + 1 as ; V cinquième ; V troisième + 3 as"],
            ["90", "A R D + 2 petits ; V 9 troisièmes + 1 as ; V troisième + 2 as ; V 9 secs + 2 as ; 9 quatrième + 2 as ; 9 cinquième + 1 as"],
            ["80", "V 9 troisièmes ; V 9 secs + 1 as ; V troisième + 1 as (ou as d'atout, ou belote) ; V quatrième ; 9 quatrième ; 9 troisième + 2 as"],
            ["Passe", "9 troisième avec un seul as, 4 petits sans V ni 9, et le reste"],
        ],
        largeurs=[3.0, 13.6],
        taille=9,
    )

    titre(doc, "Les réponses du partenaire (adversaires silencieux)", 2)
    tableau(
        doc,
        ["Ouverture du partenaire", "Je remonte de…"],
        [
            ["80", "+10 pour le V, +10 pour le 9. Par As extérieur : +10 par As avec ≥ 2 atouts ; "
                   "+10 pour 2 As avec 1 atout. Avec 0 atout : Passe strict en FFB (et en Sec sauf 3 As)."],
            ["90", "Avec ≥ 2 atouts : +10 par As extérieur. Avec 1 atout : +10 pour 2 As. "
                   "Avec 0 atout : Passe strict en FFB (et en Sec sauf 3 As)."],
            ["100, 110, 120", "+10 par As extérieur"],
            ["130 et plus", "Passe systématique"],
        ],
        largeurs=[4.8, 11.8],
        taille=9,
    )

    doc.add_page_break()

    titre(doc, "Règles tactiques de table et Match Play", 2)
    tableau(
        doc,
        ["Situation", "Règle tactique certifiée"],
        [
            ["Couleur adverse aux enchères", "Interdiction absolue de prendre ou surenchérir dans la couleur de l'ennemi."],
            ["Enchères disputées (110+)", "Exige ≥ 5 atouts, OU 4 atouts + chicane, OU Belote en main, OU soutien du partenaire. Marge de 20 en FFB, 30 en Sec."],
            ["Coincher (90 % du match)", "Seuil 5 contre 80–90, 4 contre 100–110, 3 contre 120+ (V=2, 9 3e+=1, atout >2e=1, R/D=1) ; jamais sans V ni 9 contre 120+ (≤3 atouts). En FFB : +1 As exigé sur cas limites."],
            ["Surcoincher (×3)", "Uniquement sur quasi-certitude de réussite (> 80 %) ; sinon s'abstenir."],
            ["All-In (Fin de match en retard)", "Adversaire ≥ 1 420 FFB (ou ≥ 920 Sec) avec retard ≥ 400 pts : seuil de coinche abaissé à 2–2,5."],
            ["Ligne d'arrivée (Match serré)", "À moins de 80 pts du but : plafonner à 80 même avec jeu de 100 pour supprimer le risque de chute."],
            ["Passager Clandestin (FFB)", "Il manque ≤ 60 pts ET avance ≥ 130 pts : passer systématiquement, la défense clôt le match."],
            ["Belote annoncée au jeu", "Le deuxième honneur d'atout est garanti : comptabiliser cet atout permet de dérouler ses As 1 à 2 plis plus tôt."],
            ["Convention As-10", "En attaque sur pli garanti : défausser l'As depuis As-10. En défense sur pli perdu depuis As-10 sec : jeter le 10 (sauve 1 pt)."],
        ],
        largeurs=[5.4, 11.2],
        taille=9,
    )

    titre(doc, "Mémo Entame au Pli 1", 2)
    encadre(
        doc,
        "**Preneur** : V+9+x → Valet (97 %) ; 9 sans V → petit atout (95 %) ; V sans 9 → atout à 110+ non coinché, hors atout si coinché.\n"
        "**Partenaire** : petits atouts → petit atout dès 90–100 (+4,5 pts) et impératif à 110+ (+14 pts) ; à 80, choix libre. 0 atout → As extérieur.\n"
        "**Défense avec As** : tirer l'As avec ≤ 2 atouts (et sur contrat coinché : +18,6 pts) ; avec ≥ 3 atouts hors coinche, retenir son As.\n"
        "**Défense sans As** : couleur du partenaire, puis couleur longue (≥ 3). Singlette uniquement contre 120–130 (+6,5 pts).\n"
        "**Interdits absolus** : jamais atout en défense sur contrat coinché (−22 pts) ; jamais As dans la couleur adverse en attaque (−10,5 pts)."
    )
