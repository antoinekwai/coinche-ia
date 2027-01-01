import threading
import base64
from partie import annonce_valide
import os
import copy
import json
import time
import uuid
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from flask import Flask, render_template, jsonify, request, session, send_file, abort
from regles import REGLES_STANDARD
from moteur import cartes_jouables, gagnant_pli, points, equipe_belote, decompte, COULEURS, RANGS
from jouer import trier_main
import paquet
from bot_mc_ia import BotMCIA
from bot_mc_ia_v6 import FICHIER_V6_RESEAU as _FICHIER_V6_RESEAU
from bot_champion_v13 import BotChampionV13, BotChampionV13Rapide
from ia_modele_v2 import JoueurIA_V2
from bot_coop import BotCoop
from professeur_v2 import evaluer_decision_carte, analyser_encheres_humain, conseil_carte_live, conseil_enchere_live

APP_VERSION = "13.4"
FICHIER_V6_RESEAU = str(
    Path(__file__).resolve().with_name(_FICHIER_V6_RESEAU)
)
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "coinche-cle-secrete-production-2026")


class BotGrandMaitre(BotChampionV13):
    nom = "Grand Maître (V13)"



def obtenir_bots(niveau):
    if niveau == "normal":
        return [None, BotChampionV13Rapide(), BotChampionV13Rapide(), BotChampionV13Rapide()]
    return [None, BotGrandMaitre(), BotGrandMaitre(), BotGrandMaitre()]


SESSIONS_UTILISATEURS = {}


def creer_partie_vierge():
    return {
        "session_vierge": True,
        "scores": [0, 0],
        "donneur": 0,
        "etat": "annonces",
        "mains": [[], [], [], []],
        "main_initiale_humain": [],
        "mains_initiales_toutes": [[], [], [], []],
        "contrat": None,
        "reponse_coinche": False,
        "feuille_marque": [],
        "reponse_coinche": False,
        "passes_surcoinche": 0,

        "passes_surcoinche": 0,
        "encheres": [],
        "tour": 1,
        "pli_en_cours": [],
        "historique": [],
        "plis_faits": [0, 0],
        "pts_cartes": [0, 0],
        "belote_equipe": None,
        "joueur_belote": None,
        "belote_etape": 0,
        "match_termine": False,
        "paquet": None,
        "plis_donne": [],
        "coupeur": None,
        "attente_coupe_humain": False,
        "bilan_match": None,
        "stats_match": {
            "donnes_jouees": 0,
            "contrats_pris": [0, 0],
            "contrats_reussis": [0, 0],
            "coinches_reussies": 0,
            "total_coups_humain": 0,
            "coups_parfaits_humain": 0.0,
            "erreurs_humain": 0,
            "total_encheres_humain": 0,
            "bonnes_encheres_humain": 0
        },
        "bilan_donne": None,
        "debrief_carte": [],
        "debrief_encheres": [],
        "dernier_pli": None,
        "message": "",
        "bulles": ["", "", "", ""],
        "info_pli_termine": None
    }


def obtenir_session():
    if "sid" not in session:
        session["sid"] = uuid.uuid4().hex
    sid = session["sid"]
    maintenant = time.time()

    if len(SESSIONS_UTILISATEURS) > 40:
        expires = [s for s, d in SESSIONS_UTILISATEURS.items() if maintenant - d["ts"] > 7200]
        for s in expires:
            del SESSIONS_UTILISATEURS[s]

    if sid not in SESSIONS_UTILISATEURS:
        p = creer_partie_vierge()
        b = obtenir_bots("expert")
        SESSIONS_UTILISATEURS[sid] = {"partie": p, "bots": b, "niveau": "expert", "bareme": "contrat", "ts": maintenant}
    else:
        SESSIONS_UTILISATEURS[sid]["ts"] = maintenant

    data = SESSIONS_UTILISATEURS[sid]
    return data["partie"], data["bots"], data


def nom_joueur(j):
    return ["Vous (Sud)", "Ouest", "Partenaire (Nord)", "Est"][j]


def calculer_force_camp_donne(mains_camp):
    cartes_camp = set(mains_camp[0]) | set(mains_camp[1])
    max_force = 0
    for coul in ("♠", "♥", "♦", "♣"):
        cartes_coul = [c for c in cartes_camp if c[1] == coul]
        force_coul = 0
        if len(cartes_coul) >= 5:
            if ("V", coul) in cartes_camp: force_coul += 20
            if ("9", coul) in cartes_camp: force_coul += 14
        for autre in ("♠", "♥", "♦", "♣"):
            if autre != coul and ("A", autre) in cartes_camp:
                force_coul += 11
        if force_coul > max_force:
            max_force = force_coul
    return max_force


def joueur_avec_belote(mains, atout):
    for j in range(4):
        if ("R", atout) in mains[j] and ("D", atout) in mains[j]:
            return j
    return None


def preparer_paquet_si_besoin(partie):
    if partie.get("paquet") is None or len(partie.get("paquet", [])) != 32:
        p = [(r, c) for c in COULEURS for r in RANGS]
        random.shuffle(p)
        partie["paquet"] = p


def demarrer_nouvelle_donne(partie):
    preparer_paquet_si_besoin(partie)
    coupeur = (partie["donneur"] + 3) % 4
    partie["coupeur"] = coupeur
    partie["plis_donne"] = []

    if coupeur == 0:
        partie["etat"] = "coupe"
        partie["attente_coupe_humain"] = True
        partie["message"] = f"{nom_joueur(partie['donneur'])} donne. C'est à VOUS de couper le jeu !"
        return

    partie["paquet"] = paquet.coupe_aleatoire(partie["paquet"], random.Random())
    finaliser_distribution_apres_coupe(partie)


def finaliser_distribution_apres_coupe(partie):
    partie["attente_coupe_humain"] = False
    mains = paquet.distribuer_323(partie["paquet"], donneur=partie["donneur"])
    # Instantané de début de donne : « Rejouer la donne » restaure ces mains, ce donneur et ce score d'avant clôture
    partie["donne_rejouable"] = {
        "donneur": partie["donneur"],
        "mains": [list(mains[i]) for i in range(4)],
        "scores": list(partie["scores"]),
        "feuille_marque": copy.deepcopy(partie.get("feuille_marque", [])),
        "stats_match": copy.deepcopy(partie.get("stats_match")),
    }
    poser_donne(partie, mains)


def poser_donne(partie, mains):
    partie["session_vierge"] = False
    """Pose les 4 mains et remet la donne à zéro, au début des enchères."""
    partie["mains"] = [list(mains[i]) for i in range(4)]
    partie["main_initiale_humain"] = list(partie["mains"][0])
    partie["mains_initiales_toutes"] = [list(m) for m in partie["mains"]]
    partie["contrat"] = None
    partie["encheres"] = []
    partie["pli_en_cours"] = []
    partie["historique"] = []
    partie["plis_faits"] = [0, 0]
    partie["pts_cartes"] = [0, 0]
    partie["belote_equipe"] = None
    partie["joueur_belote"] = None
    partie["belote_etape"] = 0
    partie["bilan_donne"] = None
    partie["debrief_carte"] = []
    partie["coups_a_analyser"] = []
    partie["debrief_encheres"] = []
    partie["dernier_pli"] = None
    partie["bulles"] = ["", "", "", ""]
    partie["info_pli_termine"] = None
    partie["conseil_live"] = None
    partie["etat"] = "annonces"
    partie["tour"] = (partie["donneur"] + 1) % 4
    qui_commence = "À VOUS d'ouvrir les enchères !" if partie["tour"] == 0 else f"À {nom_joueur(partie['tour'])} de parler."
    partie["message"] = f"Nouvelle donne. Donneur : {nom_joueur(partie['donneur'])}. {qui_commence}"


def executer_un_coup_bot_enchere(partie, bots, bareme="contrat"):
    # mode_score = barème de la session : le Match Play (V12) en déduit l'objectif 1000/1500
    regles = dict(REGLES_STANDARD, mode_score=bareme)
    j = partie["tour"]
    bot = bots[j]
    bot.encheres = partie["encheres"]
    # Match Play : les bots voient le score du match (NS, EO) avant chaque enchère
    for b in bots:
        if b is not None:
            b.scores_match = tuple(partie["scores"])

    # SI ON RÉPOND À UNE COINCHE : Seules Surcoinche ou Passe sont légales !
    if partie.get("reponse_coinche"):
        veut_sur = False
        if hasattr(bot, "surcoincher"):
            try:
                veut_sur = bool(bot.surcoincher(partie["mains"][j], j, partie["contrat"], regles))
            except Exception:
                veut_sur = False
        dec = "surcoinche" if veut_sur else "passe"
    else:
        dec = bot.annoncer(partie["mains"][j], j, partie["contrat"], regles)

    traiter_decision_enchere(partie, bots, j, dec)


def traiter_decision_enchere(partie, bots, joueur, dec):
    regles = REGLES_STANDARD

    # VERROU DE SÉCURITÉ ABSOLU : Si le contrat est coinché, AUCUNE annonce de points n'est permise !
    if partie.get("reponse_coinche"):
        if dec not in ("surcoinche", "passe"):
            print(f"⚠️ ENCHÈRE STRICTEMENT INTERDITE : {nom_joueur(joueur)} tentait d'annoncer {dec} après une Coinche ! Forcé à Passe.", flush=True)
            dec = "passe"

    if isinstance(dec, tuple) and not annonce_valide(dec, partie["contrat"], regles):
        print(f"⚠️ ENCHÈRE ILLÉGALE refusée : {nom_joueur(joueur)} proposait {dec} sur {partie['contrat']}", flush=True)
        dec = "passe"


    # 1. COINCHE INITIALE : ouvre la phase de réponse pour le camp attaqué
    if dec == "coinche" and partie["contrat"] and partie["contrat"]["joueur"] % 2 != joueur % 2:
        partie["contrat"]["coinche"] = 1
        partie["encheres"].append((joueur, "coinche"))
        partie["bulles"][joueur] = "⚡ COINCHE !"
        partie["reponse_coinche"] = True
        partie["passes_surcoinche"] = 0

        # Premier joueur du camp attaqué à parler (dans le sens horaire après le coincheur)
        premier_repondeur = (joueur + 1) % 4
        if premier_repondeur % 2 != partie["contrat"]["joueur"] % 2:
            premier_repondeur = (joueur + 2) % 4

        partie["tour"] = premier_repondeur
        partie["message"] = f"⚡ {nom_joueur(joueur)} a coinché ! À {nom_joueur(premier_repondeur)} de décider (Surcoinche ou Passe)."
        return

    # 2. SURCOINCHE : contrat x3, fin immédiate des enchères
    if dec == "surcoinche" and partie["contrat"] and partie["contrat"].get("coinche", 0) == 1 and partie["contrat"]["joueur"] % 2 == joueur % 2:
        partie["contrat"]["coinche"] = 2
        partie["encheres"].append((joueur, "surcoinche"))
        partie["bulles"][joueur] = "💣 SURCOINCHE !"
        partie["message"] = f"{nom_joueur(joueur)} SURCOINCHE le contrat (x3) !"
        partie["reponse_coinche"] = False
        terminer_encheres(partie)
        return

    # 3. ANNONCE NORMALE DE POINTS
    if isinstance(dec, tuple):
        val, coul = dec
        capot = regles["capot_autorise"] and val == regles["valeur_capot"]
        declarant = joueur
        for j_prec, d_prec in partie["encheres"]:
            if isinstance(d_prec, tuple) and d_prec[1] == coul and (j_prec % 2 == joueur % 2):
                declarant = j_prec
                break
        partie["contrat"] = {"valeur": val, "atout": coul, "joueur": declarant, "dernier_encherisseur": joueur, "coinche": 0, "capot": capot}
        partie["encheres"].append((joueur, dec))
        partie["bulles"][joueur] = f"{'CAPOT' if capot else val} {coul}"
        partie["message"] = f"{nom_joueur(joueur)} annonce {'CAPOT' if capot else val} {coul}."
        partie["tour"] = (joueur + 1) % 4
        return

    # 4. PASSE
    partie["encheres"].append((joueur, "passe"))
    partie["bulles"][joueur] = "Passe"
    partie["message"] = f"{nom_joueur(joueur)} passe."

    # Si on était en train de répondre à une coinche :
    if partie.get("reponse_coinche"):
        partie["passes_surcoinche"] = partie.get("passes_surcoinche", 0) + 1
        if partie["passes_surcoinche"] >= 2:
            # Les 2 joueurs du camp attaqué ont passé -> le jeu commence à x2
            partie["reponse_coinche"] = False
            terminer_encheres(partie)
            return
        else:
            # Au tour du partenaire du camp attaqué
            partenaire = (joueur + 2) % 4
            partie["tour"] = partenaire
            partie["message"] = f"{nom_joueur(joueur)} passe. À {nom_joueur(partenaire)} de décider (Surcoinche ou Passe)."
            return

    # Passes normales hors coinche
    passes = 0
    for _, d in reversed(partie["encheres"]):
        if d == "passe": passes += 1
        else: break

    if partie["contrat"] is None and len(partie["encheres"]) == 4:
        partie["etat"] = "passe_generale"
        partie["message"] = "4 passes générales ! Aucun preneur, nouvelle donne dans un instant..."
        partie["paquet"] = paquet.ramasser_mains(partie["mains"], partie["donneur"])
        partie["donneur"] = (partie["donneur"] + 1) % 4
        return

    if partie["contrat"] is not None and passes == 3:
        terminer_encheres(partie)
        return

    partie["tour"] = (joueur + 1) % 4


def terminer_encheres(partie):
    partie["etat"] = "jeu"
    atout = partie["contrat"]["atout"]
    partie["belote_equipe"] = equipe_belote(partie["mains"], atout)
    partie["joueur_belote"] = joueur_avec_belote(partie["mains"], atout)
    partie["belote_etape"] = 0
    for k in range(4):
        if "COINCHE" not in partie["bulles"][k]:
            partie["bulles"][k] = ""
    partie["tour"] = (partie["donneur"] + 1) % 4
    c_nom = "CAPOT" if partie["contrat"]["capot"] else partie["contrat"]["valeur"]
    coinche_txt = " (COINCHÉ)" if partie["contrat"]["coinche"] else ""
    partie["message"] = f"Contrat : {c_nom} {atout}{coinche_txt} par {nom_joueur(partie['contrat']['joueur'])}. À {nom_joueur(partie['tour'])} d'entamer !"


def verifier_belote_pose(partie, joueur, carte):
    if not partie["contrat"]: return
    atout = partie["contrat"]["atout"]
    if joueur == partie["joueur_belote"] and carte in [("R", atout), ("D", atout)]:
        if partie["belote_etape"] == 0:
            partie["belote_etape"] = 1
            partie["bulles"][joueur] = "📢 Belote !"
        elif partie["belote_etape"] == 1:
            partie["belote_etape"] = 2
            partie["bulles"][joueur] = "📢 Rebelote !"


def executer_un_coup_bot_carte(partie, bots):
    regles = REGLES_STANDARD
    j = partie["tour"]
    bot = bots[j]
    bot.historique = partie["historique"]
    bot.encheres = partie["encheres"]
    # Transmission de l'annonce légale de Belote si active
    if partie.get("joueur_belote") is not None and partie.get("belote_etape", 0) > 0:
        bot.belote_declaree = (partie["joueur_belote"], partie["belote_etape"])
    else:
        bot.belote_declaree = None

    atout = partie["contrat"]["atout"]
    jouables = cartes_jouables(partie["mains"][j], partie["pli_en_cours"], atout, j, regles)
    carte = bot.jouer_carte(partie["mains"][j], jouables, partie["pli_en_cours"], partie["contrat"], j, regles)
    verifier_belote_pose(partie, j, carte)
    partie["mains"][j].remove(carte)
    partie["pli_en_cours"].append((j, carte))
    partie["historique"].append((j, carte))
    partie["message"] = f"{nom_joueur(j)} a joué {carte[0]}{carte[1]}."

    if len(partie["pli_en_cours"]) == 4:
        preparer_fin_pli(partie)
    else:
        partie["tour"] = (j + 1) % 4


def preparer_fin_pli(partie):
    regles = REGLES_STANDARD
    atout = partie["contrat"]["atout"]
    pli = partie["pli_en_cours"]
    gagnant, c_gagnante = gagnant_pli(pli, atout)
    eq = gagnant % 2
    pts = sum(points(c, atout) for _, c in pli)
    if len(partie["historique"]) == 32:
        pts += regles["dix_de_der"]
    partie["pts_cartes"][eq] += pts
    partie["plis_faits"][eq] += 1
    partie["etat"] = "pli_termine"
    partie["info_pli_termine"] = {
        "gagnant": gagnant,
        "nom_gagnant": nom_joueur(gagnant),
        "carte": f"{c_gagnante[0]}{c_gagnante[1]}",
        "pts": pts
    }
    partie["message"] = f"🌟 Pli remporté par {nom_joueur(gagnant)} ({c_gagnante[0]}{c_gagnante[1]}) : +{pts} pts !"


# Le Professeur tourne hors du chemin critique : /api/jouer_carte ne fait que soumettre un
# snapshot léger. Un seul worker sérialise les analyses (le Professeur partage des bots globaux).
_EXECUTEUR_PROFESSEUR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="professeur")


def _soumettre_analyse_coup(partie, jouables, carte, belote_declaree):
    """Capture l'état du coup humain et lance son analyse en arrière-plan."""
    args = (
        list(partie["mains"][0]), list(jouables), list(partie["pli_en_cours"]),
        dict(partie["contrat"]), 0, carte, list(partie["historique"]),
        list(partie["encheres"]), REGLES_STANDARD,
    )

    def _tache():
        try:
            return evaluer_decision_carte(*args, belote_declaree=belote_declaree)
        except Exception as e:
            print(f"Avertissement analyse coup: {e}", flush=True)
            return None

    partie.setdefault("coups_a_analyser", []).append(_EXECUTEUR_PROFESSEUR.submit(_tache))


def collecter_analyses_coups(partie):
    """Attend les analyses en cours et les verse dans debrief_carte / stats_match (dans l'ordre des coups)."""
    en_attente = partie.get("coups_a_analyser") or []
    partie["coups_a_analyser"] = []
    for futur in en_attente:
        analyse = futur.result()
        if not analyse:
            continue
        partie["debrief_carte"].append(analyse)
        if not analyse.get("est_force"):
            sm = partie.setdefault("stats_match", {})
            sm["total_coups_humain"] = sm.get("total_coups_humain", 0) + 1
            lbl = analyse.get("label", "")
            if lbl == "Meilleur coup":
                sm["coups_parfaits_humain"] = sm.get("coups_parfaits_humain", 0.0) + 1.0
            elif lbl == "Solide":
                sm["coups_parfaits_humain"] = sm.get("coups_parfaits_humain", 0.8) + 0.8
            elif lbl == "Imprécision":
                sm["coups_parfaits_humain"] = sm.get("coups_parfaits_humain", 0.4) + 0.4
            elif lbl == "Erreur":
                sm["erreurs_humain"] = sm.get("erreurs_humain", 0) + 1


def ramasser_pli_et_continuer(partie, session_data):
    gagnant = partie["info_pli_termine"]["gagnant"]
    partie["dernier_pli"] = list(partie["pli_en_cours"])
    partie["plis_donne"].append((gagnant % 2, [c for _, c in partie["dernier_pli"]]))
    partie["pli_en_cours"] = []
    partie["info_pli_termine"] = None
    # Nettoyer les bulles éphémères du pli précédent (Belote, Rebelote, etc.)
    partie["bulles"] = ["", "", "", ""]


    if len(partie["historique"]) == 32:
        cloturer_donne(partie, session_data)
    else:
        partie["etat"] = "jeu"
        partie["tour"] = gagnant
        partie["message"] = f"À {nom_joueur(gagnant)} d'entamer le pli suivant."

def cloturer_donne(partie, session_data):
    partie["bulles"] = ["", "", "", ""]
    bareme = session_data.get("bareme", "contrat")
    regles = dict(REGLES_STANDARD, mode_score=bareme)
    marque, reussi = decompte(partie["contrat"], partie["pts_cartes"], partie["plis_faits"], partie["belote_equipe"], regles)
    partie["scores"][0] += marque[0]
    partie["scores"][1] += marque[1]
     # Enregistrement dans la feuille de marque officielle
    c_contrat = partie["contrat"]
    camp_preneur = c_contrat["joueur"] % 2
    capot_annonce = bool(c_contrat.get("capot"))
    capot_realise_nous = (partie["plis_faits"][0] == 8)
    capot_realise_eux  = (partie["plis_faits"][1] == 8)
    capot_non_annonce_nous = (capot_realise_nous and not (camp_preneur == 0 and capot_annonce))
    capot_non_annonce_eux  = (capot_realise_eux and not (camp_preneur == 1 and capot_annonce))

    etoile_capot = None
    if capot_non_annonce_nous:
        etoile_capot = 0  # Nous
    elif capot_non_annonce_eux:
        etoile_capot = 1  # Eux

    c_symbole = "CAPOT" if capot_annonce else c_contrat["valeur"]
    c_nom_complet = f"{c_symbole} {c_contrat['atout']}"

    partie.setdefault("feuille_marque", []).append({
        "donne": len(partie["feuille_marque"]) + 1,
        "donneur": nom_joueur(partie["donneur"]).replace(" (Sud)", "").replace(" (Nord)", ""),
        "contrat": c_nom_complet,
        "preneur": nom_joueur(c_contrat["joueur"]).replace(" (Sud)", "").replace(" (Nord)", ""),
        "coinche": c_contrat.get("coinche", 0),
        "reussi": reussi,
        "points_faits": f"{partie['pts_cartes'][0]} - {partie['pts_cartes'][1]}",
        "marque_nous": marque[0],
        "marque_eux": marque[1],
        "total_nous": partie["scores"][0],
        "total_eux": partie["scores"][1],
        "etoile_capot": etoile_capot  # 0 si Nous, 1 si Eux, None sinon
    })
    _row_courante = partie["feuille_marque"][-1]
    _row_courante["marque_nous"] = int(marque[0])
    _row_courante["marque_eux"] = int(marque[1])
    _scores_avant_donne = (
        max(0, int(partie["scores"][0]) - int(marque[0])),
        max(0, int(partie["scores"][1]) - int(marque[1])),
    )
    if partie.get("mains_initiales_toutes") and any(partie["mains_initiales_toutes"]):
        _lancer_v13_en_fond(
            _row_courante,
            partie["mains_initiales_toutes"],
            partie["donneur"],
            _scores_avant_donne,
            bareme,
        )   

    partie["etat"] = "debrief"
    dernier = partie["info_pli_termine"]["gagnant"] if partie.get("info_pli_termine") else 0
    partie["paquet"] = paquet.ramasser_plis(partie["plis_donne"], camp_dessus=dernier % 2)

    sm = partie.setdefault("stats_match", {
        "donnes_jouees": 0, "contrats_pris": [0, 0], "contrats_reussis": [0, 0],
        "coinches_reussies": 0, "total_coups_humain": 0, "coups_parfaits_humain": 0.0,
        "erreurs_humain": 0, "total_encheres_humain": 0, "bonnes_encheres_humain": 0,
        "chance_distribution_total": 0, "bad_beats": 0, "coups_de_chance": 0
    })
    collecter_analyses_coups(partie)
    sm["donnes_jouees"] += 1
    camp_preneur = partie["contrat"]["joueur"] % 2
    sm["contrats_pris"][camp_preneur] += 1
    if reussi:
        sm["contrats_reussis"][camp_preneur] += 1
    if partie["contrat"].get("coinche", 0) > 0 and not reussi:
        sm["coinches_reussies"] += 1

    c_str = "CAPOT" if partie["contrat"].get("capot") else partie["contrat"]["valeur"]
    partie["bilan_donne"] = {
        "pts_nous": partie["pts_cartes"][0],
        "pts_eux": partie["pts_cartes"][1],
        "plis_nous": partie["plis_faits"][0],
        "plis_eux": partie["plis_faits"][1],
        "belote": "Votre équipe (+20)" if partie["belote_equipe"] == 0 else ("Équipe adverse (+20)" if partie["belote_equipe"] == 1 else "Aucune"),
        "reussi": reussi,
        "marque_nous": marque[0],
        "marque_eux": marque[1],
        "preneur": nom_joueur(partie["contrat"]["joueur"]),
        "contrat_nom": f"{c_str} {partie['contrat']['atout']}"
    }
    statut = "RÉUSSI" if reussi else "CHUTÉ"
    partie["message"] = f"Donne terminée ! Contrat {c_str} {partie['contrat']['atout']} {statut}. Points : {partie['pts_cartes'][0]} à {partie['pts_cartes'][1]}."

    try:
        bareme_actuel = session_data.get("bareme", "contrat")
        comms, notes_ench = analyser_encheres_humain(
            partie["main_initiale_humain"], partie["encheres"], 0,
            score_nous=partie["scores"][0], score_eux=partie["scores"][1],
            bareme=bareme_actuel
        )

        partie["debrief_encheres"] = comms
        for n in notes_ench:
            sm["total_encheres_humain"] = sm.get("total_encheres_humain", 0) + 1
            sm["bonnes_encheres_humain"] = sm.get("bonnes_encheres_humain", 0.0) + n
    except Exception as e:
        print(f"Avertissement analyse enchères: {e}")
        partie["debrief_encheres"] = ["Analyse des enchères indisponible pour cette donne."]

    try:
        donne_rec = {
            "donneur": partie["donneur"],
            "niveau_bot": session_data.get("niveau", "coop"),
            "contrat": partie["contrat"],
            "encheres": partie["encheres"],
            "mains_depart": [[f"{r}{c}" for r, c in m] for m in partie["mains_initiales_toutes"]],
            "historique": [[j, f"{r}{c}"] for j, (r, c) in partie["historique"]],
            "bilan": partie["bilan_donne"],
            "scores": list(partie["scores"])
        }
        with open("parties_humain.jsonl", "a", encoding="utf-8") as f_jsonl:
            f_jsonl.write(json.dumps(donne_rec, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"Avertissement sauvegarde JSONL: {e}")

    try:
        mains_toutes = partie["mains_initiales_toutes"]
        f_nous = calculer_force_camp_donne([mains_toutes[0], mains_toutes[2]])
        f_eux  = calculer_force_camp_donne([mains_toutes[1], mains_toutes[3]])
        ratio_donne = (f_nous + 1.0) / (f_nous + f_eux + 2.0)
        sm["chance_distribution_total"] = sm.get("chance_distribution_total", 0.0) + ratio_donne

        nb_erreurs_donne = sum(1 for a in partie.get("debrief_carte", []) if a.get("label") == "Erreur")
        c_val = partie["contrat"]["valeur"]
        c_coinche = partie["contrat"].get("coinche", 0)

        if camp_preneur == 0 and not reussi and c_val <= 110 and c_coinche == 0 and nb_erreurs_donne == 0:
            sm["bad_beats"] = sm.get("bad_beats", 0) + 1

        if camp_preneur == 0 and reussi and (c_val >= 120 or c_coinche > 0) and f_nous < 45:
            sm["coups_de_chance"] = sm.get("coups_de_chance", 0) + 1
        elif camp_preneur == 1 and not reussi and c_val <= 100 and f_eux >= 40:
            sm["coups_de_chance"] = sm.get("coups_de_chance", 0) + 1
    except Exception as e:
        print(f"Avertissement calcul chance: {e}")

    # Objectif dynamique : 1 500 pts en FFB officiel, 1 000 pts en Standard
    bareme = session_data.get("bareme", "contrat")
    obj = 1500 if bareme == "ffb" else 1000

    if max(partie["scores"]) >= obj and partie["scores"][0] != partie["scores"][1]:
        partie["match_termine"] = True

        victoire = (partie["scores"][0] > partie["scores"][1])
        prec_carte = round(100.0 * sm.get("coups_parfaits_humain", 0.0) / max(1, sm.get("total_coups_humain", 0)), 1)
        tot_ench = sm.get("total_encheres_humain", 0)
        prec_ench = round(100.0 * sm.get("bonnes_encheres_humain", 0.0) / max(1, tot_ench), 1) if tot_ench > 0 else 100.0
        prec_globale = round((prec_carte * 0.6) + (prec_ench * 0.4), 1)


        if prec_globale >= 85:
            mention = "🌟 Grand Maître"
        elif prec_globale >= 70:
            mention = "🎓 Expert"
        elif prec_globale >= 55:
            mention = "👍 Solide"
        else:
            mention = "📚 En apprentissage"

        pct_distrib = round(100.0 * sm.get("chance_distribution_total", 0.0) / max(1, sm["donnes_jouees"]), 1)
        if pct_distrib >= 53.5:
            avis_chance = "🍀 Belles mains reçues"
        elif pct_distrib <= 46.5:
            avis_chance = "😾 Mains pauvres"
        else:
            avis_chance = "⚖️ Distribution équilibrée"

        partie["bilan_match"] = {
            "victoire": victoire,
            "score_nous": partie["scores"][0],
            "score_eux": partie["scores"][1],
            "donnes": sm["donnes_jouees"],
            "precision_carte": f"{prec_carte} %",
            "precision_encheres": f"{prec_ench} %",
            "mention": mention,
            "erreurs": sm["erreurs_humain"],
            "contrats_nous": f"{sm['contrats_reussis'][0]}/{sm['contrats_pris'][0]} réussis",
            "contrats_eux": f"{sm['contrats_reussis'][1]}/{sm['contrats_pris'][1]} réussis",
            "chance_distrib": f"{pct_distrib} %",
            "avis_chance": avis_chance,
            "bad_beats": sm.get("bad_beats", 0),
            "braquages": sm.get("coups_de_chance", 0)
        }


@app.route("/")
def index():
    partie, bots, data = obtenir_session()
    return render_template("index.html", version=APP_VERSION)




def _to_json_safe(obj):
    if isinstance(obj, tuple):
        return {"__t__": [_to_json_safe(x) for x in obj]}
    if isinstance(obj, list):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    raise TypeError(f"Non sérialisable: {type(obj)}")


def _from_json_safe(obj):
    if isinstance(obj, dict):
        if len(obj) == 1 and "__t__" in obj:
            return tuple(_from_json_safe(x) for x in obj["__t__"])
        return {k: _from_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_json_safe(x) for x in obj]
    return obj


def _encoder_snapshot(partie, data):
    """Sérialise l'état complet (4 mains, historique, enchères, scores, feuille) en base64."""
    p_clean = {}
    for k, v in partie.items():
        if k.startswith("_") or k in ("conseil_cache", "professeur_future"):
            continue
        try:
            p_clean[k] = _to_json_safe(v)
        except TypeError:
            continue
    payload = {
        "v": APP_VERSION,
        "niveau": data.get("niveau", "expert"),
        "bareme": data.get("bareme", "contrat"),
        "partie": p_clean,
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


@app.route("/api/restaurer_partie", methods=["POST"])
def route_restaurer_partie():
    """Restaure une partie complète depuis le snapshot client après redémarrage serveur."""
    body = request.get_json(silent=True) or {}
    snap = body.get("snapshot")
    if not snap or not isinstance(snap, str) or len(snap) > 200_000:
        return jsonify({"succes": False, "erreur": "snapshot invalide"}), 400
    try:
        payload = json.loads(base64.b64decode(snap.encode("ascii")).decode("utf-8"))
        p_rest = _from_json_safe(payload["partie"])
        if not isinstance(p_rest, dict) or (not any(p_rest.get("mains") or []) and not any(p_rest.get("mains_initiales_toutes") or [])):
            return jsonify({"succes": False, "erreur": "mains vides"}), 400
        _, _, data = obtenir_session()
        nouvelle = creer_partie_vierge()
        nouvelle.update(p_rest)
        nouvelle["session_vierge"] = False
        niveau = payload.get("niveau", "expert")
        if niveau not in ("normal", "expert"):
            niveau = "expert"
        bareme = payload.get("bareme", "contrat")
        if bareme not in ("contrat", "ffb"):
            bareme = "contrat"
        data["partie"] = nouvelle
        data["niveau"] = niveau
        data["bareme"] = bareme
        data["bots"] = obtenir_bots(niveau)
        return jsonify({"succes": True})
    except Exception as exc:
        return jsonify({"succes": False, "erreur": str(exc)}), 400




def _simuler_v13_a_ma_place(mains_init, donneur, scores_avant, bareme):
    """Rejoue exactement la même donne avec 4 BotChampionV13 (Sud = V13 à la place de l'humain)."""
    from moteur import equipe_belote, points as pts_carte
    from partie import phase_annonces

    regles = dict(REGLES_STANDARD, mode_score=bareme)
    bots = [BotChampionV13Rapide(), BotChampionV13Rapide(), BotChampionV13Rapide(), BotChampionV13Rapide()]
    for b in bots:
        b.encheres = []
        b.historique = []
        b.belote_declaree = None
        b.scores_match = tuple(scores_avant)

    contrat = phase_annonces([list(m) for m in mains_init], donneur, bots, regles, afficher=False)
    if contrat is None:
        return {
            "contrat_nom": "Passe générale",
            "preneur_nous": None,
            "reussi": None,
            "marque_nous": 0,
            "marque_eux": 0,
            "phrase": "À votre place, le Professeur aurait abouti à une passe générale (0 / 0).",
        }

    encheres = list(bots[(donneur + 1) % 4].encheres)
    atout = contrat["atout"]
    belote = equipe_belote(mains_init, atout)
    mains = [list(m) for m in mains_init]
    hist = []
    pts = [0, 0]
    plis = [0, 0]
    meneur = (donneur + 1) % 4

    for _ in range(8):
        pli = []
        for off in range(4):
            j = (meneur + off) % 4
            leg = cartes_jouables(mains[j], pli, atout, j, regles)
            if len(leg) == 1:
                c = leg[0]
            else:
                b = bots[j]
                b.historique = list(hist)
                b.encheres = list(encheres)
                b.belote_declaree = None
                c = b.jouer_carte(mains[j], leg, pli, contrat, j, regles)
            mains[j].remove(c)
            pli.append((j, c))
            hist.append((j, c))
        w, _ = gagnant_pli(pli, atout)
        pts[w % 2] += sum(pts_carte(c, atout) for _, c in pli)
        plis[w % 2] += 1
        meneur = w

    der_eq = meneur % 2
    pts[der_eq] += regles.get("dix_de_der", 10)
    marque, reussi = decompte(contrat, list(pts), plis, belote, regles, der_equipe=der_eq)

    est_capot = bool(contrat.get("capot")) or contrat["valeur"] >= 250
    c_nom = f"CAPOT {atout}" if est_capot else f"{contrat['valeur']} {atout}"
    if contrat.get("coinche", 0) == 1:
        c_nom += " coinché"
    elif contrat.get("coinche", 0) == 2:
        c_nom += " surcoinché"

    preneur_nous = (contrat["joueur"] % 2 == 0)
    if preneur_nous:
        qui = "le Professeur" if contrat["joueur"] == 0 else "votre camp"
        verbe = "réussi" if reussi else "chuté"
        phrase = f"À votre place, {qui} aurait pris {c_nom} et {verbe} le contrat (+{marque[0]} / +{marque[1]})."
    else:
        if reussi:
            phrase = f"À votre place, le Professeur aurait laissé {c_nom} aux adversaires sans pouvoir faire chuter (+{marque[0]} / +{marque[1]})."
        else:
            phrase = f"À votre place, le Professeur aurait défendu contre {c_nom} et fait chuter (+{marque[0]} / +{marque[1]})."

    return {
        "contrat_nom": c_nom,
        "preneur_nous": preneur_nous,
        "reussi": bool(reussi),
        "marque_nous": int(marque[0]),
        "marque_eux": int(marque[1]),
        "phrase": phrase,
    }



def _lancer_v13_en_fond(row, mains_init, donneur, scores_avant, bareme):
    """Simule la donne en arrière-plan et écrit directement dans `row` (survit au clic 'Donne suivante')."""
    if isinstance(row.get("v13"), dict) or row.get("_v13_en_cours"):
        return
    row["_v13_en_cours"] = True
    mains_copie = [list(m) for m in mains_init]
    scores_copie = tuple(scores_avant)

    def _run():
        try:
            row["v13"] = _simuler_v13_a_ma_place(mains_copie, donneur, scores_copie, bareme)
        except Exception:
            pass
        finally:
            row.pop("_v13_en_cours", None)

    threading.Thread(target=_run, daemon=True).start()


def _calculer_bilan_v13_match(partie):
    feuille = partie.get("feuille_marque") or []
    v_n = v_e = h_n = h_e = nb = 0
    for row in feuille:
        v13 = row.get("v13")
        if isinstance(v13, dict):
            nb += 1
            v_n += int(v13.get("marque_nous", 0))
            v_e += int(v13.get("marque_eux", 0))
            h_n += int(row.get("marque_nous", 0))
            h_e += int(row.get("marque_eux", 0))
    return {
        "nb": nb,
        "total_donnes": len(feuille),
        "v13_nous": v_n,
        "v13_eux": v_e,
        "hum_nous": h_n,
        "hum_eux": h_e,
        "ecart_net": (h_n - h_e) - (v_n - v_e),
    }


@app.route("/api/v13_a_ma_place", methods=["POST"])
def route_v13_a_ma_place():
    """Simule en tâche asynchrone ce que BotChampionV13 aurait obtenu sur la donne terminée."""
    partie, _, data = obtenir_session()
    feuille = partie.get("feuille_marque") or []
    if partie.get("etat") != "debrief" or not feuille:
        return jsonify({"succes": False, "erreur": "Aucune donne terminée"}), 400
    derniere = feuille[-1]
    t_wait = time.time()
    while derniere.get("_v13_en_cours") and (time.time() - t_wait) < 5.0:
        time.sleep(0.05)
    if isinstance(derniere.get("v13"), dict):
        return jsonify({
            "succes": True,
            "v13_donne": derniere["v13"],
            "bilan_v13_match": _calculer_bilan_v13_match(partie),
        })
    mains_init = partie.get("mains_initiales_toutes")
    if not mains_init or not any(mains_init):
        return jsonify({"succes": False, "erreur": "Mains initiales absentes"}), 400
    bilan = partie.get("bilan_donne") or {}
    scores_avant = (
        max(0, int(partie["scores"][0]) - int(bilan.get("marque_nous", 0))),
        max(0, int(partie["scores"][1]) - int(bilan.get("marque_eux", 0))),
    )
    bareme = data.get("bareme", "contrat")
    res = _simuler_v13_a_ma_place(mains_init, partie["donneur"], scores_avant, bareme)
    derniere["v13"] = res
    derniere.setdefault("marque_nous", int(bilan.get("marque_nous", 0)))
    derniere.setdefault("marque_eux", int(bilan.get("marque_eux", 0)))
    return jsonify({
        "succes": True,
        "v13_donne": res,
        "bilan_v13_match": _calculer_bilan_v13_match(partie),
    })


@app.route("/api/etat")
def get_etat():
    partie, bots, data = obtenir_session()
    regles = REGLES_STANDARD
    atout = partie["contrat"]["atout"] if partie["contrat"] else "♠"
    jouables = []
    if partie["etat"] == "jeu" and partie["tour"] == 0 and len(partie["pli_en_cours"]) < 4:
        jouables = cartes_jouables(partie["mains"][0], partie["pli_en_cours"], atout, 0, regles)

    h_plis = []
    for p_idx in range(len(partie["historique"]) // 4):
        pli_k = partie["historique"][4*p_idx : 4*p_idx+4]
        gagnant, c_gag = gagnant_pli(pli_k, atout)
        h_plis.append({
            "num": p_idx + 1,
            "cartes": [(nom_joueur(j), f"{c[0]}{c[1]}") for j, c in pli_k],
            "gagnant": nom_joueur(gagnant),
            "carte_gagnante": f"{c_gag[0]}{c_gag[1]}"
        })

    atout_tri = partie["contrat"]["atout"] if (partie["contrat"] and partie["etat"] != "annonces") else None
    bareme = data.get("bareme", "contrat")
    obj = 1500 if bareme == "ffb" else 1000

    # Aide au comptage : points de cartes des plis terminés de la donne en cours (+20 si belote annoncée)
    points_manche = [0, 0]
    plis_manche = [0, 0]
    if partie["etat"] in ("jeu", "pli_termine"):
        points_manche = list(partie["pts_cartes"])
        plis_manche = list(partie["plis_faits"])
        if partie.get("joueur_belote") is not None and partie.get("belote_etape", 0) >= 1:
            points_manche[partie["joueur_belote"] % 2] += 20

    return jsonify({
        "etat": partie["etat"],
        "points_manche": points_manche,
        "plis_manche": plis_manche,
        "donneur": partie["donneur"],
        "scores": partie["scores"],
        "score_objectif": obj,
        "main_humain": trier_main(partie["mains"][0], atout_tri),
        "main_brute_tirage": list(partie["main_initiale_humain"]),
        "mains_depart_toutes": [[f"{r}{c}" for r, c in trier_main(m)] for m in partie["mains_initiales_toutes"]],
        "jouables": jouables,
        "tour": partie["tour"],
        "nom_tour": nom_joueur(partie["tour"]),
        "contrat": partie["contrat"],
        "encheres": [(nom_joueur(j), d if isinstance(d, str) else f"{d[0]} {d[1]}") for j, d in partie["encheres"]],
        "pli_en_cours": [(nom_joueur(j), f"{c[0]}{c[1]}") for j, c in partie["pli_en_cours"]],
        "historique_plis": h_plis,
        "message": partie["message"],
        "bulles": partie["bulles"],
        "info_pli_termine": partie["info_pli_termine"],
        "nb_cartes_joueurs": [len(partie["mains"][j]) for j in range(4)],
        "dernier_pli_info": ({
            "cartes": [(nom_joueur(j), f"{c[0]}{c[1]}") for j, c in partie["dernier_pli"]],
            "gagnant": nom_joueur(gagnant_pli(partie["dernier_pli"], partie["contrat"]["atout"])[0]) if partie["contrat"] else "",
            "carte_gagnante": f"{gagnant_pli(partie['dernier_pli'], partie['contrat']['atout'])[1][0]}{gagnant_pli(partie['dernier_pli'], partie['contrat']['atout'])[1][1]}" if partie["contrat"] else ""
        } if partie.get("dernier_pli") and len(partie["dernier_pli"]) == 4 else None),
        "bilan_donne": partie["bilan_donne"],
        "debrief_carte": partie["debrief_carte"],
        "debrief_encheres": partie["debrief_encheres"],
        "match_termine": partie["match_termine"],
        "bilan_match": partie["bilan_match"],
        "feuille_marque": partie.get("feuille_marque", []),
        "bareme": data.get("bareme", "contrat"),
        "version": APP_VERSION,
        "derniere_couleur_camp": next((d[1] for j, d in reversed(partie.get("encheres") or []) if j % 2 == 0 and isinstance(d, tuple)), None),
        "session_vierge": bool(partie.get("session_vierge")),
        "snapshot": None if partie.get("session_vierge") else _encoder_snapshot(partie, data)
    })


@app.route("/api/step_bot", methods=["POST"])
def step_bot():
    partie, bots, data = obtenir_session()
    if partie.get("session_vierge") or (not any(partie["mains"]) and not partie.get("historique")):
        return jsonify({"succes": False, "session_vierge": True})
    if partie["etat"] == "annonces" and partie["tour"] != 0:
        executer_un_coup_bot_enchere(partie, bots, data.get("bareme", "contrat"))
    elif partie["etat"] == "jeu" and partie["tour"] != 0 and len(partie["pli_en_cours"]) < 4:
        executer_un_coup_bot_carte(partie, bots)
    elif partie["etat"] == "pli_termine":
        ramasser_pli_et_continuer(partie, data)
    return jsonify({"succes": True})


@app.route("/api/action_enchere", methods=["POST"])
def action_enchere():
    partie, bots, data = obtenir_session()
    if partie["etat"] != "annonces" or partie["tour"] != 0:
        return jsonify({"erreur": "Ce n'est pas votre tour"}), 400
    payload = request.json or {}
    choix = payload.get("choix")
    if isinstance(choix, list):
        val = int(choix[0])
        if partie["contrat"] and val <= partie["contrat"]["valeur"]:
            return jsonify({"erreur": "Enchère insuffisante"}), 400
        choix = (val, choix[1])
    traiter_decision_enchere(partie, bots, 0, choix)
    return jsonify({"succes": True})


@app.route("/api/jouer_carte", methods=["POST"])
def route_jouer_carte():
    partie, bots, data = obtenir_session()
    if partie["etat"] != "jeu" or partie["tour"] != 0:
        return jsonify({"erreur": "Ce n'est pas votre tour"}), 400
    payload = request.json or {}
    carte = (payload["rang"], payload["couleur"])
    regles = REGLES_STANDARD
    atout = partie["contrat"]["atout"]
    jouables = cartes_jouables(partie["mains"][0], partie["pli_en_cours"], atout, 0, regles)
    if carte not in jouables:
        return jsonify({"erreur": "Carte interdite"}), 400

    verifier_belote_pose(partie, 0, carte)
    belote_declaree = (
        (partie["joueur_belote"], partie["belote_etape"])
        if partie.get("joueur_belote") is not None
        and partie.get("belote_etape", 0) > 0
        else None
    )
    _soumettre_analyse_coup(partie, jouables, carte, belote_declaree)

    partie["mains"][0].remove(carte)
    partie["pli_en_cours"].append((0, carte))
    partie["historique"].append((0, carte))
    partie["message"] = f"Vous avez joué {carte[0]}{carte[1]}."

    if len(partie["pli_en_cours"]) == 4:
        preparer_fin_pli(partie)
    else:
        partie["tour"] = 1
    return jsonify({"succes": True})

@app.route("/api/changer_bareme", methods=["POST"])
def route_changer_bareme():
    partie, bots, data = obtenir_session()
    bareme = (request.json or {}).get("bareme", "contrat")
    if bareme not in ("contrat", "ffb"):
        return jsonify({"erreur": f"Barème inconnu : {bareme}"}), 400
    data["bareme"] = bareme
    return jsonify({"succes": True, "bareme": bareme})


@app.route("/api/changer_niveau_ia", methods=["POST"])
def route_changer_niveau_ia():
    partie, bots, data = obtenir_session()
    niveau = (request.json or {}).get("niveau", "coop")
    if niveau not in ("normal", "expert"):
        return jsonify({"erreur": f"Niveau inconnu : {niveau}"}), 400
    data["bots"] = obtenir_bots(niveau)
    data["niveau"] = niveau
    return jsonify({"succes": True, "niveau": niveau})


@app.route("/api/couper", methods=["POST"])
def route_couper():
    partie, bots, data = obtenir_session()
    if partie.get("etat") != "coupe":
        return jsonify({"erreur": "Pas en phase de coupe"}), 400
    corps = request.get_json(silent=True) or {}
    choix = corps.get("choix", "milieu")
    partie["paquet"] = paquet.coupe_humaine(partie["paquet"], choix, random.Random())
    finaliser_distribution_apres_coupe(partie)
    return jsonify({"succes": True})


@app.route("/api/nouvelle_donne", methods=["POST"])
def route_nouvelle_donne():
    partie, bots, data = obtenir_session()
    partie["donneur"] = (partie["donneur"] + 1) % 4
    demarrer_nouvelle_donne(partie)
    return jsonify({"succes": True, "etat": partie["etat"]})


@app.route("/api/rejouer_donne", methods=["POST"])
def route_rejouer_donne():
    """Annule la donne terminée (score et feuille d'avant) et la relance : mêmes mains, même donneur, enchères depuis le début."""
    partie, bots, data = obtenir_session()
    snap = partie.get("donne_rejouable")
    if partie["etat"] != "debrief" or not snap:
        return jsonify({"erreur": "Aucune donne terminée à rejouer"}), 400
    partie["scores"] = list(snap["scores"])
    partie["feuille_marque"] = copy.deepcopy(snap["feuille_marque"])
    partie["stats_match"] = copy.deepcopy(snap["stats_match"])
    partie["donneur"] = snap["donneur"]
    partie["match_termine"] = False
    partie["bilan_match"] = None
    partie["coups_a_analyser"] = []
    poser_donne(partie, snap["mains"])
    partie["message"] = "Donne rejouée à l'identique. " + partie["message"]
    return jsonify({"succes": True, "scores": list(partie["scores"])})


def calculer_conseil_live(partie, data):
    """Exécuté sur l'exécuteur du Professeur : une seule évaluation par état de jeu (le double clic lit le cache)."""
    cle = (partie["etat"], len(partie["encheres"]), len(partie["historique"]))
    cache = partie.get("conseil_live")
    if cache and cache["cle"] == cle:
        return cache["conseil"]
    if partie["etat"] == "annonces":
        conseil = conseil_enchere_live(
            partie["mains"][0], partie["encheres"], partie["contrat"], partie["reponse_coinche"],
            partie["scores"][0], partie["scores"][1], data.get("bareme", "contrat")
        )
    else:
        atout = partie["contrat"]["atout"]
        jouables = cartes_jouables(partie["mains"][0], partie["pli_en_cours"], atout, 0, REGLES_STANDARD)
        belote_declaree = (
            (partie["joueur_belote"], partie["belote_etape"])
            if partie.get("joueur_belote") is not None and partie.get("belote_etape", 0) > 0
            else None
        )
        conseil = conseil_carte_live(
            list(partie["mains"][0]), jouables, list(partie["pli_en_cours"]), dict(partie["contrat"]),
            list(partie["historique"]), list(partie["encheres"]), belote_declaree
        )
    partie["conseil_live"] = {"cle": cle, "conseil": conseil}
    return conseil


@app.route("/api/conseil_live", methods=["POST"])
def route_conseil_live():
    """Conseil du Professeur en direct, réservé au tour du joueur Sud (enchères ou jeu de la carte)."""
    partie, bots, data = obtenir_session()
    tour_humain = partie["tour"] == 0 and (
        partie["etat"] == "annonces" or (partie["etat"] == "jeu" and len(partie["pli_en_cours"]) < 4)
    )
    if not tour_humain:
        return jsonify({"erreur": "Ce n'est pas votre tour"}), 400
    try:
        return jsonify(_EXECUTEUR_PROFESSEUR.submit(calculer_conseil_live, partie, data).result())
    except Exception as e:
        print(f"Avertissement conseil live: {e}", flush=True)
        return jsonify({"erreur": "Conseil indisponible"}), 500


@app.route("/api/export_donne")
def route_export_donne():
    partie, bots, data = obtenir_session()
    if not partie["mains_initiales_toutes"][0]:
        return jsonify({"texte": "Aucune donne enregistrée."})
    collecter_analyses_coups(partie)
    lignes = [
        "=" * 60,
        "RAPPORT D'ANALYSE DE DONNE — COINCHE IA",
        "=" * 60
    ]
    noms_niveaux = {
        "normal": "IA Rapide (Réseau V2)",
        "expert": "Grand Maître (V13)",
        "coop": "Bot-Coop"
    }
    lignes.append(f"\nNiveau des bots : {noms_niveaux.get(data.get('niveau', 'coop'))}")
    lignes.append(f"Donneur : {nom_joueur(partie['donneur'])}")
    if partie["contrat"]:
        c = partie["contrat"]
        coinche_str = ["Non coinché", "COINCHÉ (x2)", "SURCOINCHÉ (x3)"][c.get("coinche", 0)]
        nom_c = "CAPOT" if c.get("capot") else c["valeur"]
        lignes.append(f"Contrat final : {nom_c} {c['atout']} par {nom_joueur(c['joueur'])} — {coinche_str}")
    else:
        lignes.append("Contrat final : Aucun (passe générale)")
    lignes.append("\n--- DÉROULEMENT DES ENCHÈRES ---")
    for j, d in partie["encheres"]:
        nom_j = nom_joueur(j)
        action = f"{d[0]} {d[1]}" if isinstance(d, tuple) else str(d).upper()
        lignes.append(f"  {nom_j:18} : {action}")
    lignes.append("\n--- MAINS DE DÉPART (cartes triées) ---")
    for p in range(4):
        cartes_str = " ".join(f"{r}{c}" for r, c in trier_main(partie["mains_initiales_toutes"][p]))
        lignes.append(f"  {nom_joueur(p):18} : {cartes_str}")
    if partie["historique"]:
        lignes.append("\n--- DÉROULEMENT DU JEU DE LA CARTE ---")
        atout = partie["contrat"]["atout"] if partie["contrat"] else "♠"
        regles = REGLES_STANDARD
        for num_pli in range(1, 9):
            idx_deb = (num_pli - 1) * 4
            idx_fin = num_pli * 4
            if idx_deb >= len(partie["historique"]): break
            cartes_pli = partie["historique"][idx_deb:idx_fin]
            detail_pli = "  ".join(f"{nom_joueur(j)}:{r}{c}" for j, (r, c) in cartes_pli)
            if len(cartes_pli) == 4:
                gagnant, c_gagnante = gagnant_pli(cartes_pli, atout)
                pts = sum(points(c, atout) for _, c in cartes_pli)
                if num_pli == 8: pts += regles["dix_de_der"]
                lignes.append(f"  Pli {num_pli} : {detail_pli}")
                lignes.append(f"         ==> Remporté par {nom_joueur(gagnant)} avec {c_gagnante[0]}{c_gagnante[1]} (+{pts} pts)")
    b = partie["bilan_donne"]
    if b:
        lignes.append("\n--- BILAN DE LA DONNE ---")
        lignes.append(f"  Points cartes : Vous {b['pts_nous']} — {b['pts_eux']} Eux")
        lignes.append(f"  Plis faits    : Vous {b['plis_nous']} — {b['plis_eux']} Eux")
        lignes.append(f"  Belote        : {b['belote']}")
        statut = "RÉUSSI" if b["reussi"] else "CHUTÉ"
        lignes.append(f"  Résultat      : {b['contrat_nom']} est {statut}")
        lignes.append(f"  Marque donne  : Vous +{b['marque_nous']} | Eux +{b['marque_eux']}")
        lignes.append(f"  SCORE TOTAL   : Vous {partie['scores'][0]} — {partie['scores'][1]} Eux")
    if partie["debrief_encheres"]:
        lignes.append("\n--- ANALYSE PROFESSEUR : ENCHÈRES ---")
        for txt in partie["debrief_encheres"]:
            lignes.append(f"  {txt}")
    if partie["debrief_carte"]:
        lignes.append("\n--- ANALYSE PROFESSEUR : JEU DE LA CARTE ---")
        for item in partie["debrief_carte"]:
            lignes.append(f"\n  [Pli {item['num_pli']}] Vous avez joué {item['carte_jouee'][0]}{item['carte_jouee'][1]} — Note : {item['label']}")
            lignes.append(f"    Message : {item['message']}")
            lignes.append(f"    Tactique : {item['explication']}")
            if not item.get("est_force") and item.get("options"):
                opts_str = " | ".join(f"{o['carte']}: {o.get('proba', o.get('note', ''))}" for o in item['options'])
                lignes.append(f"    Options évaluées : {opts_str}")
    lignes.append("\n" + "=" * 60)
    return jsonify({"texte": "\n".join(lignes)})


@app.route("/test_cartes")
def test_cartes():
    return render_template("test_cartes.html")


@app.route("/api/nouvelle_partie", methods=["POST"])
@app.route("/api/rejouer_match", methods=["POST"])
def route_rejouer_match():
    """Réinitialise complètement le match : scores 0–0, feuille de marque vidée, nouvelle donne."""
    partie, bots, data = obtenir_session()
    partie["scores"] = [0, 0]
    partie["donneur"] = 0
    partie["paquet"] = None
    partie["match_termine"] = False
    partie["feuille_marque"] = []
    partie["bilan_match"] = None
    partie["stats_match"] = {
        "donnes_jouees": 0,
        "contrats_pris": [0, 0],
        "contrats_reussis": [0, 0],
        "coinches_reussies": 0,
        "total_coups_humain": 0,
        "coups_parfaits_humain": 0.0,
        "chance_distribution_total": 0,
        "bad_beats": 0,
        "coups_de_chance": 0,
        "erreurs_humain": 0,
        "total_encheres_humain": 0,
        "bonnes_encheres_humain": 0
    }
    demarrer_nouvelle_donne(partie)
    return jsonify({"succes": True, "scores": list(partie["scores"])})


@app.route("/rapport")
def route_rapport():
    """Sert l'étude : PDF si disponible (ouvert dans l'onglet), sinon DOCX (téléchargement), sinon 404."""
    racine = Path(__file__).resolve().parent
    pdf = racine / "static" / "rapport_coinche.pdf"
    docx = racine / "rapport_coinche.docx"
    if pdf.is_file():
        return send_file(pdf, mimetype="application/pdf", download_name="rapport_coinche.pdf")
    if docx.is_file():
        return send_file(
            docx, as_attachment=True, download_name="rapport_coinche.docx",
            mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    abort(404)


@app.route("/health")
def health():
    return {"status": "ok", "champion": "V13", "version": APP_VERSION}, 200


port = int(os.environ.get("PORT", 5001))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=port, debug=False)
