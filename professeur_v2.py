"""Outils de conseils pédagogiques pour les enchères et le jeu de la carte."""
import random
from pathlib import Path
import numpy as np
import torch
from moteur import cartes_jouables, COULEURS, points, gagnant_pli, RANGS
from regles import REGLES_STANDARD, VARIANTE_POINTS_FAITS
from systeme_v2 import SysV2, niveau_v2
from montecarlo import manques, bilan_passe, belote_imaginee, contrat_reussi
from detective_v3 import imaginer_v3
from ia_joueur import cartes_sont_equivalentes_rapide
from bot_mc_ia_v6 import BotMCIAv6, FICHIER_V6_RESEAU
from bot_champion_v8 import BotChampionV8
from bot_champion_v13 import BotChampionV13, FICHIER_ENSEMBLE_V13
from ia_encheres_v12 import JoueurEncheresV12
from ia_encheres_pro import (
    candidats_encheres_chaudes,
    est_situation_chaude,
)


# Les deux premiers plis utilisent les évaluations rapides; les suivants sont simulés.
_ROOT = Path(__file__).resolve().parent
_PROF_BOT = BotMCIAv6(
    nb_simulations=25,
    fichier_reseau=str(_ROOT / FICHIER_V6_RESEAU),
)
_PROF_BOT_V8 = BotChampionV8()


def diagnostiquer_erreur_carte(c_jouee, top_c, jouables, main, pli, contrat, joueur, historique, sont_equiv, ecart_proba, ecart_pts):
    """Return a short explanation of the difference from the recommended card."""
    del jouables, main, pli, contrat, joueur, historique
    if c_jouee == top_c or sont_equiv or ecart_proba <= 0.08:
        return "Meilleur coup à ce stade de la donne."
    gap = max(0, int(round(abs(ecart_pts))))
    if gap == 0:
        gap = int(round(ecart_proba * 100))
    return (
        f"Écart estimé de −{gap} pts par rapport au meilleur coup "
        f"({top_c[0]}{top_c[1]})."
    )


def _evaluer_pli12_v8(
    main,
    jouables,
    pli,
    contrat,
    joueur,
    carte_jouee,
    historique,
    encheres,
    regles,
    belote_declaree,
    num_pli,
    snapshot,
):
    _PROF_BOT_V8.historique = list(historique)
    _PROF_BOT_V8.encheres = list(encheres) if encheres else []
    _PROF_BOT_V8.belote_declaree = belote_declaree
    top_carte = _PROF_BOT_V8.jouer_carte(
        main, jouables, pli, contrat, joueur, regles
    )
    scores = _PROF_BOT_V8._last_policy_scores
    score_key = "pli1_pro" if num_pli == 1 else "pli2_pro"
    if scores is None or score_key not in scores:
        raise RuntimeError(
            f"Les évaluations du Pli {num_pli} sont absentes."
        )

    score_by_card = {
        card: float(score)
        for card, score in zip(scores["cards"], scores[score_key])
    }
    if set(score_by_card) != set(jouables):
        raise RuntimeError(
            f"Les cartes évaluées ne correspondent pas aux coups légaux "
            f"du Pli {num_pli}."
        )

    sont_equiv = cartes_sont_equivalentes_rapide(
        carte_jouee,
        top_carte,
        main,
        pli,
        contrat["atout"],
        historique,
    )
    regret = max(
        0.0,
        max(score_by_card.values()) - score_by_card[carte_jouee],
    )
    if carte_jouee == top_carte or sont_equiv or regret <= 0.08:
        apprec = ("Meilleur coup", "green", "🌟 Meilleur coup")
    elif regret <= 0.16:
        apprec = ("Bon coup", "blue", "👍 Bon coup")
    elif regret <= 0.25:
        apprec = ("Imprécision", "orange", f"⚠️ Imprécision — Préférable : {top_carte[0]}{top_carte[1]}")
    else:
        apprec = ("Erreur", "red", f"❌ Erreur — Préférable : {top_carte[0]}{top_carte[1]}")

    top_score = max(score_by_card.values())
    options = [
        {
            "carte": f"{card[0]}{card[1]}",
            "proba": (
                "Meilleur"
                if card == top_carte
                else f"−{abs((score_by_card[card] - top_score) * 100):.0f} pts"
            ),
            "pts": "—",
            "top": card == top_carte,
        }
        for card in sorted(
            jouables,
            key=lambda card: (card == top_carte, score_by_card[card]),
            reverse=True,
        )
    ]
    snapshot.update({
        "label": apprec[0],
        "couleur": apprec[1],
        "message": apprec[2],
        "top_carte": top_carte,
        "ecart": regret,
        "explication": (
            "Meilleur coup à ce stade de la donne."
            if carte_jouee == top_carte or sont_equiv or regret <= 0.08
            else (
                f"Écart estimé de −{(top_score - score_by_card[carte_jouee]) * 100:.0f} "
                f"pts par rapport au meilleur coup ({top_carte[0]}{top_carte[1]})."
            )
        ),
        "options": options,
    })
    return snapshot



def evaluer_decision_carte(
    main,
    jouables,
    pli,
    contrat,
    joueur,
    carte_jouee,
    historique,
    encheres,
    regles,
    belote_declaree=None,
):
    """Évalue les deux premiers plis directement, puis les suivants par simulation."""
    atout = contrat["atout"]
    num_pli = len(historique) // 4 + 1
    
    snapshot = {
        "num_pli": num_pli,
        "main_moment": list(main),
        "pli_moment": [(j, f"{c[0]}{c[1]}") for j, c in pli],
        "carte_jouee": carte_jouee,
        "jouables": list(jouables),
        "est_force": len(jouables) <= 1
    }

    if len(jouables) <= 1:
        snapshot.update({
            "label": "Forcé",
            "couleur": "grey",
            "message": "Coup forcé (une seule carte légale).",
            "explication": "Choix imposé par les règles de la belote.",
            "options": [{"carte": f"{carte_jouee[0]}{carte_jouee[1]}", "proba": "100 %", "pts": "-", "top": True}]
        })
        return snapshot

    if num_pli <= 2:
        return _evaluer_pli12_v8(
            main,
            jouables,
            pli,
            contrat,
            joueur,
            carte_jouee,
            historique,
            encheres,
            regles,
            belote_declaree,
            num_pli,
            snapshot,
        )

    eq, attaque = joueur % 2, contrat["joueur"] % 2
    N = _PROF_BOT.nb_simulations

    # Tirage de N mains avec le détective v3 par rejeu des enchères
    mains_echantillons = [
        imaginer_v3(main, joueur, list(historique), list(encheres) if encheres else [], atout, regles)
        for _ in range(N)
    ]

    victoires = {c: 0 for c in jouables}
    pts_totaux = {c: 0 for c in jouables}

    # Points et plis déjà réalisés dans les plis passés de la donne
    passe_pts, passe_plis = bilan_passe(historique, atout)

    # Transmettre le contexte réel au simulateur (indispensable pour le Dix de Der et les coupes !)
    _PROF_BOT.historique = list(historique)
    _PROF_BOT.encheres = list(encheres) if encheres else []
    _PROF_BOT.belote_declaree = belote_declaree

    # Simulations déroulées par le réseau V2 d'élite (inclut déjà bilan_passe + Dix de Der)
    for m_sim in mains_echantillons:
        bel = belote_imaginee(m_sim, historique, atout)
        for c in jouables:
            pts_cumules, plis_cumules = _PROF_BOT.simuler_avec_ia_v2(m_sim, pli, atout, contrat, joueur, c, regles)

            reussi = contrat_reussi(contrat, pts_cumules[attaque], plis_cumules[attaque], bel == attaque, regles)
            gagne = reussi if eq == attaque else not reussi
            if gagne:
                victoires[c] += 1
            pts_totaux[c] += pts_cumules[eq]


    scores_compares = {c: (victoires[c] / N) * 1000.0 + (pts_totaux[c] / N) for c in jouables}
    top_carte = max(jouables, key=scores_compares.get)

    sont_equiv = cartes_sont_equivalentes_rapide(carte_jouee, top_carte, main, pli, atout, historique)
    
    p_top = victoires[top_carte] / N
    p_jouee = victoires[carte_jouee] / N
    ecart_proba = 0.0 if sont_equiv else max(0.0, p_top - p_jouee)
    ecart_pts = (pts_totaux[top_carte] - pts_totaux[carte_jouee]) / N

    # Formatage des options évaluées
    options = []
    for c in sorted(jouables, key=scores_compares.get, reverse=True):
        is_top = (c == top_carte)
        options.append({
            "carte": f"{c[0]}{c[1]}",
            "proba": f"{int((victoires[c] / N) * 100)} %",
            "pts": f"{int(pts_totaux[c] / N)} pts",
            "top": is_top
        })

    # Diagnostic tactique (reçoit la vraie marge ecart_proba)
    explication = diagnostiquer_erreur_carte(
        carte_jouee, top_carte, jouables, main, pli, contrat, joueur,
        historique, sont_equiv, ecart_proba, ecart_pts
    )

    # Étiquettes pédagogiques avec tolérance réaliste de simulation (8 % = 2 donnes sur 25)
    if carte_jouee == top_carte or sont_equiv or ecart_proba <= 0.08:
        apprec = ("Meilleur coup", "green", "🌟 Meilleur coup")
    elif ecart_proba <= 0.16:
        apprec = ("Bon coup", "blue", "👍 Bon coup")
    elif ecart_proba <= 0.25:
        apprec = ("Imprécision", "orange", f"⚠️ Préférable : {top_carte[0]}{top_carte[1]}")
    else:
        apprec = ("Erreur", "red", f"❌ Erreur — Préférable : {top_carte[0]}{top_carte[1]}")

    snapshot.update({
        "label": apprec[0],
        "couleur": apprec[1],
        "message": apprec[2],
        "top_carte": top_carte,
        "ecart": ecart_proba,
        "explication": explication,
        "options": options
    })
    return snapshot


# =============================================================================
# MODULE ENCHÈRES OFFICIEL : ESPÉRANCES CHIFFRÉES + SYSTÈME V2 & COINCHE
# =============================================================================

def simuler_esperance_options_tour(main_depart, encheres_avant, action_choisie, joueur_humain=0, nb_simuls=20):
    """Calcule par simulation l'espérance en points de marque des différentes options."""
    regles = REGLES_STANDARD

    # 1. Contrat en cours avant que l'humain ne parle
    dernier_contrat = None
    for j_p, d_p in encheres_avant:
        if isinstance(d_p, tuple):
            dernier_contrat = (j_p, d_p[0], d_p[1])

    # DÉTECTION SPÉCIALE : RÉPONSE À UNE COINCHE ADVERSE !
    derniere_action_adverse = None
    for j_p, d_p in reversed(encheres_avant):
        if j_p % 2 != joueur_humain % 2:
            derniere_action_adverse = d_p
            break

    en_reponse_coinche = (derniere_action_adverse == "coinche") and dernier_contrat and (dernier_contrat[0] % 2 == joueur_humain % 2)

    if en_reponse_coinche:
        # Seules 2 options légales existent sur terre : Passe ou Surcoinche !
        options = ["passe", "surcoinche"]
        preneur_actuel, val_actuelle, coul_actuelle = dernier_contrat
        bilan = {}
        # Évaluation directe des 2 options
        for opt in options:
            mult = 3 if opt == "surcoinche" else 2
            c_test = {"valeur": val_actuelle, "atout": coul_actuelle, "joueur": preneur_actuel, "coinche": mult - 1, "capot": False}
            lbl = f"Surcoinche ({val_actuelle} {coul_actuelle} x3)" if opt == "surcoinche" else f"Passe ({val_actuelle} {coul_actuelle} x2)"
            
            gains = []
            mains_sims = [imaginer_v3(main_depart, joueur_humain, [], list(encheres_avant), coul_actuelle, regles) for _ in range(nb_simuls)]
            for m in mains_sims:
                pts_t, pl_t = _PROF_BOT.simuler_avec_ia_v2(m, [], coul_actuelle, c_test, joueur_humain, m[joueur_humain][0], regles)
                bel = belote_imaginee(m, [], coul_actuelle)
                reussi = contrat_reussi(c_test, pts_t[preneur_actuel % 2], pl_t[preneur_actuel % 2], bel == (preneur_actuel % 2), regles)
                gain = (val_actuelle * mult) if reussi else (-val_actuelle * mult)
                gains.append(gain)
            bilan[lbl] = round(float(np.mean(gains)), 1)
        return bilan

    # 2. Identifier les couleurs annoncées par les adversaires
    couleurs_adverses = {
        act[1] for j_p, act in encheres_avant
        if isinstance(act, tuple) and (j_p % 2 != joueur_humain % 2)
    }

    # Options à tester
    options = ["passe"]
    est_adverse = False
    val_actuelle = 80
    coul_actuelle = "?"
    preneur_actuel = 1

    # Couleurs éligibles pour l'humain (exclut strictement les couleurs adverses)
    couleurs_libres = [c for c in COULEURS if c not in couleurs_adverses]

    if dernier_contrat:
        preneur_actuel, val_actuelle, coul_actuelle = dernier_contrat
        est_adverse = (preneur_actuel % 2 != joueur_humain % 2)
        if est_adverse:
            options.append("coinche")

        palier_suivant = val_actuelle + 10
        if palier_suivant <= 160:
            # 1. Meilleure couleur libre en main
            if couleurs_libres:
                coul_pref = max(couleurs_libres, key=lambda c: sum(1 for x in main_depart if x[1] == c))
                options.append((palier_suivant, coul_pref))

            # 2. Soutien du partenaire uniquement (si le contrat n'est PAS adverse)
            if not est_adverse:
                if (palier_suivant, coul_actuelle) not in options:
                    options.append((palier_suivant, coul_actuelle))
    else:
        # En ouverture : tester Passe, 80, 90, 100 dans la meilleure couleur
        coul_pref = max(COULEURS, key=lambda c: sum(1 for x in main_depart if x[1] == c))
        for v in (80, 90, 100):
            options.append((v, coul_pref))

    # Ajouter le choix réel du joueur s'il n'est pas déjà dans la liste (même si sous-optimal)
    if action_choisie not in options:
        options.append(action_choisie)

    # 3. Tirage de donnes cohérentes avec les enchères passées
    donneur = (encheres_avant[0][0] - 1) % 4 if encheres_avant else 0
    atout_sim = coul_actuelle if dernier_contrat else "♠"
    
    mains_sims = []
    for _ in range(nb_simuls):
        mains_sims.append(imaginer_v3(main_depart, joueur_humain, [], list(encheres_avant), atout_sim, regles))

    eq_humain = joueur_humain % 2
    bilan = {}

    # 4. Évaluation de chaque option en marque nette
    for opt in options:
        if opt == "passe":
            if dernier_contrat is None:
                # Passe générale = 0 point
                bilan["Passe (redistribution)"] = 0.0
                continue
            c = {"valeur": val_actuelle, "atout": coul_actuelle, "joueur": preneur_actuel, "coinche": 0, "capot": False}
            lbl = f"Passe ({val_actuelle} {coul_actuelle})"
        elif opt == "coinche":
            if dernier_contrat is None:
                continue
            c = {"valeur": val_actuelle, "atout": coul_actuelle, "joueur": preneur_actuel, "coinche": 1, "capot": False}
            lbl = f"Coinche ({val_actuelle} {coul_actuelle})"
        elif isinstance(opt, tuple):
            v, co = opt
            est_capot = (v == regles["valeur_capot"])
            c = {"valeur": v, "atout": co, "joueur": joueur_humain, "coinche": 0, "capot": est_capot}
            lbl = f"{'Capot' if est_capot else v} {co}"
        else:
            continue

        gains = []
        mult = 2 if c.get("coinche", 0) > 0 else 1
        val_c = c["valeur"]

        for m in mains_sims:
            m_eval = [list(mm) for mm in m]
            
            # SI OPTION COINCHE : Partenaire minimaliste (zéro As pour tester si l'humain bat le preneur tout seul !)
            if opt == "coinche":
                part = (joueur_humain + 2) % 4
                adv_e = (joueur_humain + 3) % 4
                as_p = [carte for carte in m_eval[part] if carte[0] == "A"]
                for a_carte in as_p:
                    petites = [carte for carte in m_eval[adv_e] if carte[0] in ("7", "8", "9") and carte[1] != c["atout"]]
                    if petites:
                        ech = petites[0]
                        m_eval[part].remove(a_carte); m_eval[adv_e].remove(ech)
                        m_eval[part].append(ech); m_eval[adv_e].append(a_carte)

            pts_tot, plis_tot = _PROF_BOT.simuler_avec_ia_v2(m_eval, [], c["atout"], c, joueur_humain, m_eval[joueur_humain][0], regles)
            bel = belote_imaginee(m_eval, [], c["atout"])
            camp_p = c["joueur"] % 2
            reussi = contrat_reussi(c, pts_tot[camp_p], plis_tot[camp_p], bel == camp_p, regles)
            
            if camp_p == eq_humain:
                gain = (val_c * mult) if reussi else (-val_c * mult)
            else:
                gain = (val_c * mult) if not reussi else (-val_c * mult)
            gains.append(gain)

        esp_brute = round(float(np.mean(gains)), 1)
        
        # Pénalité de sécurité sur la coinche : à 50/50, coincher est une erreur de risque !
        # La coinche n'est valorisée que si le gain net dépasse largement la sécurité du Passe
        if opt == "coinche" and esp_brute <= 20.0:
            esp_brute = round(esp_brute - 30.0, 1)

        bilan[lbl] = esp_brute

    return bilan


def force_defensive_coinche(main, atout):
    """Calcule la force de coinche sur les atouts selon la formule validée."""
    force = 0
    atouts_main = [c for c in main if c[1] == atout]
    nb_atouts = len(atouts_main)
    rangs_atout = [c[0] for c in atouts_main]

    if "V" in rangs_atout: force += 2
    if "9" in rangs_atout and nb_atouts >= 3: force += 1
    if nb_atouts >= 3: force += (nb_atouts - 2)
    if ("R" in rangs_atout or "D" in rangs_atout): force += 1
    return force


def classer_options_enchere(main_depart, joueur, dernier_c, encheres_avant, decision_recommandee, extras, couleurs_adv, regles_act, bot_v9_enc):
    """Note les options d'une situation chaude : (meilleure action, [(action, écart en pts)] trié), ou (None, []) si moins de 2 options."""
    cands = list(candidats_encheres_chaudes(
        main_depart, joueur, dernier_c, encheres_avant, decision_recommandee, regles_act
    ))
    for extra in extras:
        if extra not in cands and not (isinstance(extra, tuple) and extra[1] in couleurs_adv):
            cands.append(extra)
    if len(cands) < 2:
        return None, []
    vals = bot_v9_enc._modele_decision(
        main_depart, joueur, dernier_c, encheres_avant, cands, regles_act, decision_recommandee
    )
    max_v = max(float(value) for value in vals)
    meilleure_action = cands[max(range(len(vals)), key=lambda index: float(vals[index]))]
    scored = sorted(
        [(act, (float(v) - max_v) * 100.0) for act, v in zip(cands, vals)],
        key=lambda item: item[1],
        reverse=True,
    )
    return meilleure_action, scored


_BOT_CHAMPION = None


def _bot_champion():
    """Champion V12 partagé (chargé au premier conseil : sa décision inclut le Match Play Bellman)."""
    global _BOT_CHAMPION
    if _BOT_CHAMPION is None:
        _BOT_CHAMPION = BotChampionV13()
    return _BOT_CHAMPION


def _libelle_enchere(action):
    return f"{action[0]} {action[1]}" if isinstance(action, tuple) else str(action).upper()


def conseil_enchere_live(main, encheres, contrat, en_reponse_coinche, score_nous, score_eux, bareme="contrat"):
    """Conseil en direct aux enchères du joueur Sud : même modèle que l'analyse, Bellman en zone de fin de match."""
    if en_reponse_coinche:
        return {
            "recommande": "Passe",
            "options": [],
            "notes": ["Coinché : seules Passe ou Surcoinche sont légales. Passe de sécurité conseillée."],
        }

    regles_act = VARIANTE_POINTS_FAITS if bareme != "contrat" else REGLES_STANDARD
    dernier_c = None
    for j_prec, act_prec in encheres:
        if isinstance(act_prec, tuple):
            dernier_c = {"valeur": act_prec[0], "atout": act_prec[1], "joueur": j_prec, "coinche": 0, "capot": False}

    sys_v2 = SysV2()
    sys_v2.encheres = list(encheres)
    decision_recommandee = sys_v2.annoncer(main, 0, dernier_c, regles_act)
    bot_v9_enc = JoueurEncheresV12(fichier_ensemble=FICHIER_ENSEMBLE_V13, lambda_lcb=1.0, marge_derogation_pts=20.0)
    bot_v9_enc.encheres = list(encheres)
    decision_v9 = bot_v9_enc.annoncer(main, 0, dernier_c, regles_act)
    couleurs_adv = {act[1] for j_p, act in encheres if isinstance(act, tuple) and j_p % 2 != 0}

    options = []
    if est_situation_chaude(main, 0, dernier_c, encheres, decision_recommandee):
        meilleure_action, scored = classer_options_enchere(
            main, 0, dernier_c, encheres, decision_recommandee,
            (decision_v9,), couleurs_adv, regles_act, bot_v9_enc,
        )
        for act, ecart in scored[:4]:
            options.append({
                "libelle": _libelle_enchere(act),
                "ecart": "Meilleur" if act == meilleure_action else f"−{abs(ecart):.0f} pts",
                "top": act == meilleure_action,
            })

    notes = []
    recommande = decision_v9
    decision_match = conseil_match_play(main, encheres, contrat, score_nous, score_eux, bareme)
    if decision_match is not None:
        recommande = decision_match
        notes.append("🏁 Fin de match : conseil Match Play (Bellman).")

    if dernier_c and dernier_c["joueur"] % 2 != 0:
        force = force_defensive_coinche(main, dernier_c["atout"])
        seuil_reco = max(1, 4 - (dernier_c["valeur"] - 80) // 20)
        if force >= seuil_reco:
            notes.append(f"💡 Coinche possible : force {force} (seuil conseillé : {seuil_reco}).")

    return {"recommande": _libelle_enchere(recommande), "options": options, "notes": notes}


def conseil_match_play(main, encheres, contrat, score_nous, score_eux, bareme="contrat"):
    """Décision du Champion V12 corrigée par Bellman, uniquement en zone de fin de match (None sinon)."""
    bot = _bot_champion()
    bot.encheres = list(encheres)
    bot.scores_match = (score_nous, score_eux)
    regles = dict(REGLES_STANDARD, mode_score=bareme)
    if bot._contexte_match_play(0, contrat, regles) is None:
        return None
    return bot.annoncer(main, 0, contrat, regles)


def conseil_carte_live(main, jouables, pli, contrat, historique, encheres, belote_declaree=None):
    """Conseil en direct au jeu de la carte : évaluation de l'analyse, sans carte jouée."""
    analyse = evaluer_decision_carte(
        main, jouables, pli, contrat, 0, jouables[0], historique, encheres, REGLES_STANDARD,
        belote_declaree=belote_declaree,
    )
    options = analyse["options"]
    meilleure = next((o for o in options if o["top"]), options[0])
    pct_meilleure = int(meilleure["proba"].split()[0]) if meilleure["proba"].endswith("%") else 0
    liste = []
    for o in options:
        if o["top"]:
            ecart = "Meilleur"
        elif o["proba"].endswith("pts"):
            ecart = o["proba"]  # Plis 1–2 : écart de la politique, en points
        else:
            ecart_pct = pct_meilleure - int(o["proba"].split()[0])  # Plis 3–8 : écart de chances de victoire
            ecart = f"−{ecart_pct} %" if ecart_pct else "Égal"
        liste.append({"libelle": o["carte"], "ecart": ecart, "top": o["top"]})
    return {"recommande": meilleure["carte"], "options": liste, "notes": []}


def analyser_encheres_humain(main_depart, encheres_partie, joueur_humain=0, score_nous=0, score_eux=0, bareme="contrat"):
    """Analyse les enchères jouées et donne une recommandation concise."""
    commentaires = []
    actions_humain = [(idx, d) for idx, (j, d) in enumerate(encheres_partie) if j == joueur_humain]
    if not actions_humain:
        return ["📍 Aucune action enregistrée pour le joueur Sud."], []

    sys_v2 = SysV2()

    regles_act = VARIANTE_POINTS_FAITS if bareme != "contrat" else REGLES_STANDARD
    bot_v9_enc = JoueurEncheresV12(fichier_ensemble=FICHIER_ENSEMBLE_V13, lambda_lcb=1.0, marge_derogation_pts=20.0)


    notes_actions = []

    for tour_num, (idx_action, action) in enumerate(actions_humain, 1):
        encheres_avant = encheres_partie[:idx_action]
        action_nom = f"{action[0]} {action[1]}" if isinstance(action, tuple) else str(action).upper()

        dernier_c = None
        for j_prec, act_prec in encheres_avant:
            if isinstance(act_prec, tuple):
                dernier_c = {
                    "valeur": act_prec[0],
                    "atout": act_prec[1],
                    "joueur": j_prec,
                    "coinche": 0,
                    "capot": False
                }

        commentaires.append(f"📍 Tour {tour_num} : Vous avez choisi [{action_nom}]")

        # Détection : est-ce une réponse à une coinche adverse ?
        derniere_action_adv = None
        for j_p, d_p in reversed(encheres_avant):
            if j_p % 2 != joueur_humain % 2:
                derniere_action_adv = d_p
                break
        en_reponse_coinche = (derniere_action_adv == "coinche") and dernier_c and (dernier_c["joueur"] % 2 == joueur_humain % 2)

        # 1. CAS PARTICULIER : RÉPONSE À UNE COINCHE (seules options : Passe ou Surcoinche)
        if en_reponse_coinche:
            val_c = dernier_c["valeur"]
            coul_c = dernier_c["atout"]
            # Simulation rapide des 2 seules options
            mult_sur = 3
            mult_passe = 2
            # Le Passe est le choix de bon sens sauf jeu exceptionnel
            if action == "surcoinche":
                commentaires.append(f"  💣 Surcoinche : vous avez triplé la mise sur {val_c} {coul_c}.")
                note_tour = 0.8
            else:
                commentaires.append(f"  ✋ Passe de sécurité : vous acceptez le contrat coinché ({val_c} {coul_c}, x2).")
                note_tour = 1.0
            notes_actions.append(note_tour)
            if tour_num < len(actions_humain):
                commentaires.append("---")
            continue

        # 2. Comparer le choix du joueur à la recommandation affichée.
        sys_v2.encheres = list(encheres_avant)
        decision_recommandee = sys_v2.annoncer(main_depart, joueur_humain, dernier_c, regles_act)
        nom_reco = f"{decision_recommandee[0]} {decision_recommandee[1]}" if isinstance(decision_recommandee, tuple) else str(decision_recommandee).upper()

        bot_v9_enc.encheres = list(encheres_avant)
        decision_v9 = bot_v9_enc.annoncer(main_depart, joueur_humain, dernier_c, regles_act)
        nom_v9 = f"{decision_v9[0]} {decision_v9[1]}" if isinstance(decision_v9, tuple) else str(decision_v9).upper()

        couleurs_adv_tour = {
            act[1] for j_p, act in encheres_avant
            if isinstance(act, tuple) and (j_p % 2 != joueur_humain % 2)
        }
        annonce_adverse = isinstance(action, tuple) and (action[1] in couleurs_adv_tour)

        # Les options sont évaluées avec le même modèle que la recommandation.
        if est_situation_chaude(main_depart, joueur_humain, dernier_c, encheres_avant, decision_recommandee):
            meilleure_action, scored = classer_options_enchere(
                main_depart, joueur_humain, dernier_c, encheres_avant, decision_recommandee,
                (decision_v9, action), couleurs_adv_tour, regles_act, bot_v9_enc,
            )
            if scored:
                top_show = scored[:4]
                if all(act != action for act, _ in top_show):
                    top_show.extend(item for item in scored if item[0] == action)
                options_text = []
                for act, ecart in top_show:
                    lbl = f"{act[0]} {act[1]}" if isinstance(act, tuple) else str(act).upper()
                    suffix = "(Meilleur)" if act == meilleure_action else f"(−{abs(ecart):.0f} pts)"
                    options_text.append(f"{lbl} {suffix}")
                commentaires.append("  Options : " + " · ".join(options_text))

        # Notation et recommandation unique
        ecart_action = (
            next((abs(ec) for a, ec in scored if a == action), None)
            if commentaires and commentaires[-1].startswith("  Options : ")
            else None
        )
        note_tour = 0.6
        if annonce_adverse:
            commentaires.append(f"  ⚠️ Couleur déjà annoncée par l'adversaire : {action_nom}.")
            commentaires.append(f"  Préférable : {nom_v9}.")
            note_tour = 0.0
        elif action == decision_v9:
            commentaires.append(f"  ✅ Excellent choix : {action_nom}.")
            note_tour = 1.0
        elif ecart_action is not None and ecart_action <= 10.0:
            commentaires.append(f"  👍 Bon choix : {action_nom} (quasi équivalent à {nom_v9}).")
            note_tour = 0.9
        else:
            commentaires.append(f"  ⚠️ Préférable : {nom_v9}.")
            if action != "passe" and decision_v9 == "passe":
                commentaires.append(f"  Enchérir à {action_nom} était risqué.")
                note_tour = 0.4
            elif action == "passe" and decision_v9 != "passe":
                commentaires.append(f"  Votre jeu permettait d'annoncer {nom_v9}.")
                note_tour = 0.5

        # Coinche défensive
        if dernier_c and (dernier_c["joueur"] % 2 != joueur_humain % 2):
            force = force_defensive_coinche(main_depart, dernier_c["atout"])
            val = dernier_c["valeur"]
            seuil_reco = max(1, 4 - (val - 80) // 20)
            if force >= seuil_reco and action != "coinche":
                commentaires.append(f"  💡 Coinche possible : force {force} (seuil conseillé : {seuil_reco}).")
                note_tour = min(note_tour, 0.3)
            elif action == "coinche" and force < seuil_reco:
                commentaires.append(f"  ⚠️ Coinche risquée : force {force} (seuil conseillé : {seuil_reco}).")
                note_tour = 0.2

        notes_actions.append(note_tour)
        if tour_num < len(actions_humain):
            commentaires.append("---")

        # 4. Conseil lié au score de la partie.
        obj_match = 1500 if bareme == "ffb" else 1000
        manque_nous = obj_match - score_nous
        avance_nous = score_nous - score_eux
        retard_nous = score_eux - score_nous

        # Cas A : l'équipe est proche de la victoire.
        if bareme == "ffb" and manque_nous <= 60 and avance_nous >= 130 and action == "passe":
            commentaires.append("  🛡️ Passer suffit probablement à préserver votre avance.")
        # Cas B : Plafond d'arrivée
        elif manque_nous <= 80 and isinstance(action, tuple) and action[0] == 80:
            commentaires.append("  🏁 Cette annonce prudente peut suffire pour gagner la partie.")
        # Cas C : All-in du désespoir
        elif (obj_match - score_eux) <= 80 and retard_nous >= 350 and action == "coinche":
            commentaires.append("  💣 La coinche était nécessaire pour tenter de revenir au score.")

    return commentaires, notes_actions


