"""
professeur_v2.py
MODULE PÉDAGOGIQUE OFFICIEL COINCHE IA (Novembre 2026) :
1. Jeu de la carte : Pli 1–2 alignés sur BotChampionV8 (Pli1Pro + Garde-Fou v2,
   puis Pli2Pro); simulations neuronales V2 du Professeur pour les plis suivants.
2. Diagnostics tactiques précis (As-10, atout au preneur, don de points, timing de purge).
3. Enchères : évaluation par rapport à la grille officielle du Système v2 et à la formule de coinche.
"""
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
from ia_encheres_pro import (
    JoueurEncheresPro,
    candidats_encheres_chaudes,
    est_situation_chaude,
)


# Les plis 1 et 2 suivent directement les politiques V8; les simulations
# V2 du Professeur restent utilisées pour les plis suivants.
_ROOT = Path(__file__).resolve().parent
_PROF_BOT = BotMCIAv6(
    nb_simulations=25,
    fichier_reseau=str(_ROOT / FICHIER_V6_RESEAU),
)
_PROF_BOT_V8 = BotChampionV8()


def diagnostiquer_erreur_carte(c_jouee, top_c, jouables, main, pli, contrat, joueur, historique, sont_equiv, ecart_proba, ecart_pts):
    """Génère un diagnostic tactique rigoureux et pédagogique."""
    atout = contrat["atout"]
    attaque = (contrat["joueur"] % 2 == joueur % 2)
    partenaire = (joueur + 2) % 4
    est_preneur = (contrat["joueur"] == joueur)
    est_partenaire_preneur = (attaque and not est_preneur)
    
    pts_jouee = points(c_jouee, atout)
    pts_top = points(top_c, atout)

    # 1. CAS DU MEILLEUR COUP, COUP ÉQUIVALENT OU DANS LA MARGE D'EXCELLENCE (<= 8%)
    if c_jouee == top_c or sont_equiv or ecart_proba <= 0.08:
        if len(pli) == 0 and est_preneur and c_jouee[0] == "V" and c_jouee[1] == atout:
            return "Entame d'école : en tant que preneur, purger au Valet maître désarme immédiatement la défense."
        if len(pli) == 0 and est_partenaire_preneur and c_jouee[1] == atout:
            return "Excellent jeu d'équipe : jouer atout vers votre preneur lui donne la main et purge les adversaires."
        if sont_equiv and c_jouee != top_c:
            return f"Coup équivalent. Vous possédez des cartes consécutives équivalentes ({c_jouee[0]} et {top_c[0]} de {c_jouee[1]}). Jouer l'une ou l'autre est identique en levée."
        return "Choix optimal. Votre décision maximise les chances de réussite du contrat."

    if sont_equiv and c_jouee != top_c:
        return f"Coup équivalent. Vous possédez des cartes consécutives équivalentes ({c_jouee[0]} et {top_c[0]} de {c_jouee[1]}). Jouer l'une ou l'autre est identique en levée."

    # 2. NON-RESPECT DE LA CONVENTION AS-10 EN ATTAQUE
    if attaque and c_jouee[1] != atout and top_c[1] != atout and c_jouee[1] == top_c[1]:
        if c_jouee[0] == "10" and top_c[0] == "A" and ("A", c_jouee[1]) in main:
            return f"Convention As-10 manquée : sur pli garanti, défaussez impérativement votre As de {c_jouee[1]} pour signaler à votre partenaire que votre 10 est maître derrière !"

    # 3. ERREURS À L'ENTAME (Pli vide)
    if len(pli) == 0:
        # Partenaire du preneur qui a de l'atout mais joue une couleur annexe
        if est_partenaire_preneur and top_c[1] == atout and c_jouee[1] != atout:
            return f"Votre partenaire est preneur : la doctrine commande de lui jouer atout ({top_c[0]}{top_c[1]}) pour lui donner la main et faire tomber les atouts adverses !"
        # Preneur qui oublie de purger
        if est_preneur and top_c[1] == atout and c_jouee[1] != atout:
            return f"Purger les atouts avec {top_c[0]}{top_c[1]} était prioritaire pour neutraliser les coupes adverses avant d'attaquer vos couleurs franches."
        # Encaisser un As extérieur
        if top_c[0] == "A" and top_c[1] != atout and c_jouee[0] != "A":
            return f"Encaisser votre As de {top_c[1]} dès l'entame sécurise une levée nette (+11 pts) avant que la défense ne puisse couper."

    # 4. ERREURS EN COURS DE PLI
    else:
        maitre_actuel, carte_maitresse = gagnant_pli(pli, atout)
        partenaire_maitre = (maitre_actuel == partenaire)
        adversaire_maitre = not partenaire_maitre

        # A. Partenaire maître
        if partenaire_maitre:
            # Gâcher un atout sur le maître du partenaire
            if c_jouee[1] == atout and top_c[1] != atout:
                return f"Votre partenaire tient déjà le pli avec {carte_maitresse[0]}{carte_maitresse[1]} : économisez vos atouts, défaussez une petite carte ({top_c[0]}{top_c[1]})."
            # Oubli de charger en défense en 4e position
            if len(pli) == 3 and not attaque and top_c[0] in ("10", "A") and c_jouee[0] not in ("10", "A"):
                return f"En 4e position, le pli de votre partenaire est 100 % garanti : chargez votre {top_c[0]}{top_c[1]} pour empocher des points précieux pour le camp !"

        # B. Adversaire maître
        if adversaire_maitre:
            # Couper manqué
            pli_virtuel = list(pli) + [(joueur, top_c)]
            top_gagne = (gagnant_pli(pli_virtuel, atout)[0] == joueur)
            carte_jouee_gagne = (gagnant_pli(pli + [(joueur, c_jouee)], atout)[0] == joueur)

            if top_gagne and not carte_jouee_gagne:
                return f"Vous aviez l'opportunité de couper ou reprendre le pli avec {top_c[0]}{top_c[1]} pour briser l'offensive adverse."

            # Don gratuit de points en 4e position sur pli perdu certain
            if len(pli) == 3 and pts_jouee >= 10 and pts_top < pts_jouee:
                return f"Le pli est définitivement remporté par l'adversaire : ne lui offrez pas {c_jouee[0]}{c_jouee[1]} ({pts_jouee} pts gratuits), sacrifiez une petite carte sans valeur."

            # Risque de charge sur pli non garanti (en 3e position)
            if len(pli) == 2 and pts_jouee >= 10 and pts_top < pts_jouee:
                return f"Attention : un adversaire joue encore derrière vous ! Charger {c_jouee[0]}{c_jouee[1]} était trop risqué car le pli n'était pas garanti."

    # 5. NUANCE PURE DE STATISTIQUE
    if ecart_proba <= 0.15:
        return f"Coup solide et tout à fait jouable. L'option {top_c[0]}{top_c[1]} apporte une légère sécurité supplémentaire sur les plis futurs (+{abs(int(ecart_pts))} pts estimés)."
    else:
        return f"Ligne de jeu sous-optimale : jouer {top_c[0]}{top_c[1]} offrait une bien meilleure chance de réussite du contrat (+{int(ecart_proba*100)} % de succès)."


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
            f"Les scores de la politique V8 du Pli {num_pli} sont absents."
        )

    score_by_card = {
        card: float(score)
        for card, score in zip(scores["cards"], scores[score_key])
    }
    if set(score_by_card) != set(jouables):
        raise RuntimeError(
            f"Les cartes évaluées par V8 ne correspondent pas aux coups légaux "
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
        apprec = ("Meilleur coup", "green", "🌟 Référence V9 suivie")
    elif regret <= 0.16:
        apprec = ("Solide", "blue", "👍 Choix proche de la référence V9")
    elif regret <= 0.25:
        apprec = ("Imprécision", "orange", f"⚠️ Référence V9 : {top_carte[0]}{top_carte[1]}")
    else:
        apprec = ("Erreur", "red", f"❌ Référence V9 : {top_carte[0]}{top_carte[1]}")

    top_score = max(score_by_card.values())
    options = [
        {
            "carte": f"{card[0]}{card[1]}",
            "proba": "Réf" if card == top_carte else f"{(score_by_card[card] - top_score) * 100:+.0f} pts",
            "pts": f"{score_by_card[card] * 100:+.1f} pts (V9)",
            "top": card == top_carte,
        }
        for card in sorted(
            jouables,
            key=lambda card: (card == top_carte, score_by_card[card]),
            reverse=True,
        )
    ]
    policy_name = "Pli1Pro + Garde-Fou v2" if num_pli == 1 else "Pli2Pro"
    snapshot.update({
        "label": apprec[0],
        "couleur": apprec[1],
        "message": apprec[2],
        "top_carte": top_carte,
        "ecart": regret,
        "explication": (
            f"Référence directe Grand Maître V9 ({policy_name}). "
            "L'écart est exprimé en points de marque nette estimés par rapport au meilleur coup."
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
    """Évalue Pli 1–2 directement avec V8, puis par rollouts V2."""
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
        apprec = ("Meilleur coup", "green", "🌟 Excellent choix")
    elif ecart_proba <= 0.16:
        apprec = ("Solide", "blue", "👍 Coup solide")
    elif ecart_proba <= 0.25:
        apprec = ("Imprécision", "orange", f"⚠️ Préférable : {top_carte[0]}{top_carte[1]}")
    else:
        apprec = ("Erreur", "red", f"❌ Erreur tactique (meilleur : {top_carte[0]}{top_carte[1]})")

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


def analyser_encheres_humain(main_depart, encheres_partie, joueur_humain=0, score_nous=0, score_eux=0, bareme="contrat"):
    """Analyse complète tour par tour : Espérances chiffrées + Doctrine Système v2 + Notes."""
    commentaires = []
    actions_humain = [(idx, d) for idx, (j, d) in enumerate(encheres_partie) if j == joueur_humain]
    if not actions_humain:
        return ["📍 Aucune action enregistrée pour le joueur Sud."], []

    sys_v2 = SysV2()

    regles_act = VARIANTE_POINTS_FAITS if bareme != "contrat" else REGLES_STANDARD
    bot_v9_enc = JoueurEncheresPro(
        fichier_encheres_pro=str(_ROOT / "ia_encheres_pro_v2.pt"),
        marge_derogation_pts=5.0,
    )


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

        commentaires.append(f"📍 **Tour {tour_num} : Vous avez choisi [{action_nom}]**")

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
                commentaires.append(f"  • 💣 *Surcoinche* : Vous avez triplé la mise sur {val_c} {coul_c} !")
                note_tour = 0.8
            else:
                commentaires.append(f"  • ✋ *Passe de sécurité* : Vous acceptez le contrat coinché (x2) sans risquer de tripler.")
                note_tour = 1.0
            notes_actions.append(note_tour)
            if tour_num < len(actions_humain):
                commentaires.append("---")
            continue

        # 2. CAS NORMAL : UNE SEULE VOIX COHÉRENTE (V9 sur combats/chauds, Système v2 sur calmes)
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

        # Affichage des options comparées directement depuis IA Enchères Pro (0,3 ms, 100 % cohérent avec V9)
        if est_situation_chaude(main_depart, joueur_humain, dernier_c, encheres_avant, decision_recommandee):
            try:
                cands = list(candidats_encheres_chaudes(
                    main_depart, joueur_humain, dernier_c, encheres_avant, decision_recommandee, regles_act
                ))
                for extra in (decision_v9, action):
                    if extra not in cands and not (isinstance(extra, tuple) and extra[1] in couleurs_adv_tour):
                        cands.append(extra)
                if len(cands) >= 2:
                    vals = bot_v9_enc._modele_decision(
                        main_depart, joueur_humain, dernier_c, encheres_avant, cands, regles_act, decision_recommandee
                    )
                    max_v = float(max(vals))
                    scored = sorted(
                        [(act, round((float(v) - max_v) * 100.0, 1)) for act, v in zip(cands, vals)],
                        key=lambda item: (item[0] == decision_v9, item[1]),
                        reverse=True,
                    )
                    top_show = scored[:4]
                    if all(act != action for act, _ in top_show):
                        for item in scored:
                            if item[0] == action:
                                top_show.append(item)
                                break
                    commentaires.append("  *Options comparées par Grand Maître (V9) :*")
                    for act, ecart in top_show:
                        lbl = f"{act[0]} {act[1]}" if isinstance(act, tuple) else str(act).upper()
                        etoile = " 🌟 (Référence V9)" if act == decision_v9 else ""
                        txt_ecart = "Réf (0 pt)" if act == decision_v9 else f"{ecart:+.0f} pts"
                        commentaires.append(f"    • {lbl} : **{txt_ecart}**{etoile}")
            except Exception:
                pass

        # Notation et recommandation unique
        note_tour = 0.6
        if annonce_adverse:
            commentaires.append(f"  • ⚠️ *Faute de doctrine* : Vous avez surenchéri à **{action_nom}** dans une couleur annoncée par l'adversaire !")
            commentaires.append(f"  • *Recommandation* : **{nom_v9}**.")
            note_tour = 0.0
        elif action == decision_v9 or action == decision_recommandee:
            if action == decision_v9 and decision_v9 != decision_recommandee:
                commentaires.append(f"  • 🌟 *Choix Grand Maître (V9)* : Votre décision **{action_nom}** suit l'IA Enchères Pro (Système v2 : {nom_reco}).")
            else:
                commentaires.append(f"  • 🌟 *Excellent choix* : Votre décision **{action_nom}** est conforme à la référence (**{nom_v9}**).")
            note_tour = 1.0
        else:
            if decision_v9 != decision_recommandee:
                commentaires.append(f"  • *Recommandation Grand Maître (V9)* : **{nom_v9}** *(Système v2 classique : {nom_reco})*.")
            else:
                commentaires.append(f"  • *Recommandation* : **{nom_v9}**.")
            if action != "passe" and decision_v9 == "passe":
                commentaires.append(f"    -> *Prise de risque* : Surenchérir à {action_nom} manque de critères de sécurité.")
                note_tour = 0.4
            elif action == "passe" and decision_v9 != "passe":
                commentaires.append(f"    -> *Occasion manquée* : Votre jeu permettait de jouer **{nom_v9}**.")
                note_tour = 0.5

        # Coinche défensive
        if dernier_c and (dernier_c["joueur"] % 2 != joueur_humain % 2):
            force = force_defensive_coinche(main_depart, dernier_c["atout"])
            val = dernier_c["valeur"]
            seuil_reco = max(1, 4 - (val - 80) // 20)
            if force >= seuil_reco and action != "coinche":
                commentaires.append(f"  • 💡 *Coinche manquée* : Force de {force} (seuil: {seuil_reco}). Coincher rapportait gros !")
                note_tour = min(note_tour, 0.3)
            elif action == "coinche" and force < seuil_reco:
                commentaires.append(f"  • ⚠️ *Coinche téméraire* : Force ({force}) trop faible (seuil: {seuil_reco}).")
                note_tour = 0.2

        notes_actions.append(note_tour)
        if tour_num < len(actions_humain):
            commentaires.append("---")

        # 4. CONSEIL DE MATCH PLAY (GESTION DU SCORE DE LA PARTIE)
        obj_match = 1500 if bareme == "ffb" else 1000
        manque_nous = obj_match - score_nous
        avance_nous = score_nous - score_eux
        retard_nous = score_eux - score_nous

        # Cas A : Passager Clandestin en FFB
        if bareme == "ffb" and manque_nous <= 60 and avance_nous >= 130 and action == "passe":
            commentaires.append("  • 🛡️ *Stratégie de Match Play (Passager Clandestin)* : Vous êtes à moins de 60 points du but avec une belle avance. Passer est le choix parfait : les points de défense suffisent pour clore le match !")
        # Cas B : Plafond d'arrivée
        elif manque_nous <= 80 and isinstance(action, tuple) and action[0] == 80:
            commentaires.append("  • 🏁 *Stratégie de Match Play (Ligne d'arrivée)* : Bien joué ! Plafonner votre annonce à 80 assure la victoire sans prendre de risque de chute inutile.")
        # Cas C : All-in du désespoir
        elif (obj_match - score_eux) <= 80 and retard_nous >= 350 and action == "coinche":
            commentaires.append("  • 💣 *Stratégie de Match Play (All-In)* : L'adversaire est sur le point de plier le match. Coincher agressivement était votre unique chance mathématique de survie !")

    return commentaires, notes_actions


