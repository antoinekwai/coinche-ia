"""V8 champion combining V8 auctions, Pli1Pro, Pli2Pro, and exact endgame."""

import logging
import os
import random
from contraintes_jeu import tirer_mondes_contraints
from detective_v3 import nb_differences, rejouer_encheres
from moteur import COULEURS, RANGS
import subprocess
import threading
from functools import lru_cache
from pathlib import Path
from statistics import mean

from bot_mc_ia_v6 import BotMCIAv6
from ia_belief_v2 import (
    _get_detecteur_belief_v2,
    imaginer_hybride_v5,
)
from ia_modele_v2 import JoueurIA_V2
from ia_pli1_pro import JoueurPli1Pro, _arbitrer_equivalentes
from ia_pli2_pro import JoueurPli2Pro
from moteur import (
    cartes_jouables,
    decompte,
    equipe_belote,
    gagnant_pli,
    points,
)
from montecarlo import belote_imaginee, bilan_passe
from partie import annonce_valide, premier_declarant_couleur
from solveur_cpp import SolveurExactCPP


_ROOT = Path(__file__).resolve().parent
_PLI1_MODEL = str(_ROOT / "ia_pli1_pro.pt")
_PLI2_MODEL = str(_ROOT / "ia_pli2_pro.pt")
_BELIEF_V2_MODEL = str(_ROOT / "ia_belief_v2.pt")
_V2_MODEL = str(_ROOT / "ia_carte_v2_champion.pt")
_LOGGER = logging.getLogger(__name__)
_SOLVER_CACHE = {}
_SOLVER_CACHE_LOCK = threading.Lock()


@lru_cache(maxsize=None)
def _joueur_pli1_pro(model_path):
    return JoueurPli1Pro(
        fichier_pli1_pro=model_path,
        fichier_v2=_V2_MODEL,
    )


@lru_cache(maxsize=None)
def _joueur_pli2_pro(model_path, v2_path):
    return JoueurPli2Pro(fichier_pli2_pro=model_path, fichier_v2=v2_path)


@lru_cache(maxsize=None)
def _joueur_v2(model_path):
    return JoueurIA_V2(fichier=model_path)


def _solveur_pour(atout, regles):
    signature = tuple(sorted(
        (str(key), repr(value)) for key, value in regles.items()
    ))
    key = (atout, signature)
    with _SOLVER_CACHE_LOCK:
        solveur = _SOLVER_CACHE.get(key)
        if solveur is None:
            solveur = SolveurExactCPP(atout, regles)
            _SOLVER_CACHE[key] = solveur
    return solveur

def _imaginer_pour_encheres(
    main, joueur, encheres, contrat_ref, regles, nb_mondes=40, facteur_pool=4
):
    """Échantillonneur exact dédié aux enchères (filtre strict sur le préfixe déjà joué)."""
    inconnues = [(r, c) for c in COULEURS for r in RANGS if (r, c) not in main]
    autres = [(joueur + k) % 4 for k in (1, 2, 3)]

    def _tirage_uniforme():
        paquet = list(inconnues)
        random.shuffle(paquet)
        mains = [None] * 4
        mains[joueur] = list(main)
        for idx, p in enumerate(autres):
            mains[p] = paquet[idx * 8:(idx + 1) * 8]
        return mains

    # Cas 1 : 1er à parler (aucune enchère passée) -> uniforme pur exact
    if not encheres:
        return [_tirage_uniforme() for _ in range(nb_mondes)]

    donneur = (encheres[0][0] - 1) % 4
    n_pref = len(encheres)
    que_des_passes = all(dec == "passe" for _, dec in encheres)

    # Cas 2 : uniquement des passes -> uniforme filtré sur le préfixe exact
    if que_des_passes:
        exacts = []
        fallback = []
        for _ in range(nb_mondes * 15):
            m = _tirage_uniforme()
            rej = rejouer_encheres(m, donneur, regles)[:n_pref]
            d = nb_differences(encheres, rej)
            if d == 0:
                exacts.append(m)
                if len(exacts) >= nb_mondes:
                    return exacts
            else:
                fallback.append((d, m))
        fallback.sort(key=lambda item: item[0])
        return exacts + [m for _, m in fallback[:nb_mondes - len(exacts)]]

    # Cas 3 : enchères déjà ouvertes -> Belief v2 (hors Capot 250) + filtre sur le préfixe exact
    contrat_belief = dict(contrat_ref)
    if contrat_belief.get("capot") or contrat_belief.get("valeur", 0) > 160:
        contrat_belief["capot"] = False
        contrat_belief["valeur"] = 140
    detector = _get_detecteur_belief_v2(_BELIEF_V2_MODEL)
    probs, _ = detector.predire(
        main, [], [], encheres, contrat_belief, joueur, regles
    )
    pool = tirer_mondes_contraints(
        main, joueur, [], contrat_belief["atout"], regles, probs,
        nb_mondes=nb_mondes * facteur_pool,
    )
    scored = []
    for m in pool:
        rej = rejouer_encheres(m, donneur, regles)[:n_pref]
        scored.append((nb_differences(encheres, rej), m))
    scored.sort(key=lambda item: item[0])
    return [m for _, m in scored[:nb_mondes]]


def _evaluer_contrat_v8(
    main,
    joueur,
    encheres,
    contrat_candidat,
    regles,
    nb_mondes=40,
    facteur_pool=4,
    mondes=None,
):
    """Evaluate an auction contract with Belief v2 worlds and V2 rollouts."""
    premier = encheres[0][0] if encheres else joueur
    if mondes is None:
        mondes = _imaginer_pour_encheres(
            main, joueur, encheres, contrat_candidat, regles,
            nb_mondes=nb_mondes, facteur_pool=facteur_pool,
        )

    if not mondes:
        raise RuntimeError("Belief v2 n'a généré aucun monde pour l'enchère.")

    bot_v2 = _joueur_v2(_V2_MODEL)
    succes = []
    marques_nettes = []
    equipe_nous = joueur % 2
    atout = contrat_candidat["atout"]

    for monde in mondes:
        mains = [list(hand) for hand in monde]
        belote = equipe_belote(mains, atout)
        historique = []
        points_eq = [0, 0]
        plis_eq = [0, 0]
        der_equipe = None
        meneur = premier

        for numero_pli in range(8):
            pli = []
            for offset in range(4):
                acteur = (meneur + offset) % 4
                bot_v2.historique = historique
                bot_v2.encheres = encheres
                bot_v2.belote_declaree = None
                jouables = cartes_jouables(
                    mains[acteur], pli, atout, acteur, regles
                )
                carte = bot_v2.jouer_carte(
                    mains[acteur],
                    jouables,
                    pli,
                    contrat_candidat,
                    acteur,
                    regles,
                )
                if carte not in jouables:
                    raise RuntimeError(
                        f"JoueurIA_V2 a proposé une carte illégale: {carte!r}"
                    )
                mains[acteur].remove(carte)
                pli.append((acteur, carte))
                historique.append((acteur, carte))

            equipe_gagnante = gagnant_pli(pli, atout)[0] % 2
            plis_eq[equipe_gagnante] += 1
            points_eq[equipe_gagnante] += sum(
                points(card, atout) for _, card in pli
            )
            if numero_pli == 7:
                points_eq[equipe_gagnante] += regles["dix_de_der"]
                der_equipe = equipe_gagnante
            meneur = gagnant_pli(pli, atout)[0]

        scores, reussi = decompte(
            contrat_candidat,
            points_eq,
            plis_eq,
            belote,
            regles,
            der_equipe=der_equipe,
        )
        succes.append(bool(reussi))
        marques_nettes.append(scores[equipe_nous] - scores[1 - equipe_nous])

    return mean(succes), mean(marques_nettes)


def _classic_lead_candidates(main, legal, contract, player, auctions):
    trump = contract["atout"]
    declarer = int(contract["joueur"])
    enemy_colors = {
        decision[1]
        for seat, decision in auctions
        if seat % 2 != player % 2
        and isinstance(decision, tuple)
        and len(decision) == 2
    }
    partner_colors = {
        decision[1]
        for seat, decision in auctions
        if seat == (player + 2) % 4
        and isinstance(decision, tuple)
        and len(decision) == 2
    }
    trumps = [card for card in main if card[1] == trump]

    if player == declarer:
        if (
            contract.get("coinche", 0) == 0
            and ("V", trump) in main
            and ("9", trump) in main
            and len(trumps) >= 3
        ):
            return [("V", trump)]
        if ("9", trump) in main and ("V", trump) not in main:
            small_trumps = [
                card for card in legal
                if card[1] == trump and card[0] not in ("V", "9")
            ]
            if small_trumps:
                return small_trumps
        return []

    if player == (declarer + 2) % 4:
        small_trumps = [
            card for card in legal
            if card[1] == trump and card[0] not in ("V", "9")
        ]
        if small_trumps:
            return small_trumps
        if not trumps:
            outside_aces = [
                card for card in legal
                if card[0] == "A"
                and card[1] != trump
                and card[1] not in enemy_colors
            ]
            if outside_aces:
                return outside_aces
        return []

    outside_aces = [
        card for card in legal
        if card[0] == "A"
        and card[1] != trump
        and card[1] not in enemy_colors
    ]
    if outside_aces:
        return outside_aces
    partner_suit_cards = [
        card for card in legal if card[1] in partner_colors
    ]
    if partner_suit_cards:
        return partner_suit_cards
    if contract.get("coinche", 0) > 0:
        non_trumps = [card for card in legal if card[1] != trump]
        if non_trumps:
            return non_trumps
    return []


class BotChampionV8(BotMCIAv6):
    """V8 bidding and card-play champion."""

    nom = "Bot Champion V8"

    def __init__(
        self,
        nb_simulations=None,
        facteur_pool=None,
        nb_mondes_encheres=40,
        facteur_pool_encheres=4,
    ):
        if nb_simulations is None:
            nb_simulations = int(
                os.environ.get("COINCHE_V8_SIMULATIONS", "40")
            )
        if facteur_pool is None:
            facteur_pool = int(os.environ.get("COINCHE_V8_POOL", "5"))
        for label, value in (
            ("nb_simulations", nb_simulations),
            ("facteur_pool", facteur_pool),
            ("nb_mondes_encheres", nb_mondes_encheres),
            ("facteur_pool_encheres", facteur_pool_encheres),
        ):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{label} doit être un entier positif.")

        super().__init__(
            nb_simulations=nb_simulations,
            fichier_reseau=_V2_MODEL,
        )
        self.nb_simulations = nb_simulations
        self.facteur_pool = facteur_pool
        self.nb_mondes_encheres = nb_mondes_encheres
        self.facteur_pool_encheres = facteur_pool_encheres
        self.activer_130_capot = True
        self.activer_surcoinche = True
        self.activer_veto_coinche = True
        self.activer_coinche_opportuniste = False
        self.ia_v2 = _joueur_v2(_V2_MODEL)
        self._solveur_cpp_indisponible = False
        self._belief_v2 = _get_detecteur_belief_v2(_BELIEF_V2_MODEL)
        self._last_policy_scores = None

    def _set_policy_context(self, policy):
        policy.historique = list(self.historique)
        policy.encheres = list(self.encheres) if self.encheres else []
        policy.belote_declaree = self.belote_declaree

    def _evaluer_enchere(self, main, joueur, contrat, regles):
        return _evaluer_contrat_v8(
            main,
            joueur,
            list(self.encheres or []),
            contrat,
            regles,
            nb_mondes=self.nb_mondes_encheres,
            facteur_pool=self.facteur_pool_encheres,
        )

    def annoncer(self, main, joueur, contrat, regles):
        decision = super().annoncer(main, joueur, contrat, regles)

        if (
            self.activer_130_capot
            and isinstance(decision, tuple)
            and decision[0] >= 130
        ):
            valeur, atout = decision
            declarant = premier_declarant_couleur(
                self.encheres or [], joueur, atout
            )
            candidat = {
                "valeur": valeur,
                "atout": atout,
                "joueur": declarant,
                "dernier_encherisseur": joueur,
                "coinche": 0,
                "capot": bool(
                    regles["capot_autorise"]
                    and valeur == regles["valeur_capot"]
                ),
            }
            taux_reussite, marque_nette = self._evaluer_enchere(
                main, joueur, candidat, regles
            )
            seuil = 0.80 if candidat["capot"] else 0.75
            if taux_reussite < seuil or marque_nette <= 0:
                repli = (120, atout)
                decision = (
                    repli
                    if annonce_valide(repli, contrat, regles)
                    else "passe"
                )

        if (
            decision == "coinche"
            and self.activer_veto_coinche
            and contrat is not None
            and contrat["joueur"] % 2 != joueur % 2
        ):
            taux_reussite, _ = self._evaluer_enchere(
                main, joueur, dict(contrat), regles
            )
            return "coinche" if 1.0 - taux_reussite >= 0.58 else "passe"

        if (
            isinstance(decision, tuple)
            and decision[0] >= 120
            and regles.get("capot_autorise", True)
        ):
            valeur, atout = decision
            est_capot = (
                regles.get("capot_autorise", True)
                and valeur == regles["valeur_capot"]
            )
            has_top_trumps = (
                ("V", atout) in main
                and ("9", atout) in main
                and sum(card_suit == atout for _, card_suit in main) >= 4
            )
            capot_bid = (regles["valeur_capot"], atout)
            if (
                not est_capot
                and has_top_trumps
                and annonce_valide(capot_bid, contrat, regles)
            ):
                declarant = premier_declarant_couleur(
                    self.encheres or [], joueur, atout
                )
                capot_contract = {
                    "valeur": regles["valeur_capot"],
                    "atout": atout,
                    "joueur": declarant,
                    "dernier_encherisseur": joueur,
                    "coinche": 0,
                    "capot": True,
                }
                normal_contract = {
                    **capot_contract,
                    "valeur": valeur,
                    "capot": False,
                }
                auctions = list(self.encheres or [])
                capot_worlds = _imaginer_pour_encheres(
                    main, joueur, auctions, normal_contract, regles,
                    nb_mondes=self.nb_mondes_encheres,
                    facteur_pool=self.facteur_pool_encheres,
                )

                capot_rate, capot_margin = _evaluer_contrat_v8(
                    main,
                    joueur,
                    auctions,
                    capot_contract,
                    regles,
                    nb_mondes=self.nb_mondes_encheres,
                    facteur_pool=self.facteur_pool_encheres,
                    mondes=capot_worlds,
                )
                _, normal_margin = _evaluer_contrat_v8(
                    main,
                    joueur,
                    auctions,
                    normal_contract,
                    regles,
                    nb_mondes=self.nb_mondes_encheres,
                    facteur_pool=self.facteur_pool_encheres,
                    mondes=capot_worlds,
                )
                if capot_rate >= 0.82 and capot_margin > normal_margin + 15.0:
                    decision = capot_bid

        return decision

    def surcoincher(self, main, joueur, contrat, regles):
        if not self.activer_surcoinche:
            return super().surcoincher(main, joueur, contrat, regles)
        taux_reussite, _ = self._evaluer_enchere(
            main, joueur, dict(contrat), regles
        )
        return taux_reussite >= 0.82

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        self._last_policy_scores = None
        if not jouables:
            raise ValueError("Le bot a reçu une liste de coups légaux vide.")
        if len(jouables) == 1:
            return jouables[0]

        if len(self.historique) < 4:
            policy = _joueur_pli1_pro(_PLI1_MODEL)
            self._set_policy_context(policy)
            ai_choice = policy.jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )
            self._last_policy_scores = policy.last_scores
            if self.historique or pli:
                return ai_choice

            last_scores = policy.last_scores
            if last_scores is None:
                raise RuntimeError("Les scores Pli1Pro de l'entame sont absents.")
            score_by_card = {
                card: float(score)
                for card, score in zip(
                    last_scores["cards"], last_scores["pli1_pro"]
                )
            }
            classic_candidates = _classic_lead_candidates(
                main, jouables, contrat, joueur, self.encheres or []
            )
            trump = contrat["atout"]
            declarer = int(contrat["joueur"])
            partner = (declarer + 2) % 4
            small_trumps_only = (
                joueur == partner
                and ("V", trump) not in main
                and ("9", trump) not in main
                and any(
                    card[1] == trump and card[0] not in ("V", "9")
                    for card in classic_candidates
                )
            )
            defender_with_long_trumps_and_ace = (
                joueur % 2 != declarer % 2
                and joueur != partner
                and contrat.get("coinche", 0) == 0
                and sum(card[1] == trump for card in main) >= 3
                and any(
                    card[0] == "A" and card[1] != trump
                    for card in classic_candidates
                )
            )
            if small_trumps_only and contrat["valeur"] < 90:
                classic_candidates = []
            if defender_with_long_trumps_and_ace:
                classic_candidates = []
            if not classic_candidates:
                return ai_choice

            classic_best = max(
                classic_candidates, key=score_by_card.__getitem__
            )
            classic_choice = _arbitrer_equivalentes(
                classic_candidates,
                classic_best,
                main,
                pli,
                contrat["atout"],
                self.historique,
                joueur,
                policy.arbitrage_defensif,
            )
            advantage_points = (
                score_by_card[ai_choice] - score_by_card[classic_choice]
            ) * 100.0
            return ai_choice if advantage_points > 8.0 else classic_choice

        if len(self.historique) < 8:
            policy = _joueur_pli2_pro(_PLI2_MODEL, _V2_MODEL)
            self._set_policy_context(policy)
            selected = policy.jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )
            self._last_policy_scores = policy.last_scores
            return selected

        if self._solveur_cpp_indisponible:
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        try:
            solveur = _solveur_pour(contrat["atout"], regles)
        except (
            OSError,
            RuntimeError,
            subprocess.SubprocessError,
            AttributeError,
        ) as exc:
            self._solveur_cpp_indisponible = True
            _LOGGER.warning(
                "Solveur Exact C++ indisponible (%s) ; "
                "bascule sur BotMCIAv6 pour cette session.",
                exc,
            )
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        atout = contrat["atout"]
        camp_attaquant = contrat["joueur"] % 2
        mondes = imaginer_hybride_v5(
            main,
            joueur,
            pli,
            self.historique,
            self.encheres or [],
            contrat,
            regles,
            nb_mondes=self.nb_simulations,
            facteur_pool=self.facteur_pool,
            fichier_belief_v2=_BELIEF_V2_MODEL,
        )
        points_passes, plis_passes = bilan_passe(self.historique, atout)
        belote_att_par_monde = [
            belote_imaginee(world, self.historique, atout) == camp_attaquant
            for world in mondes
        ]
        try:
            scores = solveur.evaluer_coups_mondes(
                mondes_mains=mondes,
                pli=pli,
                premier=(joueur - len(pli)) % 4,
                joueur_actif=joueur,
                coups_candidats=jouables,
                val_contrat=contrat["valeur"],
                camp_att=camp_attaquant,
                pts_cumules_att=points_passes[camp_attaquant],
                plis_cumules_att=plis_passes[camp_attaquant],
                belote_att_par_monde=belote_att_par_monde,
                est_capot=bool(contrat.get("capot", False)),
                points_belote=regles.get("points_belote", 20),
            )
        except (
            OSError,
            RuntimeError,
            subprocess.SubprocessError,
            AttributeError,
        ) as exc:
            self._solveur_cpp_indisponible = True
            _LOGGER.warning(
                "Évaluation du solveur Exact C++ impossible (%s) ; "
                "bascule sur BotMCIAv6 pour cette session.",
                exc,
            )
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )
        if len(scores) != len(jouables):
            raise RuntimeError(
                "Le solveur CPP a renvoyé un nombre de scores invalide."
            )
        meilleur_score = max(scores)

        # Départage anti-squeeze : à l'entame, si les adversaires n'ont plus d'atout,
        # préférer une carte hors atout strictement à égalité (<= 0.5 pt) plutôt que
        # de dérouler ses atouts maîtres et forcer le partenaire à défausser à l'aveugle.
        if not pli and joueur % 2 == camp_attaquant:
            adv_1, adv_2 = (joueur + 1) % 4, (joueur + 3) % 4
            adv_ont_atout = any(
                any(card[1] == atout for card in world[p])
                for world in mondes
                for p in (adv_1, adv_2)
            )
            if not adv_ont_atout:
                hors_atout_egaux = [
                    (c, s) for c, s in zip(jouables, scores)
                    if c[1] != atout and (meilleur_score - s) <= 0.01
                ]
                if hors_atout_egaux:
                    return max(hors_atout_egaux, key=lambda entry: entry[1])[0]

        return jouables[max(range(len(scores)), key=scores.__getitem__)]

