"""V10 champion combining the V10 auction/belief models and exact Capot search."""

import logging
import subprocess
from functools import lru_cache
from pathlib import Path

from bot_champion_v8 import (
    _solveur_pour,
)
from bot_champion_v9 import BotChampionV9
from contraintes_jeu import tirer_mondes_contraints
from detective_v3 import nb_differences, rejouer_encheres
from ia_belief_v2 import _get_detecteur_belief_v2
from ia_encheres_pro import JoueurEncheresPro
from montecarlo import belote_imaginee, bilan_passe
from partie import annonce_valide, premier_declarant_couleur


_ROOT = Path(__file__).resolve().parent
_ENCHERES_V10_MODEL = str(_ROOT / "ia_encheres_pro_v2.pt")
_BELIEF_V3_MODEL = str(_ROOT / "ia_belief_v3.pt")
_LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _encherisseur_v10(marge_derogation_pts):
    return JoueurEncheresPro(
        fichier_encheres_pro=_ENCHERES_V10_MODEL,
        marge_derogation_pts=marge_derogation_pts,
    )


def _signature_monde(monde):
    return tuple(tuple(sorted(hand)) for hand in monde)


def _imaginer_pour_encheres_v10(
    main, joueur, encheres, contrat_ref, regles, nb_mondes=30,
    facteur_pool=10,
):
    """Sample V3 worlds and keep only deals reproducing the observed auction prefix."""
    detector = _get_detecteur_belief_v2(_BELIEF_V3_MODEL)
    belief_contract = dict(contrat_ref)
    if belief_contract.get("capot") or belief_contract.get("valeur", 0) > 160:
        belief_contract["capot"] = False
        belief_contract["valeur"] = 140
    probabilities, _ = detector.predire(
        main, [], [], encheres, belief_contract, joueur, regles
    )
    pool_size = max(nb_mondes * facteur_pool, 300)
    donneur = (encheres[0][0] - 1) % 4 if encheres else (joueur - 1) % 4
    unique_worlds = {}

    for _ in range(20):
        pool = tirer_mondes_contraints(
            main,
            joueur,
            [],
            contrat_ref["atout"],
            regles,
            probabilities,
            nb_mondes=pool_size,
        )
        for world in pool:
            signature = _signature_monde(world)
            if signature in unique_worlds:
                continue
            replayed = rejouer_encheres(world, donneur, regles)
            if nb_differences(encheres, replayed[:len(encheres)]) == 0:
                unique_worlds[signature] = world
                if len(unique_worlds) >= nb_mondes:
                    return list(unique_worlds.values())[:nb_mondes]
    return list(unique_worlds.values())[:nb_mondes]


class BotChampionV10(BotChampionV9):
    """V9 play with V10 auction/belief checkpoints and exact Capot promotion."""

    nom = "BotChampionV10"

    def __init__(
        self,
        nb_simulations=None,
        facteur_pool=None,
        marge_derogation_pts=20.0,
    ):
        super().__init__(
            nb_simulations=nb_simulations,
            facteur_pool=facteur_pool,
            marge_derogation_pts=marge_derogation_pts,
        )
        self._encherisseur = _encherisseur_v10(self.marge_derogation_pts)
        self._last_capot_rate = None

    def annoncer(self, main, joueur, contrat, regles):
        self._last_capot_rate = None
        self._encherisseur.encheres = list(self.encheres or [])
        decision = self._encherisseur.annoncer(main, joueur, contrat, regles)
        if (
            not regles.get("capot_autorise", True)
            or (contrat is not None and (
                contrat.get("capot", False) or contrat.get("coinche", 0) > 0
            ))
        ):
            return decision

        auctions = list(self.encheres or [])
        enemy_colors = {
            action[1]
            for seat, action in auctions
            if seat % 2 != joueur % 2
            and isinstance(action, tuple)
            and len(action) == 2
        }
        team_contract = (
            contrat is not None
            and contrat["joueur"] % 2 == joueur % 2
            and contrat["valeur"] >= 110
        )
        adversaries_silent = all(
            action == "passe"
            for seat, action in auctions
            if seat % 2 != joueur % 2
        )
        candidate_suit = (
            decision[1]
            if isinstance(decision, tuple) and len(decision) == 2
            else contrat["atout"] if contrat is not None else None
        )
        if candidate_suit is None or candidate_suit in enemy_colors:
            return decision

        trumps = [rank for rank, suit in main if suit == candidate_suit]
        has_v9 = ("V", candidate_suit) in main and ("9", candidate_suit) in main
        outside_aces = sum(
            rank == "A" and suit != candidate_suit for rank, suit in main
        )
        opening_candidate = (
            contrat is None
            and isinstance(decision, tuple)
            and decision[0] >= 120
            and has_v9
            and (len(trumps) >= 4 or ("A", candidate_suit) in main)
        )
        partner_response_candidate = (
            team_contract
            and isinstance(decision, tuple)
            and decision[0] >= 130
            and outside_aces >= 2
        )
        silent_later_turn_candidate = (
            team_contract
            and adversaries_silent
            and has_v9
            and (len(trumps) >= 4 or ("A", candidate_suit) in main)
        )
        if not (
            opening_candidate
            or partner_response_candidate
            or silent_later_turn_candidate
        ):
            return decision
        if (
            isinstance(decision, tuple)
            and decision[0] == regles["valeur_capot"]
        ):
            return decision

        capot_bid = (regles["valeur_capot"], candidate_suit)
        if not annonce_valide(capot_bid, contrat, regles):
            return decision

        declarer = (
            contrat["joueur"]
            if contrat is not None
            else premier_declarant_couleur(auctions, joueur, candidate_suit)
        )
        contract_ref = (
            dict(contrat)
            if contrat is not None
            else {
                "valeur": decision[0],
                "atout": candidate_suit,
                "joueur": declarer,
                "dernier_encherisseur": joueur,
                "coinche": 0,
                "capot": False,
            }
        )
        try:
            worlds = _imaginer_pour_encheres_v10(
                main,
                joueur,
                auctions,
                contract_ref,
                regles,
                nb_mondes=30,
            )
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            _LOGGER.warning(
                "Échantillonnage Belief v3 du Capot impossible (%s) ; "
                "conservation de l'annonce de base.",
                exc,
            )
            return decision
        if len(worlds) != 30:
            _LOGGER.warning(
                "Belief v3 n'a fourni que %d/30 mondes strictement compatibles "
                "avec le préfixe d'enchères ; Capot non promu.",
                len(worlds),
            )
            return decision
        try:
            solver = _solveur_pour(candidate_suit, regles)
            rate = solver.taux_capot_mondes(
                worlds,
                (auctions[0][0] - 1) % 4 if auctions else joueur,
                joueur % 2,
            )
        except (
            OSError,
            RuntimeError,
            subprocess.SubprocessError,
            AttributeError,
        ) as exc:
            _LOGGER.warning(
                "Solveur Capot C++ indisponible (%s) ; "
                "conservation de l'annonce de base.",
                exc,
            )
            return decision

        threshold = 0.90 if regles.get("mode_score") != "contrat" else 0.85
        self._last_capot_rate = rate
        return capot_bid if rate >= threshold else decision

    def surcoincher(self, main, joueur, contrat, regles):
        self._encherisseur.encheres = list(self.encheres or [])
        return self._encherisseur.surcoincher(main, joueur, contrat, regles)

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(self.historique) < 8:
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )
        self._last_policy_scores = None
        if not jouables:
            raise ValueError("Le bot a reçu une liste de coups légaux vide.")
        if len(jouables) == 1:
            return jouables[0]
        if self._solveur_cpp_indisponible:
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )
        try:
            solver = _solveur_pour(contrat["atout"], regles)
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
        attacking_team = contrat["joueur"] % 2
        from ia_belief_v2 import imaginer_hybride_v5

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
            fichier_belief_v2=_BELIEF_V3_MODEL,
        )
        points_passes, plis_passes = bilan_passe(self.historique, atout)
        belote_by_world = [
            belote_imaginee(world, self.historique, atout) == attacking_team
            for world in mondes
        ]
        try:
            scores = solver.evaluer_coups_mondes(
                mondes_mains=mondes,
                pli=pli,
                premier=(joueur - len(pli)) % 4,
                joueur_actif=joueur,
                coups_candidats=jouables,
                val_contrat=contrat["valeur"],
                camp_att=attacking_team,
                pts_cumules_att=points_passes[attacking_team],
                plis_cumules_att=plis_passes[attacking_team],
                belote_att_par_monde=belote_by_world,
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
        best_score = max(scores)
        if not pli and joueur % 2 == attacking_team:
            adversaries = ((joueur + 1) % 4, (joueur + 3) % 4)
            opponents_have_trump = any(
                any(card[1] == atout for card in world[player])
                for world in mondes
                for player in adversaries
            )
            if not opponents_have_trump:
                equal_non_trumps = [
                    (card, score)
                    for card, score in zip(jouables, scores)
                    if card[1] != atout and best_score - score <= 0.01
                ]
                if equal_non_trumps:
                    return max(equal_non_trumps, key=lambda item: item[1])[0]
        return jouables[max(range(len(scores)), key=scores.__getitem__)]


__all__ = ["BotChampionV10"]
