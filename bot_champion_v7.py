"""V7 card-play champion: Pli1Pro, V4 residual, then exact CPP."""

import logging
import os
import subprocess
from functools import lru_cache
from pathlib import Path

from bot_mc_ia_v6 import BotMCIAv6
from detective_hybride import imaginer_hybride_v4
from ia_pli1_pro import JoueurPli1Pro, _arbitrer_equivalentes
from ia_v4_residuel import JoueurV4Residuel
from montecarlo import belote_imaginee, bilan_passe
from solveur_cpp import SolveurExactCPP


_ROOT = Path(__file__).resolve().parent
_PLI1_MODEL = str(_ROOT / "ia_pli1_pro.pt")
_V4_MODEL = str(_ROOT / "ia_v4_ferme.pt")
_LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _joueur_pli1_pro(model_path):
    return JoueurPli1Pro(fichier_pli1_pro=model_path)


@lru_cache(maxsize=None)
def _joueur_v4_residuel(model_path):
    return JoueurV4Residuel(fichier_residuel=model_path)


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


class BotChampionV7(BotMCIAv6):
    """Keep V6 bidding while switching card-play policies by trick."""

    nom = "Bot Champion V7"

    def __init__(self, nb_simulations=None, facteur_pool=None):
        if nb_simulations is None:
            nb_simulations = int(os.environ.get("COINCHE_V7_SIMULATIONS", "40"))
        if facteur_pool is None:
            facteur_pool = int(os.environ.get("COINCHE_V7_POOL", "5"))
        if nb_simulations < 1:
            raise ValueError("nb_simulations doit être un entier positif")
        if facteur_pool < 1:
            raise ValueError("facteur_pool doit être un entier positif")
        super().__init__(nb_simulations=nb_simulations)
        self.facteur_pool = facteur_pool
        self._solveurs_cpp = {}
        self._solveur_cpp_indisponible = False

    def _solveur_cpp(self, atout, regles):
        signature = tuple(sorted(
            (str(key), repr(value)) for key, value in regles.items()
        ))
        key = (atout, signature)
        if key not in self._solveurs_cpp:
            self._solveurs_cpp[key] = SolveurExactCPP(atout, regles)
        return self._solveurs_cpp[key]

    def _set_policy_context(self, policy):
        policy.historique = list(self.historique)
        policy.encheres = list(self.encheres) if self.encheres else []
        policy.belote_declaree = self.belote_declaree

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if not jouables:
            raise ValueError("Le bot a reçu une liste de coups légaux vide")
        if len(jouables) == 1:
            return jouables[0]

        if len(self.historique) < 4:
            policy = _joueur_pli1_pro(_PLI1_MODEL)
            self._set_policy_context(policy)
            ai_choice = policy.jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )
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
            policy = _joueur_v4_residuel(_V4_MODEL)
            self._set_policy_context(policy)
            return policy.jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        atout = contrat["atout"]
        camp_attaquant = contrat["joueur"] % 2
        mondes = imaginer_hybride_v4(
            main,
            joueur,
            self.historique,
            self.encheres,
            contrat,
            regles,
            nb_mondes=self.nb_simulations,
            facteur_pool=self.facteur_pool,
        )
        points_passes, plis_passes = bilan_passe(self.historique, atout)
        belote_att_par_monde = [
            belote_imaginee(world, self.historique, atout) == camp_attaquant
            for world in mondes
        ]
        if self._solveur_cpp_indisponible:
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )
        try:
            solveur = self._solveur_cpp(atout, regles)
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
        if len(scores) != len(jouables):
            raise RuntimeError("Le solveur CPP a renvoyé un nombre de scores invalide.")
        return jouables[max(range(len(scores)), key=scores.__getitem__)]
