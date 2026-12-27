"""V11 champion : V10 + Belief v4 (jeu Plis 3-8, pool du Détecteur de Capot) + 1-pli alpha-mu.

- Plis 1-2 : V10 (Pli1Pro + Garde-Fou v2, Pli2Pro), sauf contrat Capot / >= 250 :
  taux de Capot exact sur 30 mondes Belief v4 (V10 ne sert qu'à départager les égalités).
- Plis 3-6 : Belief v4 (60 mondes) + SolveurExactCPP.evaluer_coups_imparfait.
- Plis 7-8 : Belief v4 (60 mondes) + SolveurExactCPP.evaluer_coups_mondes.
- Enchères : règles V10 inchangées ; le pool de mondes du Détecteur de Capot vient de
  Belief v4 (filtré ensuite sur le préfixe d'enchères) au lieu de Belief v3.

- Match Play (Bellman, optionnel via scores_match) : Passager Clandestin, Plafond de
  Victoire et All-In du Désespoir en fin de match (voir BotChampionV11.annoncer).

Aucune dépendance à ia_carte_v11.pt ; les réseaux sont des singletons partagés.
"""

import logging
import math
import os
import subprocess
import threading
from functools import lru_cache
from pathlib import Path

import bot_champion_v10
from bot_champion_v10 import BotChampionV10
from detective_v3 import nb_differences, rejouer_encheres
from ia_belief_v2 import _merge_history_and_pli
from ia_belief_v4 import DetecteurBeliefV4
from montecarlo import belote_imaginee, bilan_passe

_ROOT = Path(__file__).resolve().parent
_BELIEF_V4_MODEL = str(_ROOT / "ia_belief_v4.pt")
_LOGGER = logging.getLogger(__name__)

_PLI3_DEBUT = 8     # cartes jouées avant le Pli 3
_PLI7_DEBUT = 24    # cartes jouées avant le Pli 7
_NB_MONDES_CAPOT = 250
_VALEUR_CAPOT_MIN = 250

# Match Play (Bellman) : zone de fin de match = max(score) >= seuil (Théorème de Normalité)
_SEUIL_FIN_MATCH = {"contrat": 840, "ffb": 1320}
_OBJECTIF_MATCH = {"contrat": 1000, "ffb": 1500}
_PLAFOND_MAX = 160
_SEUIL_PASSAGER = 1440
_AVANCE_PASSAGER = 130
_RETARD_ALL_IN = 350


@lru_cache(maxsize=1)
def _detecteur_v4():
    return DetecteurBeliefV4(_BELIEF_V4_MODEL)


def _imaginer_pour_encheres_v11(
    main, joueur, encheres, contrat_ref, regles, nb_mondes=30, facteur_pool=10,
):
    """Comme _imaginer_pour_encheres_v10, mais le pool vient de Belief v4."""
    detector = _detecteur_v4()
    belief_contract = dict(contrat_ref)
    if belief_contract.get("capot") or belief_contract.get("valeur", 0) > 160:
        belief_contract["capot"] = False
        belief_contract["valeur"] = 140
    pool_size = max(nb_mondes * facteur_pool, 300)
    donneur = (encheres[0][0] - 1) % 4 if encheres else (joueur - 1) % 4
    unique_worlds = {}

    for _ in range(20):
        pool = detector.generer_mondes(
            main, joueur, [], [], encheres, belief_contract, regles,
            nb_mondes=pool_size, temperature=1.0,
        )
        for world in pool:
            signature = bot_champion_v10._signature_monde(world)
            if signature in unique_worlds:
                continue
            replayed = rejouer_encheres(world, donneur, regles)
            if nb_differences(encheres, replayed[:len(encheres)]) == 0:
                unique_worlds[signature] = world
                if len(unique_worlds) >= nb_mondes:
                    return list(unique_worlds.values())[:nb_mondes]
    return list(unique_worlds.values())[:nb_mondes]


# BotChampionV10.annoncer appelle _imaginer_pour_encheres_v10 par son nom de module.
# Sans toucher à bot_champion_v10.py, on y installe un aiguillage par thread : il
# n'oriente vers Belief v4 que pendant BotChampionV11.annoncer (V10 reste identique).
_ROUTAGE = threading.local()
_IMAGINER_V10 = bot_champion_v10._imaginer_pour_encheres_v10


def _imaginer_pour_encheres_aiguille(*args, **kwargs):
    if getattr(_ROUTAGE, "v11", False):
        return _imaginer_pour_encheres_v11(*args, **kwargs)
    return _IMAGINER_V10(*args, **kwargs)


if bot_champion_v10._imaginer_pour_encheres_v10 is _IMAGINER_V10:
    bot_champion_v10._imaginer_pour_encheres_v10 = _imaginer_pour_encheres_aiguille


class BotChampionV11(BotChampionV10):
    """V10 + Belief v4 aux Plis 3-8 + évaluation imparfaite (1-pli alpha-mu) aux Plis 3-6."""

    nom = "BotChampionV11"

    def __init__(
        self,
        nb_simulations=None,
        facteur_pool=None,
        marge_derogation_pts=20.0,
        nb_simulations_v11=None,
        activer_match_play=True,
    ):
        super().__init__(
            nb_simulations=nb_simulations,
            facteur_pool=facteur_pool,
            marge_derogation_pts=marge_derogation_pts,
        )
        if nb_simulations_v11 is None:
            nb_simulations_v11 = int(os.environ.get("COINCHE_V11_SIMULATIONS", "60"))
        if not isinstance(nb_simulations_v11, int) or nb_simulations_v11 < 1:
            raise ValueError("nb_simulations_v11 doit être un entier positif.")
        self.nb_simulations_v11 = nb_simulations_v11
        self._belief_v4_indisponible = False
        self._last_capot_rates = None
        # Match Play : (score_ns, score_eo) ; None = jeu normal 0-0 (rétrocompatible)
        self.scores_match = None
        self.activer_match_play = activer_match_play
        self.compteurs_match_play = {"passager": 0, "plafond": 0, "allin": 0}
        self.nb_mondes_capot = int(
            os.environ.get("COINCHE_V11_MONDES_CAPOT", str(_NB_MONDES_CAPOT))
        )
        if self.nb_mondes_capot < 1:
            raise ValueError("COINCHE_V11_MONDES_CAPOT doit être un entier positif.")

    # ------------------------------------------------------------------ enchères
    def annoncer(self, main, joueur, contrat, regles):
        ctx = self._contexte_match_play(joueur, contrat, regles)
        if ctx is not None and self._passager_clandestin(joueur, contrat, ctx):
            self.compteurs_match_play["passager"] += 1
            return "passe"
        self._last_capot_rate = None
        _ROUTAGE.v11 = True
        try:
            decision = super().annoncer(main, joueur, contrat, regles)
        finally:
            _ROUTAGE.v11 = False
        # Seuil Capot calibré pour Belief v4 (compense le sur-pointage + optimisme cartes ouvertes)
        if (
            isinstance(decision, tuple)
            and decision[0] >= 250
            and self._last_capot_rate is not None
        ):
            seuil_v11 = 0.96 if regles.get("mode_score") != "contrat" else 0.93
            if self._last_capot_rate < seuil_v11:
                self._encherisseur.encheres = list(self.encheres or [])
                decision = self._encherisseur.annoncer(main, joueur, contrat, regles)
        if ctx is None:
            return decision
        return self._arbitrer_match_play(decision, main, joueur, contrat, ctx)

    # ------------------------------------------------------------------ match play
    def _contexte_match_play(self, joueur, contrat, regles):
        """Renvoie (score_nous, score_eux, bareme, objectif) en zone de fin de match, sinon None."""
        if not self.activer_match_play or self.scores_match is None:
            return None
        score_nous = self.scores_match[joueur % 2]
        score_eux = self.scores_match[1 - (joueur % 2)]
        bareme = "ffb" if regles.get("mode_score", "contrat") == "ffb" else "contrat"
        if max(score_nous, score_eux) < _SEUIL_FIN_MATCH[bareme]:
            return None  # Théorème de Normalité : jeu inchangé
        return score_nous, score_eux, bareme, _OBJECTIF_MATCH[bareme]

    @staticmethod
    def _gain_contrat(contrat, bareme):
        """Points marqués par le preneur si son contrat réussit (plancher FFB : 2 x valeur)."""
        mult = (1, 2, 3)[contrat.get("coinche", 0)]
        return contrat["valeur"] * mult * (2 if bareme == "ffb" else 1)

    def _contrat_adverse_letal(self, joueur, contrat, score_eux, bareme, objectif):
        return (
            contrat is not None
            and contrat["joueur"] % 2 != joueur % 2
            and score_eux + self._gain_contrat(contrat, bareme) >= objectif
        )

    def _passager_clandestin(self, joueur, contrat, ctx):
        """FFB : très en avance près de l'objectif, on laisse les adversaires s'agiter."""
        score_nous, score_eux, bareme, objectif = ctx
        return (
            bareme == "ffb"
            and score_nous >= _SEUIL_PASSAGER
            and score_nous - score_eux >= _AVANCE_PASSAGER
            and not self._contrat_adverse_letal(joueur, contrat, score_eux, bareme, objectif)
        )

    def _arbitrer_match_play(self, decision, main, joueur, contrat, ctx):
        score_nous, score_eux, bareme, objectif = ctx

        # Plafond de Victoire : inutile d'annoncer plus que ce qui fait gagner le match.
        if isinstance(decision, tuple) and decision[0] < _VALEUR_CAPOT_MIN:
            valeur, couleur = decision
            val_min_legal = 80 if contrat is None else contrat["valeur"] + 10
            manque = objectif - score_nous
            if bareme == "ffb":
                val_gagnant = max(80, math.ceil(manque / 2 / 10) * 10)
            else:
                val_gagnant = max(80, math.ceil(manque / 10) * 10)
            plafond = max(val_min_legal, val_gagnant)
            if plafond < valeur and plafond <= _PLAFOND_MAX:
                self.compteurs_match_play["plafond"] += 1
                return (plafond, couleur)
            return decision

        # All-In du Désespoir : contrat adverse qui nous achève, et on est très en retard.
        if (
            decision == "passe"
            and contrat is not None
            and contrat.get("coinche", 0) == 0
            and self._contrat_adverse_letal(joueur, contrat, score_eux, bareme, objectif)
            and score_eux - score_nous >= _RETARD_ALL_IN
        ):
            force = self._force_defensive(main, contrat["atout"])
            if force >= 2 and self._coinche_vaut_mieux(force, contrat, ctx):
                self.compteurs_match_play["allin"] += 1
                return "coinche"
        return decision

    @staticmethod
    def _force_defensive(main, atout):
        rangs = [rang for rang, couleur in main if couleur == atout]
        n = len(rangs)
        force = 2 if "V" in rangs else 0
        if "9" in rangs and n >= 3:
            force += 1
        force += max(0, n - 2)
        if "R" in rangs or "D" in rangs:
            force += 1
        return force

    @staticmethod
    def _coinche_vaut_mieux(force, contrat, ctx):
        """Compare P(victoire) coinche vs passe avec les matrices de Bellman.

        Les matrices sont sur une grille 0-1000 : en FFB (objectif 1500) les points sont
        ramenés à l'échelle 1000. P(chute) est une heuristique croissante de la force."""
        import match_play

        score_nous, score_eux, bareme, objectif = ctx
        k = 1000.0 / objectif
        sn, se, v = score_nous * k, score_eux * k, contrat["valeur"] * k
        p_chute = min(0.5, 0.15 + 0.10 * force)
        try:
            p_coinche = match_play.evaluer_decision_match_play(
                "coinche", p_chute, v, sn, se,
                est_preneur=False, est_coinche=True, bareme=bareme,
            )
            if bareme == "ffb":
                chute_nous, reussite_eux = sn + (160 * k + v), se + 2 * v
            else:
                chute_nous, reussite_eux = sn + v, se + v
            p_passe = (
                p_chute * match_play.proba_victoire_match(chute_nous, se, bareme)
                + (1.0 - p_chute) * match_play.proba_victoire_match(sn, reussite_eux, bareme)
            )
        except FileNotFoundError:
            return True  # matrices absentes : on s'en tient à la règle
        return p_coinche >= p_passe

    # ------------------------------------------------------------------ jeu
    def _jouer_capot_exact(self, main, jouables, pli, contrat, joueur, regles):
        """Plis 1-2 d'un contrat Capot : choisit selon le taux de Capot exact.

        Renvoie None si le mode ne s'applique pas (V10 prend alors la main)."""
        attacking_team = contrat["joueur"] % 2
        atout = contrat["atout"]
        _, plis_passes = bilan_passe(self.historique, atout)
        if plis_passes[attacking_team] != len(self.historique) // 4:
            return None  # un pli déjà perdu : le Capot est impossible
        if self._solveur_cpp_indisponible or self._belief_v4_indisponible:
            return None
        try:
            solver = bot_champion_v10._solveur_pour(atout, regles)
            mondes = _detecteur_v4().generer_mondes(
                main, joueur, pli, self.historique, self.encheres or [], contrat, regles,
                nb_mondes=self.nb_mondes_capot, temperature=1.0,
            )
            if not mondes:
                return None
            rates = solver.taux_capot_coups(
                mondes, pli, (joueur - len(pli)) % 4, joueur, jouables, attacking_team,
            )
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError,
                AttributeError) as exc:
            _LOGGER.warning("Mode Capot exact indisponible (%s) ; choix V10.", exc)
            return None
        self._last_policy_scores = None
        self._last_capot_rates = dict(zip(jouables, rates))
        attacking = joueur % 2 == attacking_team
        best = max(rates) if attacking else min(rates)
        tied = [card for card, rate in zip(jouables, rates) if abs(rate - best) < 1e-9]
        if len(tied) == 1:
            return tied[0]
        # Égalité de taux : on départage avec la politique V10 (Pli1Pro / Pli2Pro).
        choice = super().jouer_carte(main, jouables, pli, contrat, joueur, regles)
        if choice in tied:
            return choice
        choice = super().jouer_carte(main, tied, pli, contrat, joueur, regles)
        return choice if choice in tied else tied[0]

    def _filtrer_gardefou_capot(self, jouables, contrat):
        """Garde-Fou Capot (0 ms, cartes fermées) à l'entame en attaque aux Plis 1-2 :
        si aucun pli n'a été perdu, interdit les sorties perdantes (autorise atouts + cartes maîtresses)."""
        from moteur import RANGS, force, gagnant_pli

        atout = contrat["atout"]
        camp_att = contrat["joueur"] % 2
        hist = self.historique or []
        for p_idx in range(len(hist) // 4):
            w_j, _ = gagnant_pli(hist[p_idx * 4 : p_idx * 4 + 4], atout)
            if w_j % 2 != camp_att:
                return None

        jouees = {c for _, c in hist}
        autorises = []
        for carte in jouables:
            _, coul = carte
            if coul == atout:
                autorises.append(carte)
                continue
            f_c = force(carte, atout, coul)
            if all(
                force((r_a, coul), atout, coul) <= f_c
                for r_a in RANGS
                if (r_a, coul) != carte and (r_a, coul) not in jouees
            ):
                autorises.append(carte)

        if autorises and len(autorises) < len(jouables):
            return autorises
        return None

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(self.historique) < _PLI3_DEBUT:
            self._last_capot_rates = None
            if (
                len(jouables) > 1
                and not pli
                and (contrat.get("capot") or contrat.get("valeur", 0) >= _VALEUR_CAPOT_MIN)
                and (joueur % 2 == contrat["joueur"] % 2)
            ):
                autorises = self._filtrer_gardefou_capot(jouables, contrat)
                if autorises is not None:
                    return super().jouer_carte(main, autorises, pli, contrat, joueur, regles)
            return super().jouer_carte(main, jouables, pli, contrat, joueur, regles)
        self._last_policy_scores = None
        if not jouables:
            raise ValueError("Le bot a reçu une liste de coups légaux vide.")
        if len(jouables) == 1:
            return jouables[0]
        if self._solveur_cpp_indisponible or self._belief_v4_indisponible:
            return super().jouer_carte(main, jouables, pli, contrat, joueur, regles)
        try:
            solver = bot_champion_v10._solveur_pour(contrat["atout"], regles)
        except (OSError, RuntimeError, subprocess.SubprocessError, AttributeError) as exc:
            self._solveur_cpp_indisponible = True
            _LOGGER.warning(
                "Solveur Exact C++ indisponible (%s) ; bascule sur V10 pour cette session.", exc
            )
            return super().jouer_carte(main, jouables, pli, contrat, joueur, regles)

        atout = contrat["atout"]
        attacking_team = contrat["joueur"] % 2
        try:
            mondes = _detecteur_v4().generer_mondes(
                main, joueur, pli, self.historique, self.encheres or [], contrat, regles,
                nb_mondes=self.nb_simulations_v11, temperature=1.0,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self._belief_v4_indisponible = True
            _LOGGER.warning("Belief v4 indisponible (%s) ; bascule sur V10 pour cette session.", exc)
            return super().jouer_carte(main, jouables, pli, contrat, joueur, regles)
        if not mondes:
            return super().jouer_carte(main, jouables, pli, contrat, joueur, regles)

        points_passes, plis_passes = bilan_passe(self.historique, atout)
        belote_by_world = [
            belote_imaginee(world, self.historique, atout) == attacking_team
            for world in mondes
        ]
        cartes_jouees = len(_merge_history_and_pli(self.historique, pli))
        try:
            evaluer = (
                solver.evaluer_coups_imparfait
                if _PLI3_DEBUT <= cartes_jouees < _PLI7_DEBUT
                else solver.evaluer_coups_mondes
            )
            scores = evaluer(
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
        except (OSError, RuntimeError, subprocess.SubprocessError, AttributeError) as exc:
            self._solveur_cpp_indisponible = True
            _LOGGER.warning(
                "Évaluation du solveur Exact C++ impossible (%s) ; bascule sur V10 "
                "pour cette session.", exc,
            )
            return super().jouer_carte(main, jouables, pli, contrat, joueur, regles)
        if len(scores) != len(jouables):
            raise RuntimeError("Le solveur CPP a renvoyé un nombre de scores invalide.")

        best_score = max(scores)
        # Départage anti-squeeze de V10 : attaquant à l'entame, adversaires sans atout.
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


class BotChampionV11Rapide(BotChampionV11):
    """V11 dont le jeu de la carte est rapide : Pli1Pro/Pli2Pro (plis 1-2) puis IA V2.

    Sert à isoler l'effet des enchères (Match Play) sur de gros volumes de matchs."""

    nom = "BotChampionV11Rapide"

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(jouables) == 1:
            return jouables[0]
        if len(self.historique) < _PLI3_DEBUT:
            return BotChampionV10.jouer_carte(self, main, jouables, pli, contrat, joueur, regles)
        self.ia_v2.historique = list(self.historique)
        self.ia_v2.encheres = list(self.encheres) if self.encheres else []
        self.ia_v2.belote_declaree = self.belote_declaree
        return self.ia_v2.jouer_carte(main, jouables, pli, contrat, joueur, regles)


__all__ = ["BotChampionV11", "BotChampionV11Rapide"]
