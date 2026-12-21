"""Unified belief-sampling and exact-C++ card-playing bot."""

from functools import lru_cache

from bot_mc_ia_v6 import BotMCIAv6
from contraintes_jeu import tirer_mondes_contraints
from ia_belief import DetecteurBelief
from ia_modele_v2 import JoueurIA_V2
from montecarlo import bilan_passe, belote_imaginee
from solveur_cpp import SolveurExactCPP


@lru_cache(maxsize=None)
def _joueur_v2_singleton(fichier):
    return JoueurIA_V2(fichier=fichier)


@lru_cache(maxsize=None)
def _detecteur_singleton(fichier):
    return DetecteurBelief(fichier=fichier)


class BotBeliefCPP(BotMCIAv6):
    """V6 announcement policy with belief-constrained C++ DDS card play."""

    def __init__(
        self, nb_simulations=40, pli_seuil_cpp=4,
        fichier_reseau="ia_carte_v2_champion.pt",
        fichier_belief="ia_belief_v1.pt",
    ):
        if nb_simulations < 1:
            raise ValueError("nb_simulations doit etre positif")
        if not isinstance(pli_seuil_cpp, int) or pli_seuil_cpp < 1:
            raise ValueError("pli_seuil_cpp doit etre un entier positif")
        super().__init__(
            nb_simulations=nb_simulations, fichier_reseau=fichier_reseau
        )
        self.pli_seuil_cpp = pli_seuil_cpp
        self.fichier_belief = fichier_belief
        self.ia_v2 = _joueur_v2_singleton(fichier_reseau)
        self.detecteur_belief = _detecteur_singleton(fichier_belief)
        self._solveurs_cpp = {}
        self.nom = f"Bot-Belief-CPP (pli {pli_seuil_cpp}+)"

    def _solveur_cpp(self, atout, regles):
        key = (
            atout,
            regles.get("dix_de_der", 10),
            bool(regles.get("monter_si_partenaire_maitre", True)),
            bool(regles.get("couper_si_partenaire_maitre", False)),
            regles.get("points_belote", 20),
        )
        if key not in self._solveurs_cpp:
            self._solveurs_cpp[key] = SolveurExactCPP(atout, regles)
        return self._solveurs_cpp[key]

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(jouables) == 1:
            return jouables[0]

        seuil_historique = (self.pli_seuil_cpp - 1) * 4
        if len(self.historique) < seuil_historique:
            self.ia_v2.historique = list(self.historique)
            self.ia_v2.encheres = list(self.encheres) if self.encheres else []
            self.ia_v2.belote_declaree = self.belote_declaree
            return self.ia_v2.jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        atout = contrat["atout"]
        camp_attaquant = contrat["joueur"] % 2
        probabilities, _ = self.detecteur_belief.predire(
            main, pli, self.historique, self.encheres, contrat,
            joueur, regles,
        )
        worlds = tirer_mondes_contraints(
            main, joueur, self.historique, atout, regles, probabilities,
            nb_mondes=self.nb_simulations,
        )
        points_passes, plis_passes = bilan_passe(self.historique, atout)
        belote_att_par_monde = [
            belote_imaginee(world, self.historique, atout) == camp_attaquant
            for world in worlds
        ]

        scores = self._solveur_cpp(atout, regles).evaluer_coups_mondes(
            mondes_mains=worlds,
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
        return max(zip(jouables, scores), key=lambda entry: entry[1])[0]
