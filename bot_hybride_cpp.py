"""V6 bidding with hybrid auction-aware worlds and exact C++ card evaluation."""

from functools import lru_cache

from bot_mc_ia_v6 import BotMCIAv6
from detective_hybride import imaginer_hybride_v4
from ia_modele_v2 import JoueurIA_V2
from montecarlo import bilan_passe, belote_imaginee
from solveur_cpp import SolveurExactCPP


@lru_cache(maxsize=None)
def _joueur_v2_singleton(fichier):
    return JoueurIA_V2(fichier=fichier)


class BotHybrideCPP(BotMCIAv6):
    """Keep V6 announcements and use hybrid worlds with the exact DDS solver."""

    def __init__(
        self, pli_seuil_cpp=3, nb_sim_pli2=20, nb_simulations=40,
        facteur_pool=5, fichier_reseau="ia_carte_v2_champion.pt",
    ):
        if not isinstance(pli_seuil_cpp, int) or pli_seuil_cpp < 1:
            raise ValueError("pli_seuil_cpp doit être un entier positif")
        if not isinstance(nb_sim_pli2, int) or nb_sim_pli2 < 1:
            raise ValueError("nb_sim_pli2 doit être un entier positif")
        if not isinstance(nb_simulations, int) or nb_simulations < 1:
            raise ValueError("nb_simulations doit être un entier positif")
        if not isinstance(facteur_pool, int) or facteur_pool < 1:
            raise ValueError("facteur_pool doit être un entier positif")

        super().__init__(
            nb_simulations=nb_simulations, fichier_reseau=fichier_reseau
        )
        self.pli_seuil_cpp = pli_seuil_cpp
        self.nb_sim_pli2 = nb_sim_pli2
        self.nb_simulations = nb_simulations
        self.facteur_pool = facteur_pool
        self.ia_v2 = _joueur_v2_singleton(fichier_reseau)
        self._solveurs_cpp = {}
        self.nom = f"Bot-Hybride-CPP (pli {pli_seuil_cpp}+)"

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
        if not jouables:
            raise ValueError("Le bot a reçu une liste de coups légaux vide")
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
        n_sim = (
            self.nb_sim_pli2
            if self.pli_seuil_cpp == 2 and 4 <= len(self.historique) < 8
            else self.nb_simulations
        )
        worlds = imaginer_hybride_v4(
            main, joueur, self.historique, self.encheres, contrat, regles,
            nb_mondes=n_sim, facteur_pool=self.facteur_pool,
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
