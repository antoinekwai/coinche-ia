"""Monte-Carlo bot using the exact C++ solver to evaluate imagined deals."""

from bot_mc_ia_v6 import BotMCIAv6, FICHIER_V6_RESEAU
from detective_v3 import imaginer_v3
from montecarlo import belote_imaginee, bilan_passe
from solveur_cpp import SolveurExactCPP


class BotMCPPClean(BotMCIAv6):
    """Keep the V2 policy early and batch exact DDS evaluations from a chosen ply."""

    def __init__(
        self, nb_simulations=40, pli_seuil_cpp=4,
        fichier_reseau=FICHIER_V6_RESEAU,
    ):
        if nb_simulations < 1:
            raise ValueError("nb_simulations doit etre positif")
        if not isinstance(pli_seuil_cpp, int) or pli_seuil_cpp < 1:
            raise ValueError("pli_seuil_cpp doit etre un entier positif")
        super().__init__(nb_simulations=nb_simulations, fichier_reseau=fichier_reseau)
        self.pli_seuil_cpp = pli_seuil_cpp
        self.nom = f"Bot-MC-CPP (pli {pli_seuil_cpp}+)"
        self._solveurs_cpp = {}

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

        seuil_historique = max(0, (self.pli_seuil_cpp - 1) * 4)
        if len(self.historique) < seuil_historique:
            self.ia_v2.historique = list(self.historique)
            self.ia_v2.encheres = list(self.encheres) if self.encheres else []
            self.ia_v2.belote_declaree = self.belote_declaree
            return self.ia_v2.jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        atout = contrat["atout"]
        camp_attaquant = contrat["joueur"] % 2
        points_passes, plis_passes = bilan_passe(self.historique, atout)
        mondes = [
            imaginer_v3(
                main, joueur, self.historique, self.encheres,
                atout, regles,
            )
            for _ in range(self.nb_simulations)
        ]
        belote_att_par_monde = [
            belote_imaginee(monde, self.historique, atout) == camp_attaquant
            for monde in mondes
        ]

        scores = self._solveur_cpp(atout, regles).evaluer_coups_mondes(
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
        return max(zip(jouables, scores), key=lambda item: item[1])[0]
