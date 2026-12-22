"""
bot_mc_ia_v8_dds.py
CHAMPION EXPÉRIMENTAL V8 (Architecture Hybride à 3 étages) :
- Étage 1 (Plis 1 à 3) : IA V2 pure (instantané, bon sens d'entame).
- Étage 2 (Pli 4)       : Monte-Carlo avec Réseau V2 (gestion du brouillard).
- Étage 3 (Plis 5 à 8)  : Solveur Minimax DDS (solveur_exact.py) sur mondes imaginés (perfection de fin de manche !).
"""
from regles import REGLES_STANDARD
from moteur import cartes_jouables, points
from bot_mc_ia_v6 import BotMCIAv6, FICHIER_V6_RESEAU
from solveur_exact import SolveurExact
from detective_v3 import imaginer_v3
from montecarlo import belote_imaginee, contrat_reussi, bilan_passe


class BotMCIAv8DDS(BotMCIAv6):
    nom = "Bot-MC-IA v8 (Hybride 3 Étages : IA / MC / Minimax)"

    def __init__(self, nb_simulations=20, fichier_reseau=FICHIER_V6_RESEAU):
        super().__init__(nb_simulations=nb_simulations, fichier_reseau=fichier_reseau)

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(jouables) == 1:
            return jouables[0]

        nb_cartes_jouees = len(self.historique)

        # -------------------------------------------------------------
        # ÉTAGE 1 : Plis 1 à 3 en IA V2 pure (< 12 cartes)
        # -------------------------------------------------------------
        if nb_cartes_jouees < 12:
            self.ia_v2.historique = list(self.historique)
            self.ia_v2.encheres = list(self.encheres) if self.encheres else []
            self.ia_v2.belote_declaree = self.belote_declaree
            return self.ia_v2.jouer_carte(main, jouables, pli, contrat, joueur, regles)

        # -------------------------------------------------------------
        # ÉTAGE 2 : Pli 4 en Monte-Carlo avec simulateur Réseau V2 (12 à 15 cartes)
        # Identique à V6.1 pour ne rien perdre de la gestion du brouillard !
        # -------------------------------------------------------------
        if nb_cartes_jouees < 16:
            return super().jouer_carte(main, jouables, pli, contrat, joueur, regles)

        # -------------------------------------------------------------
        # ÉTAGE 3 : Plis 5 à 8 -> SOLVEUR MINIMAX DDS SUR MONDES IMAGINÉS (>= 16 cartes)
        # -------------------------------------------------------------
        atout = contrat["atout"]
        camp_att = contrat["joueur"] % 2
        val_contrat = contrat["valeur"]
        eq_joueur = joueur % 2

        mains_echantillons = [
            imaginer_v3(main, joueur, self.historique, self.encheres, atout, regles)
            for _ in range(self.nb_simulations)
        ]

        pts_passes, _ = bilan_passe(self.historique, atout)
        pts_passes_att = pts_passes[camp_att]

        scores_cartes = {c: 0.0 for c in jouables}
        solveur = SolveurExact(atout, regles)
        premier_du_pli = (joueur - len(pli)) % 4

        for m_sim in mains_echantillons:
            bel = belote_imaginee(m_sim, self.historique, atout)
            bel_att = (bel == camp_att)

            for c in jouables:
                m_copie = [list(mm) for mm in m_sim]
                m_copie[joueur].remove(c)
                pli_virtuel = list(pli) + [(joueur, c)]

                # Résolution Minimax orientée contrat (sans clairvoyance au coup présent)
                score_02 = solveur.minimax_contrat(
                    m_copie, pli_virtuel, premier_du_pli, -99999, 99999,
                    val_contrat, camp_att, pts_passes_att, bel_att
                )

                score_bot = score_02 if (eq_joueur == 0) else -score_02
                scores_cartes[c] += score_bot

        return max(jouables, key=scores_cartes.get)
