"""V12 champion : V11 + enchères par ensemble de 5 Q-Networks (borne inférieure LCB).

Hérite intégralement de BotChampionV11 (Belief v4 Pur 60 mondes, AlphaMu Plis 3-6,
Garde-Fou Capot Plis 1-2, Détecteur de Capot Belief v4 seuils 0.93/0.96, Match Play Bellman).
Seul `self._encherisseur` change : JoueurEncheresV12 (ia_encheres_v12_ens5.pt), singleton
partagé ; la marge de surcoinche est calibrée par barème dans JoueurEncheresV12.surcoincher.
"""

from functools import lru_cache

from bot_champion_v11 import BotChampionV11
from ia_encheres_v12 import JoueurEncheresV12


@lru_cache(maxsize=None)
def _encherisseur_v12(lambda_lcb, marge_derogation_pts):
    return JoueurEncheresV12(
        lambda_lcb=lambda_lcb, marge_derogation_pts=marge_derogation_pts
    )


class BotChampionV12(BotChampionV11):
    """V11 dont les enchères utilisent l'ensemble LCB (lambda=1.0, marge=20)."""

    nom = "BotChampionV12"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._encherisseur = _encherisseur_v12(1.0, 20.0)




class BotChampionV12Rapide(BotChampionV12):
    """Mode rapide V12 (0 Mo RAM en plus, ~8 ms/coup) :
    - Enchères : Ensemble V12 LCB + Match Play Bellman (sans Détecteur Capot C++)
    - Plis 1-2 : Pli1Pro + Garde-Fou v2, Pli2Pro, Garde-Fou Capot
    - Pli 3    : réseau V2
    - Plis 4-8 : Belief v4 Pur (10 mondes) + SolveurExactCPP
    """

    nom = "Rapide (V12)"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.nb_simulations_v11 = 10

    def annoncer(self, main, joueur, contrat, regles):
        ctx = self._contexte_match_play(joueur, contrat, regles)
        if ctx is not None and self._passager_clandestin(joueur, contrat, ctx):
            self.compteurs_match_play["passager"] += 1
            return "passe"
        self._encherisseur.encheres = list(self.encheres or [])
        decision = self._encherisseur.annoncer(main, joueur, contrat, regles)
        if ctx is None:
            return decision
        return self._arbitrer_match_play(decision, main, joueur, contrat, ctx)

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(jouables) <= 1:
            return jouables[0]
        from ia_belief_v2 import _merge_history_and_pli
        n_jouees = len(_merge_history_and_pli(self.historique, pli))
        if 8 <= n_jouees < 12:
            self.ia_v2.historique = list(self.historique)
            self.ia_v2.encheres = list(self.encheres) if self.encheres else []
            self.ia_v2.belote_declaree = self.belote_declaree
            return self.ia_v2.jouer_carte(main, jouables, pli, contrat, joueur, regles)
        return super().jouer_carte(main, jouables, pli, contrat, joueur, regles)


__all__ = ["BotChampionV12", "BotChampionV12Rapide"]
