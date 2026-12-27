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


__all__ = ["BotChampionV12"]
