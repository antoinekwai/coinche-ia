"""Champion officiel V13 :
- Jeu de la carte : Belief v4 Pur (60 mondes) + AlphaMu Plis 3-6 + Garde-Fou Capot Plis 1-2
- Enchères : Ensemble de 5 Q-Networks LCB (ia_encheres_v13_ens5.pt, entraîné sur rollouts
  V12Rapide sans biais V2, certifié +5,16 Std / +8,24 FFB, coinches -55 %) + Match Play Bellman.
"""

import os
from functools import lru_cache

from bot_champion_v12 import BotChampionV12, BotChampionV12Rapide
from ia_encheres_v12 import JoueurEncheresV12

_BASE = os.path.dirname(os.path.abspath(__file__))
FICHIER_ENSEMBLE_V13 = os.path.join(_BASE, "ia_encheres_v13_ens5.pt")


@lru_cache(maxsize=None)
def _encherisseur_v13(lambda_lcb: float = 1.0, marge_derogation_pts: float = 20.0):
    return JoueurEncheresV12(
        fichier_ensemble=FICHIER_ENSEMBLE_V13,
        lambda_lcb=lambda_lcb,
        marge_derogation_pts=marge_derogation_pts,
    )


class BotChampionV13(BotChampionV12):
    """Champion officiel V13 (Grand Maître)."""

    nom = "BotChampionV13"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._encherisseur = _encherisseur_v13(1.0, 20.0)


class BotChampionV13Rapide(BotChampionV12Rapide):
    """Mode rapide V13 (~7 ms/coup, 0 Mo RAM en plus)."""

    nom = "Rapide (V13)"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._encherisseur = _encherisseur_v13(1.0, 20.0)


__all__ = ["BotChampionV13", "BotChampionV13Rapide", "FICHIER_ENSEMBLE_V13"]
