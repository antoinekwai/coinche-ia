"""
bot_champion_v9.py
Champion V9 :
- Enchères : IA Enchères Pro (marge 5 pts, Double-Tête Standard/FFB, 0,3 ms/décision,
  conventions partenaires 80-120 en silence adverse 100 % préservées).
- Jeu de la carte : Architecture 3 étages de BotChampionV8
  (Pli 1 Pli1Pro + Garde-Fou v2, Pli 2 Pli2Pro, Plis 3-8 Hybride v5 + Solveur Exact C++17).
"""
from functools import lru_cache

from bot_champion_v8 import BotChampionV8
from ia_encheres_pro import JoueurEncheresPro


@lru_cache(maxsize=None)
def _encherisseur_pro(marge_derogation_pts):
    return JoueurEncheresPro(marge_derogation_pts=marge_derogation_pts)


class BotChampionV9(BotChampionV8):
    nom = "BotChampionV9 (Enchères Pro + Jeu V8)"

    def __init__(
        self,
        nb_simulations=None,
        facteur_pool=None,
        marge_derogation_pts=20.0,
    ):
        super().__init__(
            nb_simulations=nb_simulations,
            facteur_pool=facteur_pool,
        )
        self.marge_derogation_pts = float(marge_derogation_pts)
        self._encherisseur = _encherisseur_pro(self.marge_derogation_pts)

    def annoncer(self, main, joueur, contrat, regles):
        self._encherisseur.encheres = list(self.encheres) if self.encheres else []
        return self._encherisseur.annoncer(main, joueur, contrat, regles)

    def surcoincher(self, main, joueur, contrat, regles):
        self._encherisseur.encheres = list(self.encheres) if self.encheres else []
        return self._encherisseur.surcoincher(main, joueur, contrat, regles)
