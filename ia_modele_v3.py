"""
ia_modele_v3.py
Modèle neuronal et classe joueur pour l'encodage Bayésien V3 (341 entrées).
"""
import os
import numpy as np
import torch
import torch.nn as nn
from ia_encodage_v3 import (
    encoder_situation_v3, encoder_carte_v3,
    TAILLE_SITUATION_V3, TAILLE_CARTE_V3
)
from ia_joueur import cartes_sont_equivalentes_rapide
from systeme_v2 import SysV2
from moteur import gagnant_pli

torch.set_num_threads(1)
FICHIER_V3_DEFAUT = "ia_carte_v3_champion.pt"


def creer_reseau_v3():
    """Réseau MLP à 3 couches cachées pour l'encodage V3 (341 entrées)."""
    entree = TAILLE_SITUATION_V3 + TAILLE_CARTE_V3  # 307 + 34 = 341
    return nn.Sequential(
        nn.Linear(entree, 512), nn.ReLU(),
        nn.Linear(512, 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(),
        nn.Linear(128, 1)
    )


_CACHE_V3 = {}


def charger_v3(fichier=FICHIER_V3_DEFAUT):
    """Charge le réseau V3 avec transplantation automatique depuis V2 si besoin."""
    cle = (fichier, os.path.getmtime(fichier) if os.path.exists(fichier) else 0)
    if cle not in _CACHE_V3:
        r = creer_reseau_v3()
        if os.path.exists(fichier):
            poids = torch.load(fichier, map_location="cpu")
            if poids["0.weight"].shape[1] == 341:
                r.load_state_dict(poids)
            else:
                # Transplantation V2 (324) -> V3 (341)
                with torch.no_grad():
                    # 1. Poids de situation de V2 (0 à 289) -> V3 (0 à 289)
                    r[0].weight[:, :290] = poids["0.weight"][:, :290]
                    # 2. Les 17 nouveaux descripteurs (290 à 306) démarrent à zéro
                    r[0].weight[:, 290:307] = 0.0
                    # 3. Poids de la carte candidate (290 à 323 de V2 -> 307 à 340 de V3 !)
                    r[0].weight[:, 307:341] = poids["0.weight"][:, 290:324]
                    r[0].bias.copy_(poids["0.bias"])
                    r[2].load_state_dict({"weight": poids["2.weight"], "bias": poids["2.bias"]})
                    r[4].load_state_dict({"weight": poids["4.weight"], "bias": poids["4.bias"]})
                    r[6].load_state_dict({"weight": poids["6.weight"], "bias": poids["6.bias"]})
        elif os.path.exists("ia_carte_v2_champion.pt"):
            poids_v2 = torch.load("ia_carte_v2_champion.pt", map_location="cpu")
            with torch.no_grad():
                r[0].weight[:, :290] = poids_v2["0.weight"][:, :290]
                r[0].weight[:, 290:307] = 0.0
                r[0].weight[:, 307:341] = poids_v2["0.weight"][:, 290:324]
                r[0].bias.copy_(poids_v2["0.bias"])
                r[2].load_state_dict({"weight": poids_v2["2.weight"], "bias": poids_v2["2.bias"]})
                r[4].load_state_dict({"weight": poids_v2["4.weight"], "bias": poids_v2["4.bias"]})
                r[6].load_state_dict({"weight": poids_v2["6.weight"], "bias": poids_v2["6.bias"]})

        r.eval()
        _CACHE_V3.clear()
        _CACHE_V3[cle] = r
    return _CACHE_V3[cle]


class JoueurIA_V3(SysV2):
    """Joueur IA autonome utilisant l'encodage V3 (341 entrées)."""
    nom = "IA_V3 (341 entrées)"
    arbitrage_defensif = True

    def __init__(self, fichier=FICHIER_V3_DEFAUT):
        super().__init__()
        self.fichier = fichier
        self.historique = []
        self.encheres = []
        self.belote_declaree = None

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(jouables) == 1:
            return jouables[0]

        atout = contrat["atout"]

        s = encoder_situation_v3(
            main, pli, self.historique, contrat, joueur, regles,
            self.encheres, belote_declaree=self.belote_declaree
        )
        defense_purgee = bool(s[282] == 1.0)

        vec_cartes = np.stack([
            encoder_carte_v3(c, atout, main, self.historique, pli, defense_purgee)
            for c in jouables
        ])

        s_rep = np.repeat(s[None, :], len(jouables), axis=0)
        x = np.concatenate([s_rep, vec_cartes], axis=1)

        with torch.no_grad():
            notes = charger_v3(self.fichier)(torch.from_numpy(x)).squeeze(1).numpy()

        k = int(notes.argmax())
        top_c = jouables[k]

        equivs = [
            c for c in jouables
            if cartes_sont_equivalentes_rapide(c, top_c, main, pli, atout, self.historique)
        ]
        if len(equivs) > 1:
            ordre_naturel = (["V", "9", "A", "10", "R", "D", "8", "7"] if top_c[1] == atout
                             else ["A", "10", "R", "D", "V", "9", "8", "7"])
            equivs.sort(key=lambda c: ordre_naturel.index(c[0]))
            top_c = equivs[0]

            if self.arbitrage_defensif and pli:
                g_actuel, c_gag = gagnant_pli(pli, atout)
                g_apres, _ = gagnant_pli(list(pli) + [(joueur, top_c)], atout)
                if g_actuel % 2 != joueur % 2 and g_apres != joueur:
                    perdu_sur = len(pli) >= 2 or c_gag[1] == atout
                    if perdu_sur:
                        top_c = equivs[-1]

        return top_c
