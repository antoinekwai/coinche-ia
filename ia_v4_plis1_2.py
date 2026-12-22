"""V4 card policy and state encoding specialized for the first two tricks."""

from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn

from ia_encodage_v2 import (
    TAILLE_SITUATION_V2,
    encoder_carte_v2,
    encoder_situation_v2,
)
from ia_joueur import JoueurIA, cartes_sont_equivalentes_rapide
from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2
from moteur import COULEURS, RANGS, gagnant_pli
from montecarlo import bilan_passe


TAILLE_SITUATION_V4 = 462
TAILLE_ENTREE_V4 = TAILLE_SITUATION_V4 + 34
FICHIER_V4_DEFAUT = "ia_v4_plis1_2.pt"
_CARD_INDEX = {
    (rank, suit): suit_index * 8 + rank_index
    for suit_index, suit in enumerate(COULEURS)
    for rank_index, rank in enumerate(RANGS)
}


def encoder_situation_v4(
    main, pli, historique, contrat, joueur, regles, encheres,
    belote_declaree=None,
):
    """Encode the 290 V2 features plus 172 first-trick-specific features."""
    if len(pli) > 3:
        raise ValueError("Le pli en cours doit contenir au plus 3 cartes")

    base = encoder_situation_v2(
        main, pli, historique, contrat, joueur, regles, encheres,
        belote_declaree=belote_declaree,
    )
    if base.shape != (TAILLE_SITUATION_V2,):
        raise RuntimeError(
            f"Encodage V2 inattendu: {base.shape}, "
            f"attendu {(TAILLE_SITUATION_V2,)}"
        )

    historique_joueurs = np.zeros(128, dtype=np.float32)
    for player, card in historique:
        relative = (player - joueur) % 4
        historique_joueurs[relative * 32 + _CARD_INDEX[card]] = 1.0

    entame_carte = np.zeros(32, dtype=np.float32)
    entameur = np.zeros(4, dtype=np.float32)
    if historique:
        first_player, first_card = historique[0]
        entame_carte[_CARD_INDEX[first_card]] = 1.0
        entameur[(first_player - joueur) % 4] = 1.0

    points_passe, _ = bilan_passe(historique, contrat["atout"])
    equipe = joueur % 2
    attaque = contrat["joueur"] % 2
    marge = contrat["valeur"] - points_passe[attaque]
    if belote_declaree is not None and regles.get("belote_pour_contrat", True):
        if isinstance(belote_declaree, tuple):
            equipe_belote = belote_declaree[0] % 2
        else:
            equipe_belote = int(belote_declaree) % 2
        if equipe_belote == attaque:
            marge -= regles.get("points_belote", 20)
    if equipe != attaque:
        marge = -marge

    contexte_pli = np.zeros(8, dtype=np.float32)
    contexte_pli[0] = points_passe[equipe] / 162.0
    contexte_pli[1] = points_passe[1 - equipe] / 162.0
    contexte_pli[2] = marge / 162.0
    contexte_pli[3 + len(pli)] = 1.0
    contexte_pli[7] = float(4 <= len(historique) < 8)

    encoded = np.concatenate(
        (
            base,
            historique_joueurs,
            entame_carte,
            entameur,
            contexte_pli,
        )
    )
    if encoded.shape != (TAILLE_SITUATION_V4,):
        raise RuntimeError(
            f"Taille d'encodage V4 incorrecte: {encoded.shape}"
        )
    return encoded


class ModeleV4(nn.Module):
    """496-input action-value MLP for play in tricks one and two."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(TAILLE_ENTREE_V4, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, inputs):
        return self.layers(inputs)


@lru_cache(maxsize=None)
def _charger_modele_v4(fichier):
    model = ModeleV4().cpu()
    checkpoint = torch.load(fichier, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model


@lru_cache(maxsize=None)
def _joueur_v2_singleton(fichier):
    return JoueurIA_V2(fichier=fichier)


class JoueurV4Plis12(JoueurIA):
    """Use V4 through trick two, then delegate card play to JoueurIA_V2."""

    nom = "Joueur V4 Plis 1-2"

    def __init__(
        self, fichier_v4=FICHIER_V4_DEFAUT,
        fichier_v2=FICHIER_V2_DEFAUT,
    ):
        super().__init__()
        self.fichier_v4 = fichier_v4
        self.fichier_v2 = fichier_v2
        self.ia_v2 = _joueur_v2_singleton(fichier_v2)
        self.historique = []
        self.encheres = []
        self.belote_declaree = None
        self.arbitrage_defensif = True

    def _arbitrer_equivalentes(
        self, jouables, carte_choisie, main, pli, atout, joueur,
    ):
        equivalentes = [
            card for card in jouables
            if cartes_sont_equivalentes_rapide(
                card, carte_choisie, main, pli, atout, self.historique
            )
        ]
        if len(equivalentes) <= 1:
            return carte_choisie

        ordre_naturel = (
            ["V", "9", "A", "10", "R", "D", "8", "7"]
            if carte_choisie[1] == atout
            else ["A", "10", "R", "D", "V", "9", "8", "7"]
        )
        equivalentes.sort(
            key=lambda card: ordre_naturel.index(card[0])
        )
        carte_choisie = equivalentes[0]

        if self.arbitrage_defensif and pli:
            gagnant_actuel, carte_gagnante = gagnant_pli(pli, atout)
            gagnant_apres, _ = gagnant_pli(
                list(pli) + [(joueur, carte_choisie)], atout
            )
            if gagnant_actuel % 2 != joueur % 2 and gagnant_apres != joueur:
                perdu_sur = (
                    len(pli) >= 2 or carte_gagnante[1] == atout
                )
                if perdu_sur:
                    carte_choisie = equivalentes[-1]
        return carte_choisie

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if not jouables:
            raise ValueError("Le joueur a reçu une liste de coups vide")
        if len(jouables) == 1:
            return jouables[0]

        if len(self.historique) >= 8:
            self.ia_v2.historique = list(self.historique)
            self.ia_v2.encheres = list(self.encheres) if self.encheres else []
            self.ia_v2.belote_declaree = self.belote_declaree
            return self.ia_v2.jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        atout = contrat["atout"]
        situation = encoder_situation_v4(
            main, pli, self.historique, contrat, joueur, regles,
            self.encheres, self.belote_declaree,
        )
        defense_purgee = bool(situation[282])
        card_features = np.stack(
            [
                encoder_carte_v2(
                    card, atout, main, self.historique, pli, defense_purgee
                )
                for card in jouables
            ]
        )
        inputs = np.concatenate(
            (
                np.repeat(situation[None, :], len(jouables), axis=0),
                card_features,
            ),
            axis=1,
        )
        with torch.no_grad():
            values = _charger_modele_v4(self.fichier_v4)(
                torch.from_numpy(inputs)
            ).squeeze(1).numpy()

        selected = jouables[int(values.argmax())]
        return self._arbitrer_equivalentes(
            jouables, selected, main, pli, atout, joueur
        )
