"""Compact belief encoder and masked neural card-location predictor."""

import numpy as np
import torch
import torch.nn as nn

from contraintes_jeu import deduire_contraintes
from moteur import COULEURS, RANGS, gagnant_pli


TAILLE_ENTREE_BELIEF = 464


def _card_index(card):
    rang, couleur = card
    return COULEURS.index(couleur) * 8 + RANGS.index(rang)


def encoder_belief(
    main, pli, historique, encheres, contrat, joueur, regles, interdit=None,
):
    """Encode the current public state and player's own hand into 464 floats."""
    if len(pli) > 3:
        raise ValueError("Le pli en cours doit contenir au plus 3 cartes")
    if interdit is None:
        interdit, _ = deduire_contraintes(
            main, joueur, historique, contrat["atout"], regles
        )
    interdit = np.asarray(interdit, dtype=np.bool_)
    if interdit.shape != (3, 32):
        raise ValueError("interdit doit avoir la forme (3, 32)")

    encoded = np.zeros(TAILLE_ENTREE_BELIEF, dtype=np.float32)
    offset = 0

    for card in main:
        encoded[offset + _card_index(card)] = 1.0
    offset += 32

    for _, card in historique:
        encoded[offset + _card_index(card)] = 1.0
    offset += 32

    for position, (_, card) in enumerate(pli):
        encoded[offset + position * 32 + _card_index(card)] = 1.0
    offset += 96

    encoded[offset + COULEURS.index(contrat["atout"])] = 1.0
    encoded[offset + 4 + ((contrat["joueur"] - joueur) % 4)] = 1.0
    encoded[offset + 8 + len(pli)] = 1.0
    if pli:
        master = gagnant_pli(pli, contrat["atout"])[0]
        encoded[offset + 12 + ((master - joueur) % 4)] = 1.0
    offset += 16

    auction_offset = offset
    action_counts = [0, 0, 0, 0]
    bid_counts = [0, 0, 0, 0]
    for player, decision in encheres or ():
        relative = (player - joueur) % 4
        base = auction_offset + relative * 32
        action_counts[relative] += 1
        section = encoded[base:base + 32]
        section[18] = min(1.0, action_counts[relative] / 16.0)
        section[24:28] = 0.0

        if isinstance(decision, tuple) and len(decision) == 2:
            value, suit = decision
            value = int(value)
            bid_counts[relative] += 1
            if 80 <= value <= 160 and value % 10 == 0:
                section[(value - 80) // 10] = 1.0
            if suit in COULEURS:
                section[9 + COULEURS.index(suit)] = 1.0
                section[28] = float(suit == contrat["atout"])
                section[29] = float(suit != contrat["atout"])
            section[16] = float(value >= 250)
            section[17] = 1.0
            if bid_counts[relative] == 1:
                section[20] = value / 250.0
            section[21] = max(section[21], value / 250.0)
            section[22] = value / 250.0
            section[24:28] = 0.0
            section[25] = 1.0
            section[30] = float(value >= 250)
        elif decision == "passe":
            section[13] = 1.0
            section[23] = float(action_counts[relative] == 1)
            section[24:28] = 0.0
            section[24] = 1.0
        elif decision == "coinche":
            section[14] = 1.0
            section[24:28] = 0.0
            section[26] = 1.0
        elif decision == "surcoinche":
            section[15] = 1.0
            section[24:28] = 0.0
            section[27] = 1.0
        section[19] = min(1.0, bid_counts[relative] / 8.0)
        section[31] = 1.0
    offset += 128

    encoded[offset:offset + 96] = interdit.reshape(-1).astype(np.float32)
    offset += 96

    for trick_index in range(min(len(historique) // 4, 8)):
        trick = historique[trick_index * 4:trick_index * 4 + 4]
        leader = trick[0][0]
        winner = gagnant_pli(trick, contrat["atout"])[0]
        base = offset + trick_index * 8
        encoded[base + ((leader - joueur) % 4)] = 1.0
        encoded[base + 4 + ((winner - joueur) % 4)] = 1.0

    offset += 64
    if offset != TAILLE_ENTREE_BELIEF:
        raise RuntimeError(f"Taille d'encodage incorrecte: {offset}")
    return encoded


class ModeleBelief(nn.Module):
    """MLP mapping a 464-float state to 32 x 3 card-owner logits."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(TAILLE_ENTREE_BELIEF, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 96),
        )

    def forward(self, inputs):
        return self.layers(inputs).reshape(-1, 32, 3)


class DetecteurBelief:
    """CPU inference wrapper returning owner probabilities and exact constraints."""

    def __init__(self, fichier="ia_belief_v1.pt"):
        self.fichier = fichier
        self.model = ModeleBelief().cpu()
        checkpoint = torch.load(fichier, map_location="cpu")
        state = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state)
        self.model.eval()

    def predire(
        self, main, pli, historique, encheres, contrat, joueur, regles,
    ):
        interdit, _ = deduire_contraintes(
            main, joueur, historique, contrat["atout"], regles
        )
        features = encoder_belief(
            main, pli, historique, encheres, contrat, joueur, regles,
            interdit=interdit,
        )
        with torch.no_grad():
            logits = self.model(torch.from_numpy(features).unsqueeze(0))[0]
            forbidden = torch.from_numpy(interdit.T.copy())
            logits = logits.masked_fill(forbidden, -1e9)
            probabilities = torch.softmax(logits, dim=-1)
            probabilities = probabilities.masked_fill(forbidden, 0.0)
        return probabilities.numpy().T.astype(np.float32, copy=False), interdit

    __call__ = predire
    predict = predire
