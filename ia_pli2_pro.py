"""Canonical Pli 2 features and residual policy for Belote."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from contraintes_jeu import deduire_contraintes
from ia_encodage_v2 import encoder_situation_v2
from ia_pli1_pro import (
    _arbitrer_equivalentes,
    _auction_summary,
    _relative_suit,
    _score_v2_candidates,
    carte_canon_idx,
)
from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2
from moteur import (
    COULEURS,
    ORDRE_ATOUT,
    ORDRE_NON_ATOUT,
    RANGS,
    gagnant_pli,
    points,
)
from montecarlo import bilan_passe


_BASE_DIR = Path(__file__).resolve().parent
FICHIER_PLI2_PRO_DEFAUT = str(_BASE_DIR / "ia_pli2_pro.pt")

DIM_SITUATION_PLI2 = 364
DIM_CARTE_PLI2 = 48
DIM_PLI2 = DIM_SITUATION_PLI2 + DIM_CARTE_PLI2


def _rotate_suit(suit, amount):
    return COULEURS[(COULEURS.index(suit) + amount) % 4]


def _rotate_cards(cards, amount):
    return [(rank, _rotate_suit(suit, amount)) for rank, suit in cards]


def _rotate_history(history, amount):
    return [(player, (rank, _rotate_suit(suit, amount))) for player, (rank, suit) in history]


def _rotate_auctions(auctions, amount):
    rotated = []
    for player, decision in auctions:
        if isinstance(decision, tuple) and len(decision) == 2:
            value, suit = decision
            decision = (value, _rotate_suit(suit, amount))
        rotated.append((player, decision))
    return rotated


def encoder_pli2_pro(
    main,
    pli,
    historique,
    encheres,
    contrat,
    joueur,
    jouables,
    regles,
    belote_declaree=None,
):
    """Encode Pli 2 state and candidate cards into a float32 ``(N, 412)`` array."""
    if not 4 <= len(historique) < 8:
        raise ValueError("L'historique doit correspondre au Pli 2 (4 à 7 cartes).")
    if len(pli) > 3:
        raise ValueError("Le pli en cours doit contenir au plus trois cartes.")
    if len(historique[:4]) != 4:
        raise ValueError("Le Pli 1 complet doit être présent dans l'historique.")
    if not jouables:
        return np.empty((0, DIM_PLI2), dtype=np.float32)

    atout = contrat["atout"]
    atout_idx = COULEURS.index(atout)
    history_pli1 = historique[:4]
    situation = np.zeros(DIM_SITUATION_PLI2, dtype=np.float32)

    # Current hand in the trump-relative canonical suit order.
    for rank, suit in main:
        situation[carte_canon_idx(rank, suit, atout_idx)] = 1.0

    # Exact first-trick cards, grouped by player relative to the acting player.
    for player, card in history_pli1:
        relative = (player - joueur) % 4
        rank, suit = card
        offset = 32 + relative * 32
        situation[offset + carte_canon_idx(rank, suit, atout_idx)] = 1.0

    offset_pli1 = 160
    requested_pli1 = history_pli1[0][1][1]
    situation[offset_pli1 + _relative_suit(requested_pli1, atout_idx)] = 1.0

    leader_pli1 = history_pli1[0][0]
    situation[164 + ((leader_pli1 - joueur) % 4)] = 1.0
    winner_pli1 = gagnant_pli(history_pli1, atout)[0]
    situation[168 + ((winner_pli1 - joueur) % 4)] = 1.0
    points_pli1 = sum(points(card, atout) for _, card in history_pli1)
    situation[172] = points_pli1 / 50.0
    situation[173] = float(winner_pli1 % 2 == joueur % 2)

    forbidden, _ = deduire_contraintes(
        main, joueur, history_pli1, atout, regles
    )
    for relative_index in range(3):
        for suit in COULEURS:
            suit_index = COULEURS.index(suit)
            if np.all(
                forbidden[
                    relative_index,
                    suit_index * 8:(suit_index + 1) * 8,
                ]
            ):
                canonical_suit = _relative_suit(suit, atout_idx)
                situation[174 + relative_index * 4 + canonical_suit] = 1.0

    # Ordered Pli 2 cards, current trick size, provisional winner, and points.
    for position, (_, card) in enumerate(pli):
        rank, suit = card
        situation[186 + position * 32 + carte_canon_idx(rank, suit, atout_idx)] = 1.0
    situation[282 + len(pli)] = 1.0
    if pli:
        winner_current = gagnant_pli(pli, atout)[0]
        situation[286 + ((winner_current - joueur) % 4)] = 1.0
        situation[290] = float(winner_current == (joueur + 2) % 4)
        situation[291] = sum(points(card, atout) for _, card in pli) / 50.0

    # Contract, cumulative first-trick score, and public context.
    situation[292] = float(contrat["valeur"]) / 160.0
    situation[293] = float(bool(contrat.get("capot", False)))
    preneur = int(contrat["joueur"])
    situation[294 + ((preneur - joueur) % 4)] = 1.0
    situation[298] = float(preneur % 2 == joueur % 2)
    situation[299] = float(contrat.get("coinche", 0)) / 2.0

    coincheur = next(
        (int(seat) for seat, decision in encheres or [] if decision == "coinche"),
        None,
    )
    if coincheur is not None:
        situation[300 + ((coincheur - joueur) % 4)] = 1.0

    past_points, _ = bilan_passe(history_pli1, atout)
    situation[304] = past_points[joueur % 2] / 162.0
    situation[305] = past_points[1 - joueur % 2] / 162.0
    if belote_declaree is not None:
        declared_player = (
            int(belote_declaree[0])
            if isinstance(belote_declaree, tuple)
            else int(belote_declaree)
        )
        situation[306 + ((declared_player - joueur) % 4)] = 1.0

    known_cards = set(main) | {card for _, card in historique}
    unknown_trumps = 8 - sum(suit == atout for _, suit in known_cards)
    situation[310] = max(0.0, unknown_trumps / 8.0)
    v2_situation = encoder_situation_v2(
        main,
        pli,
        historique,
        contrat,
        joueur,
        regles,
        encheres,
        belote_declaree=belote_declaree,
    )
    defense_purgee = bool(v2_situation[282] == 1.0)
    situation[311] = float(defense_purgee)

    # Auction summary follows the Pli1Pro 4 x 10 representation.
    auction_features, auction_records = _auction_summary(
        encheres, joueur, atout_idx
    )
    situation[312:352] = auction_features

    # Hand shape: Pli1Pro shape descriptors with the Pli 2 lead indicator.
    hand_lengths = [0, 0, 0, 0]
    for _, suit in main:
        hand_lengths[_relative_suit(suit, atout_idx)] += 1
    situation[352:356] = np.asarray(hand_lengths, dtype=np.float32) / 8.0
    situation[356] = sum(
        rank == "A" and suit != atout for rank, suit in main
    ) / 3.0
    situation[357] = float(("V", atout) in main)
    situation[358] = float(("9", atout) in main)
    situation[359] = float(("R", atout) in main and ("D", atout) in main)
    suit_counts = {
        suit: sum(card_suit == suit for _, card_suit in main)
        for suit in COULEURS
    }
    situation[360] = sum(
        count == 1 for suit, count in suit_counts.items() if suit != atout
    ) / 3.0
    situation[361] = sum(
        count == 0 for suit, count in suit_counts.items() if suit != atout
    ) / 3.0
    leader_of_pli2 = winner_pli1
    situation[362] = float(joueur == leader_of_pli2)
    situation[363] = float(preneur == (joueur + 1) % 4)

    partner = (joueur + 2) % 4
    partner_suits = {
        decision[1]
        for decision in auction_records[(partner - joueur) % 4]
        if isinstance(decision, tuple) and len(decision) == 2
    }
    enemy_suits = {
        decision[1]
        for relative, decisions in auction_records.items()
        if (joueur + relative) % 2 != joueur % 2
        for decision in decisions
        if isinstance(decision, tuple) and len(decision) == 2
    }

    known_cards.update(card for _, card in pli)
    candidate_features = np.zeros(
        (len(jouables), DIM_CARTE_PLI2), dtype=np.float32
    )
    for row, card in enumerate(jouables):
        rank, suit = card
        feature = candidate_features[row]
        feature[carte_canon_idx(rank, suit, atout_idx)] = 1.0
        feature[32] = float(suit == atout)
        feature[33] = float(bool(pli) and suit == pli[0][1][1])
        feature[34] = points(card, atout) / 20.0
        order = ORDRE_ATOUT if suit == atout else ORDRE_NON_ATOUT
        rank_order = order[rank]
        feature[35] = rank_order / 7.0
        higher_ranks = [
            candidate for candidate in RANGS
            if order[candidate] > rank_order
        ]
        is_suit_master = not any(
            (higher_rank, suit) not in known_cards
            for higher_rank in higher_ranks
        )
        feature[36] = float(is_suit_master)
        feature[37] = float(
            is_suit_master and (suit == atout or defense_purgee)
        )
        hand_length = suit_counts[suit]
        feature[38] = float(suit in partner_suits)
        feature[39] = float(suit in enemy_suits)
        feature[40] = float(hand_length == 1)
        feature[41] = float(hand_length == 2)
        feature[42] = float(
            rank == "10" and suit != atout and ("A", suit) not in main
        )
        feature[43] = float(
            rank == "A" and suit != atout and hand_length == 1
        )
        feature[44] = float(suit == atout and rank in ("R", "D"))
        feature[45] = hand_length / 8.0
        if pli:
            feature[46] = float(
                gagnant_pli(list(pli) + [(joueur, card)], atout)[0] == joueur
            )
        feature[47] = float(hand_length == 1 and suit in partner_suits)

    result = np.concatenate(
        (
            np.repeat(situation[None, :], len(jouables), axis=0),
            candidate_features,
        ),
        axis=1,
    )
    if result.shape != (len(jouables), DIM_PLI2):
        raise RuntimeError(f"Dimension d'encodage Pli2 invalide: {result.shape}")
    return result


def _verifier_invariance_rotation_pli2():
    import random

    from moteur import cartes_jouables, gagnant_pli
    from regles import REGLES_STANDARD

    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    random.Random(51).shuffle(deck)
    hands = [deck[index * 8:(index + 1) * 8] for index in range(4)]
    contract = {
        "valeur": 100,
        "atout": COULEURS[2],
        "joueur": 2,
        "dernier_encherisseur": 2,
        "coinche": 1,
        "capot": False,
    }
    auctions = [
        (1, "passe"),
        (2, (90, COULEURS[2])),
        (3, (100, COULEURS[0])),
        (0, "passe"),
        (1, "coinche"),
    ]
    history = []
    leader = 0
    trick = []
    for position in range(4):
        player = (leader + position) % 4
        legal = cartes_jouables(
            hands[player], trick, contract["atout"], player, REGLES_STANDARD
        )
        card = legal[0]
        hands[player].remove(card)
        trick.append((player, card))
        history.append((player, card))
    leader = gagnant_pli(trick, contract["atout"])[0]

    second_trick = []
    player = leader
    legal = cartes_jouables(
        hands[player], second_trick, contract["atout"], player, REGLES_STANDARD
    )
    card = legal[0]
    hands[player].remove(card)
    second_trick.append((player, card))
    history.append((player, card))
    player = (player + 1) % 4
    legal = cartes_jouables(
        hands[player], second_trick, contract["atout"], player, REGLES_STANDARD
    )
    baseline = encoder_pli2_pro(
        hands[player],
        second_trick,
        history,
        auctions,
        contract,
        player,
        legal,
        REGLES_STANDARD,
        belote_declaree=(leader, 1),
    )

    for amount in (1, 2, 3):
        rotated_contract = dict(
            contract,
            atout=_rotate_suit(contract["atout"], amount),
        )
        rotated_hands = [_rotate_cards(hand, amount) for hand in hands]
        rotated_history = _rotate_history(history, amount)
        rotated_trick = _rotate_history(second_trick, amount)
        rotated_legal = _rotate_cards(legal, amount)
        rotated = encoder_pli2_pro(
            rotated_hands[player],
            rotated_trick,
            rotated_history,
            _rotate_auctions(auctions, amount),
            rotated_contract,
            player,
            rotated_legal,
            REGLES_STANDARD,
            belote_declaree=(leader, 1),
        )
        if not np.array_equal(baseline, rotated):
            raise AssertionError(
                f"Encodage Pli2Pro non invariant à la rotation +{amount}."
            )
    return True


class ModelePli2Pro(nn.Module):
    """Residual action-value model on top of the V2 scores."""

    def __init__(self, scale_init=1.0):
        super().__init__()
        self.delta = nn.Sequential(
            nn.Linear(DIM_PLI2, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(384, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, 1),
        )
        self.scale_v2 = nn.Parameter(
            torch.tensor(float(scale_init), dtype=torch.float32)
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, inputs, v2_score):
        return self.scale_v2 * v2_score + self.delta(inputs).squeeze(-1)


@lru_cache(maxsize=None)
def _charger_modele_pli2_pro(fichier):
    if not Path(fichier).is_file():
        raise FileNotFoundError(f"Modèle Pli2Pro introuvable: {fichier}")
    model = ModelePli2Pro().cpu()
    checkpoint = torch.load(fichier, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model


class JoueurPli2Pro(JoueurIA_V2):
    """Use the dedicated residual policy on trick two, then fall back to V2."""

    nom = "IA Pli2 Pro"

    def __init__(
        self,
        fichier_pli2_pro=FICHIER_PLI2_PRO_DEFAUT,
        fichier_v2=FICHIER_V2_DEFAUT,
    ):
        super().__init__(fichier=fichier_v2)
        self.fichier_pli2_pro = str(fichier_pli2_pro)
        self.arbitrage_defensif = True
        self.last_scores = None

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        self.last_scores = None
        if not 4 <= len(self.historique) < 8 or len(jouables) <= 1:
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        features = encoder_pli2_pro(
            main,
            pli,
            self.historique,
            self.encheres,
            contrat,
            joueur,
            jouables,
            regles,
            belote_declaree=self.belote_declaree,
        )
        v2_scores = _score_v2_candidates(
            main,
            jouables,
            pli,
            contrat,
            joueur,
            regles,
            self.historique,
            self.encheres,
            self.belote_declaree,
            self.fichier,
        )
        model = _charger_modele_pli2_pro(self.fichier_pli2_pro)
        with torch.no_grad():
            residual_scores = model(
                torch.from_numpy(features),
                torch.from_numpy(v2_scores),
            ).numpy()

        selected = _arbitrer_equivalentes(
            jouables,
            jouables[int(residual_scores.argmax())],
            main,
            pli,
            contrat["atout"],
            self.historique,
            joueur,
            self.arbitrage_defensif,
        )
        self.last_scores = {
            "cards": list(jouables),
            "v2": v2_scores.copy(),
            "pli2_pro": residual_scores.copy(),
            "pli2_pro_choice": selected,
        }
        return selected
