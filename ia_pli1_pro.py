"""Canonical first-trick features and residual policy for Belote."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ia_encodage_v2 import encoder_carte_v2, encoder_situation_v2
from ia_joueur import cartes_sont_equivalentes_rapide
from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2, charger_v2
from moteur import (
    COULEURS,
    ORDRE_ATOUT,
    ORDRE_NON_ATOUT,
    RANGS,
    gagnant_pli,
    points,
)


_BASE_DIR = Path(__file__).resolve().parent
FICHIER_PLI1_PRO_DEFAUT = str(_BASE_DIR / "ia_pli1_pro.pt")
DIM_SITUATION_PLI1 = 202
DIM_CARTE_PLI1 = 48
DIM_PLI1 = DIM_SITUATION_PLI1 + DIM_CARTE_PLI1


def carte_canon_idx(rang, couleur, atout_idx):
    """Return a card index with the trump suit always at canonical suit zero."""
    suit = COULEURS.index(couleur) if isinstance(couleur, str) else int(couleur)
    rank = RANGS.index(rang) if isinstance(rang, str) else int(rang)
    if not 0 <= suit < 4 or not 0 <= rank < 8 or not 0 <= atout_idx < 4:
        raise ValueError("Indice de carte ou d'atout hors limites.")
    canonical_suit = (suit - atout_idx) % 4
    return canonical_suit * 8 + rank


def _relative_suit(couleur, atout_idx):
    return (COULEURS.index(couleur) - atout_idx) % 4


def _auction_summary(encheres, joueur, atout_idx):
    features = np.zeros(40, dtype=np.float32)
    records = {seat: [] for seat in range(4)}
    first_bid_seen = False
    for seat, decision in encheres or []:
        seat = int(seat)
        relative = (seat - joueur) % 4
        records[relative].append(decision)
        offset = relative * 10
        if isinstance(decision, tuple) and len(decision) == 2:
            value, suit = decision
            features[offset + (0 if not first_bid_seen else 1)] = 1.0
            first_bid_seen = True
            features[offset + 2:offset + 6] = 0.0
            features[offset + 2 + _relative_suit(suit, atout_idx)] = 1.0
            features[offset + 6] = max(features[offset + 6], float(value) / 160.0)
            features[offset + 9] += 0.25
        elif decision == "coinche":
            features[offset + 7] = 1.0

    for relative, decisions in records.items():
        offset = relative * 10
        features[offset + 8] = float(
            bool(decisions) and all(decision == "passe" for decision in decisions)
        )
    return features, records


def encoder_pli1_pro(main, pli, encheres, contrat, joueur, jouables, regles):
    """Encode the first-trick state and candidate cards into a (N, 250) matrix."""
    if len(pli) > 3:
        raise ValueError("Le pli en cours doit contenir au plus trois cartes.")
    if len(jouables) == 0:
        return np.empty((0, DIM_PLI1), dtype=np.float32)

    atout = contrat["atout"]
    atout_idx = COULEURS.index(atout)
    situation = np.zeros(DIM_SITUATION_PLI1, dtype=np.float32)

    for rank, suit in main:
        situation[carte_canon_idx(rank, suit, atout_idx)] = 1.0

    # Current trick: three ordered cards, trick size, winner, partner status, points.
    for position, (_, card) in enumerate(pli):
        rank, suit = card
        offset = 32 + position * 32
        situation[offset + carte_canon_idx(rank, suit, atout_idx)] = 1.0
    situation[128 + len(pli)] = 1.0
    if pli:
        winner, _ = gagnant_pli(pli, atout)
        situation[132 + ((winner - joueur) % 4)] = 1.0
        situation[136] = float(winner == (joueur + 2) % 4)
        situation[137] = sum(points(card, atout) for _, card in pli) / 50.0

    # Contract and auction context, all seats and suits relative to this player.
    situation[138] = float(contrat["valeur"]) / 160.0
    situation[139] = float(bool(contrat.get("capot", False)))
    preneur = int(contrat["joueur"])
    situation[140 + ((preneur - joueur) % 4)] = 1.0
    situation[144] = float(preneur % 2 == joueur % 2)
    situation[145] = float(contrat.get("coinche", 0)) / 2.0

    coincheur = next(
        (int(seat) for seat, decision in encheres or [] if decision == "coinche"),
        None,
    )
    if coincheur is not None:
        situation[146 + ((coincheur - joueur) % 4)] = 1.0

    auction_features, auction_records = _auction_summary(
        encheres, joueur, atout_idx
    )
    situation[150:190] = auction_features

    # Hand shape in canonical suit order.
    lengths = [0, 0, 0, 0]
    for _, suit in main:
        lengths[_relative_suit(suit, atout_idx)] += 1
    situation[190:194] = np.asarray(lengths, dtype=np.float32) / 8.0
    situation[194] = sum(rank == "A" and suit != atout for rank, suit in main) / 3.0
    situation[195] = float(("V", atout) in main)
    situation[196] = float(("9", atout) in main)
    situation[197] = float(("R", atout) in main and ("D", atout) in main)
    suit_counts = {suit: sum(card[1] == suit for card in main) for suit in COULEURS}
    situation[198] = sum(
        count == 1 for suit, count in suit_counts.items() if suit != atout
    ) / 3.0
    situation[199] = sum(
        count == 0 for suit, count in suit_counts.items() if suit != atout
    ) / 3.0
    first_speaker = int(encheres[0][0]) if encheres else (preneur + 1) % 4
    situation[200] = float(joueur == first_speaker)
    situation[201] = float(preneur == (joueur + 1) % 4)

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

    known_cards = set(main) | {card for _, card in pli}
    trump_count_known = sum(
        suit == atout for _, suit in known_cards
    )
    defense_purgee = trump_count_known == len(RANGS)
    hand_counts = suit_counts
    candidate_features = np.zeros((len(jouables), DIM_CARTE_PLI1), dtype=np.float32)
    for row, card in enumerate(jouables):
        rank, suit = card
        canonical_idx = carte_canon_idx(rank, suit, atout_idx)
        feature = candidate_features[row]
        feature[canonical_idx] = 1.0
        feature[32] = float(suit == atout)
        feature[33] = float(bool(pli) and suit == pli[0][1][1])
        feature[34] = points(card, atout) / 20.0

        rank_order = ORDRE_ATOUT[rank] if suit == atout else ORDRE_NON_ATOUT[rank]
        feature[35] = rank_order / 7.0
        order = ORDRE_ATOUT if suit == atout else ORDRE_NON_ATOUT
        higher_ranks = [candidate for candidate in RANGS if order[candidate] > rank_order]
        is_suit_master = not any(
            (higher_rank, suit) not in known_cards for higher_rank in higher_ranks
        )
        feature[36] = float(is_suit_master)
        feature[37] = float(
            is_suit_master and (suit == atout or defense_purgee)
        )

        hand_length = hand_counts[suit]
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
    if result.shape != (len(jouables), DIM_PLI1):
        raise RuntimeError(f"Dimension d'encodage invalide: {result.shape}")
    return result


def _rotate_suit(suit, amount):
    return COULEURS[(COULEURS.index(suit) + amount) % 4]


def _rotate_auction(auctions, amount):
    rotated = []
    for player, decision in auctions:
        if isinstance(decision, tuple) and len(decision) == 2:
            value, suit = decision
            decision = (value, _rotate_suit(suit, amount))
        rotated.append((player, decision))
    return rotated


def _verifier_invariance_rotation():
    main = [
        ("V", "♥"), ("9", "♥"), ("A", "♥"), ("10", "♠"),
        ("R", "♦"), ("D", "♣"), ("8", "♠"), ("7", "♣"),
    ]
    pli = [(1, ("A", "♠")), (2, ("10", "♠"))]
    auctions = [
        (1, "passe"), (2, (90, "♥")), (3, (100, "♠")),
        (0, "passe"), (1, "coinche"),
    ]
    contract = {
        "valeur": 100, "atout": "♥", "joueur": 2,
        "coinche": 1, "capot": False,
    }
    player = 3
    legal = [("7", "♥"), ("8", "♥"), ("D", "♥"), ("R", "♦"), ("A", "♠")]
    baseline = encoder_pli1_pro(
        main, pli, auctions, contract, player, legal, {}
    )
    for amount in (1, 2, 3):
        rotated_main = [(rank, _rotate_suit(suit, amount)) for rank, suit in main]
        rotated_trick = [
            (seat, (rank, _rotate_suit(suit, amount)))
            for seat, (rank, suit) in pli
        ]
        rotated_contract = dict(
            contract, atout=_rotate_suit(contract["atout"], amount)
        )
        rotated_legal = [
            (rank, _rotate_suit(suit, amount)) for rank, suit in legal
        ]
        rotated = encoder_pli1_pro(
            rotated_main,
            rotated_trick,
            _rotate_auction(auctions, amount),
            rotated_contract,
            player,
            rotated_legal,
            {},
        )
        if not np.array_equal(baseline, rotated):
            raise AssertionError(
                f"Encodage Pli1Pro non invariant à la rotation +{amount}."
            )
    return True


def _score_v2_candidates(
    main, jouables, pli, contrat, joueur, regles, historique, encheres,
    belote_declaree, fichier_v2,
):
    situation = encoder_situation_v2(
        main, pli, historique, contrat, joueur, regles, encheres,
        belote_declaree=belote_declaree,
    )
    defense_purgee = bool(situation[282] == 1.0)
    card_features = np.stack(
        [
            encoder_carte_v2(
                card, contrat["atout"], main, historique, pli,
                defense_purgee,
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
    model = charger_v2(fichier_v2)
    with torch.no_grad():
        scores = model(torch.from_numpy(inputs)).squeeze(1).numpy()
    return scores.astype(np.float32, copy=False)


def _arbitrer_equivalentes(
    jouables, carte_choisie, main, pli, atout, historique, joueur,
    arbitrage_defensif=True,
):
    equivalent = [
        card for card in jouables
        if cartes_sont_equivalentes_rapide(
            card, carte_choisie, main, pli, atout, historique
        )
    ]
    if len(equivalent) <= 1:
        return carte_choisie

    natural_order = (
        ["V", "9", "A", "10", "R", "D", "8", "7"]
        if carte_choisie[1] == atout
        else ["A", "10", "R", "D", "V", "9", "8", "7"]
    )
    equivalent.sort(key=lambda card: natural_order.index(card[0]))
    selected = equivalent[0]
    if arbitrage_defensif and pli:
        current_winner, winning_card = gagnant_pli(pli, atout)
        resulting_winner, _ = gagnant_pli(
            list(pli) + [(joueur, selected)], atout
        )
        if current_winner % 2 != joueur % 2 and resulting_winner != joueur:
            if len(pli) >= 2 or winning_card[1] == atout:
                selected = equivalent[-1]
    return selected


class ModelePli1Pro(nn.Module):
    """Residual MLP that corrects the V2 action-value scores."""

    def __init__(self, scale_init=0.25):
        super().__init__()
        self.delta = nn.Sequential(
            nn.Linear(DIM_PLI1, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )
        self.scale_v2 = nn.Parameter(
            torch.tensor(float(scale_init), dtype=torch.float32)
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, inputs, v2_score):
        return self.scale_v2 * v2_score + self.delta(inputs).squeeze(-1)


@lru_cache(maxsize=None)
def _charger_modele_pli1_pro(fichier):
    model = ModelePli1Pro().cpu()
    checkpoint = torch.load(fichier, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model


class JoueurPli1Pro(JoueurIA_V2):
    """Use the dedicated residual policy on trick one, then fall back to V2."""

    nom = "IA Pli1 Pro"

    def __init__(
        self,
        fichier_pli1_pro=FICHIER_PLI1_PRO_DEFAUT,
        fichier_v2=FICHIER_V2_DEFAUT,
    ):
        super().__init__(fichier=fichier_v2)
        self.fichier_pli1_pro = str(fichier_pli1_pro)
        self.arbitrage_defensif = True
        self.last_scores = None

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        self.last_scores = None
        if len(self.historique) >= 4 or len(jouables) <= 1:
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        features = encoder_pli1_pro(
            main, pli, self.encheres, contrat, joueur, jouables, regles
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
        model = _charger_modele_pli1_pro(self.fichier_pli1_pro)
        with torch.no_grad():
            residual_scores = model(
                torch.from_numpy(features),
                torch.from_numpy(v2_scores),
            ).numpy()

        selected_index = int(residual_scores.argmax())
        v2_index = int(v2_scores.argmax())
        selected = _arbitrer_equivalentes(
            jouables,
            jouables[selected_index],
            main,
            pli,
            contrat["atout"],
            self.historique,
            joueur,
            self.arbitrage_defensif,
        )
        v2_choice = _arbitrer_equivalentes(
            jouables,
            jouables[v2_index],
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
            "pli1_pro": residual_scores.copy(),
            "v2_choice": v2_choice,
            "pli1_pro_choice": selected,
        }
        return selected
