"""Canonical card-location belief model and auction-aware world sampler."""

from functools import lru_cache
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn

from contraintes_jeu import deduire_contraintes, tirer_mondes_contraints
from detective_v3 import nb_differences, rejouer_encheres
from ia_pli1_pro import _auction_summary, carte_canon_idx
from moteur import COULEURS, RANGS, gagnant_pli


_BASE_DIR = Path(__file__).resolve().parent
FICHIER_BELIEF_V2_DEFAUT = str(_BASE_DIR / "ia_belief_v2.pt")

DIM_BELIEF_V2 = 606


def _merge_history_and_pli(historique, pli):
    combined = list(historique)
    seen = set(combined)
    for played in pli:
        if played not in seen:
            combined.append(played)
            seen.add(played)
    return combined


def _canonicalize_forbidden(interdit, atout_idx):
    canonical = np.zeros((3, 32), dtype=np.bool_)
    for raw_suit in range(4):
        canonical_suit = (raw_suit - atout_idx) % 4
        raw_start = raw_suit * 8
        canonical_start = canonical_suit * 8
        canonical[:, canonical_start:canonical_start + 8] = (
            interdit[:, raw_start:raw_start + 8]
        )
    return canonical


def _decanonicalize_probabilities(probabilities_canonical, atout_idx):
    probabilities_raw = np.zeros((3, 32), dtype=np.float32)
    for canonical_suit in range(4):
        raw_suit = (canonical_suit + atout_idx) % 4
        canonical_start = canonical_suit * 8
        raw_start = raw_suit * 8
        probabilities_raw[:, raw_start:raw_start + 8] = (
            probabilities_canonical[:, canonical_start:canonical_start + 8]
        )
    return probabilities_raw


def _masked_probabilities(model, features, valid_mask):
    with torch.no_grad():
        logits = model(torch.from_numpy(features).unsqueeze(0))[0]
        valid = torch.from_numpy(valid_mask.T.copy())
        masked = logits.masked_fill(~valid, -1e9)
        probabilities = torch.softmax(masked, dim=-1)
        probabilities = probabilities.masked_fill(~valid, 0.0)
    return probabilities.numpy().T.astype(np.float32, copy=False)


def encoder_belief_v2(
    main,
    pli,
    historique,
    encheres,
    contrat,
    joueur,
    regles,
    interdit=None,
):
    """Encode a belief state as a canonical 606-float vector."""
    if len(pli) > 3:
        raise ValueError("Le pli en cours doit contenir au plus trois cartes.")
    atout = contrat["atout"]
    atout_idx = COULEURS.index(atout)
    played_history = _merge_history_and_pli(historique, pli)
    if interdit is None:
        interdit, capacities = deduire_contraintes(
            main, joueur, played_history, atout, regles
        )
    else:
        interdit = np.asarray(interdit, dtype=np.bool_)
        if interdit.shape != (3, 32):
            raise ValueError("interdit doit avoir la forme (3, 32).")
        _, capacities = deduire_contraintes(
            main, joueur, played_history, atout, regles
        )
    interdit = np.asarray(interdit, dtype=np.bool_)
    if interdit.shape != (3, 32):
        raise ValueError("interdit doit avoir la forme (3, 32).")

    encoded = np.zeros(DIM_BELIEF_V2, dtype=np.float32)

    # Own hand, canonical suit zero always denoting trump.
    for card in main:
        rank, suit = card
        encoded[carte_canon_idx(rank, suit, atout_idx)] = 1.0

    # Cards played and discards, indexed by player relative to the observer.
    for player, card in played_history:
        relative = (player - joueur) % 4
        rank, suit = card
        card_offset = 32 + relative * 32
        encoded[card_offset + carte_canon_idx(rank, suit, atout_idx)] = 1.0

    for trick_start in range(0, len(played_history), 4):
        trick = played_history[trick_start:trick_start + 4]
        if not trick:
            continue
        demanded_suit = trick[0][1][1]
        for player, card in trick:
            rank, suit = card
            if suit != demanded_suit and suit != atout:
                relative = (player - joueur) % 4
                offset = 160 + relative * 32
                encoded[offset + carte_canon_idx(rank, suit, atout_idx)] = 1.0

    # Current trick in play order, size, and provisional master.
    for position, (_, card) in enumerate(pli):
        rank, suit = card
        offset = 288 + position * 32
        encoded[offset + carte_canon_idx(rank, suit, atout_idx)] = 1.0
    encoded[384 + len(pli)] = 1.0
    if pli:
        master = gagnant_pli(pli, atout)[0]
        encoded[388 + ((master - joueur) % 4)] = 1.0

    # Contract context.
    encoded[392] = float(contrat["valeur"]) / 160.0
    encoded[393] = float(bool(contrat.get("capot", False)))
    preneur = int(contrat["joueur"])
    encoded[394 + ((preneur - joueur) % 4)] = 1.0
    encoded[398] = float(contrat.get("coinche", 0)) / 2.0
    coincheur = next(
        (int(seat) for seat, decision in encheres or [] if decision == "coinche"),
        None,
    )
    if coincheur is not None:
        encoded[399 + ((coincheur - joueur) % 4)] = 1.0

    auction_features, _ = _auction_summary(
        encheres, joueur, atout_idx
    )
    encoded[403:443] = auction_features

    forbidden_canonical = _canonicalize_forbidden(interdit, atout_idx)
    encoded[443:539] = forbidden_canonical.reshape(-1).astype(np.float32)
    encoded[539:542] = np.asarray(capacities, dtype=np.float32) / 8.0

    # Completed-trick leaders and winners, relative to the observer.
    completed_tricks = len(played_history) // 4
    for trick_index in range(min(completed_tricks, 8)):
        trick = played_history[trick_index * 4:trick_index * 4 + 4]
        offset = 542 + trick_index * 8
        leader = trick[0][0]
        winner = gagnant_pli(trick, atout)[0]
        encoded[offset + ((leader - joueur) % 4)] = 1.0
        encoded[offset + 4 + ((winner - joueur) % 4)] = 1.0

    if not np.all(np.isfinite(encoded)):
        raise RuntimeError("L'encodage Belief v2 contient une valeur non finie.")
    return encoded


class ModeleBeliefV2(nn.Module):
    """MLP producing owner logits for 32 canonical cards and three opponents."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(DIM_BELIEF_V2, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(512, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(384, 192),
            nn.GELU(),
            nn.Linear(192, 96),
        )

    def forward(self, inputs):
        return self.layers(inputs).reshape(-1, 32, 3)


@lru_cache(maxsize=None)
def _charger_modele_belief_v2(fichier):
    path = Path(fichier)
    if not path.is_file():
        raise FileNotFoundError(f"Modèle Belief v2 introuvable: {path}")
    model = ModeleBeliefV2().cpu()
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model


class DetecteurBeliefV2:
    """Lazy singleton-backed CPU predictor returning raw card indices."""

    def __init__(self, fichier=FICHIER_BELIEF_V2_DEFAUT):
        self.fichier = str(Path(fichier).resolve())

    @property
    def model(self):
        return _charger_modele_belief_v2(self.fichier)

    def predire(
        self,
        main,
        pli,
        historique,
        encheres,
        contrat,
        joueur,
        regles,
    ):
        atout_idx = COULEURS.index(contrat["atout"])
        played_history = _merge_history_and_pli(historique, pli)
        interdit, _ = deduire_contraintes(
            main, joueur, played_history, contrat["atout"], regles
        )
        features = encoder_belief_v2(
            main,
            pli,
            historique,
            encheres,
            contrat,
            joueur,
            regles,
            interdit=interdit,
        )
        forbidden_canonical = _canonicalize_forbidden(
            interdit, atout_idx
        )
        probabilities_canonical = _masked_probabilities(
            self.model,
            features,
            ~forbidden_canonical,
        )
        return (
            _decanonicalize_probabilities(
                probabilities_canonical, atout_idx
            ),
            interdit,
        )

    __call__ = predire
    predict = predire


@lru_cache(maxsize=None)
def _get_detecteur_belief_v2(fichier=FICHIER_BELIEF_V2_DEFAUT):
    return DetecteurBeliefV2(fichier)


def _signature_monde(monde):
    return tuple(tuple(sorted(hand)) for hand in monde)


def _tirage_pondere_sans_remplacement(candidats, nombre, tolerance):
    restants = list(candidats)
    choisis = []
    while restants and len(choisis) < nombre:
        poids = [tolerance ** difference for _, _, difference in restants]
        if not any(poids):
            meilleure = min(difference for _, _, difference in restants)
            indices = [
                index
                for index, (_, _, difference) in enumerate(restants)
                if difference == meilleure
            ]
            index = random.choice(indices)
        else:
            index = random.choices(
                range(len(restants)), weights=poids, k=1
            )[0]
        choisis.append(restants.pop(index))
    return choisis


def _distance_encheres(vraies, rejouees):
    """Distance graduée entre deux séquences d'enchères (0.0 si identiques)."""
    dist = 0.0
    for (j1, a1), (j2, a2) in zip(vraies, rejouees):
        if j1 == j2 and a1 == a2:
            continue
        if (
            j1 == j2
            and isinstance(a1, tuple)
            and isinstance(a2, tuple)
            and a1[1] == a2[1]
        ):
            v1 = 170 if a1[0] >= 250 else a1[0]
            v2 = 170 if a2[0] >= 250 else a2[0]
            dist += 0.2 + min(0.8, abs(v1 - v2) / 80.0)
        else:
            dist += 2.5
    dist += 1.0 * abs(len(vraies) - len(rejouees))
    return dist


def _filtrer_pool_encheres(pool, encheres, played_history, regles, nb_mondes, tolerance):
    """Filtre un pool de mondes par rejeu des enchères (exacts, sinon Importance Sampling gradué)."""
    donneur = (encheres[0][0] - 1) % 4
    uniques = {}
    for world in pool:
        signature = _signature_monde(world)
        if signature in uniques:
            continue
        start_hands = [list(hand) for hand in world]
        for player, card in played_history:
            start_hands[player].append(card)
        replayed = rejouer_encheres(start_hands, donneur, regles)
        difference = _distance_encheres(encheres, replayed)
        uniques[signature] = (signature, world, difference)

    candidates = list(uniques.values())
    if not candidates:
        raise RuntimeError("Belief v2 n'a généré aucun monde candidat.")

    # 1. Si au moins 10 mondes sont 100 % exacts (d == 0) : 0 % poubelle, 0 doublon !
    exact = [c for c in candidates if c[2] == 0.0]
    if len(exact) >= 10:
        if len(exact) > nb_mondes:
            exact = random.sample(exact, nb_mondes)
        return [world for _, world, _ in exact]

    # 2. Sinon (enchère rare, humain hors-système, combat V9) :
    #    Importance Sampling sur les mondes proches de min_dist uniquement.
    min_dist = min(c[2] for c in candidates)
    proches = [c for c in candidates if c[2] <= min_dist + 2.0]
    poids = [tolerance ** (c[2] - min_dist) for c in proches]
    if not any(poids):
        best = [c for c in proches if c[2] == min_dist]
        selected = random.choices(best, k=nb_mondes)
    else:
        selected = random.choices(proches, weights=poids, k=nb_mondes)

    return [world for _, world, _ in selected]


def imaginer_hybride_v5(
    main,
    joueur,
    pli,
    historique,
    encheres,
    contrat,
    regles,
    nb_mondes=40,
    facteur_pool=5,
    tolerance=0.15,
    fichier_belief_v2=FICHIER_BELIEF_V2_DEFAUT,
):
    """Sample auction-consistent hidden worlds using the true current trick."""
    if not isinstance(nb_mondes, int) or nb_mondes < 1:
        raise ValueError("nb_mondes doit être un entier positif.")
    if not isinstance(facteur_pool, int) or facteur_pool < 1:
        raise ValueError("facteur_pool doit être un entier positif.")
    if not 0.0 <= tolerance <= 1.0:
        raise ValueError("tolerance doit être comprise entre 0 et 1.")

    detector = _get_detecteur_belief_v2(str(Path(fichier_belief_v2).resolve()))
    probabilities, _ = detector.predire(
        main, pli, historique, encheres, contrat, joueur, regles
    )
    atout = contrat["atout"]
    played_history = _merge_history_and_pli(historique, pli)
    if not encheres:
        return tirer_mondes_contraints(
            main,
            joueur,
            played_history,
            atout,
            regles,
            probabilities,
            nb_mondes=nb_mondes,
        )

    pool = tirer_mondes_contraints(
        main,
        joueur,
        played_history,
        atout,
        regles,
        probabilities,
        nb_mondes=nb_mondes * facteur_pool,
    )
    return _filtrer_pool_encheres(
        pool, encheres, played_history, regles, nb_mondes, tolerance
    )


def _rotate_suit(suit, amount):
    return COULEURS[(COULEURS.index(suit) + amount) % 4]


def _rotate_history(history, amount):
    return [
        (player, (rank, _rotate_suit(suit, amount)))
        for player, (rank, suit) in history
    ]


def _rotate_auctions(auctions, amount):
    rotated = []
    for player, decision in auctions:
        if isinstance(decision, tuple) and len(decision) == 2:
            value, suit = decision
            decision = (value, _rotate_suit(suit, amount))
        rotated.append((player, decision))
    return rotated


def _verifier_invariance_rotation_belief_v2():
    from moteur import cartes_jouables
    from regles import REGLES_STANDARD

    rng = random.Random(20261206)
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    rng.shuffle(deck)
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
        (2, (90, contract["atout"])),
        (3, (100, COULEURS[0])),
        (0, "passe"),
        (1, "coinche"),
    ]
    history = []
    trick = []
    leader = 0
    for _ in range(4):
        player = (leader + len(trick)) % 4
        legal = cartes_jouables(
            hands[player], trick, contract["atout"], player,
            REGLES_STANDARD,
        )
        card = legal[0]
        hands[player].remove(card)
        trick.append((player, card))
        history.append((player, card))
    leader = gagnant_pli(trick, contract["atout"])[0]
    trick = []
    player = leader
    legal = cartes_jouables(
        hands[player], trick, contract["atout"], player, REGLES_STANDARD
    )
    card = legal[0]
    hands[player].remove(card)
    trick.append((player, card))
    history.append((player, card))
    player = (player + 1) % 4
    legal = cartes_jouables(
        hands[player], trick, contract["atout"], player, REGLES_STANDARD
    )

    forbidden, _ = deduire_contraintes(
        hands[player], player, history, contract["atout"], REGLES_STANDARD
    )
    features = encoder_belief_v2(
        hands[player], trick, history, auctions, contract, player,
        REGLES_STANDARD, forbidden,
    )
    mask = ~_canonicalize_forbidden(
        forbidden, COULEURS.index(contract["atout"])
    )
    torch.manual_seed(17)
    model = ModeleBeliefV2().cpu().eval()
    baseline_canonical = _masked_probabilities(model, features, mask)
    baseline_raw = _decanonicalize_probabilities(
        baseline_canonical, COULEURS.index(contract["atout"])
    )

    for amount in (1, 2, 3):
        rotated_contract = dict(
            contract,
            atout=_rotate_suit(contract["atout"], amount),
        )
        rotated_hands = [
            [
                (rank, _rotate_suit(suit, amount))
                for rank, suit in hand
            ]
            for hand in hands
        ]
        rotated_history = _rotate_history(history, amount)
        rotated_pli = _rotate_history(trick, amount)
        rotated_forbidden, _ = deduire_contraintes(
            rotated_hands[player],
            player,
            rotated_history,
            rotated_contract["atout"],
            REGLES_STANDARD,
        )
        rotated_features = encoder_belief_v2(
            rotated_hands[player],
            rotated_pli,
            rotated_history,
            _rotate_auctions(auctions, amount),
            rotated_contract,
            player,
            REGLES_STANDARD,
            rotated_forbidden,
        )
        if not np.array_equal(features, rotated_features):
            raise AssertionError(
                f"Encodage Belief v2 non invariant à la rotation +{amount}."
            )
        rotated_mask = ~_canonicalize_forbidden(
            rotated_forbidden, COULEURS.index(rotated_contract["atout"])
        )
        rotated_canonical = _masked_probabilities(
            model, rotated_features, rotated_mask
        )
        rotated_raw = _decanonicalize_probabilities(
            rotated_canonical,
            COULEURS.index(rotated_contract["atout"]),
        )
        for raw_suit in range(4):
            for rank_index in range(8):
                original_index = raw_suit * 8 + rank_index
                rotated_suit = (raw_suit + amount) % 4
                rotated_index = rotated_suit * 8 + rank_index
                if not np.array_equal(
                    baseline_raw[:, original_index],
                    rotated_raw[:, rotated_index],
                ):
                    raise AssertionError(
                        "Probabilité dé-canonisée non invariante pour "
                        f"la carte index {original_index}, rotation +{amount}."
                    )
    return True
