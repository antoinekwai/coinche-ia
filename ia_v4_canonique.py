"""Canonical, ply-specific V4 policies trained from the closed-information cache."""

import math
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from bench_clean import bench_miroir
from bot_hybride_cpp import BotHybrideCPP
from ia_encodage_v2 import encoder_carte_v2
from ia_joueur import JoueurIA, cartes_sont_equivalentes_rapide
from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2, charger_v2
from ia_v4_plis1_2 import encoder_situation_v4
from moteur import COULEURS, gagnant_pli
from regles import REGLES_STANDARD


_BASE_DIR = Path(__file__).resolve().parent
_DATASET_PATH = _BASE_DIR / "dataset_v4_ferme.npz"
_MODEL_PATH = _BASE_DIR / "ia_v4_canonique.pt"
_SEED = 20261204
_BATCH_DECISIONS = 256
_MAX_CANDIDATES = 8
_CANONICAL_DIM = 336
_V2_COLUMNS = np.concatenate((np.arange(0, 290), np.arange(462, 496)))
_V2_INPUT_DIM = 324


class _ModeleV4Canonique(nn.Module):
    def __init__(self, input_dim, hidden_dims, scale_init):
        super().__init__()
        first, second = hidden_dims
        self.delta = nn.Sequential(
            nn.Linear(input_dim, first),
            nn.LayerNorm(first),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(first, second),
            nn.LayerNorm(second),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(second, 1),
        )
        self.scale_v2 = nn.Parameter(
            torch.tensor(float(scale_init), dtype=torch.float32)
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, inputs, v2_scores):
        return self.scale_v2 * v2_scores + self.delta(inputs).squeeze(-1)


class ModeleV4Pli1(_ModeleV4Canonique):
    def __init__(self, input_dim, scale_init=0.25):
        super().__init__(input_dim, (192, 96), scale_init)


class ModeleV4Pli2(_ModeleV4Canonique):
    def __init__(self, input_dim, scale_init=0.25):
        super().__init__(input_dim, (256, 128), scale_init)


def _encoded_features(
    main, pli, historique, contrat, joueur, regles, encheres,
):
    situation = encoder_situation_v4(
        main, pli, historique, contrat, joueur, regles, encheres
    )
    defense_purgee = bool(situation[282])
    cards = np.stack(
        [
            encoder_carte_v2(
                card, contrat["atout"], main, historique, pli,
                defense_purgee,
            )
            for card in main
        ]
    )
    return np.concatenate(
        (np.repeat(situation[None, :], len(cards), axis=0), cards),
        axis=1,
    )


def _canonicalize_encoded(features):
    if features.shape[-1] != 496:
        raise ValueError(f"496 colonnes attendues, reçu {features.shape}")
    original_shape = features.shape
    rows = np.asarray(features, dtype=np.float32).reshape(-1, 496)
    count = len(rows)
    hands = rows[:, :32].reshape(count, 4, 8)
    histories = rows[:, 32:128].reshape(count, 3, 4, 8)
    tricks = rows[:, 128:224].reshape(count, 3, 4, 8)
    voids = rows[:, 224:236].reshape(count, 3, 4)
    candidates = rows[:, 462:494].reshape(count, 4, 8)

    suit_signatures = []
    for suit in (1, 2, 3):
        suit_signatures.append(
            np.concatenate(
                (
                    hands[:, suit],
                    histories[:, :, suit].reshape(count, -1),
                    tricks[:, :, suit].reshape(count, -1),
                    voids[:, :, suit],
                    rows[:, 283 + suit:284 + suit],
                    candidates[:, suit],
                ),
                axis=1,
            )
        )
    signatures = np.stack(suit_signatures, axis=1)
    # Sort the three non-trump suits by their complete observable feature
    # signature. Equal signatures imply identical blocks, so tie order is moot.
    permutation = np.lexsort(
        np.flip(signatures, axis=2).transpose(2, 0, 1), axis=-1
    )
    full_permutation = np.concatenate(
        (np.zeros((count, 1), dtype=np.int64), permutation + 1), axis=1
    )

    def reorder_suits(block, players, width):
        reshaped = block.reshape(count, players, 4, width)
        order = full_permutation[:, None, :, None]
        return np.take_along_axis(
            reshaped, order, axis=2
        ).reshape(count, players * 4 * width)

    canonical = np.concatenate(
        (
            reorder_suits(rows[:, :32], 1, 8),
            reorder_suits(rows[:, 32:128], 3, 8),
            reorder_suits(rows[:, 128:224], 3, 8),
            np.take_along_axis(
                voids, full_permutation[:, None, :], axis=2
            ).reshape(count, 12),
            rows[:, 236:283],
            np.take_along_axis(
                rows[:, 283:287], full_permutation, axis=1
            ),
            rows[:, 287:290],
            rows[:, 450:462],
            reorder_suits(rows[:, 462:494], 1, 8),
            rows[:, 494:496],
        ),
        axis=1,
    )
    if canonical.shape != (count, _CANONICAL_DIM):
        raise RuntimeError(f"Vecteur canonique invalide: {canonical.shape}")
    return canonical.reshape(*original_shape[:-1], _CANONICAL_DIM)


def _rotate_suit(suit, offset):
    return COULEURS[(COULEURS.index(suit) + offset) % 4]


def _rotate_card(card, offset):
    return card[0], _rotate_suit(card[1], offset)


def _rotate_contract(contract, offset):
    rotated = dict(contract)
    rotated["atout"] = _rotate_suit(contract["atout"], offset)
    return rotated


def _rotate_auctions(auctions, offset):
    return [
        (
            player,
            (bid[0], _rotate_suit(bid[1], offset))
            if isinstance(bid, tuple)
            else bid,
        )
        for player, bid in auctions
    ]


def _check_rotation_invariance():
    current_hand = [
        ("7", "♠"), ("8", "♥"), ("9", "♦"), ("10", "♣"),
        ("V", "♠"), ("D", "♥"), ("R", "♦"), ("A", "♣"),
    ]
    prior_trick = [
        (1, ("7", "♥")),
        (2, ("8", "♣")),
        (3, ("9", "♠")),
        (0, ("10", "♦")),
    ]
    hand_after_first_trick = [
        card for card in current_hand if card != ("10", "♦")
    ]
    cases = (
        (current_hand, []),
        (hand_after_first_trick, prior_trick),
    )
    contract = {
        "joueur": 2,
        "atout": "♠",
        "valeur": 90,
        "capot": False,
        "coinche": 0,
    }
    auctions = [(0, (90, "♠")), (1, "passe"), (2, "passe")]
    for hand, history in cases:
        original = _canonicalize_encoded(
            _encoded_features(
                hand, [], history, contract, 0, REGLES_STANDARD, auctions
            )
        )
        for offset in range(1, 4):
            rotated = _canonicalize_encoded(
                _encoded_features(
                    [_rotate_card(card, offset) for card in hand],
                    [],
                    [
                        (player, _rotate_card(card, offset))
                        for player, card in history
                    ],
                    _rotate_contract(contract, offset),
                    0,
                    REGLES_STANDARD,
                    _rotate_auctions(auctions, offset),
                )
            )
            if not np.array_equal(original, rotated):
                raise AssertionError(
                    f"Le vecteur canonique change sous la rotation +{offset}"
                )
    print(
        "Test de rotation: vecteurs canoniques identiques bit à bit "
        "pour les 4 atouts (Pli 1 et Pli 2).",
        flush=True,
    )


def _decision_groups(data, row_indices):
    if not len(row_indices):
        return []
    selected_ids = data["decision_ids"][row_indices]
    order = np.argsort(selected_ids, kind="stable")
    sorted_rows = row_indices[order]
    sorted_ids = selected_ids[order]
    boundaries = np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1
    return [
        group
        for group in np.split(sorted_rows, boundaries)
    ]


def _validate_dataset_archive(archive):
    required = {
        "features", "targets", "v2_scores", "deal_ids", "decision_ids",
        "plies", "chosen",
    }
    missing = required - set(archive.files)
    if missing:
        raise ValueError(f"Cache incomplet, tableaux manquants: {sorted(missing)}")
    if {"atout_idx", "atouts", "trumps"} & set(archive.files):
        raise RuntimeError(
            "Le cache contient des métadonnées d'atout inattendues; "
            "réexaminer la stratégie de canonisation."
        )


def _verify_cached_v2_scores(data, v2_model):
    features = data["features"]
    scores = data["v2_scores"]
    indices = np.linspace(
        0, len(scores) - 1, num=min(10, len(scores)), dtype=np.int64
    )
    v2_model.eval()
    with torch.no_grad():
        for index in indices:
            rows = np.flatnonzero(
                data["decision_ids"] == data["decision_ids"][index]
            )
            v2_features = np.concatenate(
                (features[rows, :290], features[rows, 462:496]), axis=1
            )
            group_input = torch.from_numpy(v2_features)
            computed = v2_model(group_input).squeeze(1).numpy()
            local_index = int(np.flatnonzero(rows == index)[0])
            if not np.array_equal(computed[local_index], scores[index]):
                raise RuntimeError(
                    f"Le score V2 du cache diffère à la ligne {index}: "
                    f"{computed[local_index]} != {scores[index]}"
                )
    print(
        "V2 vérifié: colonnes 0..289 + 462..495; "
        "10 scores reproduits bit à bit.",
        flush=True,
    )


def _compute_canonical_v2_scores(canonical_features, v2_model, batch_size=2048):
    scores = np.empty(len(canonical_features), dtype=np.float32)
    v2_model.eval()
    with torch.no_grad():
        for start in range(0, len(scores), batch_size):
            end = min(start + batch_size, len(scores))
            canonical = canonical_features[start:end]
            v2_input = np.concatenate(
                (canonical[:, :290], canonical[:, 302:336]), axis=1
            )
            if v2_input.shape[1] != _V2_INPUT_DIM:
                raise RuntimeError(f"Vue V2 canonique invalide: {v2_input.shape}")
            scores[start:end] = (
                v2_model(torch.from_numpy(v2_input)).squeeze(1).numpy()
            )
    return scores


def _active_mask(canonical_features, train_rows):
    minima = np.full(_CANONICAL_DIM, np.inf, dtype=np.float32)
    maxima = np.full(_CANONICAL_DIM, -np.inf, dtype=np.float32)
    for start in range(0, len(train_rows), 8192):
        batch = canonical_features[train_rows[start:start + 8192]]
        minima = np.minimum(minima, batch.min(axis=0))
        maxima = np.maximum(maxima, batch.max(axis=0))
    return minima != maxima


def _initial_scale(data, groups):
    numerator = 0.0
    denominator = 0.0
    for rows in groups:
        base = data["v2_scores"][rows].astype(np.float64)
        targets = data["targets"][rows].astype(np.float64)
        base -= base.mean()
        targets -= targets.mean()
        numerator += float(np.dot(base, targets))
        denominator += float(np.dot(base, base))
    if denominator <= 1e-12:
        return 0.25
    estimate = numerator / denominator
    return float(estimate) if estimate > 0 else 0.25


def _padded_batch(data, canonical_features, groups, mask):
    count = len(groups)
    dim = int(mask.sum())
    inputs = np.zeros(
        (count, _MAX_CANDIDATES, dim), dtype=np.float32
    )
    targets = np.zeros((count, _MAX_CANDIDATES), dtype=np.float32)
    scores = np.zeros_like(targets)
    valid = np.zeros_like(targets)
    for index, rows in enumerate(groups):
        candidates = len(rows)
        if not 2 <= candidates <= _MAX_CANDIDATES:
            raise ValueError(
                f"Décision avec {candidates} candidats (attendu 2 à 8)"
            )
        inputs[index, :candidates] = canonical_features[rows][:, mask]
        targets[index, :candidates] = data["targets"][rows]
        scores[index, :candidates] = data["v2_scores"][rows]
        valid[index, :candidates] = 1.0
    return inputs, targets, scores, valid


def _centered_loss(predictions, targets, valid):
    counts = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
    pred_centered = (
        predictions
        - (predictions * valid).sum(dim=1, keepdim=True) / counts
    ) * valid
    target_centered = (
        targets
        - (targets * valid).sum(dim=1, keepdim=True) / counts
    ) * valid
    loss = nn.functional.smooth_l1_loss(
        pred_centered, target_centered, beta=0.3, reduction="none"
    )
    return (loss * valid).sum() / valid.sum().clamp_min(1.0)


def _predict_groups(
    model, data, canonical_features, groups, mask, batch_decisions, device,
):
    model.eval()
    losses = []
    predictions_by_group = []
    with torch.no_grad():
        for start in range(0, len(groups), batch_decisions):
            current = groups[start:start + batch_decisions]
            x, y, scores, valid = _padded_batch(
                data, canonical_features, current, mask
            )
            x_tensor = torch.from_numpy(x).to(device)
            y_tensor = torch.from_numpy(y).to(device)
            score_tensor = torch.from_numpy(scores).to(device)
            valid_tensor = torch.from_numpy(valid).to(device)
            predictions = model(x_tensor, score_tensor)
            losses.append(
                float(
                    _centered_loss(
                        predictions, y_tensor, valid_tensor
                    ).item()
                )
            )
            predictions_by_group.extend(predictions.cpu().numpy())

    regrets_v4 = []
    regrets_v2 = []
    top1_v4 = []
    top1_v2 = []
    for rows, predicted in zip(groups, predictions_by_group):
        targets = data["targets"][rows]
        best = float(targets.max())
        chosen_v4 = int(np.argmax(predicted[:len(rows)]))
        chosen_v2_rows = np.flatnonzero(data["chosen"][rows])
        if len(chosen_v2_rows) != 1:
            raise RuntimeError(
                f"Décision {data['decision_ids'][rows[0]]}: "
                "choix V2 manquant ou multiple"
            )
        chosen_v2 = int(chosen_v2_rows[0])
        regrets_v4.append(best - float(targets[chosen_v4]))
        regrets_v2.append(best - float(targets[chosen_v2]))
        top1_v4.append(targets[chosen_v4] >= best - 1e-4)
        top1_v2.append(targets[chosen_v2] >= best - 1e-4)
    return (
        float(np.mean(losses)) if losses else math.nan,
        np.asarray(regrets_v4, dtype=np.float64),
        np.asarray(regrets_v2, dtype=np.float64),
        np.asarray(top1_v4, dtype=np.float64),
        np.asarray(top1_v2, dtype=np.float64),
    )


def _train_epoch(
    model, optimizer, data, canonical_features, groups, mask, device, rng,
):
    model.train()
    order = rng.permutation(len(groups))
    total_loss = 0.0
    total_candidates = 0
    for start in range(0, len(order), _BATCH_DECISIONS):
        current = [
            groups[index]
            for index in order[start:start + _BATCH_DECISIONS]
        ]
        x, y, scores, valid = _padded_batch(
            data, canonical_features, current, mask
        )
        x_tensor = torch.from_numpy(x).to(device)
        y_tensor = torch.from_numpy(y).to(device)
        score_tensor = torch.from_numpy(scores).to(device)
        valid_tensor = torch.from_numpy(valid).to(device)
        loss = _centered_loss(
            model(x_tensor, score_tensor), y_tensor, valid_tensor
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        n = int(valid_tensor.sum().item())
        total_loss += float(loss.item()) * n
        total_candidates += n
    return total_loss / max(total_candidates, 1)


def _audit_line(trick, v4_regret, v2_regret, v4_top1, v2_top1):
    differences = v4_regret - v2_regret
    margin = (
        1.96 * differences.std(ddof=1) / math.sqrt(len(differences))
        if len(differences) > 1 else 0.0
    )
    print(
        f"  Pli {trick} ({len(differences)} décisions): "
        f"Top-1 V4_canonique {100*v4_top1.mean():.2f}% ; "
        f"V2 {100*v2_top1.mean():.2f}% ; "
        f"regret V4_canonique {v4_regret.mean():.5f} ; "
        f"V2 {v2_regret.mean():.5f} ; "
        f"V4−V2 IC95% "
        f"[{differences.mean()-margin:+.5f}, "
        f"{differences.mean()+margin:+.5f}]",
        flush=True,
    )


def _checkpoint_entry(model, mask, epoch, best_regret, scale_init):
    return {
        "model_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },
        "mask": torch.from_numpy(mask.copy()),
        "active_dim": int(mask.sum()),
        "epoch": int(epoch),
        "best_val_regret": float(best_regret),
        "scale_init": float(scale_init),
    }


def _train_one_ply(
    trick, data, canonical_features, train_rows, train_groups,
    validation_groups, device, output_path, existing_entries,
):
    mask = _active_mask(canonical_features, train_rows)
    active_dim = int(mask.sum())
    if active_dim == 0:
        raise RuntimeError(f"Aucune dimension active au pli {trick}")
    scale_init = _initial_scale(data, train_groups)
    model_class = ModeleV4Pli1 if trick == 1 else ModeleV4Pli2
    model = model_class(active_dim, scale_init=scale_init).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1.5e-4, weight_decay=5e-3
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=25
    )
    best_regret = math.inf
    best_epoch = 0
    best_entry = None
    print(
        f"\nPli {trick}: {active_dim}/{_CANONICAL_DIM} dimensions actives, "
        f"{len(train_groups)} décisions train, "
        f"{len(validation_groups)} validation, scale_v2 initial="
        f"{scale_init:.7g}.",
        flush=True,
    )
    for epoch in range(1, 26):
        train_loss = _train_epoch(
            model, optimizer, data, canonical_features, train_groups,
            mask, device, np.random.default_rng(_SEED + trick * 100 + epoch),
        )
        val_loss, val_regret, _, _, _ = _predict_groups(
            model, data, canonical_features, validation_groups, mask,
            _BATCH_DECISIONS, device,
        )
        mean_val_regret = float(val_regret.mean())
        scheduler.step()
        if mean_val_regret < best_regret:
            best_regret = mean_val_regret
            best_epoch = epoch
            best_entry = _checkpoint_entry(
                model, mask, epoch, best_regret, scale_init
            )
            entries = dict(existing_entries)
            entries[f"pli{trick}"] = best_entry
            torch.save(
                {
                    "format_version": 1,
                    "canonical_dim": _CANONICAL_DIM,
                    "canonicalizer": "trump-first, sorted non-trump suit signatures",
                    "dropped_raw_columns": (290, 450),
                    "mask_actif_pli1": (
                        entries["pli1"]["mask"] if "pli1" in entries else None
                    ),
                    "mask_actif_pli2": (
                        entries["pli2"]["mask"] if "pli2" in entries else None
                    ),
                    **entries,
                },
                output_path,
            )
        print(
            f"  Epoch {epoch:02d}/25 — train_loss {train_loss:.5f}, "
            f"val_loss {val_loss:.5f}, val_regret {mean_val_regret:.5f}, "
            f"scale_v2 {model.scale_v2.item():.7g}, "
            f"lr {scheduler.get_last_lr()[0]:.2e}",
            flush=True,
        )

    if best_entry is None:
        raise RuntimeError(f"Aucun checkpoint sauvegardé au pli {trick}")
    checkpoint = torch.load(output_path, map_location="cpu")
    best_entry = checkpoint[f"pli{trick}"]
    model.load_state_dict(best_entry["model_state_dict"])
    model.to(device)
    _, regrets_v4, regrets_v2, top1_v4, top1_v2 = _predict_groups(
        model, data, canonical_features, validation_groups, mask,
        _BATCH_DECISIONS, device,
    )
    print(
        f"Meilleur pli {trick}: epoch {best_epoch}, "
        f"regret V4 {best_regret:.5f}, checkpoint {output_path}.",
        flush=True,
    )
    _audit_line(trick, regrets_v4, regrets_v2, top1_v4, top1_v2)
    return best_entry, (
        regrets_v4, regrets_v2, top1_v4, top1_v2
    )


def _load_model_entry(path, trick):
    checkpoint = torch.load(path, map_location="cpu")
    key = f"pli{trick}"
    if key not in checkpoint:
        raise ValueError(f"Checkpoint incomplet: {key} absent de {path}")
    entry = checkpoint[key]
    mask = entry["mask"].numpy().astype(bool, copy=False)
    model_class = ModeleV4Pli1 if trick == 1 else ModeleV4Pli2
    model = model_class(
        entry["active_dim"], scale_init=entry["scale_init"]
    ).cpu()
    model.load_state_dict(entry["model_state_dict"])
    model.eval()
    return model, mask


@lru_cache(maxsize=8)
def _cached_model(path, trick):
    return _load_model_entry(path, trick)


class JoueurV4Canonique(JoueurIA):
    nom = "Joueur V4 Canonique"

    def __init__(
        self, fichier_v4=str(_MODEL_PATH),
        fichier_v2=FICHIER_V2_DEFAUT,
    ):
        super().__init__()
        self.fichier_v4 = str(fichier_v4)
        self.fichier_v2 = fichier_v2
        self.ia_v2 = JoueurIA_V2(fichier=fichier_v2)
        self.historique = []
        self.encheres = []
        self.belote_declaree = None

    def _choose_v4(self, main, jouables, pli, contrat, joueur, regles):
        trick = 1 if len(self.historique) < 4 else 2
        situation = encoder_situation_v4(
            main, pli, self.historique, contrat, joueur, regles,
            self.encheres, self.belote_declaree,
        )
        defense_purgee = bool(situation[282])
        cards = np.stack(
            [
                encoder_carte_v2(
                    card, contrat["atout"], main, self.historique, pli,
                    defense_purgee,
                )
                for card in jouables
            ]
        )
        full_features = np.concatenate(
            (
                np.repeat(situation[None, :], len(jouables), axis=0),
                cards,
            ),
            axis=1,
        )
        canonical = _canonicalize_encoded(full_features)
        v2_input = torch.from_numpy(full_features[:, _V2_COLUMNS])
        with torch.no_grad():
            v2_scores = (
                charger_v2(self.fichier_v2)(v2_input).squeeze(1).numpy()
            )
            model, mask = _cached_model(self.fichier_v4, trick)
            predictions = model(
                torch.from_numpy(canonical[:, mask]),
                torch.from_numpy(v2_scores),
            ).numpy()
        selected = jouables[int(predictions.argmax())]
        equivalent = [
            card for card in jouables
            if cartes_sont_equivalentes_rapide(
                card, selected, main, pli, contrat["atout"],
                self.historique,
            )
        ]
        if len(equivalent) > 1:
            trump_order = (
                ["V", "9", "A", "10", "R", "D", "8", "7"]
                if selected[1] == contrat["atout"]
                else ["A", "10", "R", "D", "V", "9", "8", "7"]
            )
            equivalent.sort(key=lambda card: trump_order.index(card[0]))
            selected = equivalent[0]
        return selected

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if not jouables:
            raise ValueError("Le joueur a reçu une liste de coups vide")
        if len(jouables) == 1:
            return jouables[0]
        if len(self.historique) < 8:
            return self._choose_v4(
                main, jouables, pli, contrat, joueur, regles
            )
        self.ia_v2.historique = list(self.historique)
        self.ia_v2.encheres = list(self.encheres)
        self.ia_v2.belote_declaree = self.belote_declaree
        return self.ia_v2.jouer_carte(
            main, jouables, pli, contrat, joueur, regles
        )


class BotV4CanoniqueHybrideCPP(BotHybrideCPP):
    nom = "Bot V4 Canonique + Hybride CPP"

    def __init__(self, fichier_v4=str(_MODEL_PATH)):
        super().__init__(pli_seuil_cpp=3, nb_simulations=40, facteur_pool=5)
        self.joueur_v4_canonique = JoueurV4Canonique(
            fichier_v4=fichier_v4, fichier_v2=FICHIER_V2_DEFAUT
        )

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(self.historique) < 8:
            self.joueur_v4_canonique.historique = list(self.historique)
            self.joueur_v4_canonique.encheres = list(self.encheres)
            self.joueur_v4_canonique.belote_declaree = self.belote_declaree
            return self.joueur_v4_canonique.jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )
        return super().jouer_carte(
            main, jouables, pli, contrat, joueur, regles
        )


def entrainer(
    dataset_path=_DATASET_PATH, output_path=_MODEL_PATH, seed=_SEED,
):
    started = time.perf_counter()
    with np.load(dataset_path, allow_pickle=False) as archive:
        _validate_dataset_archive(archive)
        data = {name: archive[name] for name in archive.files}
    print(
        f"Cache chargé: {len(data['targets']):,} cartes candidates, "
        f"{len(np.unique(data['deal_ids'])):,} donnes, "
        f"{time.perf_counter()-started:.2f} s.",
        flush=True,
    )
    if data["features"].shape != (len(data["targets"]), 496):
        raise ValueError(f"Dimensions de features invalides: {data['features'].shape}")
    v2_model = charger_v2(FICHIER_V2_DEFAUT)
    _verify_cached_v2_scores(data, v2_model)

    deals = np.unique(data["deal_ids"])
    val_count = max(1, int(round(len(deals) * 0.05)))
    validation_deals = np.random.default_rng(seed).choice(
        deals, size=val_count, replace=False
    )
    is_validation = np.isin(data["deal_ids"], validation_deals)
    canonical_features = _canonicalize_encoded(data["features"])
    data["v2_scores"] = _compute_canonical_v2_scores(
        canonical_features, v2_model
    )
    print(
        "Canonicalisation vectorisée: atout en groupe 0 et trois groupes "
        "hors-atout triés par signature observable. Les scores V2 de "
        "référence sont recalculés sur ces mêmes caractéristiques "
        "canonisées; l'ancien score du cache a été vérifié séparément.",
        flush=True,
    )

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"Split par donne: {len(deals)-val_count} train / {val_count} val; "
        f"entraînement sur {device}.",
        flush=True,
    )
    results = {}
    entries = {}
    for trick in (1, 2):
        rows = np.flatnonzero(data["plies"] == trick)
        train_rows = rows[~is_validation[rows]]
        validation_rows = rows[is_validation[rows]]
        train_groups = _decision_groups(data, train_rows)
        validation_groups = _decision_groups(data, validation_rows)
        expected = len(deals) - val_count
        if len(train_groups) != expected or len(validation_groups) != val_count:
            raise RuntimeError(
                f"Split pli {trick} incohérent: "
                f"{len(train_groups)} train / {len(validation_groups)} val"
            )
        entries[f"pli{trick}"], results[trick] = _train_one_ply(
            trick, data, canonical_features, train_rows, train_groups,
            validation_groups, device, output_path, entries,
        )
    return results


def main():
    random.seed(_SEED)
    np.random.seed(_SEED)
    torch.manual_seed(_SEED)
    torch.set_num_threads(1)
    _check_rotation_invariance()

    with np.load(_DATASET_PATH, allow_pickle=False) as archive:
        _validate_dataset_archive(archive)
        keys = set(archive.files)
        if "atout_idx" not in keys:
            print(
                "Vérification cache: aucun atout brut; rotation exacte des "
                "blocs V4 [290:450] impossible depuis ce fichier.",
                flush=True,
            )
    result = entrainer()

    print(
        "\nDuel 1 : JoueurV4Canonique contre JoueurIA_V2, "
        "3 000 donnes miroir, seed_base=1000.",
        flush=True,
    )
    duel_one = bench_miroir(
        lambda: JoueurV4Canonique(),
        lambda: JoueurIA_V2(fichier=FICHIER_V2_DEFAUT),
        nb_donnes=3000,
        seed_base=1000,
    )
    if duel_one["mean"] <= 0.0:
        print("Duel 1 non positif; Duel 2 ignoré.", flush=True)
        return result

    print(
        "\nDuel 2 : BotV4CanoniqueHybrideCPP contre BotMCIAv6, "
        "300 donnes miroir, seed_base=1000.",
        flush=True,
    )
    bench_miroir(
        lambda: BotV4CanoniqueHybrideCPP(),
        lambda: BotMCIAv6(),
        nb_donnes=300,
        seed_base=1000,
    )
    return result


if __name__ == "__main__":
    from bot_mc_ia_v6 import BotMCIAv6

    main()
