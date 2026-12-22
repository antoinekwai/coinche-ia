"""Counterfactual exact-solver data generation and training for early-trick V4."""

import argparse
import math
import multiprocessing as mp
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ia_encodage_v2 import encoder_carte_v2
from ia_modele_v2 import JoueurIA_V2
from ia_v4_plis1_2 import (
    FICHIER_V4_DEFAUT,
    ModeleV4,
    encoder_situation_v4,
)
from moteur import (
    COULEURS,
    RANGS,
    cartes_jouables,
    equipe_belote,
    gagnant_pli,
)
from montecarlo import bilan_passe
from partie import phase_annonces
from regles import REGLES_STANDARD
from solveur_cpp import SolveurExactCPP


_WORKER_BOTS = None
_WORKER_SOLVERS = None
_CARD_COUNT = 496
_MODEL_PATH = Path(__file__).with_name(FICHIER_V4_DEFAUT)
_DATASET_PATH = Path(__file__).with_name("dataset_v4_plis1_2.npz")
_DATASET_VERSION = 1
_MAX_CANDIDATES = 8


def _random_deal(rng):
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    rng.shuffle(deck)
    return [deck[index * 8:(index + 1) * 8] for index in range(4)]


def _worker_state():
    global _WORKER_BOTS, _WORKER_SOLVERS
    torch.set_num_threads(1)
    if _WORKER_BOTS is None:
        _WORKER_BOTS = [
            JoueurIA_V2(fichier="ia_carte_v2_champion.pt")
            for _ in range(4)
        ]
        _WORKER_SOLVERS = {}
    return _WORKER_BOTS, _WORKER_SOLVERS


def _jouer_jusqua_deux_plis(mains, donneur, contract, auctions, bots, regles):
    hands = [list(hand) for hand in mains]
    history = []
    leader = (donneur + 1) % 4
    decision_states = {1: [], 2: []}

    for trick_number in (1, 2):
        trick = []
        for offset in range(4):
            player = (leader + offset) % 4
            legal = cartes_jouables(
                hands[player], trick, contract["atout"], player, regles
            )
            for bot in bots:
                bot.historique = history
                bot.encheres = auctions
                bot.belote_declaree = None
            card = bots[player].jouer_carte(
                hands[player], legal, trick, contract, player, regles
            )
            if card not in legal:
                raise RuntimeError(f"JoueurIA_V2 a joué illégalement {card}")

            if len(legal) >= 2:
                decision_states[trick_number].append(
                    {
                        "mains": [list(hand) for hand in hands],
                        "pli": list(trick),
                        "historique": list(history),
                        "joueur": player,
                        "jouables": list(legal),
                        "choix_v2": card,
                    }
                )

            hands[player].remove(card)
            trick.append((player, card))
            history.append((player, card))

        leader = gagnant_pli(trick, contract["atout"])[0]

    if not decision_states[1] or not decision_states[2]:
        raise RuntimeError("Aucune décision non forcée au Pli 1 ou au Pli 2")
    return decision_states


def _finir_jusqua_debut_pli3(
    state, carte_candidate, contract, auctions, bots, regles,
):
    hands = [list(hand) for hand in state["mains"]]
    trick = list(state["pli"])
    history = list(state["historique"])
    player = state["joueur"]
    if carte_candidate not in state["jouables"]:
        raise ValueError(f"Carte contrefactuelle illégale: {carte_candidate}")

    hands[player].remove(carte_candidate)
    trick.append((player, carte_candidate))
    history.append((player, carte_candidate))
    next_player = (player + 1) % 4
    leader_pli3 = None

    def finish_trick(current_trick, current_history, next_to_play):
        winner = gagnant_pli(current_trick, contract["atout"])[0]
        if len(current_history) == 8:
            return current_trick, winner, winner
        return [], winner, winner

    if len(trick) == 4:
        trick, winner, next_player = finish_trick(
            trick, history, next_player
        )
        if len(history) == 8:
            leader_pli3 = winner

    while len(history) < 8:
        player = next_player
        legal = cartes_jouables(
            hands[player], trick, contract["atout"], player, regles
        )
        for bot in bots:
            bot.historique = history
            bot.encheres = auctions
            bot.belote_declaree = None
        card = bots[player].jouer_carte(
            hands[player], legal, trick, contract, player, regles
        )
        if card not in legal:
            raise RuntimeError(
                f"JoueurIA_V2 a joué illégalement {card} en contrefactuel"
            )
        hands[player].remove(card)
        trick.append((player, card))
        history.append((player, card))
        next_player = (player + 1) % 4

        if len(trick) == 4:
            trick, winner, next_player = finish_trick(
                trick, history, next_player
            )
            if len(history) == 8:
                leader_pli3 = winner

    if len(history) != 8 or leader_pli3 is None:
        raise RuntimeError("La simulation contrefactuelle n'a pas terminé le Pli 2")
    return hands, history, leader_pli3


def _counterfactual_targets(
    state, mains_depart, contract, camp_att, bots, solver_cache, regles,
):
    leader_result = []
    atout = contract["atout"]
    belote_att = equipe_belote(mains_depart, atout) == camp_att

    for candidate in state["jouables"]:
        hands, history, leader = _finir_jusqua_debut_pli3(
            state, candidate, contract, state["encheres"], bots, regles
        )
        points_passes, plis_passes = bilan_passe(history, atout)
        if atout not in solver_cache:
            solver_cache[atout] = SolveurExactCPP(atout, regles)
        solver = solver_cache[atout]
        result_02 = solver.minimax_contrat(
            hands, [], leader, -999, 999,
            contract["valeur"], camp_att, points_passes[camp_att],
            belote_att, plis_passes[camp_att],
            bool(contract.get("capot", False)),
            regles.get("points_belote", 20),
        )
        team = state["joueur"] % 2
        value_team = result_02 if team == 0 else -result_02
        won = 1.0 if value_team > 0 else -1.0
        delta_final = (
            points_passes[team] - points_passes[1 - team]
            + value_team - (1000 if value_team > 0 else -1000)
        )
        target = won + 0.15 * max(
            -1.0, min(1.0, delta_final / 162.0)
        )
        leader_result.append((leader, target))

    return leader_result


def _features_for_decision(state, contract, auctions, regles):
    player = state["joueur"]
    hand = state["mains"][player]
    history = state["historique"]
    trick = state["pli"]
    situation = encoder_situation_v4(
        hand, trick, history, contract, player, regles, auctions,
        belote_declaree=None,
    )
    defense_purgee = bool(situation[282])
    cards = np.stack(
        [
            encoder_carte_v2(
                card, contract["atout"], hand, history, trick,
                defense_purgee,
            )
            for card in state["jouables"]
        ]
    )
    inputs = np.concatenate(
        (
            np.repeat(situation[None, :], len(state["jouables"]), axis=0),
            cards,
        ),
        axis=1,
    )
    if inputs.shape != (len(state["jouables"]), _CARD_COUNT):
        raise RuntimeError(f"Batch de caractéristiques incorrect: {inputs.shape}")
    return inputs


def _generer_lot_donnes(task):
    """Generate one chunk of active deals and write its compact training shard."""
    chunk_id, deal_start, active_goal, seed, output_dir, prefix = task
    bots, solver_cache = _worker_state()
    regles = dict(REGLES_STANDARD)
    feature_batches = []
    target_batches = []
    deal_batches = []
    decision_batches = []
    ply_batches = []
    chosen_batches = []
    accepted = 0
    attempts = 0
    decisions_total = 0
    started = time.perf_counter()
    maximum_attempts = max(100, active_goal * 20)

    while accepted < active_goal:
        if attempts >= maximum_attempts:
            raise RuntimeError(
                f"Lot {chunk_id}: {accepted}/{active_goal} donnes actives "
                f"après {attempts} tentatives"
            )
        attempt_seed = seed + attempts
        rng = random.Random(attempt_seed)
        mains_depart = _random_deal(rng)
        donne_id = deal_start + accepted
        donneur = donne_id % 4
        random.seed(attempt_seed + 1_000_000)
        attempts += 1

        for bot in bots:
            bot.historique = []
            bot.encheres = []
            bot.belote_declaree = None
        contract = phase_annonces(
            [list(hand) for hand in mains_depart],
            donneur, bots, regles, afficher=False,
        )
        if contract is None:
            continue

        auctions = list(bots[(donneur + 1) % 4].encheres)
        for bot in bots:
            bot.historique = []
            bot.encheres = auctions
            bot.belote_declaree = None
        states_by_trick = _jouer_jusqua_deux_plis(
            mains_depart, donneur, contract, auctions, bots, regles
        )
        belote_team = equipe_belote(mains_depart, contract["atout"])
        camp_att = contract["joueur"] % 2

        for trick_number in (1, 2):
            state = random.choice(states_by_trick[trick_number])
            state["encheres"] = auctions
            targets = _counterfactual_targets(
                state, mains_depart, contract, camp_att, bots,
                solver_cache, regles,
            )
            inputs = _features_for_decision(
                state, contract, auctions, regles
            )
            target_values = np.asarray(
                [target for _, target in targets], dtype=np.float32
            )
            chosen_index = state["jouables"].index(state["choix_v2"])
            chosen = np.zeros(len(state["jouables"]), dtype=np.bool_)
            chosen[chosen_index] = True
            row_count = len(state["jouables"])
            feature_batches.append(inputs)
            target_batches.append(target_values)
            deal_batches.append(
                np.full(row_count, donne_id, dtype=np.int32)
            )
            decision_batches.append(
                np.full(
                    row_count, donne_id * 2 + trick_number - 1,
                    dtype=np.int64,
                )
            )
            ply_batches.append(
                np.full(row_count, trick_number, dtype=np.uint8)
            )
            chosen_batches.append(chosen)
            decisions_total += 1

        accepted += 1

    if feature_batches:
        features = np.concatenate(feature_batches, axis=0)
        targets = np.concatenate(target_batches, axis=0)
        deal_ids = np.concatenate(deal_batches)
        decision_ids = np.concatenate(decision_batches)
        ply_ids = np.concatenate(ply_batches)
        chosen = np.concatenate(chosen_batches)
    else:
        features = np.empty((0, _CARD_COUNT), dtype=np.float32)
        targets = np.empty(0, dtype=np.float32)
        deal_ids = np.empty(0, dtype=np.int32)
        decision_ids = np.empty(0, dtype=np.int64)
        ply_ids = np.empty(0, dtype=np.uint8)
        chosen = np.empty(0, dtype=np.bool_)

    output_path = Path(output_dir) / f"{prefix}_{chunk_id:05d}.npz"
    np.savez(
        output_path,
        features=features,
        targets=targets,
        deal_ids=deal_ids,
        decision_ids=decision_ids,
        ply_ids=ply_ids,
        chosen=chosen,
    )
    elapsed = time.perf_counter() - started
    return (
        chunk_id, str(output_path), accepted, attempts,
        decisions_total, len(targets), elapsed,
    )


def _make_tasks(
    total_active, chunk_size, seed, deal_offset, output_dir, prefix,
):
    tasks = []
    deal_cursor = 0
    chunk_id = 0
    while deal_cursor < total_active:
        count = min(chunk_size, total_active - deal_cursor)
        tasks.append(
            (
                chunk_id,
                deal_offset + deal_cursor,
                count,
                seed + chunk_id * 1_000_003,
                str(output_dir),
                prefix,
            )
        )
        deal_cursor += count
        chunk_id += 1
    return tasks


def _generer_donnees_parallel(
    pool, nb_donnes, chunk_size, seed, deal_offset, output_dir, prefix,
    progress=True,
):
    tasks = _make_tasks(
        nb_donnes, chunk_size, seed, deal_offset, output_dir, prefix
    )
    paths = []
    completed = 0
    candidate_total = 0
    decision_total = 0
    row_total = 0
    started = time.perf_counter()

    for result in pool.imap_unordered(
        _generer_lot_donnes, tasks, chunksize=1
    ):
        _, path, accepted, attempts, decisions, rows, _ = result
        paths.append(path)
        completed += accepted
        candidate_total += attempts
        decision_total += decisions
        row_total += rows
        if progress and (
            completed % 1000 == 0 or completed == nb_donnes
            or accepted < chunk_size
        ):
            elapsed = time.perf_counter() - started
            rate = completed / elapsed if elapsed else 0.0
            print(
                f"{prefix}: {completed}/{nb_donnes} donnes actives "
                f"({rate:.2f} donnes/s, {elapsed:.1f} s)",
                flush=True,
            )

    elapsed = time.perf_counter() - started
    return {
        "paths": paths,
        "active_deals": completed,
        "candidates": candidate_total,
        "decisions": decision_total,
        "rows": row_total,
        "elapsed_seconds": elapsed,
        "deals_per_second": completed / elapsed if elapsed else 0.0,
    }


def _charger_shards(paths):
    parts = {
        "features": [],
        "targets": [],
        "deal_ids": [],
        "decision_ids": [],
        "ply_ids": [],
        "chosen": [],
    }
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            for name in parts:
                parts[name].append(shard[name])
    return {
        name: np.concatenate(arrays, axis=0)
        for name, arrays in parts.items()
    }


def _save_dataset_cache(path, data, nb_donnes, seed):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("wb") as stream:
        np.savez(
            stream,
            **data,
            dataset_version=np.asarray(_DATASET_VERSION, dtype=np.int16),
            nb_donnes=np.asarray(nb_donnes, dtype=np.int32),
            seed=np.asarray(seed, dtype=np.int64),
        )
    temporary_path.replace(path)


def _load_dataset_cache(path, expected_donnes, expected_seed):
    data_names = (
        "features",
        "targets",
        "deal_ids",
        "decision_ids",
        "ply_ids",
        "chosen",
    )
    with np.load(path, allow_pickle=False) as archive:
        version = int(archive["dataset_version"])
        cached_donnes = int(archive["nb_donnes"])
        cached_seed = int(archive["seed"])
        if version != _DATASET_VERSION:
            raise ValueError(
                f"Version de cache inconnue ({version}): {path}"
            )
        if (cached_donnes, cached_seed) != (
            expected_donnes,
            expected_seed,
        ):
            raise ValueError(
                f"Le cache {path} correspond à {cached_donnes} donnes "
                f"(seed {cached_seed}), pas à {expected_donnes} "
                f"(seed {expected_seed}). Choisissez un autre "
                "--dataset-cache ou régénérez le cache."
            )
        missing = [name for name in data_names if name not in archive]
        if missing:
            raise ValueError(
                f"Cache incomplet {path}; tableaux absents: {missing}"
            )
        data = {name: archive[name] for name in data_names}

    row_count = len(data["targets"])
    if data["features"].shape != (row_count, _CARD_COUNT):
        raise ValueError(
            f"Dimensions de features invalides dans {path}: "
            f"{data['features'].shape}"
        )
    if any(len(data[name]) != row_count for name in data_names[1:]):
        raise ValueError(f"Tailles incohérentes dans le cache {path}")
    if not np.all(np.isfinite(data["features"])) or not np.all(
        np.isfinite(data["targets"])
    ):
        raise ValueError(f"Le cache contient des valeurs non finies: {path}")
    return data


def _decision_groups(data, row_mask):
    rows = np.flatnonzero(row_mask)
    if not len(rows):
        return []
    order = np.argsort(data["decision_ids"][rows], kind="stable")
    sorted_rows = rows[order]
    sorted_ids = data["decision_ids"][sorted_rows]
    boundaries = np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1
    groups = np.split(sorted_rows, boundaries)
    for group in groups:
        count = len(group)
        if not 2 <= count <= _MAX_CANDIDATES:
            raise ValueError(
                f"Décision {data['decision_ids'][group[0]]} contient "
                f"{count} candidats (attendu: 2 à {_MAX_CANDIDATES})"
            )
        if np.unique(data["deal_ids"][group]).size != 1:
            raise ValueError("Une décision chevauche plusieurs donnes")
    return groups


def _padded_decision_batch(data, groups):
    batch_size = len(groups)
    features = np.zeros(
        (batch_size, _MAX_CANDIDATES, _CARD_COUNT), dtype=np.float32
    )
    targets = np.zeros((batch_size, _MAX_CANDIDATES), dtype=np.float32)
    mask = np.zeros((batch_size, _MAX_CANDIDATES), dtype=np.float32)
    for index, rows in enumerate(groups):
        count = len(rows)
        features[index, :count] = data["features"][rows]
        targets[index, :count] = data["targets"][rows]
        mask[index, :count] = 1.0
    return features, targets, mask


def _centered_loss(predictions, targets, mask, criterion):
    counts = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    pred_advantage = (
        predictions
        - (predictions * mask).sum(dim=1, keepdim=True) / counts
    ) * mask
    target_advantage = (
        targets - (targets * mask).sum(dim=1, keepdim=True) / counts
    ) * mask
    element_loss = criterion(pred_advantage, target_advantage)
    return (element_loss * mask).sum() / mask.sum().clamp_min(1.0)


def _train_decision_epoch(
    model, optimizer, data, groups, batch_decisions, device, criterion, rng,
):
    model.train()
    order = rng.permutation(len(groups))
    loss_total = 0.0
    candidate_count = 0
    for start in range(0, len(order), batch_decisions):
        batch_groups = [
            groups[index]
            for index in order[start:start + batch_decisions]
        ]
        features, targets, mask = _padded_decision_batch(data, batch_groups)
        features = torch.from_numpy(features).to(device)
        targets = torch.from_numpy(targets).to(device)
        mask = torch.from_numpy(mask).to(device)

        optimizer_loss = _centered_loss(
            model(features).squeeze(-1), targets, mask, criterion
        )
        optimizer.zero_grad(set_to_none=True)
        optimizer_loss.backward()
        optimizer.step()

        count = int(mask.sum().item())
        loss_total += float(optimizer_loss.item()) * count
        candidate_count += count
    return loss_total / max(candidate_count, 1)


def _evaluate_centered(model, data, groups, batch_decisions, device, criterion):
    model.eval()
    loss_total = 0.0
    candidate_count = 0
    regret_total = 0.0
    decision_count = 0
    with torch.no_grad():
        for start in range(0, len(groups), batch_decisions):
            batch_groups = groups[start:start + batch_decisions]
            features, targets, mask = _padded_decision_batch(data, batch_groups)
            features = torch.from_numpy(features).to(device)
            targets_tensor = torch.from_numpy(targets).to(device)
            mask_tensor = torch.from_numpy(mask).to(device)
            predictions = model(features).squeeze(-1)
            loss = _centered_loss(
                predictions, targets_tensor, mask_tensor, criterion
            )
            count = int(mask_tensor.sum().item())
            loss_total += float(loss.item()) * count
            candidate_count += count

            prediction_values = predictions.cpu().numpy()
            for index, rows in enumerate(batch_groups):
                count = len(rows)
                values = data["targets"][rows]
                chosen = int(prediction_values[index, :count].argmax())
                regret_total += float(values.max() - values[chosen])
                decision_count += 1
    return (
        loss_total / max(candidate_count, 1),
        regret_total / max(decision_count, 1),
    )


def _audit_decisions(model, data, validation_rows, batch_size, device):
    validation_indices = np.flatnonzero(validation_rows)
    validation_features = data["features"][validation_indices]
    predictions = np.empty(len(validation_indices), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(validation_indices), batch_size):
            end = min(start + batch_size, len(validation_indices))
            tensor = torch.from_numpy(validation_features[start:end]).to(device)
            predictions[start:end] = (
                model(tensor).squeeze(1).detach().cpu().numpy()
            )

    decision_ids = data["decision_ids"][validation_indices]
    ply_ids = data["ply_ids"][validation_indices]
    target_values = data["targets"][validation_indices]
    chosen_v2 = data["chosen"][validation_indices]
    unique_decisions, groups = np.unique(
        decision_ids, return_inverse=True
    )
    decision_targets = [[] for _ in unique_decisions]
    decision_predictions = [[] for _ in unique_decisions]
    v2_rows = np.full(len(unique_decisions), -1, dtype=np.int64)
    decision_ply = np.zeros(len(unique_decisions), dtype=np.uint8)

    for row, group in enumerate(groups):
        decision_targets[group].append(float(target_values[row]))
        decision_predictions[group].append(float(predictions[row]))
        decision_ply[group] = ply_ids[row]
        if chosen_v2[row]:
            if v2_rows[group] != -1:
                raise RuntimeError(
                    f"Plusieurs coups V2 marqués pour la décision "
                    f"{unique_decisions[group]}"
                )
            v2_rows[group] = len(decision_targets[group]) - 1

    regrets = {1: {"V4": [], "V2": []}, 2: {"V4": [], "V2": []}}
    top1 = {1: {"V4": [], "V2": []}, 2: {"V4": [], "V2": []}}
    for group, decision in enumerate(unique_decisions):
        values = np.asarray(decision_targets[group], dtype=np.float32)
        scores = np.asarray(decision_predictions[group], dtype=np.float32)
        if v2_rows[group] < 0:
            raise RuntimeError(f"Le coup choisi V2 manque pour {decision}")
        v4_index = int(scores.argmax())
        v2_index = int(v2_rows[group])
        best = float(values.max())
        trick_number = int(decision_ply[group])
        for label, index in (("V4", v4_index), ("V2", v2_index)):
            chosen_target = float(values[index])
            top1[trick_number][label].append(
                chosen_target >= best - 1e-4
            )
            regrets[trick_number][label].append(best - chosen_target)

    print("\nAudit contrefactuel sur les décisions de validation:")
    audit = {}
    for trick_number in (1, 2):
        count = len(regrets[trick_number]["V4"])
        regret_diff = np.asarray(
            regrets[trick_number]["V4"], dtype=np.float64
        ) - np.asarray(regrets[trick_number]["V2"], dtype=np.float64)
        if count > 1:
            margin = 1.96 * regret_diff.std(ddof=1) / math.sqrt(count)
        else:
            margin = 0.0
        diff_mean = float(regret_diff.mean()) if count else math.inf
        diff_ci = (diff_mean - margin, diff_mean + margin)
        audit[trick_number] = {
            "top1_v4": float(np.mean(top1[trick_number]["V4"])),
            "top1_v2": float(np.mean(top1[trick_number]["V2"])),
            "regret_v4": float(np.mean(regrets[trick_number]["V4"])),
            "regret_v2": float(np.mean(regrets[trick_number]["V2"])),
            "regret_diff_ci95": diff_ci,
        }
        print(
            f"  Pli {trick_number} ({count} décisions): "
            f"Top-1 V4 {100*np.mean(top1[trick_number]['V4']):.2f}% ; "
            f"V2 {100*np.mean(top1[trick_number]['V2']):.2f}% ; "
            f"regret moyen V4 {np.mean(regrets[trick_number]['V4']):.5f} ; "
            f"V2 {np.mean(regrets[trick_number]['V2']):.5f} ; "
            f"V4−V2 IC95% [{diff_ci[0]:.5f}, {diff_ci[1]:.5f}]"
        )
    audit["beats_v2_nettement"] = all(
        audit[trick]["regret_diff_ci95"][1] < 0.0
        for trick in (1, 2)
    )
    print(
        "  Critère benchmark (IC95% du regret V4−V2 sous zéro aux deux plis): "
        f"{'OUI' if audit['beats_v2_nettement'] else 'NON'}"
    )
    return audit


def entrainer(
    nb_donnes=50_000, epochs=20, seed=20261203,
    batch_decisions=256,
    crash_test_donnes=200, workers=None, chunk_size=250,
    output_model=_MODEL_PATH, dataset_cache=_DATASET_PATH,
):
    if nb_donnes < 1 or epochs < 1 or batch_decisions < 1:
        raise ValueError(
            "nb_donnes, epochs et batch_decisions doivent être positifs"
        )
    worker_count = min(8, os.cpu_count() or 4) if workers is None else workers
    if worker_count < 1:
        raise ValueError("workers doit être positif")

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    output_model = Path(output_model)
    dataset_cache = Path(dataset_cache)
    if dataset_cache.exists():
        cache_started = time.perf_counter()
        data = _load_dataset_cache(dataset_cache, nb_donnes, seed)
        cache_elapsed = time.perf_counter() - cache_started
        unique_deals = np.unique(data["deal_ids"])
        generated = {
            "active_deals": len(unique_deals),
            "rows": len(data["targets"]),
            "decisions": len(np.unique(data["decision_ids"])),
            "elapsed_seconds": 0.0,
            "deals_per_second": 0.0,
            "from_cache": True,
        }
        print(
            f"Dataset rechargé depuis {dataset_cache} en "
            f"{cache_elapsed:.2f} s: {generated['active_deals']} donnes, "
            f"{generated['decisions']} décisions, {generated['rows']} paires.",
            flush=True,
        )
    else:
        print("Pré-compilation C++ dans le processus principal…", flush=True)
        _precompiled_solver = SolveurExactCPP("♠", REGLES_STANDARD)
        temp_root = tempfile.TemporaryDirectory(prefix="coinche_v4_data_")
        try:
            context = mp.get_context("spawn")
            with context.Pool(processes=worker_count) as pool:
                smoke = _generer_donnees_parallel(
                    pool, crash_test_donnes, max(1, min(25, chunk_size)),
                    seed + 10_000_000, 1_000_000, temp_root.name,
                    "crash_test", progress=True,
                )
                print(
                    f"Crash-test: {smoke['active_deals']} donnes actives en "
                    f"{smoke['elapsed_seconds']:.1f} s "
                    f"({smoke['deals_per_second']:.2f} donnes/s), "
                    f"{smoke['decisions']} décisions, {smoke['rows']} paires; "
                    f"{worker_count} workers.",
                    flush=True,
                )
                for path in smoke["paths"]:
                    Path(path).unlink(missing_ok=True)

                generated = _generer_donnees_parallel(
                    pool, nb_donnes, chunk_size, seed, 0,
                    temp_root.name, "train", progress=True,
                )

            print(
                f"\nGénération terminée: "
                f"{generated['active_deals']} donnes actives, "
                f"{generated['decisions']} décisions, {generated['rows']} "
                f"paires en {generated['elapsed_seconds']:.1f} s "
                f"({generated['deals_per_second']:.2f} donnes/s).",
                flush=True,
            )
            data = _charger_shards(generated["paths"])
            _save_dataset_cache(
                dataset_cache, data, nb_donnes=nb_donnes, seed=seed
            )
            print(f"Dataset sauvegardé: {dataset_cache}", flush=True)
        finally:
            temp_root.cleanup()

    unique_deals = np.unique(data["deal_ids"])
    validation_deal_count = max(1, int(round(len(unique_deals) * 0.05)))
    rng = np.random.default_rng(seed)
    validation_deals = rng.choice(
        unique_deals, size=validation_deal_count, replace=False
    )
    validation_rows = np.isin(data["deal_ids"], validation_deals)
    train_groups = _decision_groups(data, ~validation_rows)
    validation_groups = _decision_groups(data, validation_rows)
    if not train_groups or not validation_groups:
        raise RuntimeError("Le split par donne a produit un ensemble vide")

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = ModeleV4().to(device)
    criterion = nn.SmoothL1Loss(beta=0.3, reduction="none")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4, weight_decay=1e-3
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    best_validation_regret = math.inf
    best_epoch = 0
    output_model.parent.mkdir(parents=True, exist_ok=True)
    train_nonflat = np.mean(
        [
            np.ptp(data["targets"][rows]) > 0.05
            for rows in train_groups
        ]
    )
    validation_nonflat = np.mean(
        [
            np.ptp(data["targets"][rows]) > 0.05
            for rows in validation_groups
        ]
    )

    print(
        f"Entraînement centré par décision: {len(train_groups)} décisions "
        f"train / {len(validation_groups)} validation sur {device}; "
        f"split strict par donne {len(unique_deals)-validation_deal_count}/"
        f"{validation_deal_count}. "
        f"Décisions non plates (>0,05): train {100*train_nonflat:.1f}%, "
        f"validation {100*validation_nonflat:.1f}%.",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        train_loss = _train_decision_epoch(
            model, optimizer, data, train_groups, batch_decisions, device,
            criterion, np.random.default_rng(seed + epoch),
        )
        validation_loss, validation_regret = _evaluate_centered(
            model, data, validation_groups, batch_decisions, device, criterion
        )
        scheduler.step()
        if validation_regret < best_validation_regret:
            best_validation_regret = validation_regret
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    },
                    "epoch": epoch,
                    "input_dim": _CARD_COUNT,
                },
                output_model,
            )
        print(
            f"Epoch {epoch:02d}/{epochs} — train_loss {train_loss:.5f}, "
            f"val_loss {validation_loss:.5f}, "
            f"val_regret {validation_regret:.5f}, "
            f"lr {scheduler.get_last_lr()[0]:.2e}",
            flush=True,
        )

    checkpoint = torch.load(output_model, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    print(
        f"\nMeilleur epoch: {best_epoch}, regret validation "
        f"{best_validation_regret:.5f}; modèle enregistré: {output_model}",
        flush=True,
    )
    audit = _audit_decisions(
        model, data, validation_rows, batch_decisions, device
    )

    return {
        "output_model": str(output_model),
        "best_epoch": best_epoch,
        "validation_regret": best_validation_regret,
        "audit": audit,
        "generation": generated,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--donnes", type=int, default=50_000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--crash-test-donnes", type=int, default=200)
    parser.add_argument("--output-model", type=Path, default=_MODEL_PATH)
    parser.add_argument(
        "--dataset-cache", type=Path, default=_DATASET_PATH
    )
    parser.add_argument("--batch-decisions", type=int, default=256)
    args = parser.parse_args()
    entrainer(
        nb_donnes=args.donnes,
        epochs=args.epochs,
        seed=args.seed,
        batch_decisions=args.batch_decisions,
        workers=args.workers,
        chunk_size=args.chunk_size,
        crash_test_donnes=args.crash_test_donnes,
        output_model=args.output_model,
        dataset_cache=args.dataset_cache,
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()
