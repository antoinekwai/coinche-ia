"""Generate closed-card Pli 2 targets, train the residual model, and validate it."""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import multiprocessing as mp
import os
import random
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from bot_champion_v7 import BotChampionV7
from bench_clean import _distribuer
from ia_encodage_v2 import encoder_carte_v2
from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2, charger_v2
from ia_pli1_pro import _score_v2_candidates
from ia_pli2_pro import (
    DIM_PLI2,
    FICHIER_PLI2_PRO_DEFAUT,
    JoueurPli2Pro,
    ModelePli2Pro,
    _verifier_invariance_rotation_pli2,
    encoder_pli2_pro,
)
from ia_v4_plis1_2 import encoder_situation_v4
from ia_v4_residuel import (
    JoueurV4Residuel,
    _load_residual_model,
)
from moteur import (
    COULEURS,
    ORDRE_ATOUT,
    ORDRE_NON_ATOUT,
    RANGS,
    cartes_jouables,
    decompte,
    equipe_belote,
    gagnant_pli,
    points,
)
from montecarlo import bilan_passe
from partie import jouer_donne, phase_annonces
from regles import REGLES_STANDARD


_BASE_DIR = Path(__file__).resolve().parent
_DATASET_DEFAULT = _BASE_DIR / "dataset_pli2_pro_250k.npz"
_MODEL_DEFAULT = Path(FICHIER_PLI2_PRO_DEFAUT)
_V2_MODEL_PATH = _BASE_DIR / FICHIER_V2_DEFAUT
_V4_MODEL_PATH = _BASE_DIR / "ia_v4_ferme.pt"
_SEED = 20261206
_NB_DEALS = 250_000
_TRAIN_DEALS = 240_000
_VALIDATION_DEALS = 10_000
_MAX_CANDIDATES = 8
_DATA_FIELDS = (
    "features",
    "targets",
    "v2_scores",
    "v4_scores",
    "decision_ids",
    "deal_ids",
    "is_lead_pli2",
    "is_coinched",
    "contract_value",
)

_CHAMPION_BOTS = None
_ROLLOUT_BOTS = None
_WORKER_V2_MODEL = None
_WORKER_V4_MODEL = None
_DUEL_BOTS = None
_DUEL_BASELINE = None
_DUEL_MODEL_PATH = None


def _worker_init(v2_path, pli2_path, v4_path):
    global _CHAMPION_BOTS, _ROLLOUT_BOTS, _WORKER_V2_MODEL, _WORKER_V4_MODEL
    torch.set_num_threads(1)
    if not Path(v2_path).is_file():
        raise FileNotFoundError(f"Modèle V2 introuvable: {v2_path}")
    if not Path(pli2_path).is_file():
        raise FileNotFoundError(f"Modèle Pli1Pro introuvable: {pli2_path}")
    if not Path(v4_path).is_file():
        raise FileNotFoundError(f"Modèle V4 fermé introuvable: {v4_path}")

    _CHAMPION_BOTS = [BotChampionV7() for _ in range(4)]
    _ROLLOUT_BOTS = [JoueurIA_V2(fichier=v2_path) for _ in range(4)]
    _WORKER_V2_MODEL = charger_v2(v2_path).cpu().eval()
    _WORKER_V4_MODEL = _load_residual_model(v4_path).cpu().eval()


def _reset_bots(bots):
    for bot in bots:
        bot.historique = []
        bot.encheres = []
        bot.belote_declaree = None


def _set_context(bots, history, auctions):
    for bot in bots:
        bot.historique = history
        bot.encheres = auctions
        bot.belote_declaree = None


def _capture_pli2_state(hands, dealer, contract, auctions, bots):
    working_hands = [list(hand) for hand in hands]
    history = []
    leader = (dealer + 1) % 4
    first_trick = []

    for offset in range(4):
        player = (leader + offset) % 4
        _set_context(bots, history, auctions)
        legal = cartes_jouables(
            working_hands[player],
            first_trick,
            contract["atout"],
            player,
            REGLES_STANDARD,
        )
        chosen = bots[player].jouer_carte(
            working_hands[player],
            legal,
            first_trick,
            contract,
            player,
            REGLES_STANDARD,
        )
        if chosen not in legal:
            raise RuntimeError(f"BotChampionV7 a joué illégalement {chosen!r} au Pli 1.")
        working_hands[player].remove(chosen)
        first_trick.append((player, chosen))
        history.append((player, chosen))

    leader_pli2 = gagnant_pli(first_trick, contract["atout"])[0]
    trick = []
    snapshots = []
    for offset in range(4):
        player = (leader_pli2 + offset) % 4
        _set_context(bots, history, auctions)
        legal = cartes_jouables(
            working_hands[player], trick, contract["atout"], player,
            REGLES_STANDARD,
        )
        if len(legal) >= 2:
            snapshots.append(
                {
                    "mains": [list(hand) for hand in working_hands],
                    "historique": list(history),
                    "pli": list(trick),
                    "joueur": player,
                    "jouables": list(legal),
                    "is_lead_pli2": offset == 0,
                }
            )

        chosen = bots[player].jouer_carte(
            working_hands[player],
            legal,
            trick,
            contract,
            player,
            REGLES_STANDARD,
        )
        if chosen not in legal:
            raise RuntimeError(f"BotChampionV7 a joué illégalement {chosen!r} au Pli 2.")
        working_hands[player].remove(chosen)
        trick.append((player, chosen))
        history.append((player, chosen))

    if not snapshots:
        return None
    lead = next((state for state in snapshots if state["is_lead_pli2"]), None)
    other_positions = [
        state for state in snapshots if not state["is_lead_pli2"]
    ]
    draw = random.random()
    if draw < 0.60 and lead is not None:
        return lead
    if other_positions:
        return random.choice(other_positions)
    return lead if lead is not None else random.choice(snapshots)


def _same_equivalence_block(card_a, card_b, hands, player, pli, history, atout):
    rank_a, suit_a = card_a
    rank_b, suit_b = card_b
    if suit_a != suit_b or points(card_a, atout) != points(card_b, atout):
        return False
    order = ORDRE_ATOUT if suit_a == atout else ORDRE_NON_ATOUT
    ordered_ranks = sorted(RANGS, key=order.__getitem__)
    index_a = ordered_ranks.index(rank_a)
    index_b = ordered_ranks.index(rank_b)
    low, high = sorted((index_a, index_b))
    own_hand = set(hands[player])
    current_table = {card for _, card in pli}
    first_trick_seen = {card for _, card in history[:4]}
    other_hands = set().union(
        *(set(hand) for seat, hand in enumerate(hands) if seat != player)
    )
    for rank in ordered_ranks[low + 1:high]:
        intermediate = (rank, suit_a)
        if intermediate in first_trick_seen:
            continue
        if intermediate in current_table or intermediate in other_hands:
            return False
        if intermediate in own_hand:
            if points(intermediate, atout) != points(card_a, atout):
                return False
            continue
        return False
    return True


def _equivalence_groups(cards, hands, player, pli, history, atout):
    groups = []
    unassigned = set(cards)
    while unassigned:
        representative = next(card for card in cards if card in unassigned)
        group = [
            card
            for card in cards
            if card in unassigned
            and _same_equivalence_block(
                representative, card, hands, player, pli, history, atout
            )
        ]
        if not group:
            group = [representative]
        groups.append(group)
        unassigned.difference_update(group)
    return groups


def _finish_closed_game(state, candidate, contract, auctions, bots, belote_team):
    hands = [list(hand) for hand in state["mains"]]
    history = list(state["historique"])
    trick = list(state["pli"])
    player = state["joueur"]
    if candidate not in state["jouables"]:
        raise ValueError(f"Candidat illégal au Pli 2: {candidate!r}")

    hands[player].remove(candidate)
    trick.append((player, candidate))
    history.append((player, candidate))
    if len(trick) == 4:
        winner = gagnant_pli(trick, contract["atout"])[0]
        trick = []
        player = winner
    else:
        player = (player + 1) % 4

    last_winner = None
    while len(history) < 32:
        legal = cartes_jouables(
            hands[player], trick, contract["atout"], player, REGLES_STANDARD
        )
        _set_context(bots, history, auctions)
        chosen = bots[player].jouer_carte(
            hands[player], legal, trick, contract, player, REGLES_STANDARD
        )
        if chosen not in legal:
            raise RuntimeError(
                f"JoueurIA_V2 a joué illégalement {chosen!r} dans le rollout."
            )
        hands[player].remove(chosen)
        trick.append((player, chosen))
        history.append((player, chosen))
        if len(trick) == 4:
            last_winner = gagnant_pli(trick, contract["atout"])[0]
            trick = []
            player = last_winner
        else:
            player = (player + 1) % 4

    if len(history) != 32 or last_winner is None:
        raise RuntimeError("Le rollout fermé n'a pas terminé les huit plis.")
    points_eq, tricks_eq = bilan_passe(history, contract["atout"])
    der_team = last_winner % 2
    points_eq[der_team] += REGLES_STANDARD["dix_de_der"]
    scores, _ = decompte(
        contract,
        points_eq,
        tricks_eq,
        belote_team,
        REGLES_STANDARD,
        der_equipe=der_team,
    )
    team = state["joueur"] % 2
    return (scores[team] - scores[1 - team]) / 100.0


def _v4_action_scores(state, contract, auctions, v2_scores):
    player = state["joueur"]
    main = state["mains"][player]
    trick = state["pli"]
    situation = encoder_situation_v4(
        main,
        trick,
        state["historique"],
        contract,
        player,
        REGLES_STANDARD,
        auctions,
        belote_declaree=None,
    )
    defense_purgee = bool(situation[282])
    card_features = np.stack(
        [
            encoder_carte_v2(
                card,
                contract["atout"],
                main,
                state["historique"],
                trick,
                defense_purgee,
            )
            for card in state["jouables"]
        ]
    )
    features = np.concatenate(
        (
            np.repeat(situation[None, :], len(state["jouables"]), axis=0),
            card_features,
        ),
        axis=1,
    )
    if _WORKER_V4_MODEL is None:
        raise RuntimeError("Le modèle V4 n'est pas chargé dans le worker.")
    with torch.no_grad():
        return _WORKER_V4_MODEL(
            torch.from_numpy(features),
            torch.from_numpy(v2_scores),
        ).numpy().astype(np.float32, copy=False)


def _generate_active_deal(deal_id, attempt_seed, champion_bots, rollout_bots):
    hands = _distribuer(random.Random(attempt_seed))
    dealer = deal_id % 4
    _reset_bots(champion_bots)
    _reset_bots(rollout_bots)
    random.seed(attempt_seed + 1_000_003)
    contract = phase_annonces(
        [list(hand) for hand in hands],
        dealer,
        champion_bots,
        REGLES_STANDARD,
        afficher=False,
    )
    if contract is None:
        return None
    auctions = list(champion_bots[(dealer + 1) % 4].encheres)
    for bot in (*champion_bots, *rollout_bots):
        bot.encheres = auctions

    state = _capture_pli2_state(
        hands, dealer, contract, auctions, champion_bots
    )
    if state is None:
        return None

    player = state["joueur"]
    features = encoder_pli2_pro(
        state["mains"][player],
        state["pli"],
        state["historique"],
        auctions,
        contract,
        player,
        state["jouables"],
        REGLES_STANDARD,
        belote_declaree=None,
    )
    v2_scores = _score_v2_candidates(
        state["mains"][player],
        state["jouables"],
        state["pli"],
        contract,
        player,
        REGLES_STANDARD,
        state["historique"],
        auctions,
        None,
        str(_V2_MODEL_PATH),
    )
    v4_scores = _v4_action_scores(state, contract, auctions, v2_scores)

    belote_team = equipe_belote(hands, contract["atout"])
    targets_by_card = {}
    for group in _equivalence_groups(
        state["jouables"],
        state["mains"],
        player,
        state["pli"],
        state["historique"],
        contract["atout"],
    ):
        target = _finish_closed_game(
            state,
            group[0],
            contract,
            auctions,
            rollout_bots,
            belote_team,
        )
        for card in group:
            targets_by_card[card] = target
    targets = np.asarray(
        [targets_by_card[card] for card in state["jouables"]],
        dtype=np.float32,
    )

    count = len(state["jouables"])
    if not (
        features.shape == (count, DIM_PLI2)
        and v2_scores.shape == v4_scores.shape == targets.shape == (count,)
    ):
        raise RuntimeError("Dimensions incohérentes dans l'exemple Pli2Pro.")
    return {
        "features": features.astype(np.float16),
        "targets": targets,
        "v2_scores": v2_scores.astype(np.float32, copy=False),
        "v4_scores": v4_scores.astype(np.float32, copy=False),
        "decision_ids": np.full(count, deal_id, dtype=np.int64),
        "deal_ids": np.full(count, deal_id, dtype=np.int64),
        "is_lead_pli2": np.full(
            count, state["is_lead_pli2"], dtype=np.bool_
        ),
        "is_coinched": np.full(
            count, contract.get("coinche", 0) > 0, dtype=np.bool_
        ),
        "contract_value": np.full(
            count, contract["valeur"], dtype=np.int16
        ),
    }


def _generate_chunk(task):
    chunk_id, deal_start, active_goal, seed, seed_stride, output_dir, tag = task
    if _CHAMPION_BOTS is None or _ROLLOUT_BOTS is None:
        raise RuntimeError("Worker de génération non initialisé.")
    batches = {name: [] for name in _DATA_FIELDS}
    active = 0
    attempts = 0
    max_attempts = max(100, active_goal * 20)
    while active < active_goal:
        if attempts >= max_attempts:
            raise RuntimeError(
                f"Lot {chunk_id}: {active}/{active_goal} donnes actives "
                f"après {attempts} tentatives."
            )
        attempt_seed = seed + chunk_id * seed_stride + attempts
        deal_id = deal_start + active
        sample = _generate_active_deal(
            deal_id, attempt_seed, _CHAMPION_BOTS, _ROLLOUT_BOTS
        )
        attempts += 1
        if sample is None:
            continue
        active += 1
        for name in _DATA_FIELDS:
            batches[name].append(sample[name])

    data = {
        name: np.concatenate(parts, axis=0)
        for name, parts in batches.items()
    }
    shard = Path(output_dir) / f"{tag}_{chunk_id:06d}.npz"
    np.savez(shard, **data)
    return str(shard), active, attempts, len(data["targets"])


def _make_tasks(nb_deals, chunk_size, seed, output_dir, tag):
    tasks = []
    deal_start = 0
    chunk_id = 0
    seed_stride = 10_000_000
    while deal_start < nb_deals:
        active_goal = min(chunk_size, nb_deals - deal_start)
        tasks.append(
            (
                chunk_id,
                deal_start,
                active_goal,
                seed,
                seed_stride,
                str(output_dir),
                tag,
            )
        )
        deal_start += active_goal
        chunk_id += 1
    return tasks


def _generate_parallel(executor, nb_deals, chunk_size, seed, output_dir, tag):
    tasks = _make_tasks(nb_deals, chunk_size, seed, output_dir, tag)
    futures = [executor.submit(_generate_chunk, task) for task in tasks]
    paths = []
    active = attempts = rows = 0
    next_report = 10_000
    started = time.perf_counter()
    for future in concurrent.futures.as_completed(futures):
        path, count, tried, row_count = future.result()
        paths.append(path)
        active += count
        attempts += tried
        rows += row_count
        while active >= next_report:
            elapsed = time.perf_counter() - started
            print(
                f"{tag}: {active:,}/{nb_deals:,} donnes actives "
                f"({active / max(elapsed, 1e-9):.2f} donnes/s, "
                f"{elapsed / 60.0:.1f} min)",
                flush=True,
            )
            next_report += 10_000
    elapsed = time.perf_counter() - started
    if active != nb_deals:
        raise RuntimeError(f"Génération incomplète: {active}/{nb_deals}.")
    if active >= next_report - 10_000:
        print(
            f"{tag}: {active:,}/{nb_deals:,} donnes actives "
            f"({active / max(elapsed, 1e-9):.2f} donnes/s, "
            f"{elapsed / 60.0:.1f} min)",
            flush=True,
        )
    return {
        "paths": sorted(paths),
        "active_deals": active,
        "attempts": attempts,
        "rows": rows,
        "elapsed_seconds": elapsed,
        "deals_per_second": active / max(elapsed, 1e-9),
    }


def _merge_shards(paths, row_count, temp_dir):
    dtypes = {
        "features": np.float16,
        "targets": np.float32,
        "v2_scores": np.float32,
        "v4_scores": np.float32,
        "decision_ids": np.int64,
        "deal_ids": np.int64,
        "is_lead_pli2": np.bool_,
        "is_coinched": np.bool_,
        "contract_value": np.int16,
    }
    mapped = {}
    for name, dtype in dtypes.items():
        shape = (row_count, DIM_PLI2) if name == "features" else (row_count,)
        mapped[name] = np.lib.format.open_memmap(
            Path(temp_dir) / f"{name}.npy",
            mode="w+",
            dtype=dtype,
            shape=shape,
        )

    cursor = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            count = len(shard["targets"])
            for name in _DATA_FIELDS:
                mapped[name][cursor:cursor + count] = shard[name]
        cursor += count
    if cursor != row_count:
        raise RuntimeError(
            f"Fusion de shards incohérente: {cursor} lignes, attendu {row_count}."
        )
    for array in mapped.values():
        array.flush()
    return mapped


def _save_cache(path, data, nb_deals, seed):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            **data,
            dataset_version=np.asarray(1, dtype=np.int16),
            nb_donnes=np.asarray(nb_deals, dtype=np.int32),
            seed=np.asarray(seed, dtype=np.int64),
            input_dim=np.asarray(DIM_PLI2, dtype=np.int16),
        )
    temporary.replace(path)


def _validate_data(data, expected_deals=None):
    count = len(data["targets"])
    if set(_DATA_FIELDS) - set(data):
        raise ValueError(f"Cache incomplet: {sorted(set(_DATA_FIELDS) - set(data))}")
    if data["features"].shape != (count, DIM_PLI2):
        raise ValueError(f"Dimension des features invalide: {data['features'].shape}")
    if data["features"].dtype != np.float16:
        raise ValueError("features doit être stocké en float16.")
    for name in ("targets", "v2_scores", "v4_scores"):
        if data[name].dtype != np.float32:
            raise ValueError(f"{name} doit être stocké en float32.")
        if not np.all(np.isfinite(data[name])):
            raise ValueError(f"{name} contient des valeurs non finies.")
    for name in _DATA_FIELDS:
        if len(data[name]) != count:
            raise ValueError(f"Longueur incohérente pour {name}.")
    unique_deals = np.unique(data["deal_ids"])
    if expected_deals is not None and len(unique_deals) != expected_deals:
        raise ValueError(
            f"Cache attendu: {expected_deals} donnes, trouvé {len(unique_deals)}."
        )
    ids, inverse, counts = np.unique(
        data["decision_ids"], return_inverse=True, return_counts=True
    )
    invalid = np.flatnonzero((counts < 2) | (counts > _MAX_CANDIDATES))
    if len(invalid):
        raise ValueError(
            f"Décision {ids[int(invalid[0])]}: nombre de cartes candidates "
            f"invalide ({counts[int(invalid[0])]})"
        )
    if not np.array_equal(np.unique(data["decision_ids"]), unique_deals):
        raise ValueError("Une donne doit correspondre à une seule décision Pli 2.")
    return len(unique_deals), count


def _load_cache(path, expected_deals, expected_seed):
    with np.load(path, allow_pickle=False) as archive:
        if int(archive["dataset_version"]) != 1:
            raise ValueError(f"Version de cache inconnue: {path}")
        if int(archive["nb_donnes"]) != expected_deals:
            raise ValueError(
                f"Cache attendu pour {expected_deals} donnes, "
                f"trouvé {int(archive['nb_donnes'])}."
            )
        if int(archive["seed"]) != expected_seed:
            raise ValueError(
                f"Cache créé avec seed {int(archive['seed'])}, "
                f"seed attendu {expected_seed}."
            )
        if int(archive["input_dim"]) != DIM_PLI2:
            raise ValueError("Dimension d'entrée du cache incompatible.")
        data = {name: archive[name] for name in _DATA_FIELDS}
    deals, rows = _validate_data(data, expected_deals)
    print(f"Cache chargé: {deals:,} donnes, {rows:,} cartes candidates.", flush=True)
    return data


def _load_or_generate_data(
    cache_path, nb_deals, seed, workers, chunk_size, crash_test_deals
):
    cache_path = Path(cache_path)
    if cache_path.is_file():
        return _load_cache(cache_path, nb_deals, seed)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="coinche_pli2_pro_") as temporary:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_worker_init,
            initargs=(
                str(_V2_MODEL_PATH),
                str(_BASE_DIR / "ia_pli1_pro.pt"),
                str(_V4_MODEL_PATH),
            ),
        ) as executor:
            pilot_dir = Path(temporary) / "pilot"
            pilot_dir.mkdir()
            pilot = _generate_parallel(
                executor,
                crash_test_deals,
                min(50, chunk_size),
                seed + 500_000_000,
                pilot_dir,
                "crash-test",
            )
            estimate_hours = nb_deals / max(pilot["deals_per_second"], 1e-9) / 3600
            print(
                f"Crash-test réussi: {pilot['active_deals']:,} donnes actives, "
                f"{pilot['deals_per_second']:.3f} donnes/s sur {workers} workers; "
                f"estimation 250k: {estimate_hours:.2f} h.",
                flush=True,
            )

            full_dir = Path(temporary) / "full"
            full_dir.mkdir()
            generated = _generate_parallel(
                executor,
                nb_deals,
                chunk_size,
                seed,
                full_dir,
                "dataset",
            )
        print(
            f"Génération complète: {generated['active_deals']:,} donnes actives, "
            f"{generated['rows']:,} candidats, {generated['attempts']:,} tentatives, "
            f"{generated['elapsed_seconds'] / 3600:.2f} h.",
            flush=True,
        )

        merged = _merge_shards(
            generated["paths"], generated["rows"], temporary
        )
        try:
            _validate_data(merged, nb_deals)
            _save_cache(cache_path, merged, nb_deals, seed)
        finally:
            for array in merged.values():
                mmap = getattr(array, "_mmap", None)
                if mmap is not None:
                    mmap.close()
        print(
            f"Cache enregistré: {cache_path} "
            f"({cache_path.stat().st_size / (1024 ** 2):.1f} MiB).",
            flush=True,
        )
    return _load_cache(cache_path, nb_deals, seed)


def _decision_groups(data, rows_mask):
    rows = np.flatnonzero(rows_mask)
    if rows.size == 0:
        return []
    order = np.argsort(data["decision_ids"][rows], kind="stable")
    rows = rows[order]
    ids = data["decision_ids"][rows]
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    ends = np.r_[starts[1:], len(rows)]
    return [rows[start:end] for start, end in zip(starts, ends)]


def _initial_scale(data, groups):
    numerator = 0.0
    denominator = 0.0
    for rows in groups:
        scores = data["v2_scores"][rows].astype(np.float64)
        targets = data["targets"][rows].astype(np.float64)
        scores -= scores.mean()
        targets -= targets.mean()
        numerator += float(np.dot(scores, targets))
        denominator += float(np.dot(scores, scores))
    return numerator / denominator if denominator > 1e-12 else 1.0


def _padded_batch(data, groups):
    size = len(groups)
    features = np.zeros(
        (size, _MAX_CANDIDATES, DIM_PLI2), dtype=np.float16
    )
    targets = np.zeros((size, _MAX_CANDIDATES), dtype=np.float32)
    v2_scores = np.zeros_like(targets)
    mask = np.zeros_like(targets)
    for index, rows in enumerate(groups):
        count = len(rows)
        if not 2 <= count <= _MAX_CANDIDATES:
            raise ValueError(f"Nombre de candidats invalide: {count}.")
        features[index, :count] = data["features"][rows]
        targets[index, :count] = data["targets"][rows]
        v2_scores[index, :count] = data["v2_scores"][rows]
        mask[index, :count] = 1.0
    return features, targets, v2_scores, mask


def _centered_loss(predictions, targets, mask, mse_loss):
    counts = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    prediction_advantages = (
        predictions
        - (predictions * mask).sum(dim=1, keepdim=True) / counts
    ) * mask
    target_advantages = (
        targets
        - (targets * mask).sum(dim=1, keepdim=True) / counts
    ) * mask
    return (
        mse_loss(prediction_advantages, target_advantages) * mask
    ).sum() / mask.sum()


def _to_device_batch(x, y, v2, mask, device):
    x_tensor = torch.from_numpy(x).to(device).to(dtype=torch.float32)
    return (
        x_tensor,
        torch.from_numpy(y).to(device),
        torch.from_numpy(v2).to(device),
        torch.from_numpy(mask).to(device),
    )


def _train_epoch(
    model, optimizer, data, groups, batch_decisions, device, rng, mse_loss
):
    model.train()
    order = rng.permutation(len(groups))
    total_loss = 0.0
    total_candidates = 0
    for start in range(0, len(order), batch_decisions):
        batch_groups = [
            groups[index] for index in order[start:start + batch_decisions]
        ]
        batch = _padded_batch(data, batch_groups)
        x, y, v2, mask = _to_device_batch(*batch, device)
        loss = _centered_loss(model(x, v2), y, mask, mse_loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        count = int(mask.sum().item())
        total_loss += float(loss.item()) * count
        total_candidates += count
    return total_loss / max(total_candidates, 1)


def _predict_regrets(model, data, groups, batch_decisions, device):
    model.eval()
    regrets = []
    with torch.no_grad():
        for start in range(0, len(groups), batch_decisions):
            batch_groups = groups[start:start + batch_decisions]
            features, _, v2_scores, _ = _padded_batch(data, batch_groups)
            x = torch.from_numpy(features).to(device).float()
            v2 = torch.from_numpy(v2_scores).to(device)
            predictions = model(x, v2).cpu().numpy()
            for index, rows in enumerate(batch_groups):
                count = len(rows)
                chosen = int(predictions[index, :count].argmax())
                targets = data["targets"][rows]
                regrets.append(
                    float(targets.max() - targets[chosen]) * 100.0
                )
    return np.asarray(regrets, dtype=np.float64)


def _save_best_checkpoint(model, path, epoch, validation_regret, scale_init, seed):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "model_state_dict": {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            },
            "input_dim": DIM_PLI2,
            "scale_init": scale_init,
            "epoch": epoch,
            "validation_regret_points": validation_regret,
            "target": "closed_decompte_net_margin",
            "seed": seed,
        },
        temporary,
    )
    temporary.replace(path)


def _paired_difference(values_a, values_b):
    differences = np.asarray(values_a, dtype=np.float64) - np.asarray(
        values_b, dtype=np.float64
    )
    if len(differences) == 0:
        return 0.0, 0.0
    mean_diff = float(differences.mean())
    ci = (
        1.96 * float(differences.std(ddof=1)) / math.sqrt(len(differences))
        if len(differences) > 1 else 0.0
    )
    return mean_diff, ci


def _audit_validation(model, data, validation_rows, batch_decisions, device):
    groups = _decision_groups(data, validation_rows)
    pro_regrets = _predict_regrets(
        model, data, groups, batch_decisions, device
    )
    v2_regrets = []
    v4_regrets = []
    group_meta = []
    for rows in groups:
        targets = data["targets"][rows]
        v2_choice = int(data["v2_scores"][rows].argmax())
        v4_choice = int(data["v4_scores"][rows].argmax())
        best = float(targets.max())
        v2_regrets.append((best - float(targets[v2_choice])) * 100.0)
        v4_regrets.append((best - float(targets[v4_choice])) * 100.0)
        group_meta.append(
            {
                "lead": bool(data["is_lead_pli2"][rows[0]]),
                "coinched": bool(data["is_coinched"][rows[0]]),
                "value": int(data["contract_value"][rows[0]]),
            }
        )
    v2_regrets = np.asarray(v2_regrets, dtype=np.float64)
    v4_regrets = np.asarray(v4_regrets, dtype=np.float64)

    criteria = (
        ("Global", lambda meta: True),
        ("Entame Pli 2 seule", lambda meta: meta["lead"]),
        (
            "Contrats 80–100",
            lambda meta: 80 <= meta["value"] <= 100,
        ),
        (
            "Contrats ≥110 ou coinchés",
            lambda meta: meta["value"] >= 110 or meta["coinched"],
        ),
        ("Contrats coinchés seuls", lambda meta: meta["coinched"]),
    )
    results = {}
    print("\n=== Audit de regret — validation stricte par donne ===", flush=True)
    for label, predicate in criteria:
        selected = np.asarray(
            [index for index, meta in enumerate(group_meta) if predicate(meta)],
            dtype=np.int64,
        )
        if not len(selected):
            print(f"{label:<32} aucune donne", flush=True)
            continue
        r_v2 = v2_regrets[selected]
        r_v4 = v4_regrets[selected]
        r_pro = pro_regrets[selected]
        v4_vs_v2, ci_v4_v2 = _paired_difference(r_v4, r_v2)
        pro_vs_v2, ci_v2 = _paired_difference(r_pro, r_v2)
        pro_vs_v4, ci_v4 = _paired_difference(r_pro, r_v4)
        results[label] = {
            "n": int(len(selected)),
            "v2_regret": float(r_v2.mean()),
            "v4_regret": float(r_v4.mean()),
            "pli2pro_regret": float(r_pro.mean()),
            "v4_minus_v2": v4_vs_v2,
            "v4_minus_v2_ci95": ci_v4_v2,
            "pli2pro_minus_v2": pro_vs_v2,
            "pli2pro_minus_v2_ci95": ci_v2,
            "pli2pro_minus_v4": pro_vs_v4,
            "pli2pro_minus_v4_ci95": ci_v4,
        }
        print(
            f"{label:<32} n={len(selected):>6,} | "
            f"regret V2 {r_v2.mean():.3f} pt, "
            f"V4_ferme {r_v4.mean():.3f} pt, "
            f"Pli2Pro {r_pro.mean():.3f} pt | "
            f"Δ V4−V2 {v4_vs_v2:+.3f} ± {ci_v4_v2:.3f} pt | "
            f"Δ Pro−V2 {pro_vs_v2:+.3f} ± {ci_v2:.3f} pt | "
            f"Δ Pro−V4 {pro_vs_v4:+.3f} ± {ci_v4:.3f} pt (IC95 %)",
            flush=True,
        )
    return results


class _DuelBot(BotChampionV7):
    """Same V7 Pli 1; select a dedicated policy only for Pli 2."""

    def __init__(self, pli2_policy, model_path):
        super().__init__()
        self.pli2_policy_name = pli2_policy
        self.pli2_policy = (
            JoueurPli2Pro(fichier_pli2_pro=model_path)
            if pli2_policy == "pro"
            else None
        )
        self.v2_policy = JoueurIA_V2()
        self.v4_policy = JoueurV4Residuel(
            fichier_residuel=str(_V4_MODEL_PATH)
        )

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(self.historique) < 4:
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        if 4 <= len(self.historique) < 8:
            policy = (
                self.pli2_policy
                if self.pli2_policy_name == "pro"
                else (
                    self.v2_policy
                    if self.pli2_policy_name == "v2"
                    else self.v4_policy
                )
            )
        else:
            policy = self.v2_policy
        policy.historique = list(self.historique)
        policy.encheres = list(self.encheres or [])
        policy.belote_declaree = self.belote_declaree
        return policy.jouer_carte(
            main, jouables, pli, contrat, joueur, regles
        )


def _duel_worker_init(model_path, baseline_name):
    global _DUEL_BOTS, _DUEL_BASELINE, _DUEL_MODEL_PATH
    torch.set_num_threads(1)
    _DUEL_BASELINE = baseline_name
    _DUEL_MODEL_PATH = model_path
    _DUEL_BOTS = {
        "pro": [
            _DuelBot("pro", model_path),
            _DuelBot("pro", model_path),
        ],
        "baseline": [
            _DuelBot(baseline_name, model_path),
            _DuelBot(baseline_name, model_path),
        ],
    }


def _reset_duel_bot(bot):
    bot.historique = []
    bot.encheres = []
    bot.belote_declaree = None
    for policy in (bot.pli2_policy, bot.v2_policy, bot.v4_policy):
        if policy is not None:
            policy.historique = []
            policy.encheres = []
            policy.belote_declaree = None


def _duel_chunk(task):
    indices, seed_base = task
    pro_bots = _DUEL_BOTS["pro"]
    baseline_bots = _DUEL_BOTS["baseline"]
    results = []
    for index in indices:
        hands = _distribuer(random.Random(seed_base + index))
        dealer = index % 4
        all_bots = (*pro_bots, *baseline_bots)
        for bot in all_bots:
            _reset_duel_bot(bot)
        random.seed(seed_base + 2 * index)
        outbound = jouer_donne(
            dealer,
            [
                pro_bots[0], baseline_bots[0],
                pro_bots[1], baseline_bots[1],
            ],
            dict(REGLES_STANDARD),
            mains=hands,
        )
        margin_out = (
            0.0 if outbound is None
            else outbound["scores"][0] - outbound["scores"][1]
        )

        for bot in all_bots:
            _reset_duel_bot(bot)
        random.seed(seed_base + 2 * index + 1)
        returned = jouer_donne(
            dealer,
            [
                baseline_bots[0], pro_bots[0],
                baseline_bots[1], pro_bots[1],
            ],
            dict(REGLES_STANDARD),
            mains=hands,
        )
        margin_return = (
            0.0 if returned is None
            else returned["scores"][1] - returned["scores"][0]
        )
        result = outbound if outbound is not None else returned
        results.append(
            (
                index,
                (margin_out + margin_return) / 2.0,
                None if result is None else dict(result["contrat"]),
            )
        )
    return results


def _report_duel(title, baseline_name, model_path, nb_deals=5000, seed_base=110000, workers=8):
    tasks = [
        (
            list(range(start, min(start + 10, nb_deals))),
            seed_base,
        )
        for start in range(0, nb_deals, 10)
    ]
    started = time.perf_counter()
    reports = []
    completed = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_duel_worker_init,
        initargs=(str(model_path), baseline_name),
    ) as executor:
        futures = [executor.submit(_duel_chunk, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            batch = future.result()
            reports.extend(batch)
            completed += len(batch)
            if completed % 500 == 0 or completed >= nb_deals:
                print(
                    f"{title}: {min(completed, nb_deals):,}/{nb_deals:,} "
                    "donnes miroir",
                    flush=True,
                )
    reports.sort(key=lambda result: result[0])
    values = np.asarray([report[1] for report in reports], dtype=np.float64)
    mean_value = float(values.mean()) if len(values) else 0.0
    ci = (
        1.96 * float(values.std(ddof=1)) / math.sqrt(len(values))
        if len(values) > 1 else 0.0
    )
    wins = int(np.sum(values > 0))
    losses = int(np.sum(values < 0))
    draws = len(values) - wins - losses
    elapsed = time.perf_counter() - started
    print(
        f"\n=== {title}: Pli2Pro vs {baseline_name.upper()} — "
        f"{len(reports):,} donnes miroir / {2 * len(reports):,} manches ===\n"
        f"Marque nette: {mean_value:+.2f} ± {ci:.2f} pts (IC95 %) | "
        f"W/L/D={wins}/{losses}/{draws} | "
        f"seed_base={seed_base}, {workers} workers, {elapsed:.1f} s",
        flush=True,
    )
    return reports


def entrainer(
    dataset_cache=_DATASET_DEFAULT,
    output_model=_MODEL_DEFAULT,
    nb_deals=_NB_DEALS,
    seed=_SEED,
    workers=None,
    chunk_size=64,
    crash_test_deals=500,
    batch_decisions=512,
    epochs=15,
    crash_test_only=False,
    skip_duels=False,
    duel_deals=5000,
):
    if min(
        nb_deals, chunk_size, crash_test_deals, batch_decisions, epochs,
        duel_deals,
    ) < 1:
        raise ValueError("Les tailles et nombres d'epochs doivent être positifs.")
    worker_count = min(8, os.cpu_count() or 4) if workers is None else workers
    if not 1 <= worker_count <= 8:
        raise ValueError("Le nombre de workers doit être compris entre 1 et 8.")
    if nb_deals == _NB_DEALS and (
        nb_deals - _VALIDATION_DEALS != _TRAIN_DEALS
    ):
        raise RuntimeError("Le split demandé doit être 240 000/10 000.")
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS est indisponible; l'entraînement demandé doit utiliser le GPU MPS."
        )
    for model_path in (_V2_MODEL_PATH, _BASE_DIR / "ia_pli1_pro.pt", _V4_MODEL_PATH):
        if not model_path.is_file():
            raise FileNotFoundError(f"Modèle requis introuvable: {model_path}")

    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not _verifier_invariance_rotation_pli2():
        raise RuntimeError("Le test d'invariance de rotation Pli2Pro a échoué.")
    print(
        f"Canonisation vérifiée bit à bit; DIM_PLI2={DIM_PLI2} "
        "(364 situation + 48 carte).",
        flush=True,
    )

    if crash_test_only:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=mp.get_context("spawn"),
            initializer=_worker_init,
            initargs=(
                str(_V2_MODEL_PATH),
                str(_BASE_DIR / "ia_pli1_pro.pt"),
                str(_V4_MODEL_PATH),
            ),
        ) as executor:
            with tempfile.TemporaryDirectory(prefix="coinche_pli2_smoke_") as temp:
                _generate_parallel(
                    executor,
                    crash_test_deals,
                    min(50, chunk_size),
                    seed + 500_000_000,
                    temp,
                    "crash-test",
                )
        return None

    data = _load_or_generate_data(
        dataset_cache,
        nb_deals,
        seed,
        worker_count,
        chunk_size,
        crash_test_deals,
    )
    deals = np.unique(data["deal_ids"])
    validation_count = (
        _VALIDATION_DEALS if nb_deals == _NB_DEALS
        else max(1, int(round(nb_deals * 0.04)))
    )
    if validation_count >= len(deals):
        raise ValueError("Le dataset doit contenir au moins une donne train.")
    validation_deals = np.random.default_rng(seed).choice(
        deals, size=validation_count, replace=False
    )
    validation_mask = np.isin(data["deal_ids"], validation_deals)
    train_groups = _decision_groups(data, ~validation_mask)
    validation_groups = _decision_groups(data, validation_mask)
    if len(train_groups) != len(deals) - validation_count:
        raise RuntimeError("Le split train/validation n'est pas strict par donne.")
    if len(validation_groups) != validation_count:
        raise RuntimeError("Le nombre de donnees de validation est incorrect.")
    if nb_deals == _NB_DEALS and (
        len(train_groups) != 240_000 or len(validation_groups) != 10_000
    ):
        raise RuntimeError("Le split exact 240 000/10 000 a échoué.")

    scale_init = _initial_scale(data, train_groups)
    device = torch.device("mps")
    model = ModelePli2Pro(scale_init=scale_init).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=2e-3
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    mse_loss = nn.MSELoss(reduction="none")
    best_regret = math.inf
    best_epoch = 0
    output_model = Path(output_model)
    print(
        f"Entraînement MPS: {len(train_groups):,} décisions train / "
        f"{len(validation_groups):,} validation; "
        f"scale_v2 initial={scale_init:.6g}; batch={batch_decisions}; "
        f"epochs={epochs}.",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        train_loss = _train_epoch(
            model,
            optimizer,
            data,
            train_groups,
            batch_decisions,
            device,
            np.random.default_rng(seed + epoch),
            mse_loss,
        )
        validation_regrets = _predict_regrets(
            model,
            data,
            validation_groups,
            batch_decisions,
            device,
        )
        validation_regret = float(validation_regrets.mean())
        scheduler.step()
        if validation_regret < best_regret:
            best_regret = validation_regret
            best_epoch = epoch
            _save_best_checkpoint(
                model, output_model, epoch, best_regret, scale_init, seed
            )
        print(
            f"Epoch {epoch:02d}/{epochs} — loss {train_loss:.6f}, "
            f"regret validation {validation_regret:.3f} pt, "
            f"scale_v2={model.scale_v2.item():.6g}, "
            f"lr={scheduler.get_last_lr()[0]:.2e}",
            flush=True,
        )

    checkpoint = torch.load(output_model, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    print(
        f"Meilleur epoch {best_epoch}, regret validation "
        f"{best_regret:.3f} pt; modèle sauvegardé: {output_model}",
        flush=True,
    )
    audit = _audit_validation(
        model, data, validation_mask, batch_decisions, device
    )
    duel_v2 = duel_v4 = None
    if not skip_duels:
        duel_v2 = _report_duel(
            "Duel 1",
            "v2",
            output_model,
            nb_deals=duel_deals,
            seed_base=110000,
            workers=worker_count,
        )
        duel_v4 = _report_duel(
            "Duel 2",
            "v4",
            output_model,
            nb_deals=duel_deals,
            seed_base=110000,
            workers=worker_count,
        )
    return {
        "model": str(output_model),
        "best_epoch": best_epoch,
        "best_validation_regret": best_regret,
        "audit": audit,
        "duel_v2": duel_v2,
        "duel_v4": duel_v4,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-cache", default=str(_DATASET_DEFAULT))
    parser.add_argument("--output-model", default=str(_MODEL_DEFAULT))
    parser.add_argument("--nb-donnes", type=int, default=_NB_DEALS)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--crash-test", type=int, default=500)
    parser.add_argument("--crash-test-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--skip-duels", action="store_true")
    parser.add_argument("--duel-donnes", type=int, default=5000)
    args = parser.parse_args()
    entrainer(
        dataset_cache=args.dataset_cache,
        output_model=args.output_model,
        nb_deals=args.nb_donnes,
        workers=args.workers,
        chunk_size=args.chunk_size,
        crash_test_deals=args.crash_test,
        epochs=args.epochs,
        crash_test_only=args.crash_test_only,
        skip_duels=args.skip_duels,
        duel_deals=args.duel_donnes,
    )


if __name__ == "__main__":
    main()
