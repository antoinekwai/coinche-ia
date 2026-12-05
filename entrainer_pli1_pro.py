"""Generate closed-information first-trick targets and train IA Pli1 Pro."""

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

from bench_clean import _distribuer
from ia_encodage_v2 import encoder_carte_v2, encoder_situation_v2
from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2, charger_v2
from ia_pli1_pro import (
    DIM_PLI1,
    FICHIER_PLI1_PRO_DEFAUT,
    JoueurPli1Pro,
    ModelePli1Pro,
    _verifier_invariance_rotation,
    encoder_pli1_pro,
)
from moteur import (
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
_DATASET_DEFAULT = _BASE_DIR / "dataset_pli1_pro_250k.npz"
_MODEL_DEFAULT = Path(FICHIER_PLI1_PRO_DEFAUT)
_SEED = 20261210
_NB_DEALS = 250_000
_MAX_CANDIDATES = 8
_WORKER_BOTS = None
_WORKER_V2_MODEL = None


def _worker_init(v2_file):
    global _WORKER_BOTS, _WORKER_V2_MODEL
    torch.set_num_threads(1)
    if not Path(v2_file).is_file():
        raise FileNotFoundError(f"Modèle V2 introuvable: {v2_file}")
    _WORKER_BOTS = [
        JoueurIA_V2(fichier=str(v2_file))
        for _ in range(4)
    ]
    _WORKER_V2_MODEL = charger_v2(str(v2_file)).cpu().eval()


def _reset_bots(bots):
    for bot in bots:
        bot.historique = []
        bot.encheres = []
        bot.belote_declaree = None


def _first_trick_snapshots(hands, dealer, contract, auctions, bots):
    working_hands = [list(hand) for hand in hands]
    history = []
    leader = (dealer + 1) % 4
    trick = []
    snapshots = []

    for position in range(4):
        player = (leader + position) % 4
        legal = cartes_jouables(
            working_hands[player], trick, contract["atout"], player,
            REGLES_STANDARD,
        )
        for bot in bots:
            bot.historique = history
            bot.encheres = auctions
            bot.belote_declaree = None
        chosen = bots[player].jouer_carte(
            working_hands[player],
            legal,
            trick,
            contract,
            player,
            REGLES_STANDARD,
        )
        if chosen not in legal:
            raise RuntimeError(f"V2 a joué illégalement {chosen!r}.")
        if len(legal) > 1:
            snapshots.append(
                {
                    "mains": [list(hand) for hand in working_hands],
                    "historique": list(history),
                    "pli": list(trick),
                    "joueur": player,
                    "jouables": list(legal),
                    "choix_v2": chosen,
                    "is_lead": position == 0,
                }
            )
        working_hands[player].remove(chosen)
        trick.append((player, chosen))
        history.append((player, chosen))

    if not snapshots:
        return None
    lead = next((state for state in snapshots if state["is_lead"]), None)
    other_positions = [state for state in snapshots if not state["is_lead"]]
    draw = random.random()
    if draw < 0.60 and lead is not None:
        return lead
    if other_positions:
        return random.choice(other_positions)
    if lead is not None:
        return lead
    return random.choice(snapshots)


def _finish_closed_game(state, candidate, contract, auctions, bots, belote_team):
    hands = [list(hand) for hand in state["mains"]]
    history = list(state["historique"])
    trick = list(state["pli"])
    player = state["joueur"]
    if candidate not in state["jouables"]:
        raise ValueError(f"Candidat illégal: {candidate!r}")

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
        for bot in bots:
            bot.historique = history
            bot.encheres = auctions
            bot.belote_declaree = None
        chosen = bots[player].jouer_carte(
            hands[player], legal, trick, contract, player, REGLES_STANDARD
        )
        if chosen not in legal:
            raise RuntimeError(
                f"V2 a joué illégalement {chosen!r} dans le rollout fermé."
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
    last_team = last_winner % 2
    points_eq[last_team] += REGLES_STANDARD["dix_de_der"]
    scores, _ = decompte(
        contract,
        points_eq,
        tricks_eq,
        belote_team,
        REGLES_STANDARD,
        der_equipe=last_team,
    )
    return scores


def _v2_scores(state, contract, auctions):
    player = state["joueur"]
    hand = state["mains"][player]
    trick = state["pli"]
    situation = encoder_situation_v2(
        hand, trick, state["historique"], contract, player,
        REGLES_STANDARD, auctions, belote_declaree=None,
    )
    defense_purgee = bool(situation[282] == 1.0)
    card_features = np.stack(
        [
            encoder_carte_v2(
                card, contract["atout"], hand, state["historique"], trick,
                defense_purgee,
            )
            for card in state["jouables"]
        ]
    )
    inputs = np.concatenate(
        (
            np.repeat(situation[None, :], len(state["jouables"]), axis=0),
            card_features,
        ),
        axis=1,
    )
    with torch.no_grad():
        scores = _WORKER_V2_MODEL(torch.from_numpy(inputs)).squeeze(1).numpy()
    return scores.astype(np.float32, copy=False)


def _same_equivalence_block(card_a, card_b, hand, atout):
    rank_a, suit_a = card_a
    rank_b, suit_b = card_b
    if suit_a != suit_b or points(card_a, atout) != points(card_b, atout):
        return False
    order = ORDRE_ATOUT if suit_a == atout else ORDRE_NON_ATOUT
    ordered_ranks = sorted(RANGS, key=order.__getitem__)
    index_a = ordered_ranks.index(rank_a)
    index_b = ordered_ranks.index(rank_b)
    low, high = sorted((index_a, index_b))
    return all(
        (rank, suit_a) in hand and points((rank, suit_a), atout) == points(card_a, atout)
        for rank in ordered_ranks[low + 1:high]
    )


def _equivalence_groups(cards, hand, atout):
    groups = []
    unassigned = set(cards)
    while unassigned:
        representative = next(card for card in cards if card in unassigned)
        group = [
            card for card in cards
            if card in unassigned
            and _same_equivalence_block(representative, card, hand, atout)
        ]
        if not group:
            group = [representative]
        groups.append(group)
        unassigned.difference_update(group)
    return groups


def _counterfactual_targets(state, contract, auctions, bots, belote_team):
    target_by_card = {}
    hand = state["mains"][state["joueur"]]
    for group in _equivalence_groups(
        state["jouables"], hand, contract["atout"]
    ):
        representative = group[0]
        final_scores = _finish_closed_game(
            state, representative, contract, auctions, bots, belote_team
        )
        team = state["joueur"] % 2
        target = (final_scores[team] - final_scores[1 - team]) / 100.0
        for card in group:
            target_by_card[card] = target
    return np.asarray(
        [target_by_card[card] for card in state["jouables"]],
        dtype=np.float32,
    )


def _generate_active_deal(deal_id, attempt_seed, bots):
    rng = random.Random(attempt_seed)
    hands = _distribuer(rng)
    dealer = deal_id % 4
    random.seed(attempt_seed + 1_000_003)
    _reset_bots(bots)
    contract = phase_annonces(
        [list(hand) for hand in hands],
        dealer,
        bots,
        REGLES_STANDARD,
        afficher=False,
    )
    if contract is None:
        return None

    auctions = list(bots[(dealer + 1) % 4].encheres)
    for bot in bots:
        bot.encheres = auctions
    state = _first_trick_snapshots(hands, dealer, contract, auctions, bots)
    if state is None:
        raise RuntimeError("Aucune décision non forcée au premier pli.")

    belote_team = equipe_belote(hands, contract["atout"])
    features = encoder_pli1_pro(
        state["mains"][state["joueur"]],
        state["pli"],
        auctions,
        contract,
        state["joueur"],
        state["jouables"],
        REGLES_STANDARD,
    )
    scores_v2 = _v2_scores(state, contract, auctions)
    targets = _counterfactual_targets(
        state, contract, auctions, bots, belote_team
    )
    if not (
        features.shape == (len(state["jouables"]), DIM_PLI1)
        and scores_v2.shape == targets.shape == (len(state["jouables"]),)
    ):
        raise RuntimeError("Dimensions incohérentes dans un exemple Pli1Pro.")

    count = len(state["jouables"])
    return {
        "features": features.astype(np.float16),
        "targets": targets,
        "v2_scores": scores_v2,
        "decision_ids": np.full(count, deal_id, dtype=np.int64),
        "deal_ids": np.full(count, deal_id, dtype=np.int64),
        "is_lead": np.full(count, state["is_lead"], dtype=np.bool_),
        "is_coinched": np.full(
            count, contract.get("coinche", 0) > 0, dtype=np.bool_
        ),
        "contract_value": np.full(
            count, contract["valeur"], dtype=np.int16
        ),
        "chosen_v2": np.asarray(
            [card == state["choix_v2"] for card in state["jouables"]],
            dtype=np.bool_,
        ),
    }


def _generate_chunk(task):
    chunk_id, deal_start, active_goal, seed, seed_stride, output_dir, tag = task
    bots = _WORKER_BOTS
    if bots is None or _WORKER_V2_MODEL is None:
        raise RuntimeError("Worker non initialisé.")
    batches = {
        name: []
        for name in (
            "features", "targets", "v2_scores", "decision_ids", "deal_ids",
            "is_lead", "is_coinched", "contract_value", "chosen_v2",
        )
    }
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
        sample = _generate_active_deal(deal_id, attempt_seed, bots)
        attempts += 1
        if sample is None:
            continue
        active += 1
        for name, value in sample.items():
            batches[name].append(value)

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
    seed_stride = 1_000_000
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
    paths = []
    active = 0
    attempts = 0
    rows = 0
    next_report = 10_000
    started = time.perf_counter()
    futures = [executor.submit(_generate_chunk, task) for task in tasks]
    for future in concurrent.futures.as_completed(futures):
        path, count, tried, row_count = future.result()
        paths.append(path)
        active += count
        attempts += tried
        rows += row_count
        if active >= next_report or active == nb_deals:
            elapsed = time.perf_counter() - started
            rate = active / max(elapsed, 1e-9)
            print(
                f"{tag}: {active:,}/{nb_deals:,} donnes actives "
                f"({rate:.2f} donnes/s, {elapsed:.1f} s)",
                flush=True,
            )
            next_report += 10_000
    elapsed = time.perf_counter() - started
    return {
        "paths": sorted(paths),
        "active_deals": active,
        "attempts": attempts,
        "rows": rows,
        "elapsed_seconds": elapsed,
        "deals_per_second": active / max(elapsed, 1e-9),
    }


def _load_shards(paths):
    names = (
        "features", "targets", "v2_scores", "decision_ids", "deal_ids",
        "is_lead", "is_coinched", "contract_value", "chosen_v2",
    )
    parts = {name: [] for name in names}
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            for name in names:
                parts[name].append(shard[name])
    return {name: np.concatenate(items, axis=0) for name, items in parts.items()}


def _validate_data(data, expected_deals=None):
    count = len(data["targets"])
    required = (
        "features", "targets", "v2_scores", "decision_ids", "deal_ids",
        "is_lead", "is_coinched", "contract_value", "chosen_v2",
    )
    missing = [name for name in required if name not in data]
    if missing:
        raise ValueError(f"Dataset incomplet, tableaux absents: {missing}")
    if data["features"].shape != (count, DIM_PLI1):
        raise ValueError(f"Dimensions de features invalides: {data['features'].shape}")
    if data["features"].dtype != np.float16:
        raise ValueError("Le cache doit stocker features en float16.")
    for name in required[1:]:
        if len(data[name]) != count:
            raise ValueError(f"Longueur incohérente pour {name}.")
    if data["targets"].dtype != np.float32 or data["v2_scores"].dtype != np.float32:
        raise ValueError("targets et v2_scores doivent être en float32.")
    if expected_deals is not None:
        unique_deals = np.unique(data["deal_ids"])
        if len(unique_deals) != expected_deals:
            raise ValueError(
                f"Cache attendu: {expected_deals} donnes, "
                f"trouvé {len(unique_deals)}."
            )
    if not all(
        np.all(np.isfinite(data[name]))
        for name in ("features", "targets", "v2_scores")
    ):
        raise ValueError("Le dataset contient des valeurs non finies.")
    decision_ids, inverse, candidate_counts = np.unique(
        data["decision_ids"], return_inverse=True, return_counts=True
    )
    invalid_counts = np.flatnonzero(
        (candidate_counts < 2) | (candidate_counts > _MAX_CANDIDATES)
    )
    if len(invalid_counts):
        index = int(invalid_counts[0])
        raise ValueError(
            f"Décision {decision_ids[index]}: nombre de candidats invalide "
            f"({candidate_counts[index]})."
        )
    chosen_counts = np.bincount(
        inverse,
        weights=data["chosen_v2"].astype(np.int8),
        minlength=len(decision_ids),
    )
    if np.any(chosen_counts != 1):
        index = int(np.flatnonzero(chosen_counts != 1)[0])
        raise ValueError(
            f"Décision {decision_ids[index]}: choix V2 non unique."
        )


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
            input_dim=np.asarray(DIM_PLI1, dtype=np.int16),
        )
    temporary.replace(path)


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
        if int(archive["input_dim"]) != DIM_PLI1:
            raise ValueError("Dimension d'entrée du cache incompatible.")
        data = {
            name: archive[name]
            for name in (
                "features", "targets", "v2_scores", "decision_ids", "deal_ids",
                "is_lead", "is_coinched", "contract_value", "chosen_v2",
            )
        }
    _validate_data(data, expected_deals)
    return data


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
    return numerator / denominator if denominator > 1e-12 else 0.25


def _padded_batch(data, groups):
    size = len(groups)
    features = np.zeros((size, _MAX_CANDIDATES, DIM_PLI1), dtype=np.float32)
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


def _centered_mse(predictions, targets, mask):
    counts = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    prediction_adv = (
        predictions
        - (predictions * mask).sum(dim=1, keepdim=True) / counts
    ) * mask
    target_adv = (
        targets - (targets * mask).sum(dim=1, keepdim=True) / counts
    ) * mask
    return (((prediction_adv - target_adv) ** 2) * mask).sum() / mask.sum()


def _train_epoch(model, optimizer, data, groups, batch_decisions, device, rng):
    model.train()
    order = rng.permutation(len(groups))
    total_loss = 0.0
    total_candidates = 0
    for start in range(0, len(order), batch_decisions):
        batch_groups = [groups[index] for index in order[start:start + batch_decisions]]
        x, y, v2, mask = _padded_batch(data, batch_groups)
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)
        v2 = torch.from_numpy(v2).to(device)
        mask = torch.from_numpy(mask).to(device)
        loss = _centered_mse(model(x, v2), y, mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        count = int(mask.sum().item())
        total_loss += float(loss.item()) * count
        total_candidates += count
    return total_loss / max(total_candidates, 1)


def _evaluate(model, data, groups, batch_decisions, device):
    model.eval()
    regrets_pro = []
    with torch.no_grad():
        for start in range(0, len(groups), batch_decisions):
            batch_groups = groups[start:start + batch_decisions]
            x, _, v2, _ = _padded_batch(data, batch_groups)
            predictions = model(
                torch.from_numpy(x).to(device),
                torch.from_numpy(v2).to(device),
            ).cpu().numpy()
            for index, rows in enumerate(batch_groups):
                count = len(rows)
                chosen = int(predictions[index, :count].argmax())
                targets = data["targets"][rows]
                regrets_pro.append(float(targets.max() - targets[chosen]))
    return np.asarray(regrets_pro, dtype=np.float64)


def _paired_summary(data, groups, model_regrets, selected_mask, label):
    selected = [
        (index, rows)
        for index, rows in enumerate(groups)
        if selected_mask(rows)
    ]
    if not selected:
        return None
    regret_pro = np.asarray([model_regrets[index] for index, _ in selected])
    regret_v2 = []
    for _, rows in selected:
        chosen = np.flatnonzero(data["chosen_v2"][rows])
        if len(chosen) != 1:
            raise RuntimeError("Choix V2 manquant ou multiple dans l'audit.")
        targets = data["targets"][rows]
        regret_v2.append(float(targets.max() - targets[int(chosen[0])]))
    regret_v2 = np.asarray(regret_v2, dtype=np.float64)
    difference = (regret_pro - regret_v2) * 100.0
    mean_diff = float(difference.mean())
    margin = (
        1.96 * float(difference.std(ddof=1)) / math.sqrt(len(difference))
        if len(difference) > 1 else 0.0
    )
    result = {
        "n": len(selected),
        "regret_v2": float(regret_v2.mean() * 100.0),
        "regret_pli1_pro": float(regret_pro.mean() * 100.0),
        "diff": mean_diff,
        "ci95": (mean_diff - margin, mean_diff + margin),
    }
    print(
        f"{label:<35} n={result['n']:>6,} | "
        f"regret V2 {result['regret_v2']:.3f} pt | "
        f"Pli1Pro {result['regret_pli1_pro']:.3f} pt | "
        f"Δ Pro−V2 {mean_diff:+.3f} ± {margin:.3f} pt (IC95 %)",
        flush=True,
    )
    return result


def _audit_validation(model, data, validation_rows, batch_decisions, device):
    groups = _decision_groups(data, validation_rows)
    regrets_pro = _evaluate(
        model, data, groups, batch_decisions, device
    )

    def metadata(rows, name):
        return data[name][rows[0]]

    metrics = {}
    criteria = [
        ("Global", lambda rows: len(rows) > 0),
        ("Entame seule", lambda rows: bool(metadata(rows, "is_lead"))),
        (
            "Contrats 80–100",
            lambda rows: (
                80 <= int(metadata(rows, "contract_value")) <= 100
            ),
        ),
        (
            "Contrats ≥110 ou coinchés",
            lambda rows: (
                int(metadata(rows, "contract_value")) >= 110
                or bool(metadata(rows, "is_coinched"))
            ),
        ),
        (
            "Contrats coinchés seuls",
            lambda rows: bool(metadata(rows, "is_coinched")),
        ),
    ]
    for label, criterion in criteria:
        metrics[label] = _paired_summary(
            data, groups, regrets_pro, criterion, label
        )
    return metrics


def _load_or_generate_data(
    cache_path, nb_deals, seed, workers, chunk_size, crash_test_deals,
    crash_test_only=False,
):
    cache_path = Path(cache_path)
    if cache_path.is_file():
        started = time.perf_counter()
        data = _load_cache(cache_path, nb_deals, seed)
        print(
            f"Cache chargé en {time.perf_counter() - started:.2f} s: "
            f"{len(np.unique(data['deal_ids'])):,} donnes actives, "
            f"{len(data['targets']):,} cartes candidates.",
            flush=True,
        )
        return data

    temp_root = tempfile.TemporaryDirectory(prefix="coinche_pli1_pro_")
    try:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_worker_init,
            initargs=(str(_BASE_DIR / FICHIER_V2_DEFAUT),),
        ) as executor:
            pilot_dir = Path(temp_root.name) / "pilot"
            pilot_dir.mkdir()
            pilot = _generate_parallel(
                executor,
                crash_test_deals,
                min(50, chunk_size),
                seed + 500_000_000,
                pilot_dir,
                "crash_test",
            )
            print(
                f"Crash-test: {pilot['active_deals']} donnes actives, "
                f"{pilot['deals_per_second']:.2f} donnes/s sur "
                f"{workers} workers; estimation pour {nb_deals:,}: "
                f"{nb_deals / max(pilot['deals_per_second'], 1e-9) / 3600:.2f} h.",
                flush=True,
            )
            if crash_test_only:
                return None

            full_dir = Path(temp_root.name) / "full"
            full_dir.mkdir()
            generated = _generate_parallel(
                executor,
                nb_deals,
                chunk_size,
                seed,
                full_dir,
                "train",
            )
        print(
            f"Génération terminée: {generated['active_deals']:,} donnes "
            f"actives, {generated['rows']:,} candidats, "
            f"{generated['attempts']:,} tentatives, "
            f"{generated['elapsed_seconds'] / 3600:.2f} h.",
            flush=True,
        )
        data = _load_shards(generated["paths"])
        order = np.argsort(data["deal_ids"], kind="stable")
        data = {name: values[order] for name, values in data.items()}
        _validate_data(data, nb_deals)
        _save_cache(cache_path, data, nb_deals, seed)
        print(
            f"Cache enregistré: {cache_path} "
            f"({cache_path.stat().st_size / (1024 ** 2):.1f} MiB).",
            flush=True,
        )
        return data
    finally:
        temp_root.cleanup()


def _case_data():
    return [
        {
            "number": 4,
            "player": 1,
            "main": [
                ("7", "♦"), ("R", "♦"), ("A", "♦"), ("10", "♠"),
                ("R", "♥"), ("A", "♥"), ("8", "♣"), ("A", "♣"),
            ],
            "contract": {
                "valeur": 120, "atout": "♦", "joueur": 2,
                "dernier_encherisseur": 0, "coinche": 1, "capot": False,
            },
            "auctions": [
                (1, "passe"), (2, (100, "♦")), (3, (110, "♣")),
                (0, (120, "♦")), (1, "coinche"),
            ],
        },
        {
            "number": 6,
            "player": 3,
            "main": [
                ("7", "♠"), ("R", "♠"), ("A", "♠"), ("7", "♥"),
                ("V", "♥"), ("V", "♦"), ("10", "♣"), ("A", "♣"),
            ],
            "contract": {
                "valeur": 130, "atout": "♠", "joueur": 2,
                "dernier_encherisseur": 0, "coinche": 1, "capot": False,
            },
            "auctions": [
                (3, "passe"), (0, "passe"), (1, (80, "♦")),
                (2, (110, "♠")), (3, (120, "♦")), (0, (130, "♠")),
                (1, "passe"), (2, "passe"), (3, "coinche"),
            ],
        },
    ]


def _qualitative_audit(model_path):
    print("\n=== Contrôle qualitatif: cas d'audit 4 et 6 ===", flush=True)
    for case in _case_data():
        bot = JoueurPli1Pro(fichier_pli1_pro=str(model_path))
        bot.encheres = list(case["auctions"])
        v2 = JoueurIA_V2()
        v2.encheres = list(case["auctions"])
        legal = cartes_jouables(
            case["main"], [], case["contract"]["atout"],
            case["player"], REGLES_STANDARD,
        )
        v2_choice = v2.jouer_carte(
            case["main"], legal, [], case["contract"], case["player"],
            REGLES_STANDARD,
        )
        pro_choice = bot.jouer_carte(
            case["main"], legal, [], case["contract"], case["player"],
            REGLES_STANDARD,
        )
        scores = bot.last_scores
        print(
            f"\nExemple {case['number']} — contrat "
            f"{case['contract']['valeur']} {case['contract']['atout']} "
            f"coinché, J{case['player']}: V2={v2_choice[0]}{v2_choice[1]}, "
            f"Pli1Pro={pro_choice[0]}{pro_choice[1]}"
        )
        print("  Top 3 V2:")
        for index in np.argsort(scores["v2"])[-3:][::-1]:
            card = scores["cards"][int(index)]
            print(f"    {card[0]}{card[1]}  score={scores['v2'][index]:+.6f}")
        print("  Top 3 Pli1Pro:")
        for index in np.argsort(scores["pli1_pro"])[-3:][::-1]:
            card = scores["cards"][int(index)]
            print(
                f"    {card[0]}{card[1]}  "
                f"score={scores['pli1_pro'][index]:+.6f}"
            )


def _reset_match_bot(bot):
    bot.historique = []
    bot.encheres = []
    bot.belote_declaree = None
    bot.last_scores = None


def _duel_worker_init(model_path):
    torch.set_num_threads(1)
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Modèle Pli1Pro introuvable: {model_path}")


def _play_mirror_chunk(task):
    indices, seed_base, model_path = task
    bots_pro = [
        JoueurPli1Pro(fichier_pli1_pro=model_path),
        JoueurPli1Pro(fichier_pli1_pro=model_path),
    ]
    bots_v2 = [JoueurIA_V2(), JoueurIA_V2()]
    reports = []
    for index in indices:
        hands = _distribuer(random.Random(seed_base + index))
        donor = index % 4
        for bot in (*bots_pro, *bots_v2):
            _reset_match_bot(bot)
        random.seed(seed_base + 2 * index)
        outbound = jouer_donne(
            donor,
            [bots_pro[0], bots_v2[0], bots_pro[1], bots_v2[1]],
            dict(REGLES_STANDARD),
            mains=hands,
        )
        margin_outbound = (
            0 if outbound is None
            else outbound["scores"][0] - outbound["scores"][1]
        )
        for bot in (*bots_pro, *bots_v2):
            _reset_match_bot(bot)
        random.seed(seed_base + 2 * index + 1)
        returned = jouer_donne(
            donor,
            [bots_v2[0], bots_pro[0], bots_v2[1], bots_pro[1]],
            dict(REGLES_STANDARD),
            mains=hands,
        )
        margin_return = (
            0 if returned is None
            else returned["scores"][1] - returned["scores"][0]
        )
        result = outbound if outbound is not None else returned
        contract = None if result is None else dict(result["contrat"])
        reports.append(
            {
                "deal_id": index,
                "margin": (margin_outbound + margin_return) / 2.0,
                "contract": contract,
            }
        )
    return reports


def _duel_ci(values):
    if not values:
        return 0.0, 0.0
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, 1.96 * std / math.sqrt(len(values))


def _print_duel_category(reports, label, predicate):
    selected = [
        report for report in reports
        if predicate(report["contract"])
    ]
    values = [report["margin"] for report in selected]
    if not values:
        print(f"{label}: aucune donne", flush=True)
        return
    mean, ci = _duel_ci(values)
    wins = sum(value > 0 for value in values)
    losses = sum(value < 0 for value in values)
    draws = len(values) - wins - losses
    print(
        f"{label:<34} n={len(values):>4} | "
        f"{mean:+.2f} ± {ci:.2f} pts (IC95 %) | "
        f"W/L/D {wins}/{losses}/{draws}",
        flush=True,
    )


def _grand_mirror_duel(model_path, nb_deals=3000, seed_base=10000, workers=None):
    worker_count = min(8, os.cpu_count() or 4) if workers is None else workers
    tasks = [
        (
            list(range(start, min(start + 5, nb_deals))),
            seed_base,
            str(model_path),
        )
        for start in range(0, nb_deals, 5)
    ]
    reports = []
    started = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=mp.get_context("spawn"),
        initializer=_duel_worker_init,
        initargs=(str(model_path),),
    ) as executor:
        futures = [executor.submit(_play_mirror_chunk, task) for task in tasks]
        done = 0
        for future in concurrent.futures.as_completed(futures):
            reports.extend(future.result())
            done += len(future.result())
            if done % 100 == 0 or done >= nb_deals:
                print(f"Duel miroir: {min(done, nb_deals):,}/{nb_deals:,}", flush=True)
    elapsed = time.perf_counter() - started
    reports.sort(key=lambda result: result["deal_id"])
    print(
        f"\n=== Grand duel miroir: {nb_deals:,} donnes, "
        f"{2 * nb_deals:,} manches, seed_base={seed_base} ===",
        flush=True,
    )
    _print_duel_category(
        reports,
        "Global",
        lambda contract: contract is None or contract["valeur"] >= 0,
    )
    _print_duel_category(
        reports,
        "Contrats 80–100",
        lambda contract: (
            contract is not None
            and 80 <= contract["valeur"] <= 100
        ),
    )
    _print_duel_category(
        reports,
        "Contrats ≥110 ou coinchés",
        lambda contract: contract is not None and (
            contract["valeur"] >= 110 or contract.get("coinche", 0) > 0
        ),
    )
    _print_duel_category(
        reports,
        "Contrats coinchés seuls",
        lambda contract: (
            contract is not None and contract.get("coinche", 0) > 0
        ),
    )
    print(f"Temps total duel: {elapsed:.1f} s ({worker_count} workers).", flush=True)
    return reports


def entrainer(
    dataset_cache=_DATASET_DEFAULT,
    output_model=_MODEL_DEFAULT,
    nb_deals=_NB_DEALS,
    seed=_SEED,
    workers=None,
    chunk_size=256,
    crash_test_deals=500,
    batch_decisions=512,
    epochs=15,
    crash_test_only=False,
    skip_duel=False,
):
    if min(nb_deals, chunk_size, crash_test_deals, batch_decisions, epochs) < 1:
        raise ValueError("Les tailles et nombres d'epochs doivent être positifs.")
    worker_count = min(8, os.cpu_count() or 4) if workers is None else workers
    if not 1 <= worker_count <= 8:
        raise ValueError("Le nombre de workers doit être compris entre 1 et 8.")
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS est indisponible; l'entraînement demandé doit s'exécuter sur GPU MPS."
        )
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if not _verifier_invariance_rotation():
        raise RuntimeError("Le test d'invariance de rotation a échoué.")
    print(
        f"Canonisation vérifiée bit à bit; DIM_PLI1={DIM_PLI1} "
        "(202 situation + 48 candidat).",
        flush=True,
    )

    data = _load_or_generate_data(
        dataset_cache,
        nb_deals,
        seed,
        worker_count,
        chunk_size,
        crash_test_deals,
        crash_test_only,
    )
    if crash_test_only:
        return None

    unique_deals = np.unique(data["deal_ids"])
    validation_count = int(round(nb_deals * 0.04))
    if validation_count != 10_000 and nb_deals == 250_000:
        raise RuntimeError("Le split attendu doit être 240 000/10 000.")
    validation_deals = np.random.default_rng(seed).choice(
        unique_deals, size=validation_count, replace=False
    )
    validation_rows = np.isin(data["deal_ids"], validation_deals)
    train_groups = _decision_groups(data, ~validation_rows)
    validation_groups = _decision_groups(data, validation_rows)
    if len(train_groups) != nb_deals - validation_count or len(validation_groups) != validation_count:
        raise RuntimeError(
            f"Split strict invalide: {len(train_groups)} train / "
            f"{len(validation_groups)} validation."
        )

    scale_init = _initial_scale(data, train_groups)
    device = torch.device("mps")
    model = ModelePli1Pro(scale_init=scale_init).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=2e-3
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    output_model = Path(output_model)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    best_regret = math.inf
    best_epoch = 0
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
        )
        val_regrets = _evaluate(
            model,
            data,
            validation_groups,
            batch_decisions,
            device,
        )
        val_regret = float(val_regrets.mean())
        scheduler.step()
        if val_regret < best_regret:
            best_regret = val_regret
            best_epoch = epoch
            temporary = output_model.with_name(output_model.name + ".tmp")
            torch.save(
                {
                    "model_state_dict": {
                        name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()
                    },
                    "input_dim": DIM_PLI1,
                    "scale_init": scale_init,
                    "epoch": epoch,
                    "validation_regret": best_regret,
                    "target": "closed_decompte_net_margin",
                    "seed": seed,
                },
                temporary,
            )
            temporary.replace(output_model)
        print(
            f"Epoch {epoch:02d}/{epochs} — loss {train_loss:.6f}, "
            f"regret validation {val_regret * 100.0:.3f} pt, "
            f"scale_v2 {model.scale_v2.item():.6g}, "
            f"lr {scheduler.get_last_lr()[0]:.2e}",
            flush=True,
        )

    checkpoint = torch.load(output_model, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    print(
        f"Meilleur epoch {best_epoch}, regret validation "
        f"{best_regret * 100.0:.3f} pt; modèle sauvegardé: {output_model}",
        flush=True,
    )
    audit = _audit_validation(
        model, data, validation_rows, batch_decisions, device
    )
    _qualitative_audit(output_model)
    duel = None if skip_duel else _grand_mirror_duel(output_model)
    return {
        "model": str(output_model),
        "best_epoch": best_epoch,
        "best_validation_regret": best_regret,
        "validation_audit": audit,
        "duel": duel,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-cache",
        default=str(_DATASET_DEFAULT),
        help="Cache NPZ du dataset (défaut: dataset_pli1_pro_250k.npz).",
    )
    parser.add_argument(
        "--output-model",
        default=str(_MODEL_DEFAULT),
        help="Checkpoint du modèle Pli1Pro.",
    )
    parser.add_argument("--nb-donnes", type=int, default=_NB_DEALS)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--crash-test", type=int, default=500)
    parser.add_argument("--crash-test-only", action="store_true")
    parser.add_argument("--skip-duel", action="store_true")
    args = parser.parse_args()
    entrainer(
        dataset_cache=args.dataset_cache,
        output_model=args.output_model,
        nb_deals=args.nb_donnes,
        workers=args.workers,
        chunk_size=args.chunk_size,
        crash_test_deals=args.crash_test,
        crash_test_only=args.crash_test_only,
        skip_duel=args.skip_duel,
    )


if __name__ == "__main__":
    main()
