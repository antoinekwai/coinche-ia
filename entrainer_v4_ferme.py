"""Closed-information counterfactual training and benchmarks for V4."""

import argparse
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

from bench_clean import _distribuer, _reset_bot, bench_miroir
from bot_hybride_cpp import BotHybrideCPP
from bot_mc_ia_v6 import BotMCIAv6
from ia_encodage_v2 import encoder_carte_v2
from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2, charger_v2
from ia_v4_residuel import (
    ModeleV4Residuel,
    JoueurV4Residuel,
    _centered_loss,
    _decision_groups,
    _evaluate,
    _initial_scale,
    _padded_batch,
    _train_epoch,
)
from moteur import (
    COULEURS,
    RANGS,
    cartes_jouables,
    decompte,
    equipe_belote,
    gagnant_pli,
)
from montecarlo import bilan_passe, contrat_reussi
from partie import jouer_donne, phase_annonces
from regles import REGLES_STANDARD
from ia_v4_plis1_2 import encoder_situation_v4


_BASE_DIR = Path(__file__).resolve().parent
_DATASET_PATH = _BASE_DIR / "dataset_v4_ferme.npz"
_MODEL_PATH = _BASE_DIR / "ia_v4_ferme.pt"
_WORKER_BOTS = None
_WORKER_V2_MODEL = None
_CARD_COUNT = 496
_MAX_CANDIDATES = 8
_SEED = 20261204


def _worker_state():
    global _WORKER_BOTS, _WORKER_V2_MODEL
    torch.set_num_threads(1)
    if _WORKER_BOTS is None:
        _WORKER_BOTS = [
            JoueurIA_V2(fichier=FICHIER_V2_DEFAUT)
            for _ in range(4)
        ]
        _WORKER_V2_MODEL = charger_v2(FICHIER_V2_DEFAUT).cpu().eval()
    return _WORKER_BOTS, _WORKER_V2_MODEL


def _reset_v2_bots(bots, auctions=None):
    for bot in bots:
        bot.historique = []
        bot.encheres = [] if auctions is None else list(auctions)
        bot.belote_declaree = None


def _simulate_first_two_tricks(mains, donneur, contract, auctions, bots, rng):
    hands = [list(hand) for hand in mains]
    history = []
    leader = (donneur + 1) % 4
    decisions = {1: [], 2: []}

    for trick_number in (1, 2):
        trick = []
        for offset in range(4):
            player = (leader + offset) % 4
            legal = cartes_jouables(
                hands[player], trick, contract["atout"], player,
                REGLES_STANDARD,
            )
            for bot in bots:
                bot.historique = history
                bot.encheres = list(auctions)
                bot.belote_declaree = None
            card = bots[player].jouer_carte(
                hands[player], legal, trick, contract, player,
                REGLES_STANDARD,
            )
            if card not in legal:
                raise RuntimeError(
                    f"V2 a joué illégalement {card} au pli {trick_number}"
                )
            if len(legal) >= 2:
                decisions[trick_number].append(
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

    if not decisions[1] or not decisions[2]:
        raise RuntimeError("Décision non forcée absente au pli 1 ou au pli 2")
    return decisions


def _finish_closed_game(state, candidate, contract, auctions, bots, belote_team):
    hands = [list(hand) for hand in state["mains"]]
    history = list(state["historique"])
    trick = list(state["pli"])
    player = state["joueur"]
    if candidate not in state["jouables"]:
        raise ValueError(f"Candidat illégal: {candidate}")

    hands[player].remove(candidate)
    trick.append((player, candidate))
    history.append((player, candidate))
    if len(trick) == 4:
        last_winner = gagnant_pli(trick, contract["atout"])[0]
        trick = []
        player = last_winner
    else:
        last_winner = None
        player = (player + 1) % 4

    while len(history) < 32:
        legal = cartes_jouables(
            hands[player], trick, contract["atout"], player, REGLES_STANDARD
        )
        for bot in bots:
            bot.historique = history
            bot.encheres = list(auctions)
            bot.belote_declaree = None
        card = bots[player].jouer_carte(
            hands[player], legal, trick, contract, player, REGLES_STANDARD
        )
        if card not in legal:
            raise RuntimeError(
                f"V2 a joué illégalement {card} pendant la simulation fermée"
            )
        hands[player].remove(card)
        trick.append((player, card))
        history.append((player, card))
        if len(trick) == 4:
            last_winner = gagnant_pli(trick, contract["atout"])[0]
            trick = []
            player = last_winner
        else:
            player = (player + 1) % 4

    if len(history) != 32 or last_winner is None:
        raise RuntimeError("La simulation fermée n'a pas terminé les 8 plis")
    points_eq, tricks_eq = bilan_passe(history, contract["atout"])
    points_eq[last_winner % 2] += REGLES_STANDARD["dix_de_der"]
    attack = contract["joueur"] % 2
    success = contrat_reussi(
        contract,
        points_eq[attack],
        tricks_eq[attack],
        belote_team == attack,
        REGLES_STANDARD,
    )
    final_scores, exact_success = decompte(
        contract,
        points_eq,
        tricks_eq,
        belote_team,
        REGLES_STANDARD,
        der_equipe=last_winner % 2,
    )
    if success != exact_success:
        raise RuntimeError("contrat_reussi et decompte divergent")
    return final_scores, success, points_eq, tricks_eq


def _features_and_v2_scores(state, contract, auctions, v2_model):
    player = state["joueur"]
    hand = state["mains"][player]
    history = state["historique"]
    trick = state["pli"]
    situation = encoder_situation_v4(
        hand, trick, history, contract, player, REGLES_STANDARD, auctions,
        belote_declaree=None,
    )
    defense_purgee = bool(situation[282])
    card_features = np.stack(
        [
            encoder_carte_v2(
                card, contract["atout"], hand, history, trick,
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
    v2_features = np.concatenate(
        (features[:, :290], features[:, 462:496]), axis=1
    )
    if features.shape != (len(state["jouables"]), _CARD_COUNT):
        raise RuntimeError(f"Encodage V4 fermé invalide: {features.shape}")
    with torch.no_grad():
        scores = v2_model(
            torch.from_numpy(v2_features)
        ).squeeze(1).numpy()
    return features, scores


def _counterfactual_targets(
    state, contract, camp_att, auctions, bots, belote_team,
):
    outputs = []
    team = state["joueur"] % 2
    for candidate in state["jouables"]:
        final_scores, success, _, _ = _finish_closed_game(
            state, candidate, contract, auctions, bots, belote_team
        )
        delta_final = final_scores[team] - final_scores[1 - team]
        won = success if camp_att == team else not success
        signed_win = 1.0 if won else -1.0
        target = signed_win + 0.15 * max(
            -1.0, min(1.0, delta_final / 162.0)
        )
        outputs.append(target)
    return np.asarray(outputs, dtype=np.float32)


def _generer_lot_donnes(task):
    chunk_id, deal_start, active_goal, seed, output_dir = task
    bots, v2_model = _worker_state()
    feature_batches = []
    target_batches = []
    score_batches = []
    deal_batches = []
    decision_batches = []
    ply_batches = []
    chosen_batches = []
    accepted = 0
    attempts = 0
    started = time.perf_counter()
    max_attempts = max(100, active_goal * 20)

    while accepted < active_goal:
        if attempts >= max_attempts:
            raise RuntimeError(
                f"Lot {chunk_id}: {accepted}/{active_goal} donnes actives "
                f"après {attempts} tentatives"
            )
        attempt_seed = seed + attempts
        rng = random.Random(attempt_seed)
        hands = _distribuer(rng)
        deal_id = deal_start + accepted
        dealer = deal_id % 4
        random.seed(attempt_seed + 1_000_000)
        attempts += 1

        _reset_v2_bots(bots)
        contract = phase_annonces(
            [list(hand) for hand in hands],
            dealer,
            bots,
            REGLES_STANDARD,
            afficher=False,
        )
        if contract is None:
            continue
        auctions = list(bots[(dealer + 1) % 4].encheres)
        decisions = _simulate_first_two_tricks(
            hands, dealer, contract, auctions, bots, rng
        )
        belote_team = equipe_belote(hands, contract["atout"])
        camp_att = contract["joueur"] % 2

        for trick_number in (1, 2):
            state = rng.choice(decisions[trick_number])
            features, scores_v2 = _features_and_v2_scores(
                state, contract, auctions, v2_model
            )
            targets = _counterfactual_targets(
                state, contract, camp_att, auctions, bots, belote_team
            )
            if targets.shape != (len(state["jouables"]),):
                raise RuntimeError("Nombre de cibles contrefactuelles incorrect")
            chosen = np.zeros(len(state["jouables"]), dtype=np.bool_)
            chosen[state["jouables"].index(state["choix_v2"])] = True
            count = len(state["jouables"])
            feature_batches.append(features)
            target_batches.append(targets)
            score_batches.append(scores_v2.astype(np.float32, copy=False))
            deal_batches.append(np.full(count, deal_id, dtype=np.int32))
            decision_batches.append(
                np.full(
                    count, deal_id * 2 + trick_number - 1, dtype=np.int64
                )
            )
            ply_batches.append(np.full(count, trick_number, dtype=np.uint8))
            chosen_batches.append(chosen)
        accepted += 1

    data = {
        "features": np.concatenate(feature_batches, axis=0).astype(
            np.float32, copy=False
        ),
        "targets": np.concatenate(target_batches).astype(
            np.float32, copy=False
        ),
        "v2_scores": np.concatenate(score_batches).astype(
            np.float32, copy=False
        ),
        "deal_ids": np.concatenate(deal_batches),
        "decision_ids": np.concatenate(decision_batches),
        "plies": np.concatenate(ply_batches),
        "chosen": np.concatenate(chosen_batches),
    }
    shard_path = Path(output_dir) / f"ferme_{chunk_id:05d}.npz"
    np.savez(shard_path, **data)
    elapsed = time.perf_counter() - started
    return (
        chunk_id,
        str(shard_path),
        accepted,
        attempts,
        accepted * 2,
        len(data["targets"]),
        elapsed,
    )


def _make_tasks(nb_donnes, chunk_size, seed, output_dir, deal_offset=0):
    tasks = []
    offset = 0
    chunk_id = 0
    while offset < nb_donnes:
        count = min(chunk_size, nb_donnes - offset)
        tasks.append(
            (
                chunk_id,
                deal_offset + offset,
                count,
                seed + chunk_id * 1_000_003,
                str(output_dir),
            )
        )
        offset += count
        chunk_id += 1
    return tasks


def _generer_parallel(
    pool, nb_donnes, chunk_size, seed, output_dir, prefix, deal_offset=0,
):
    tasks = _make_tasks(
        nb_donnes, chunk_size, seed, output_dir, deal_offset=deal_offset
    )
    paths = []
    completed = 0
    total_attempts = 0
    total_decisions = 0
    total_rows = 0
    started = time.perf_counter()
    for result in pool.imap_unordered(
        _generer_lot_donnes, tasks, chunksize=1
    ):
        _, path, accepted, attempts, decisions, rows, _ = result
        paths.append(path)
        completed += accepted
        total_attempts += attempts
        total_decisions += decisions
        total_rows += rows
        if completed % 1000 == 0 or completed == nb_donnes:
            elapsed = time.perf_counter() - started
            print(
                f"{prefix}: {completed}/{nb_donnes} donnes actives "
                f"({completed / max(elapsed, 1e-9):.2f} donnes/s, "
                f"{elapsed:.1f} s)",
                flush=True,
            )
    elapsed = time.perf_counter() - started
    return {
        "paths": paths,
        "active_deals": completed,
        "attempts": total_attempts,
        "decisions": total_decisions,
        "rows": total_rows,
        "elapsed_seconds": elapsed,
        "deals_per_second": completed / max(elapsed, 1e-9),
    }


def _load_shards(paths):
    names = (
        "features",
        "targets",
        "v2_scores",
        "deal_ids",
        "decision_ids",
        "plies",
        "chosen",
    )
    parts = {name: [] for name in names}
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            for name in names:
                parts[name].append(shard[name])
    return {
        name: np.concatenate(arrays, axis=0)
        for name, arrays in parts.items()
    }


def _save_cache(path, data, nb_donnes, seed):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("wb") as stream:
        np.savez(
            stream,
            **data,
            dataset_version=np.asarray(1, dtype=np.int16),
            nb_donnes=np.asarray(nb_donnes, dtype=np.int32),
            seed=np.asarray(seed, dtype=np.int64),
        )
    temporary_path.replace(path)


def _load_cache(path, expected_deals, expected_seed):
    names = (
        "features",
        "targets",
        "v2_scores",
        "deal_ids",
        "decision_ids",
        "plies",
        "chosen",
    )
    with np.load(path, allow_pickle=False) as archive:
        if int(archive["dataset_version"]) != 1:
            raise ValueError(f"Version de cache inconnue: {path}")
        if (int(archive["nb_donnes"]), int(archive["seed"])) != (
            expected_deals,
            expected_seed,
        ):
            raise ValueError(
                f"Le cache {path} ne correspond pas à "
                f"{expected_deals} donnes / seed {expected_seed}"
            )
        missing = [name for name in names if name not in archive]
        if missing:
            raise ValueError(f"Cache incomplet: tableaux manquants {missing}")
        data = {name: archive[name] for name in names}
    count = len(data["targets"])
    if data["features"].shape != (count, _CARD_COUNT):
        raise ValueError(f"Features invalides: {data['features'].shape}")
    if any(len(data[name]) != count for name in names[1:]):
        raise ValueError("Tailles incohérentes dans le cache")
    if not np.all(np.isfinite(data["features"])) or not all(
        np.all(np.isfinite(data[name]))
        for name in ("targets", "v2_scores")
    ):
        raise ValueError("Le cache contient des valeurs non finies")
    return data


def _audit_validation(model, data, validation_rows, batch_decisions, device):
    groups = _decision_groups(data, validation_rows)
    _, _, prediction_groups = _evaluate(
        model,
        data,
        data["v2_scores"],
        groups,
        batch_decisions,
        device,
        nn.SmoothL1Loss(beta=0.3, reduction="none"),
    )
    metrics = {}
    per_trick = {
        1: {"V4": [], "V2": [], "top1_v4": [], "top1_v2": []},
        2: {"V4": [], "V2": [], "top1_v4": [], "top1_v2": []},
    }
    for rows, predicted in zip(groups, prediction_groups):
        trick_number = int(data["plies"][rows[0]])
        targets = data["targets"][rows]
        selected_v4 = int(predicted.argmax())
        v2_choices = np.flatnonzero(data["chosen"][rows])
        if len(v2_choices) != 1:
            raise RuntimeError(
                f"La décision {data['decision_ids'][rows[0]]} n'a pas "
                "exactement un choix V2"
            )
        selected_v2 = int(v2_choices[0])
        best = float(targets.max())
        per_trick[trick_number]["V4"].append(
            best - float(targets[selected_v4])
        )
        per_trick[trick_number]["V2"].append(
            best - float(targets[selected_v2])
        )
        per_trick[trick_number]["top1_v4"].append(
            targets[selected_v4] >= best - 1e-4
        )
        per_trick[trick_number]["top1_v2"].append(
            targets[selected_v2] >= best - 1e-4
        )

    all_differences = []
    for trick_number in (1, 2):
        regrets_v4 = np.asarray(
            per_trick[trick_number]["V4"], dtype=np.float64
        )
        regrets_v2 = np.asarray(
            per_trick[trick_number]["V2"], dtype=np.float64
        )
        differences = regrets_v4 - regrets_v2
        margin = (
            1.96 * differences.std(ddof=1) / math.sqrt(len(differences))
            if len(differences) > 1 else 0.0
        )
        ci = (float(differences.mean() - margin),
              float(differences.mean() + margin))
        metrics[trick_number] = {
            "top1_v4": float(np.mean(per_trick[trick_number]["top1_v4"])),
            "top1_v2": float(np.mean(per_trick[trick_number]["top1_v2"])),
            "regret_v4": float(regrets_v4.mean()),
            "regret_v2": float(regrets_v2.mean()),
            "regret_diff_ci95": ci,
        }
        all_differences.extend(differences.tolist())
        print(
            f"  Pli {trick_number} ({len(differences)} décisions): "
            f"Top-1 V4_ferme {100*metrics[trick_number]['top1_v4']:.2f}% ; "
            f"V2 {100*metrics[trick_number]['top1_v2']:.2f}% ; "
            f"regret V4_ferme {regrets_v4.mean():.5f} ; "
            f"V2 {regrets_v2.mean():.5f} ; "
            f"V4_ferme−V2 IC95% [{ci[0]:.5f}, {ci[1]:.5f}]",
            flush=True,
        )

    all_differences = np.asarray(all_differences, dtype=np.float64)
    margin = (
        1.96 * all_differences.std(ddof=1) / math.sqrt(len(all_differences))
        if len(all_differences) > 1 else 0.0
    )
    metrics["global_regret_diff"] = float(all_differences.mean())
    metrics["global_regret_diff_ci95"] = (
        metrics["global_regret_diff"] - margin,
        metrics["global_regret_diff"] + margin,
    )
    print(
        f"  Global regret V4_ferme−V2: "
        f"{metrics['global_regret_diff']:+.5f}, IC95% "
        f"[{metrics['global_regret_diff_ci95'][0]:+.5f}, "
        f"{metrics['global_regret_diff_ci95'][1]:+.5f}]",
        flush=True,
    )
    return metrics


def _load_or_generate_data(
    cache_path, nb_donnes, seed, workers, chunk_size, crash_test_donnes,
):
    cache_path = Path(cache_path)
    if cache_path.exists():
        started = time.perf_counter()
        data = _load_cache(cache_path, nb_donnes, seed)
        print(
            f"Cache rechargé en {time.perf_counter()-started:.2f} s: "
            f"{len(np.unique(data['deal_ids']))} donnes, "
            f"{len(data['targets'])} cartes candidates.",
            flush=True,
        )
        return data, {"from_cache": True, "active_deals": nb_donnes}

    temp_root = tempfile.TemporaryDirectory(prefix="coinche_v4_ferme_")
    try:
        context = mp.get_context("spawn")
        with context.Pool(processes=workers) as pool:
            crash = _generer_parallel(
                pool,
                crash_test_donnes,
                max(1, min(25, chunk_size)),
                seed + 10_000_000,
                temp_root.name,
                "crash_test",
                deal_offset=1_000_000,
            )
            for path in crash["paths"]:
                Path(path).unlink(missing_ok=True)
            print(
                f"Crash-test: {crash['active_deals']} donnes actives, "
                f"{crash['deals_per_second']:.2f} donnes/s, "
                f"{crash['decisions']} décisions, {crash['rows']} paires, "
                f"{workers} workers.",
                flush=True,
            )
            generated = _generer_parallel(
                pool,
                nb_donnes,
                chunk_size,
                seed,
                temp_root.name,
                "train",
            )
        print(
            f"Génération complète: {generated['active_deals']} donnes, "
            f"{generated['decisions']} décisions, {generated['rows']} "
            f"candidats en {generated['elapsed_seconds']:.1f} s "
            f"({generated['deals_per_second']:.2f} donnes/s).",
            flush=True,
        )
        data = _load_shards(generated["paths"])
        _save_cache(cache_path, data, nb_donnes, seed)
        print(f"Dataset sauvegardé: {cache_path}", flush=True)
    finally:
        temp_root.cleanup()
    return data, generated


def entrainer(
    nb_donnes=50_000,
    epochs=15,
    batch_decisions=256,
    workers=None,
    chunk_size=100,
    crash_test_donnes=200,
    seed=_SEED,
    dataset_cache=_DATASET_PATH,
    output_model=_MODEL_PATH,
):
    if min(nb_donnes, epochs, batch_decisions, chunk_size) < 1:
        raise ValueError(
            "nb_donnes, epochs, batch_decisions et chunk_size doivent être positifs"
        )
    worker_count = (
        min(8, os.cpu_count() or 4) if workers is None else workers
    )
    if worker_count < 1:
        raise ValueError("workers doit être positif")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    data, generation = _load_or_generate_data(
        dataset_cache,
        nb_donnes,
        seed,
        worker_count,
        chunk_size,
        crash_test_donnes,
    )
    unique_deals = np.unique(data["deal_ids"])
    if len(unique_deals) != nb_donnes:
        raise ValueError(
            f"Dataset attendu: {nb_donnes} donnes; trouvé {len(unique_deals)}"
        )
    validation_deal_count = max(1, int(round(nb_donnes * 0.05)))
    validation_deals = np.random.default_rng(seed).choice(
        unique_deals, size=validation_deal_count, replace=False
    )
    validation_rows = np.isin(data["deal_ids"], validation_deals)
    train_groups = _decision_groups(data, ~validation_rows)
    validation_groups = _decision_groups(data, validation_rows)
    if len(train_groups) != (nb_donnes - validation_deal_count) * 2:
        raise RuntimeError("Split d'entraînement invalide par donne")
    if len(validation_groups) != validation_deal_count * 2:
        raise RuntimeError("Split de validation invalide par donne")

    scale_init = _initial_scale(data, data["v2_scores"], train_groups)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = ModeleV4Residuel(scale_init=scale_init).to(device)
    loss_fn = nn.SmoothL1Loss(beta=0.3, reduction="none")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=3e-3
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    output_model = Path(output_model)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    best_regret = math.inf
    best_epoch = 0
    print(
        f"Entraînement sur {device}: {len(train_groups)} décisions train / "
        f"{len(validation_groups)} validation, {worker_count} workers de génération, "
        f"scale_v2 initial={scale_init:.6g}.",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        train_loss = _train_epoch(
            model,
            optimizer,
            data,
            data["v2_scores"],
            train_groups,
            batch_decisions,
            device,
            loss_fn,
            np.random.default_rng(seed + epoch),
        )
        val_loss, val_regret, _ = _evaluate(
            model,
            data,
            data["v2_scores"],
            validation_groups,
            batch_decisions,
            device,
            loss_fn,
        )
        scheduler.step()
        if val_regret < best_regret:
            best_regret = val_regret
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    },
                    "epoch": epoch,
                    "input_dim": _CARD_COUNT,
                    "scale_init": scale_init,
                    "target_mode": "closed_information",
                },
                output_model,
            )
        print(
            f"Epoch {epoch:02d}/{epochs} — train_loss {train_loss:.5f}, "
            f"val_loss {val_loss:.5f}, val_regret {val_regret:.5f}, "
            f"scale_v2 {model.scale_v2.item():.6g}, "
            f"lr {scheduler.get_last_lr()[0]:.2e}",
            flush=True,
        )
    checkpoint = torch.load(output_model, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    print(
        f"Meilleur epoch {best_epoch}, regret validation "
        f"{best_regret:.5f}, modèle: {output_model}",
        flush=True,
    )
    audit = _audit_validation(
        model, data, validation_rows, batch_decisions, device
    )
    return {
        "model": str(output_model),
        "best_epoch": best_epoch,
        "best_regret": best_regret,
        "audit": audit,
        "generation": generation,
    }


class BotV4ResiduelFermeCPP(BotHybrideCPP):
    """Closed-information V4 residual for tricks one and two, hybrid DDS later."""

    nom = "Bot V4 Fermé + Hybride CPP"

    def __init__(self, fichier_v4=_MODEL_PATH):
        super().__init__(
            pli_seuil_cpp=3,
            nb_simulations=40,
            facteur_pool=5,
        )
        self.ia_residuel = JoueurV4Residuel(
            fichier_residuel=str(fichier_v4),
            fichier_v2=FICHIER_V2_DEFAUT,
        )

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(self.historique) < 8:
            self.ia_residuel.historique = list(self.historique)
            self.ia_residuel.encheres = (
                list(self.encheres) if self.encheres else []
            )
            self.ia_residuel.belote_declaree = self.belote_declaree
            return self.ia_residuel.jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )
        return super().jouer_carte(
            main, jouables, pli, contrat, joueur, regles
        )


class _TraceJoueurV4(JoueurV4Residuel):
    def __init__(self, model_path):
        super().__init__(fichier_residuel=str(model_path))
        self.events = []

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        card = super().jouer_carte(
            main, jouables, pli, contrat, joueur, regles
        )
        if len(self.historique) < 8:
            self.events.append(
                {
                    "ply": len(self.historique) // 4 + 1,
                    "trick_pos": len(self.historique) % 4,
                    "player": joueur,
                    "hand": tuple(main),
                    "card": card,
                    "contract": dict(contrat),
                }
            )
        return card


class _TraceJoueurV2(JoueurIA_V2):
    def __init__(self):
        super().__init__(fichier=FICHIER_V2_DEFAUT)
        self.events = []

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        card = super().jouer_carte(
            main, jouables, pli, contrat, joueur, regles
        )
        if len(self.historique) < 8:
            self.events.append(
                {
                    "ply": len(self.historique) // 4 + 1,
                    "trick_pos": len(self.historique) % 4,
                    "player": joueur,
                    "hand": tuple(main),
                    "card": card,
                    "contract": dict(contrat),
                }
            )
        return card


def _play_traced_mirror_deal(index, seed_base, model_path):
    hands = _distribuer(random.Random(seed_base + index))
    dealer = index % 4
    bots_v4 = [_TraceJoueurV4(model_path), _TraceJoueurV4(model_path)]
    bots_v2 = [_TraceJoueurV2(), _TraceJoueurV2()]

    for bot in (*bots_v4, *bots_v2):
        _reset_bot(bot)
    random.seed(seed_base + 2 * index)
    result_outbound = jouer_donne(
        dealer,
        [bots_v4[0], bots_v2[0], bots_v4[1], bots_v2[1]],
        dict(REGLES_STANDARD),
        mains=hands,
    )
    events_v4 = [event for bot in bots_v4 for event in bot.events]
    events_v2 = [event for bot in bots_v2 for event in bot.events]

    for bot in (*bots_v4, *bots_v2):
        _reset_bot(bot)
        bot.events = []
    random.seed(seed_base + 2 * index + 1)
    result_return = jouer_donne(
        dealer,
        [bots_v2[0], bots_v4[0], bots_v2[1], bots_v4[1]],
        dict(REGLES_STANDARD),
        mains=hands,
    )
    events_v4.extend(event for bot in bots_v4 for event in bot.events)
    events_v2.extend(event for bot in bots_v2 for event in bot.events)
    contract = (
        result_outbound["contrat"]
        if result_outbound is not None
        else result_return["contrat"] if result_return is not None else None
    )
    return hands, contract, events_v4, events_v2


def _format_hand(hand):
    return " ".join(f"{rank}{suit}" for rank, suit in hand)


def _print_best_deal_summaries(report, seed_base, model_path, count=5):
    differences = report["differences"]
    best_indices = np.argsort(differences)[::-1][:count]
    print("\nCinq meilleures donnes miroir V4_ferme contre V2:")
    for index in best_indices:
        hands, contract, events_v4, events_v2 = _play_traced_mirror_deal(
            int(index), seed_base, model_path
        )
        gain = differences[int(index)]
        if contract is None:
            print(f"  Donne {index}: +{gain:.1f} pts, donne passée.")
            continue
        contract_text = (
            f"{contract['valeur']} {contract['atout']}, "
            f"preneur J{contract['joueur']}, coinche {contract['coinche']}, "
            f"capot={contract['capot']}"
        )
        v4_by_key = {}
        v2_by_key = {}
        for event in events_v4:
            v4_by_key.setdefault(
                (event["ply"], event["player"]), event
            )
        for event in events_v2:
            v2_by_key.setdefault(
                (event["ply"], event["player"]), event
            )
        shared = sorted(
            set(v4_by_key) & set(v2_by_key),
            key=lambda key: (key[0] != 1, key[0], key[1]),
        )
        print(
            f"\n  Donne {index}: marque nette miroir +{gain:.1f} pts"
            f"\n    Contrat: {contract_text}"
        )
        if not shared:
            print("    Aucune paire de décision commune à afficher.")
            continue
        for key in shared[:2]:
            v4_event = v4_by_key[key]
            v2_event = v2_by_key[key]
            print(
                f"    Pli {key[0]}, joueur J{key[1]}:"
                f"\n      Main V4: {_format_hand(v4_event['hand'])}"
                f"\n      V4 choisit {v4_event['card'][0]}{v4_event['card'][1]}"
                f"\n      Main V2: {_format_hand(v2_event['hand'])}"
                f"\n      V2 choisit {v2_event['card'][0]}{v2_event['card'][1]}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--donnes", type=int, default=50_000)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-decisions", type=int, default=256)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--crash-test-donnes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=_SEED)
    parser.add_argument("--dataset-cache", type=Path, default=_DATASET_PATH)
    parser.add_argument("--output-model", type=Path, default=_MODEL_PATH)
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()
    result = entrainer(
        nb_donnes=args.donnes,
        epochs=args.epochs,
        batch_decisions=args.batch_decisions,
        workers=args.workers,
        chunk_size=args.chunk_size,
        crash_test_donnes=args.crash_test_donnes,
        seed=args.seed,
        dataset_cache=args.dataset_cache,
        output_model=args.output_model,
    )
    if args.skip_bench:
        return

    print(
        "\nDuel 1 : JoueurV4Residuel fermé plis 1-2 vs JoueurIA_V2, "
        "1 000 donnes miroir.",
        flush=True,
    )
    duel_1 = bench_miroir(
        lambda: JoueurV4Residuel(
            fichier_residuel=str(args.output_model),
            fichier_v2=FICHIER_V2_DEFAUT,
        ),
        lambda: JoueurIA_V2(fichier=FICHIER_V2_DEFAUT),
        nb_donnes=1000,
        seed_base=1000,
    )
    _print_best_deal_summaries(
        duel_1, seed_base=1000, model_path=args.output_model, count=5
    )
    if duel_1["mean"] <= 0.0:
        print(
            "Duel 1 non positif; le Duel 2 est ignoré.",
            flush=True,
        )
        return

    print(
        "\nDuel 2 : BotV4ResiduelHybrideCPP vs BotMCIAv6, "
        "200 donnes miroir.",
        flush=True,
    )
    bench_miroir(
        lambda: BotV4ResiduelFermeCPP(args.output_model),
        lambda: BotMCIAv6(),
        nb_donnes=200,
        seed_base=1000,
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()
