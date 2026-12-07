"""Generate, train, audit, and duel the dual-head Enchères Pro model."""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import multiprocessing as mp
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ia_encheres_pro import (
    CAT_COMBAT,
    CAT_COINCHE,
    CAT_DIALOGUE_CAPOT,
    CAT_HAUT_PALIER,
    CAT_SURCOINCHE,
    CATEGORIES_ENCHERES,
    DIM_ENCHERES_PRO,
    JoueurDialogueCapotBase,
    JoueurEncheresPro,
    ModeleEncheresPro,
    _charger_modele_encheres_pro,
    _decision_legale,
    candidats_encheres_chaudes,
    categorie_decision_chaude,
    encoder_enchere_pro,
    est_situation_chaude,
    _verifier_invariance_rotation_encheres,
)
from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2
from moteur import (
    COULEURS,
    RANGS,
    cartes_jouables,
    decompte,
    equipe_belote,
    gagnant_pli,
    points,
)
from partie import annonce_valide, premier_declarant_couleur
from regles import REGLES_STANDARD, VARIANTE_POINTS_FAITS


_ROOT = Path(__file__).resolve().parent
_DATASET_DEFAULT = _ROOT / "dataset_encheres_pro_150k.npz"
_MODEL_DEFAULT = _ROOT / "ia_encheres_pro.pt"
_SEED = 20261207
_TARGET_DECISIONS = 150_000
_TRAIN_DECISIONS = 142_000
_VALIDATION_DECISIONS = 8_000
_CHUNK_SIZE = 4
_BASE_BOTS = None
_CARD_BOTS = None
_WORKER_V2_PATH = None
_DUEL_BOTS = None
_DUEL_MODEL_PATH = None
_DUEL_MARGIN = None


def _deal(rng):
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    rng.shuffle(deck)
    return [deck[index * 8:(index + 1) * 8] for index in range(4)]


def _reset_bot(bot):
    bot.historique = []
    bot.encheres = []
    bot.belote_declaree = None
    for name in ("_decision_count", "_decision_time_ms"):
        if hasattr(bot, name):
            setattr(bot, name, 0 if name.endswith("count") else 0.0)


def _set_auction_context(bots, encheres):
    for bot in bots:
        bot.encheres = list(encheres)


def _trailing_passes(encheres):
    count = 0
    for _, action in reversed(encheres):
        if action != "passe":
            break
        count += 1
    return count


def _make_contract(action, seat, contract, encheres, rules):
    value, suit = action
    declarer = premier_declarant_couleur(encheres, seat, suit)
    return {
        "valeur": value,
        "atout": suit,
        "joueur": declarer,
        "dernier_encherisseur": seat,
        "coinche": 0,
        "capot": bool(
            rules.get("capot_autorise", True)
            and value == rules["valeur_capot"]
        ),
    }


def _append_action(action, seat, contract, encheres, rules):
    """Apply one ordinary auction action; coinches use a separate path."""
    if (
        action == "coinche"
        and contract is not None
        and contract["joueur"] % 2 != seat % 2
        and contract.get("coinche", 0) == 0
    ):
        encheres.append((seat, "coinche"))
        changed = dict(contract)
        changed["coinche"] = 1
        return changed, True, 0
    if (
        isinstance(action, tuple)
        and len(action) == 2
        and annonce_valide(action, contract, rules)
    ):
        encheres.append((seat, action))
        return _make_contract(action, seat, contract, encheres[:-1], rules), False, 0
    encheres.append((seat, "passe"))
    return contract, False, _trailing_passes(encheres)


def _resolve_coinche(contract, encheres, hands, start_after, bots, rules, skip=None):
    """Run the same attack-side surcoinche checks as partie.phase_annonces."""
    if contract is None:
        return contract
    coincher = next(
        (
            seat for seat, action in reversed(encheres)
            if action == "coinche"
        ),
        start_after,
    )
    attack = contract["joueur"] % 2
    for offset in range(1, 4):
        player = (coincher + offset) % 4
        if player % 2 != attack or player == skip:
            continue
        bot = bots[player]
        bot.encheres = list(encheres)
        if bot.surcoincher(hands[player], player, contract, rules):
            contract["coinche"] = 2
            break
    return contract


def _capture_state(
    states,
    hands,
    dealer,
    player,
    contract,
    encheres,
    decision_base,
    rules,
    kind=None,
):
    if not est_situation_chaude(
        hands[player], player, contract, encheres, decision_base
    ):
        return
    candidates = candidats_encheres_chaudes(
        hands[player], player, contract, encheres, decision_base, rules
    )
    if len(candidates) < 2:
        return
    category = (
        kind if kind is not None
        else categorie_decision_chaude(
            player, contract, encheres, decision_base
        )
    )
    states.append({
        "main": list(hands[player]),
        "mains": [list(hand) for hand in hands],
        "dealer": dealer,
        "player": player,
        "contract": dict(contract) if contract is not None else None,
        "auctions": list(encheres),
        "decision_base": decision_base,
        "candidates": list(candidates),
        "category": int(category),
    })


def _run_base_auction(hands, dealer, bots, rules, collect=False):
    """Play one real base-policy auction and optionally record hot states."""
    encheres = []
    contract = None
    consecutive_passes = 0
    states = []
    player = (dealer + 1) % 4
    for _ in range(24):
        bot = bots[player]
        bot.encheres = list(encheres)
        decision = bot.annoncer(hands[player], player, contract, rules)
        if collect:
            _capture_state(
                states, hands, dealer, player, contract, encheres,
                decision, rules,
            )
        contract, is_coinche, consecutive_passes = _append_action(
            decision, player, contract, encheres, rules
        )
        if is_coinche:
            for offset in range(1, 4):
                responder = (player + offset) % 4
                if responder % 2 != contract["joueur"] % 2:
                    continue
                bot = bots[responder]
                bot.encheres = list(encheres)
                base_surcoinche = bool(
                    bot.surcoincher(
                        hands[responder], responder, contract, rules
                    )
                )
                action = "surcoinche" if base_surcoinche else "passe"
                if collect:
                    _capture_state(
                        states,
                        hands,
                        dealer,
                        responder,
                        contract,
                        encheres,
                        action,
                        rules,
                        kind=CAT_SURCOINCHE,
                    )
                if base_surcoinche:
                    contract["coinche"] = 2
                    break
            return contract, encheres, states

        if contract is None and consecutive_passes >= 4:
            return None, encheres, states
        if contract is not None and consecutive_passes >= 3:
            return contract, encheres, states
        player = (player + 1) % 4
    raise RuntimeError("La phase d'enchères de base n'a pas convergé.")


def _finish_auction_from_state(state, candidate, base_bots, rules):
    hands = [list(hand) for hand in state["mains"]]
    encheres = list(state["auctions"])
    contract = dict(state["contract"]) if state["contract"] is not None else None
    player = state["player"]

    if contract is not None and contract.get("coinche", 0) == 1:
        if candidate == "surcoinche":
            contract["coinche"] = 2
            return contract, encheres
        if candidate != "passe":
            raise ValueError(f"Action de réponse à la coinche invalide: {candidate!r}")
        return (
            _resolve_coinche(
                contract,
                encheres,
                hands,
                player,
                base_bots,
                rules,
                skip=player,
            ),
            encheres,
        )

    contract, is_coinche, consecutive_passes = _append_action(
        candidate, player, contract, encheres, rules
    )
    if is_coinche:
        return (
            _resolve_coinche(
                contract, encheres, hands, player, base_bots, rules
            ),
            encheres,
        )
    if contract is None and consecutive_passes >= 4:
        return None, encheres
    if contract is not None and consecutive_passes >= 3:
        return contract, encheres

    player = (player + 1) % 4
    for _ in range(20):
        bot = base_bots[player]
        bot.encheres = list(encheres)
        action = bot.annoncer(hands[player], player, contract, rules)
        contract, is_coinche, consecutive_passes = _append_action(
            action, player, contract, encheres, rules
        )
        if is_coinche:
            return (
                _resolve_coinche(
                    contract, encheres, hands, player, base_bots, rules
                ),
                encheres,
            )
        if contract is None and consecutive_passes >= 4:
            return None, encheres
        if contract is not None and consecutive_passes >= 3:
            return contract, encheres
        player = (player + 1) % 4
    raise RuntimeError("Le rollout d'enchères n'a pas convergé.")


def _play_v2_closed(mains, contract, dealer, encheres, card_bots, rules):
    if contract is None:
        return [0, 0], [0, 0], None, None
    hands = [list(hand) for hand in mains]
    atout = contract["atout"]
    belote = equipe_belote(hands, atout)
    points_by_team = [0, 0]
    tricks_by_team = [0, 0]
    leader = (dealer + 1) % 4
    history = []
    last_team = None
    for trick_number in range(8):
        trick = []
        for offset in range(4):
            player = (leader + offset) % 4
            bot = card_bots[player]
            bot.historique = list(history)
            bot.encheres = list(encheres)
            bot.belote_declaree = None
            legal = cartes_jouables(
                hands[player], trick, atout, player, REGLES_STANDARD
            )
            chosen = bot.jouer_carte(
                hands[player], legal, trick, contract, player, REGLES_STANDARD
            )
            if chosen not in legal:
                raise RuntimeError(
                    f"JoueurIA_V2 a proposé une carte illégale: {chosen!r}."
                )
            hands[player].remove(chosen)
            trick.append((player, chosen))
            history.append((player, chosen))
        winner = gagnant_pli(trick, atout)[0]
        last_team = winner % 2
        tricks_by_team[last_team] += 1
        points_by_team[last_team] += sum(
            points(card, atout) for _, card in trick
        )
        if trick_number == 7:
            points_by_team[last_team] += REGLES_STANDARD["dix_de_der"]
        leader = winner
    return points_by_team, tricks_by_team, last_team, belote


def _candidate_targets(state, candidate, base_bots, card_bots, rules):
    contract, auctions = _finish_auction_from_state(
        state, candidate, base_bots, rules
    )
    if contract is None:
        return 0.0, 0.0
    points_by_team, tricks_by_team, last_team, belote = _play_v2_closed(
        state["mains"],
        contract,
        state["dealer"],
        auctions,
        card_bots,
        rules,
    )
    team = state["player"] % 2
    targets = []
    for scoring_rules in (REGLES_STANDARD, VARIANTE_POINTS_FAITS):
        scores, _ = decompte(
            contract,
            points_by_team,
            tricks_by_team,
            belote,
            scoring_rules,
            der_equipe=last_team,
        )
        targets.append((scores[team] - scores[1 - team]) / 100.0)
    return targets[0], targets[1]


def _worker_init(v2_path):
    global _BASE_BOTS, _CARD_BOTS, _WORKER_V2_PATH
    torch.set_num_threads(1)
    path = str(Path(v2_path).resolve())
    if not Path(path).is_file():
        raise FileNotFoundError(f"Modèle V2 introuvable: {path}")
    _WORKER_V2_PATH = path
    _BASE_BOTS = [JoueurDialogueCapotBase(path) for _ in range(4)]
    _CARD_BOTS = [JoueurIA_V2(fichier=path) for _ in range(4)]


def _process_deal_chunk(task):
    start, stop, seed = task
    records = []
    attempts = stop - start
    for deal_id in range(start, stop):
        rng = random.Random(seed + deal_id)
        random.seed(seed + deal_id)
        hands = _deal(rng)
        dealer = deal_id % 4
        for bot in _BASE_BOTS:
            _reset_bot(bot)
        contract, _, states = _run_base_auction(
            hands, dealer, _BASE_BOTS, REGLES_STANDARD, collect=True
        )
        del contract
        if not states:
            continue
        state = rng.choice(states)
        candidate_rows = []
        for candidate in state["candidates"]:
            feature = encoder_enchere_pro(
                state["main"],
                state["player"],
                state["contract"],
                state["auctions"],
                [candidate],
                REGLES_STANDARD,
                decision_base=state["decision_base"],
            )[0]
            target_std, target_ffb = _candidate_targets(
                state,
                candidate,
                _BASE_BOTS,
                _CARD_BOTS,
                REGLES_STANDARD,
            )
            candidate_rows.append(
                (
                    feature.astype(np.float16),
                    target_std,
                    target_ffb,
                    candidate == state["decision_base"],
                    state["category"],
                )
            )
        records.append((deal_id, candidate_rows))
    return attempts, records


def _generate_records(
    target_decisions,
    workers,
    seed,
    attempt_limit=None,
    crash_test_attempts=None,
):
    workers = min(8, workers, os.cpu_count() or 1)
    if workers < 1:
        raise ValueError("Le nombre de workers doit être positif.")
    if crash_test_attempts is not None:
        attempt_limit = crash_test_attempts
    if attempt_limit is None:
        attempt_limit = target_decisions * 3

    collected = []
    attempts_done = 0
    deals = 0
    next_report = 10_000
    started = time.perf_counter()
    next_start = 0
    pending = set()
    chunk_size = _CHUNK_SIZE
    context = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_worker_init,
        initargs=(str(_ROOT / FICHIER_V2_DEFAUT),),
    ) as executor:
        while attempts_done < attempt_limit and (
            crash_test_attempts is not None
            or len(collected) < target_decisions
        ):
            while (
                next_start < attempt_limit
                and len(pending) < workers
            ):
                stop = min(next_start + chunk_size, attempt_limit)
                future = executor.submit(
                    _process_deal_chunk, (next_start, stop, seed)
                )
                pending.add(future)
                next_start = stop
            if not pending:
                break
            done, pending = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                attempts, records = future.result()
                attempts_done += attempts
                for deal_id, candidate_rows in records:
                    if len(collected) >= target_decisions:
                        break
                    collected.append((deal_id, candidate_rows))
                    if len(collected) >= next_report:
                        elapsed = max(time.perf_counter() - started, 1e-9)
                        print(
                            f"Enchères Pro: {len(collected):,}/"
                            f"{target_decisions:,} décisions actives; "
                            f"{attempts_done:,} donnes, "
                            f"{len(collected) / elapsed:.2f} décisions/s.",
                            flush=True,
                        )
                        next_report += 10_000
                deals = len(collected)
                if crash_test_attempts is not None and attempts_done >= crash_test_attempts:
                    elapsed = max(time.perf_counter() - started, 1e-9)
                    print(
                        f"Enchères Pro: {deals:,}/{target_decisions:,} "
                        f"décisions actives; {attempts_done:,} donnes, "
                        f"{deals / elapsed:.2f} décisions/s.",
                        flush=True,
                    )
        for future in pending:
            attempts, records = future.result()
            attempts_done += attempts
            for deal_id, candidate_rows in records:
                if len(collected) >= target_decisions:
                    break
                collected.append((deal_id, candidate_rows))

    elapsed = time.perf_counter() - started
    row_count = sum(len(rows) for _, rows in collected)
    return collected, attempts_done, row_count, elapsed


def _flatten_records(records):
    records = sorted(records, key=lambda record: record[0])
    total_rows = sum(len(rows) for _, rows in records)
    features = np.empty((total_rows, DIM_ENCHERES_PRO), dtype=np.float16)
    targets_std = np.empty(total_rows, dtype=np.float32)
    targets_ffb = np.empty(total_rows, dtype=np.float32)
    decision_ids = np.empty(total_rows, dtype=np.int32)
    deal_ids = np.empty(total_rows, dtype=np.int32)
    is_sys_choice = np.empty(total_rows, dtype=np.bool_)
    cat_decision = np.empty(total_rows, dtype=np.int8)
    row = 0
    for decision_id, (deal_id, candidate_rows) in enumerate(records):
        for feature, target_std, target_ffb, is_system, category in candidate_rows:
            features[row] = feature
            targets_std[row] = target_std
            targets_ffb[row] = target_ffb
            decision_ids[row] = decision_id
            deal_ids[row] = deal_id
            is_sys_choice[row] = is_system
            cat_decision[row] = category
            row += 1
    return {
        "features": features,
        "targets_std": targets_std,
        "targets_ffb": targets_ffb,
        "decision_ids": decision_ids,
        "deal_ids": deal_ids,
        "is_sys_choice": is_sys_choice,
        "cat_decision": cat_decision,
    }


def _save_dataset(cache_path, data):
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with temp_path.open("wb") as stream:
        np.savez(
            stream,
            **data,
        )
    os.replace(temp_path, cache_path)


def _load_dataset(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {field: archive[field] for field in archive.files}
    expected = {
        "features": np.float16,
        "targets_std": np.float32,
        "targets_ffb": np.float32,
        "decision_ids": np.int32,
        "deal_ids": np.int32,
        "is_sys_choice": np.bool_,
        "cat_decision": np.int8,
    }
    for field, dtype in expected.items():
        if field not in data or data[field].dtype != dtype:
            raise ValueError(
                f"Champ dataset invalide ({field}): "
                f"{data.get(field, np.array([])).dtype} != {dtype}."
            )
    if data["features"].ndim != 2 or data["features"].shape[1] != DIM_ENCHERES_PRO:
        raise ValueError("Les features du dataset ont une dimension invalide.")
    return data


def _split_decisions(data):
    deals = np.unique(data["deal_ids"])
    if len(deals) != _TARGET_DECISIONS:
        raise ValueError(
            f"Le split attendu exige {_TARGET_DECISIONS:,} donnes actives, "
            f"dataset fourni: {len(deals):,}."
        )
    train_deals = set(deals[:-_VALIDATION_DECISIONS].tolist())
    validation_deals = set(deals[-_VALIDATION_DECISIONS:].tolist())
    if len(train_deals) != _TRAIN_DECISIONS or len(validation_deals) != _VALIDATION_DECISIONS:
        raise RuntimeError("Le split strict par donne a une taille invalide.")
    train_rows = np.flatnonzero(np.isin(data["deal_ids"], list(train_deals)))
    validation_rows = np.flatnonzero(
        np.isin(data["deal_ids"], list(validation_deals))
    )
    return train_deals, validation_deals, train_rows, validation_rows


def _decision_groups(data, rows):
    groups = {}
    for row in rows:
        groups.setdefault(int(data["decision_ids"][row]), []).append(int(row))
    return groups


def _centered_loss(prediction, target, groups, batch_decisions, mse):
    losses = []
    offset = 0
    for decision_id in batch_decisions:
        count = len(groups[decision_id])
        pred = prediction[offset:offset + count]
        truth = target[offset:offset + count]
        losses.append(
            mse(
                pred - pred.mean(),
                truth - truth.mean(),
            )
        )
        offset += count
    return torch.stack(losses).mean()


def _batch_rows(groups, decision_ids):
    return np.asarray(
        [row for decision in decision_ids for row in groups[decision]],
        dtype=np.int64,
    )


def _regret_report(model, data, groups, rows, device):
    results = {}
    categories = {
        "Global": None,
        "Combats": CAT_COMBAT,
        "2e/3e tour Capot": CAT_DIALOGUE_CAPOT,
        "Hauts paliers": CAT_HAUT_PALIER,
        "Coinches": CAT_COINCHE,
        "Surcoinches": CAT_SURCOINCHE,
    }
    selected_rows = set(int(row) for row in rows)
    prediction_lookup = np.empty(
        (len(data["decision_ids"]), 2), dtype=np.float32
    )
    with torch.no_grad():
        model.eval()
        ordered_rows = np.asarray(sorted(selected_rows), dtype=np.int64)
        for start in range(0, len(ordered_rows), 4096):
            batch_rows = ordered_rows[start:start + 4096]
            x = torch.from_numpy(
                data["features"][batch_rows].astype(np.float32, copy=False)
            ).to(device)
            pred_std, pred_ffb = model(x)
            prediction_lookup[batch_rows, 0] = pred_std.cpu().numpy()
            prediction_lookup[batch_rows, 1] = pred_ffb.cpu().numpy()

        for head_name, target_name, head_index in (
            ("Standard", "targets_std", 0),
            ("FFB", "targets_ffb", 1),
        ):
            model.eval()
            regrets_system = {label: [] for label in categories}
            regrets_pro = {label: [] for label in categories}
            for decision_id, group_rows in groups.items():
                if group_rows[0] not in selected_rows:
                    continue
                predictions = prediction_lookup[group_rows, head_index]
                targets = data[target_name][group_rows]
                sys_indices = np.flatnonzero(
                    data["is_sys_choice"][group_rows]
                )
                if len(sys_indices):
                    sys_index = int(sys_indices[0])
                else:
                    sys_index = int(predictions.argmax())
                pro_index = int(predictions.argmax())
                regret_system = float(
                    (targets.max() - targets[sys_index]) * 100.0
                )
                regret_pro = float(
                    (targets.max() - targets[pro_index]) * 100.0
                )
                category = int(data["cat_decision"][group_rows[0]])
                for label, required in categories.items():
                    if required is None or category == required:
                        regrets_system[label].append(regret_system)
                        regrets_pro[label].append(regret_pro)
            for label in categories:
                baseline = regrets_system[label]
                pro = regrets_pro[label]
                results[(head_name, label)] = {
                    "n": len(pro),
                    "system_v2": statistics.mean(baseline) if baseline else 0.0,
                    "encheres_pro": statistics.mean(pro) if pro else 0.0,
                }
    return results


def _train_model(data, output_path, epochs=18, batch_decisions=512, seed=_SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Entraînement Enchères Pro sur {device}.", flush=True)
    train_deals, val_deals, train_rows, validation_rows = _split_decisions(data)
    train_groups = _decision_groups(data, train_rows)
    validation_groups = _decision_groups(data, validation_rows)
    train_ids = list(train_groups)
    model = ModeleEncheresPro().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4, weight_decay=2e-3
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    mse = nn.MSELoss()
    best_regret = float("inf")
    best_state = None
    started = time.perf_counter()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_ids)
        epoch_losses = []
        for start in range(0, len(train_ids), batch_decisions):
            batch_ids = train_ids[start:start + batch_decisions]
            rows = _batch_rows(train_groups, batch_ids)
            x = torch.from_numpy(
                data["features"][rows].astype(np.float32, copy=False)
            ).to(device)
            target_std = torch.from_numpy(data["targets_std"][rows]).to(device)
            target_ffb = torch.from_numpy(data["targets_ffb"][rows]).to(device)
            pred_std, pred_ffb = model(x)
            loss_std = _centered_loss(
                pred_std, target_std, train_groups, batch_ids, mse
            )
            loss_ffb = _centered_loss(
                pred_ffb, target_ffb, train_groups, batch_ids, mse
            )
            loss = loss_std + 0.5 * loss_ffb
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        scheduler.step()

        model.eval()
        val_scores = _regret_report(
            model, data, validation_groups, validation_rows, device
        )
        std_regret = val_scores[("Standard", "Global")]["encheres_pro"]
        ffb_regret = val_scores[("FFB", "Global")]["encheres_pro"]
        mean_regret = (std_regret + ffb_regret) / 2.0
        print(
            f"Epoch {epoch:02d}/{epochs}: loss={statistics.mean(epoch_losses):.6f} "
            f"| regret validation Std={std_regret:.3f} pt, "
            f"FFB={ffb_regret:.3f} pt, moyenne={mean_regret:.3f} pt",
            flush=True,
        )
        if mean_regret < best_regret:
            best_regret = mean_regret
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            torch.save(
                {
                    "model_state_dict": best_state,
                    "dim": DIM_ENCHERES_PRO,
                    "epoch": epoch,
                    "validation_regret_pts": mean_regret,
                    "train_deals": len(train_deals),
                    "validation_deals": len(val_deals),
                },
                output_path,
            )
    if best_state is None:
        raise RuntimeError("Aucun checkpoint Enchères Pro n'a été sauvegardé.")
    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - started
    print(
        f"Meilleur checkpoint: {output_path} | regret moyen "
        f"{best_regret:.3f} pt | {elapsed:.1f} s.",
        flush=True,
    )
    return model, device, train_groups, validation_groups, validation_rows


def _audit_validation(model, data, validation_groups, validation_rows, device):
    results = _regret_report(
        model, data, validation_groups, validation_rows, device
    )
    print("\n=== Audit validation: regret moyen en points ===", flush=True)
    for mode in ("Standard", "FFB"):
        for category in (
            "Global",
            "Combats",
            "2e/3e tour Capot",
            "Hauts paliers",
            "Coinches",
            "Surcoinches",
        ):
            result = results[(mode, category)]
            print(
                f"{mode:<8} {category:<22} n={result['n']:>5,} | "
                f"Système v2 {result['system_v2']:.3f} pt | "
                f"Enchères Pro {result['encheres_pro']:.3f} pt",
                flush=True,
            )
    return results


def _duel_worker_init(model_path, margin):
    global _DUEL_BOTS, _DUEL_MODEL_PATH, _DUEL_MARGIN
    torch.set_num_threads(1)
    _DUEL_MODEL_PATH = str(Path(model_path).resolve())
    _DUEL_MARGIN = float(margin)
    _DUEL_BOTS = {
        "pro": [
            JoueurEncheresPro(
                fichier_encheres_pro=_DUEL_MODEL_PATH,
                marge_derogation_pts=_DUEL_MARGIN,
            )
            for _ in range(2)
        ],
        "v2": [JoueurIA_V2() for _ in range(2)],
    }


def _play_duel_hand(dealer, hands, rules, pro_seats, game_seed):
    pro_team = pro_seats[0] % 2
    pro_bots = _DUEL_BOTS["pro"]
    v2_bots = _DUEL_BOTS["v2"]
    bots = [None] * 4
    for index, seat in enumerate(pro_seats):
        bots[seat] = pro_bots[index]
    other_seats = [seat for seat in range(4) if seat not in pro_seats]
    for index, seat in enumerate(other_seats):
        bots[seat] = v2_bots[index]
    for bot in bots:
        _reset_bot(bot)
    random.seed(game_seed)
    contract = __import__("partie").phase_annonces(
        [list(hand) for hand in hands],
        dealer,
        bots,
        dict(rules),
        afficher=False,
    )
    auctions = max(
        (list(bot.encheres or []) for bot in bots),
        key=len,
        default=[],
    )
    for bot in bots:
        bot.encheres = list(auctions)
    if contract is None:
        return {
            "margin": 0.0,
            "contract": None,
            "auctions": auctions,
            "succeeded": False,
            "pro_time_ms": sum(
                bot._decision_time_ms for bot in pro_bots
            ),
            "pro_decisions": sum(
                bot._decision_count for bot in pro_bots
            ),
        }

    working_hands = [list(hand) for hand in hands]
    atout = contract["atout"]
    belote = equipe_belote(working_hands, atout)
    points_by_team = [0, 0]
    tricks_by_team = [0, 0]
    leader = (dealer + 1) % 4
    history = []
    last_team = None
    for trick_number in range(8):
        trick = []
        for offset in range(4):
            player = (leader + offset) % 4
            bot = bots[player]
            bot.historique = list(history)
            bot.encheres = list(auctions)
            bot.belote_declaree = None
            legal = cartes_jouables(
                working_hands[player], trick, atout, player, REGLES_STANDARD
            )
            card = bot.jouer_carte(
                working_hands[player],
                legal,
                trick,
                contract,
                player,
                REGLES_STANDARD,
            )
            if card not in legal:
                raise RuntimeError(f"Bot de duel illégal: {card!r}.")
            working_hands[player].remove(card)
            trick.append((player, card))
            history.append((player, card))
        winner = gagnant_pli(trick, atout)[0]
        last_team = winner % 2
        tricks_by_team[last_team] += 1
        points_by_team[last_team] += sum(
            points(card, atout) for _, card in trick
        )
        if trick_number == 7:
            points_by_team[last_team] += rules["dix_de_der"]
        leader = winner
    scores, succeeded = decompte(
        contract,
        points_by_team,
        tricks_by_team,
        belote,
        rules,
        der_equipe=last_team,
    )
    return {
        "margin": scores[pro_team] - scores[1 - pro_team],
        "contract": dict(contract),
        "auctions": auctions,
        "succeeded": bool(succeeded),
        "pro_time_ms": sum(bot._decision_time_ms for bot in pro_bots),
        "pro_decisions": sum(bot._decision_count for bot in pro_bots),
    }


def _count_auction_events(result, pro_team):
    auctions = result["auctions"]
    survey_count = 0
    team_bids = [
        (seat, action)
        for seat, action in auctions
        if seat % 2 == pro_team and isinstance(action, tuple)
    ]
    for first, second, third in zip(team_bids, team_bids[1:], team_bids[2:]):
        if (
            first[1][1] == second[1][1] == third[1][1]
            and second[1][0] == first[1][0] + 10
            and third[1][0] == second[1][0] + 10
        ):
            survey_count += 1
    capot = bool(
        result["contract"]
        and result["contract"].get("capot")
        and result["contract"]["joueur"] % 2 == pro_team
    )
    coinches = [
        seat for seat, action in auctions
        if action == "coinche" and seat % 2 == pro_team
    ]
    return {
        "surveys": survey_count,
        "capot": int(capot),
        "capot_success": int(capot and result["succeeded"]),
        "coinches": len(coinches),
        "coinche_fall": sum(
            1 for _ in coinches if result["contract"] is not None
            and result["contract"]["joueur"] % 2 != pro_team
            and not result["succeeded"]
        ),
    }


def _duel_chunk(task):
    start, stop, seed_base, rules, margin = task
    reports = []
    for deal_id in range(start, stop):
        hands = _deal(random.Random(seed_base + deal_id))
        dealer = deal_id % 4
        for bot in (*_DUEL_BOTS["pro"], *_DUEL_BOTS["v2"]):
            _reset_bot(bot)
        outbound = _play_duel_hand(
            dealer,
            hands,
            rules,
            (0, 2),
            seed_base + 2 * deal_id,
        )
        outbound_events = _count_auction_events(outbound, 0)
        for bot in (*_DUEL_BOTS["pro"], *_DUEL_BOTS["v2"]):
            _reset_bot(bot)
        returned = _play_duel_hand(
            dealer,
            hands,
            rules,
            (1, 3),
            seed_base + 2 * deal_id + 1,
        )
        returned_events = _count_auction_events(returned, 1)
        margin_values = [outbound["margin"], returned["margin"]]
        event_values = {
            key: outbound_events[key] + returned_events[key]
            for key in outbound_events
        }
        pro_ms = outbound["pro_time_ms"] + returned["pro_time_ms"]
        pro_calls = outbound["pro_decisions"] + returned["pro_decisions"]
        reports.append(
            (
                deal_id,
                (margin_values[0] + margin_values[1]) / 2.0,
                event_values,
                pro_ms,
                pro_calls,
            )
        )
    return reports


def _run_duel(label, rules, margin, deals=3000, seed_base=180000, workers=8):
    chunk_size = 10
    tasks = [
        (
            start,
            min(start + chunk_size, deals),
            seed_base,
            dict(rules),
            margin,
        )
        for start in range(0, deals, chunk_size)
    ]
    reports = []
    completed = 0
    started = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(8, workers, os.cpu_count() or 1),
        mp_context=mp.get_context("spawn"),
        initializer=_duel_worker_init,
        initargs=(str(_MODEL_DEFAULT), margin),
    ) as executor:
        futures = [executor.submit(_duel_chunk, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            batch = future.result()
            reports.extend(batch)
            completed += len(batch)
            if completed % 250 == 0 or completed >= deals:
                print(
                    f"{label}: {min(completed, deals):,}/{deals:,} donnes miroir",
                    flush=True,
                )

    reports.sort(key=lambda result: result[0])
    margins = np.asarray([report[1] for report in reports], dtype=np.float64)
    n = len(margins)
    average = float(margins.mean()) if n else 0.0
    standard_error = (
        float(margins.std(ddof=1)) / math.sqrt(n) if n > 1 else 0.0
    )
    ci = 1.96 * standard_error
    z = average / standard_error if standard_error else 0.0
    p_value = math.erfc(abs(z) / math.sqrt(2.0)) if standard_error else 1.0
    wins = int(np.sum(margins > 0))
    losses = int(np.sum(margins < 0))
    draws = n - wins - losses
    total_surveys = sum(report[2]["surveys"] for report in reports)
    total_capot = sum(report[2]["capot"] for report in reports)
    capot_wins = sum(report[2]["capot_success"] for report in reports)
    total_coinches = sum(report[2]["coinches"] for report in reports)
    coinche_falls = sum(report[2]["coinche_fall"] for report in reports)
    decisions = sum(report[4] for report in reports)
    total_latency = sum(report[3] for report in reports)
    elapsed = time.perf_counter() - started
    print(
        f"\n=== Duel {label} — {n:,} donnes miroir / {2 * n:,} manches ===\n"
        f"Marque nette: {average:+.2f} ± {ci:.2f} pt (IC95 %) | "
        f"W/L/D={wins}/{losses}/{draws} | p≈{p_value:.4g}\n"
        f"Sondages +10: {total_surveys} | Capots: {total_capot}, "
        f"réussite={capot_wins}/{total_capot} "
        f"({100 * capot_wins / max(1, total_capot):.1f} %) | "
        f"Coinches: {total_coinches}, chutes={coinche_falls} "
        f"({100 * coinche_falls / max(1, total_coinches):.1f} %)\n"
        f"Latence moyenne par décision enchère: "
        f"{total_latency / max(1, decisions):.3f} ms | "
        f"{elapsed:.1f} s, marge={margin:g} pts, seed_base={seed_base}",
        flush=True,
    )
    return reports


def _crash_test(workers, seed, deals=300):
    print(
        f"\n=== Crash-test enchères: {deals} donnes ===",
        flush=True,
    )
    records, attempts, rows, elapsed = _generate_records(
        target_decisions=deals,
        workers=workers,
        seed=seed,
        crash_test_attempts=deals,
    )
    active = len(records)
    candidate_count = sum(len(candidate_rows) for _, candidate_rows in records)
    print(
        f"Crash-test: {attempts} donnes, {active} décisions chaudes, "
        f"{candidate_count} candidats; {active / max(elapsed, 1e-9):.2f} "
        f"décisions/s, {rows / max(elapsed, 1e-9):.2f} rollouts/s "
        f"({elapsed:.1f} s).",
        flush=True,
    )
    if not _verifier_invariance_rotation_encheres():
        raise AssertionError("Échec du test d'invariance des enchères.")
    return records


def entrainer(
    dataset_cache=_DATASET_DEFAULT,
    output_model=_MODEL_DEFAULT,
    nb_deals=_TARGET_DECISIONS,
    workers=8,
    seed=_SEED,
    crash_test_deals=300,
    duel_deals=3000,
    skip_duels=False,
):
    torch.set_num_threads(1)
    if nb_deals != _TARGET_DECISIONS:
        raise ValueError(
            "Le split scientifique est défini pour exactement 150 000 décisions."
        )
    _crash_test(workers, seed, crash_test_deals)

    cache_path = Path(dataset_cache)
    if cache_path.is_file():
        print(f"Chargement du cache dataset {cache_path}.", flush=True)
        data = _load_dataset(cache_path)
    else:
        print(
            f"\n=== Génération de {_TARGET_DECISIONS:,} décisions actives ===",
            flush=True,
        )
        records, attempts, rows, elapsed = _generate_records(
            _TARGET_DECISIONS,
            workers,
            seed,
            attempt_limit=_TARGET_DECISIONS * 3,
        )
        if len(records) != _TARGET_DECISIONS:
            raise RuntimeError(
                f"Génération incomplète: {len(records):,}/"
                f"{_TARGET_DECISIONS:,} décisions actives après "
                f"{attempts:,} donnes."
            )
        data = _flatten_records(records)
        _save_dataset(cache_path, data)
        print(
            f"Dataset sauvegardé: {cache_path} | {len(records):,} décisions, "
            f"{rows:,} paires situation-action, {attempts:,} donnes, "
            f"{elapsed:.1f} s.",
            flush=True,
        )

    _split_decisions(data)
    model, device, train_groups, validation_groups, validation_rows = _train_model(
        data, output_model, seed=seed
    )
    _audit_validation(
        model, data, validation_groups, validation_rows, device
    )
    if not skip_duels:
        for rules, rules_label in (
            (REGLES_STANDARD, "Standard"),
            (VARIANTE_POINTS_FAITS, "FFB"),
        ):
            for margin in (0.0, 5.0):
                _run_duel(
                    f"{rules_label} marge={margin:g}",
                    rules,
                    margin,
                    deals=duel_deals,
                    seed_base=180000,
                    workers=workers,
                )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train and validate the double-head Enchères Pro model."
    )
    parser.add_argument("--dataset-cache", type=Path, default=_DATASET_DEFAULT)
    parser.add_argument("--output-model", type=Path, default=_MODEL_DEFAULT)
    parser.add_argument("--nb-deals", type=int, default=_TARGET_DECISIONS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=_SEED)
    parser.add_argument("--crash-test-deals", type=int, default=300)
    parser.add_argument("--duel-deals", type=int, default=3000)
    parser.add_argument("--skip-duels", action="store_true")
    parser.add_argument("--crash-test-only", action="store_true")
    args = parser.parse_args(argv)

    if args.crash_test_only:
        torch.set_num_threads(1)
        _crash_test(args.workers, args.seed, args.crash_test_deals)
        return
    entrainer(
        dataset_cache=args.dataset_cache,
        output_model=args.output_model,
        nb_deals=args.nb_deals,
        workers=args.workers,
        seed=args.seed,
        crash_test_deals=args.crash_test_deals,
        duel_deals=args.duel_deals,
        skip_duels=args.skip_duels,
    )


if __name__ == "__main__":
    main()
