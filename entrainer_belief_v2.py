"""Generate, train, and scientifically audit the Belief v2 model."""

import argparse
import concurrent.futures
import math
import multiprocessing as mp
import os
import random
import statistics
import time
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from contraintes_jeu import deduire_contraintes
from detective_hybride import imaginer_hybride_v4
from detective_v2 import coherente
from detective_v3 import nb_differences, rejouer_encheres
from ia_belief import DetecteurBelief, ModeleBelief
from ia_belief_v2 import (
    DIM_BELIEF_V2,
    DetecteurBeliefV2,
    ModeleBeliefV2,
    _canonicalize_forbidden,
    _merge_history_and_pli,
    encoder_belief_v2,
    imaginer_hybride_v5,
)
from ia_modele_v2 import JoueurIA_V2
from ia_pli2_pro import JoueurPli2Pro
from moteur import (
    COULEURS,
    RANGS,
    cartes_jouables,
    gagnant_pli,
)
from partie import phase_annonces
from regles import REGLES_STANDARD
from bot_champion_v7 import BotChampionV7


_BASE_DIR = Path(__file__).resolve().parent
_DEFAULT_CACHE = _BASE_DIR / "dataset_belief_v2_120k.npz"
_DEFAULT_MODEL = _BASE_DIR / "ia_belief_v2.pt"
_V1_MODEL = _BASE_DIR / "ia_belief_v1.pt"
_V2_CARD_MODEL = _BASE_DIR / "ia_carte_v2_champion.pt"
_V2_BELIEF_MODEL = _DEFAULT_MODEL
_DEFAULT_WORKERS = min(8, os.cpu_count() or 4)
_WORKER_BOTS = None
_WORKER_V1 = None
_WORKER_V2 = None
_CARD_INDEX = {
    (rank, suit): suit_index * 8 + rank_index
    for suit_index, suit in enumerate(COULEURS)
    for rank_index, rank in enumerate(RANGS)
}
_AUDIT_METHODS = (
    "Hybride v4 (Belief v1)",
    "Hybride v5 — pool 5",
    "Hybride v5 — pool 3",
)


class _BotSelfPlayV7(BotChampionV7):
    """Champion bidding and Pli 1 guard, then Pli2Pro and V2."""

    def __init__(self):
        super().__init__()
        self._policy_pli2 = JoueurPli2Pro()
        self._policy_v2 = JoueurIA_V2(fichier=str(_V2_CARD_MODEL))

    def _set_policy_context(self, policy):
        policy.historique = list(self.historique)
        policy.encheres = list(self.encheres) if self.encheres else []
        policy.belote_declaree = self.belote_declaree

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(self.historique) < 4:
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )
        policy = (
            self._policy_pli2
            if len(self.historique) < 8
            else self._policy_v2
        )
        self._set_policy_context(policy)
        return policy.jouer_carte(
            main, jouables, pli, contrat, joueur, regles
        )


def _worker_init(v2_belief_path=None):
    global _WORKER_BOTS, _WORKER_V1, _WORKER_V2, _V2_BELIEF_MODEL
    torch.set_num_threads(1)
    if v2_belief_path is not None:
        _V2_BELIEF_MODEL = Path(v2_belief_path)
    _WORKER_BOTS = [_BotSelfPlayV7() for _ in range(4)]
    _WORKER_V1 = DetecteurBelief(str(_V1_MODEL))
    _WORKER_V2 = (
        DetecteurBeliefV2(str(_V2_BELIEF_MODEL))
        if Path(_V2_BELIEF_MODEL).is_file()
        else None
    )


def _new_deal(seed):
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    random.Random(seed).shuffle(deck)
    return [deck[index * 8:(index + 1) * 8] for index in range(4)]


def _canonicalize_probabilities(probabilities_raw, atout_idx):
    canonical = np.zeros((3, 32), dtype=np.float32)
    for raw_suit in range(4):
        canonical_suit = (raw_suit - atout_idx) % 4
        canonical[:, canonical_suit * 8:(canonical_suit + 1) * 8] = (
            probabilities_raw[:, raw_suit * 8:(raw_suit + 1) * 8]
        )
    return canonical


def _record_example(hands, history, trick, auctions, contract, player, rules):
    main = hands[player]
    played_history = _merge_history_and_pli(history, trick)
    forbidden, _ = deduire_contraintes(
        main, player, played_history, contract["atout"], rules
    )
    features = encoder_belief_v2(
        main,
        trick,
        history,
        auctions,
        contract,
        player,
        rules,
        interdit=forbidden,
    )
    atout_idx = COULEURS.index(contract["atout"])
    forbidden_canonical = _canonicalize_forbidden(forbidden, atout_idx)
    valid_mask = ~forbidden_canonical.T
    targets = np.full(32, -1, dtype=np.int8)
    known = set(main) | {card for _, card in played_history}
    owners = {
        card: owner
        for owner, owner_hand in enumerate(hands)
        for card in owner_hand
    }

    for card in _CARD_INDEX:
        if card in known:
            continue
        owner = owners.get(card)
        if owner is None:
            raise RuntimeError(f"Carte cachée sans détenteur réel : {card}")
        relative = (owner - player) % 4
        if relative == 0:
            raise RuntimeError("Une carte de la main active est inconnue.")
        target = relative - 1
        rank, suit = card
        canonical_index = (
            (COULEURS.index(suit) - atout_idx) % 4
        ) * 8 + RANGS.index(rank)
        if not valid_mask[canonical_index, target]:
            raise RuntimeError(
                f"Les contraintes excluent le détenteur réel de {card}."
            )
        targets[canonical_index] = target

    probabilities_v1, _ = _WORKER_V1.predire(
        main,
        trick,
        history,
        auctions,
        contract,
        player,
        rules,
    )
    canonical_v1 = _canonicalize_probabilities(
        probabilities_v1, atout_idx
    ).T
    if canonical_v1.shape != (32, 3):
        raise RuntimeError("Forme inattendue pour les probabilités Belief v1.")
    return features, valid_mask, targets, canonical_v1


def _play_active_deal(deal_id, seed, sample=True):
    """Play one accepted deal and optionally record its four training states."""
    for attempt in range(30):
        game_seed = seed + deal_id * 1_000_003 + attempt * 97_409
        hands = _new_deal(game_seed)
        donor = deal_id % 4
        bots = _WORKER_BOTS
        for bot in bots:
            bot.historique = []
            bot.encheres = []
            bot.belote_declaree = None

        random.seed(game_seed ^ 0x5EED5EED)
        np.random.seed((game_seed ^ 0x2C1B3C6D) % (2**32))
        contract = phase_annonces(
            [list(hand) for hand in hands],
            donor,
            bots,
            REGLES_STANDARD,
            afficher=False,
        )
        if contract is None:
            continue

        auctions = list(bots[(donor + 1) % 4].encheres)
        for bot in bots:
            bot.encheres = auctions
            bot.historique = []
            bot.belote_declaree = None

        move_rng = random.Random(game_seed ^ 0x19A4D7B3)
        target_moves = [
            move_rng.choice((0, 2)),
            move_rng.randrange(4, 8),
            move_rng.randrange(8, 16),
            move_rng.randrange(16, 24),
        ]
        examples = []
        history = []
        trick = []
        leader = (donor + 1) % 4
        active_sample_index = 0

        for move_index in range(32):
            player = (leader + len(trick)) % 4
            if (
                sample
                and active_sample_index < 4
                and move_index == target_moves[active_sample_index]
            ):
                examples.append(
                    _record_example(
                        hands,
                        history,
                        trick,
                        auctions,
                        contract,
                        player,
                        REGLES_STANDARD,
                    )
                )
                active_sample_index += 1

            bot = bots[player]
            bot.historique = history
            bot.encheres = auctions
            bot.belote_declaree = None
            legal = cartes_jouables(
                hands[player],
                trick,
                contract["atout"],
                player,
                REGLES_STANDARD,
            )
            card = bot.jouer_carte(
                hands[player],
                legal,
                trick,
                contract,
                player,
                REGLES_STANDARD,
            )
            if card not in legal:
                raise RuntimeError(f"Carte illégale au move {move_index}: {card}")
            hands[player].remove(card)
            trick.append((player, card))
            history.append((player, card))
            if len(trick) == 4:
                leader = gagnant_pli(trick, contract["atout"])[0]
                trick = []

        if sample and len(examples) != 4:
            raise RuntimeError(
                f"Donne active {deal_id}: {len(examples)}/4 états capturés."
            )
        return examples
    raise RuntimeError(
        f"Aucune donne active trouvée pour l'identifiant {deal_id} "
        "après 30 tentatives."
    )


def _chunk_generate(task):
    start_id, deal_count, seed = task
    rows = deal_count * 4
    features = np.empty((rows, DIM_BELIEF_V2), dtype=np.float16)
    masks = np.empty((rows, 32, 3), dtype=np.bool_)
    targets = np.empty((rows, 32), dtype=np.int8)
    v1_probs = np.empty((rows, 32, 3), dtype=np.float16)
    deal_ids = np.empty(rows, dtype=np.int32)
    moment_ids = np.empty(rows, dtype=np.int8)

    for local_index in range(deal_count):
        deal_id = start_id + local_index
        examples = _play_active_deal(deal_id, seed, sample=True)
        for moment, (x, mask, y, baseline) in enumerate(examples):
            row = local_index * 4 + moment
            features[row] = x.astype(np.float16)
            masks[row] = mask
            targets[row] = y
            v1_probs[row] = baseline.astype(np.float16)
            deal_ids[row] = deal_id
            moment_ids[row] = moment
    return start_id, features, masks, targets, v1_probs, deal_ids, moment_ids


def _make_generation_tasks(nb_deals, chunk_size, seed):
    tasks = []
    for start_id in range(0, nb_deals, chunk_size):
        count = min(chunk_size, nb_deals - start_id)
        tasks.append((start_id, count, seed))
    return tasks


def _generate_chunks(executor, nb_deals, chunk_size, seed, destination=None):
    rows = nb_deals * 4
    if destination is None:
        arrays = {
            "x": np.empty((rows, DIM_BELIEF_V2), dtype=np.float16),
            "mask": np.empty((rows, 32, 3), dtype=np.bool_),
            "y": np.empty((rows, 32), dtype=np.int8),
            "v1": np.empty((rows, 32, 3), dtype=np.float16),
            "deal_ids": np.empty(rows, dtype=np.int32),
            "moment_ids": np.empty(rows, dtype=np.int8),
        }
    else:
        arrays = {
            "x": np.lib.format.open_memmap(
                destination / "x.npy", mode="w+", dtype=np.float16,
                shape=(rows, DIM_BELIEF_V2),
            ),
            "mask": np.lib.format.open_memmap(
                destination / "mask.npy", mode="w+", dtype=np.bool_,
                shape=(rows, 32, 3),
            ),
            "y": np.lib.format.open_memmap(
                destination / "y.npy", mode="w+", dtype=np.int8,
                shape=(rows, 32),
            ),
            "v1": np.lib.format.open_memmap(
                destination / "v1.npy", mode="w+", dtype=np.float16,
                shape=(rows, 32, 3),
            ),
            "deal_ids": np.lib.format.open_memmap(
                destination / "deal_ids.npy", mode="w+", dtype=np.int32,
                shape=(rows,),
            ),
            "moment_ids": np.lib.format.open_memmap(
                destination / "moment_ids.npy", mode="w+", dtype=np.int8,
                shape=(rows,),
            ),
        }
    started = time.perf_counter()
    tasks = _make_generation_tasks(nb_deals, chunk_size, seed)
    completed_deals = 0
    for result in executor.map(_chunk_generate, tasks):
        start_id, x, mask, y, v1, deal_ids, moment_ids = result
        start = start_id * 4
        end = start + len(x)
        arrays["x"][start:end] = x
        arrays["mask"][start:end] = mask
        arrays["y"][start:end] = y
        arrays["v1"][start:end] = v1
        arrays["deal_ids"][start:end] = deal_ids
        arrays["moment_ids"][start:end] = moment_ids
        completed_deals += len(x) // 4
        if completed_deals % 10_000 == 0 or completed_deals == nb_deals:
            elapsed = time.perf_counter() - started
            print(
                f"Génération {completed_deals:,}/{nb_deals:,} donnes actives "
                f"({completed_deals / max(elapsed, 1e-9):.2f} donnes/s).",
                flush=True,
            )
    for array in arrays.values():
        if hasattr(array, "flush"):
            array.flush()
    elapsed = time.perf_counter() - started
    return arrays, elapsed


def _save_cache(path, arrays, nb_deals, seed):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        dataset_version=np.asarray(1, dtype=np.int16),
        nb_deals=np.asarray(nb_deals, dtype=np.int32),
        seed=np.asarray(seed, dtype=np.int64),
        input_dim=np.asarray(DIM_BELIEF_V2, dtype=np.int32),
        x=arrays["x"],
        mask_valide_canon=arrays["mask"],
        y_canon=arrays["y"],
        v1_probs_canon=arrays["v1"],
        deal_ids=arrays["deal_ids"],
        moment_ids=arrays["moment_ids"],
    )


def _load_cache(path, expected_deals, expected_seed):
    with np.load(path, allow_pickle=False) as archive:
        if int(archive["dataset_version"]) != 1:
            raise ValueError(f"Version de cache inconnue: {path}")
        if int(archive["nb_deals"]) != expected_deals:
            raise ValueError(
                f"Cache prévu pour {expected_deals} donnes, "
                f"trouvé {int(archive['nb_deals'])}."
            )
        if int(archive["seed"]) != expected_seed:
            raise ValueError(
                f"Cache créé avec seed {int(archive['seed'])}, "
                f"seed attendu {expected_seed}."
            )
        if int(archive["input_dim"]) != DIM_BELIEF_V2:
            raise ValueError("Dimension d'entrée du cache incompatible.")
        data = {
            key: archive[key]
            for key in (
                "x",
                "mask_valide_canon",
                "y_canon",
                "v1_probs_canon",
                "deal_ids",
                "moment_ids",
            )
        }
    expected_rows = expected_deals * 4
    if data["x"].shape != (expected_rows, DIM_BELIEF_V2):
        raise ValueError("Forme des features invalide dans le cache.")
    if data["x"].dtype != np.float16:
        raise ValueError("Les features du cache doivent être en float16.")
    if data["mask_valide_canon"].shape != (expected_rows, 32, 3):
        raise ValueError("Forme du masque invalide dans le cache.")
    unique_deals, counts = np.unique(
        data["deal_ids"], return_counts=True
    )
    if (
        len(unique_deals) != expected_deals
        or not np.array_equal(unique_deals, np.arange(expected_deals))
        or np.any(counts != 4)
    ):
        raise ValueError(
            "Le cache doit contenir exactement quatre états pour chaque donne."
        )
    return data


def _generate_or_load_cache(
    cache_path, nb_deals, seed, workers, crash_test_deals, chunk_size
):
    cache_path = Path(cache_path)
    if cache_path.is_file():
        print(f"Cache existant : {cache_path}", flush=True)
        return _load_cache(cache_path, nb_deals, seed)

    context = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_worker_init,
    ) as executor:
        with tempfile.TemporaryDirectory(prefix="coinche_belief_v2_pilot_"):
            pilot_count = min(crash_test_deals, nb_deals)
            _, pilot_elapsed = _generate_chunks(
                executor,
                pilot_count,
                max(10, min(25, pilot_count // max(workers, 1))),
                seed + 900_000_000,
            )
            speed = pilot_count / max(pilot_elapsed, 1e-9)
            estimated_hours = nb_deals / max(speed, 1e-9) / 3600.0
            print(
                f"Crash-test réussi : {pilot_count} donnes actives, "
                f"{speed:.2f} donnes/s sur {workers} workers; "
                f"estimation 120k : {estimated_hours:.2f} h.",
                flush=True,
            )

        with tempfile.TemporaryDirectory(prefix="coinche_belief_v2_data_") as temporary:
            memmaps, elapsed = _generate_chunks(
                executor,
                nb_deals,
                chunk_size,
                seed,
                Path(temporary),
            )
            print(
                f"Génération terminée en {elapsed / 3600:.2f} h; "
                f"compression du cache...",
                flush=True,
            )
            _save_cache(cache_path, memmaps, nb_deals, seed)
            for array in memmaps.values():
                mmap = getattr(array, "_mmap", None)
                if mmap is not None:
                    mmap.close()
            print(
                f"Cache enregistré : {cache_path} "
                f"({cache_path.stat().st_size / (1024 ** 2):.1f} MiB).",
                flush=True,
            )
    return _load_cache(cache_path, nb_deals, seed)


def _split_by_deal(data, nb_deals, seed):
    rng = np.random.default_rng(seed)
    validation_deals = np.sort(
        rng.choice(nb_deals, size=6_000 if nb_deals == 120_000 else max(
            1, int(round(nb_deals * 0.05))
        ), replace=False)
    )
    validation_rows = np.isin(data["deal_ids"], validation_deals)
    train_rows = np.flatnonzero(~validation_rows)
    validation_rows = np.flatnonzero(validation_rows)
    if nb_deals == 120_000 and (
        len(validation_deals) != 6_000
        or len(train_rows) != 114_000 * 4
        or len(validation_rows) != 6_000 * 4
    ):
        raise RuntimeError("Le split strict 114k/6k est invalide.")
    return train_rows, validation_rows, validation_deals


def _batch_loss(model, data, rows, device, criterion, optimizer=None):
    total_loss = 0.0
    total_targets = 0
    is_training = optimizer is not None
    if is_training:
        model.train()
    else:
        model.eval()
    with torch.set_grad_enabled(is_training):
        for start in range(0, len(rows), 512):
            batch_rows = rows[start:start + 512]
            inputs = torch.from_numpy(
                data["x"][batch_rows].astype(np.float32, copy=False)
            ).to(device)
            valid = torch.from_numpy(
                data["mask_valide_canon"][batch_rows]
            ).to(device)
            labels = torch.from_numpy(
                data["y_canon"][batch_rows].astype(np.int64, copy=False)
            ).to(device)
            if is_training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs).masked_fill(~valid, -1e9)
            loss = criterion(logits.reshape(-1, 3), labels.reshape(-1))
            if is_training:
                loss.backward()
                optimizer.step()
            target_count = int((labels != -1).sum().item())
            total_loss += float(loss.item()) * target_count
            total_targets += target_count
    if total_targets == 0:
        raise RuntimeError("Aucune cible valide dans l'ensemble évalué.")
    return total_loss / total_targets


def _train_model(
    data, train_rows, validation_rows, model_path, epochs, seed,
):
    torch.manual_seed(seed)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = ModeleBeliefV2().to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=2e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    rng = np.random.default_rng(seed)
    best_loss = math.inf
    best_epoch = 0
    print(
        f"Entraînement {len(train_rows):,} états / "
        f"{len(validation_rows):,} validation sur {device}; "
        f"features float16, batch 512.",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        shuffled_rows = rng.permutation(train_rows)
        train_loss = _batch_loss(
            model, data, shuffled_rows, device, criterion, optimizer
        )
        validation_loss = _batch_loss(
            model, data, validation_rows, device, criterion
        )
        scheduler.step()
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in model.state_dict().items()
                    },
                    "epoch": epoch,
                    "input_dim": DIM_BELIEF_V2,
                },
                model_path,
            )
        print(
            f"Epoch {epoch:02d}/{epochs} — loss train {train_loss:.5f}, "
            f"validation {validation_loss:.5f}, "
            f"lr {scheduler.get_last_lr()[0]:.2e}",
            flush=True,
        )
    if best_epoch == 0:
        raise RuntimeError("Aucun checkpoint Belief v2 n'a été sauvegardé.")
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(
        f"Meilleur checkpoint : epoch {best_epoch}, "
        f"val_loss {best_loss:.5f}, fichier {model_path}.",
        flush=True,
    )
    return model, device, best_epoch, best_loss


def _neural_validation_audit(
    data, validation_rows, model, device,
):
    masks = data["mask_valide_canon"][validation_rows]
    labels = data["y_canon"][validation_rows].astype(np.int64)
    baseline_v1 = data["v1_probs_canon"][validation_rows].astype(np.float32)
    valid_counts = masks.sum(axis=2)
    eligible = (labels >= 0) & (valid_counts > 1)
    if not np.any(eligible):
        raise RuntimeError("Aucune carte inconnue non forcée en validation.")

    chosen_counts = valid_counts[eligible].astype(np.float64)
    uniform_ce = float(np.mean(np.log(chosen_counts)))
    uniform_top1 = float(np.mean(1.0 / chosen_counts))

    v1_targets = labels[eligible]
    selected_probabilities = baseline_v1[
        np.broadcast_to(eligible[:, :, None], baseline_v1.shape)
    ].reshape(-1, 3)
    # Boolean extraction is row-major; the flattened target order matches it.
    v1_ce = float(
        np.mean(
            -np.log(
                np.maximum(
                    selected_probabilities[
                        np.arange(len(v1_targets)), v1_targets
                    ],
                    1e-9,
                )
            )
        )
    )
    v1_top1 = float(
        np.mean(selected_probabilities.argmax(axis=1) == v1_targets)
    )

    v2_ce_sum = 0.0
    v2_correct = 0
    target_count = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(validation_rows), 512):
            batch_rows = validation_rows[start:start + 512]
            x = torch.from_numpy(
                data["x"][batch_rows].astype(np.float32, copy=False)
            ).to(device)
            mask = torch.from_numpy(
                data["mask_valide_canon"][batch_rows]
            ).to(device)
            y = torch.from_numpy(
                data["y_canon"][batch_rows].astype(np.int64, copy=False)
            ).to(device)
            logits = model(x).masked_fill(~mask, -1e9)
            batch_eligible = (y >= 0) & (mask.sum(dim=2) > 1)
            if torch.any(batch_eligible):
                selected_logits = logits[batch_eligible]
                selected_targets = y[batch_eligible]
                v2_ce_sum += float(
                    F.cross_entropy(
                        selected_logits, selected_targets, reduction="sum"
                    ).item()
                )
                v2_correct += int(
                    (selected_logits.argmax(dim=1) == selected_targets).sum()
                )
                target_count += int(selected_targets.numel())
    if target_count != int(eligible.sum()):
        raise RuntimeError("Comptage des cibles V2 incohérent.")
    v2_ce = v2_ce_sum / target_count
    v2_top1 = v2_correct / target_count

    v1_model = ModeleBelief().cpu().eval()
    checkpoint_v1 = torch.load(_V1_MODEL, map_location="cpu")
    v1_model.load_state_dict(
        checkpoint_v1.get("model_state_dict", checkpoint_v1)
    )
    v2_cpu = model.cpu().eval()
    v1_input = torch.zeros(1, 464, dtype=torch.float32)
    v2_input = torch.from_numpy(
        data["x"][validation_rows[0]].astype(np.float32, copy=False)
    ).unsqueeze(0)
    for _ in range(25):
        with torch.no_grad():
            v1_model(v1_input)
            v2_cpu(v2_input)
    repeats = 300
    started = time.perf_counter()
    with torch.no_grad():
        for _ in range(repeats):
            v1_model(v1_input)
    v1_ms = 1000.0 * (time.perf_counter() - started) / repeats
    started = time.perf_counter()
    with torch.no_grad():
        for _ in range(repeats):
            v2_cpu(v2_input)
    v2_ms = 1000.0 * (time.perf_counter() - started) / repeats
    model.to(device)

    print(
        f"\nAUDIT NEURAL — {target_count:,} cartes inconnues non forcées\n"
        f"  Uniforme   : CE {uniform_ce:.5f}, Top-1 attendu {uniform_top1:.3%}\n"
        f"  Belief v1  : CE {v1_ce:.5f}, Top-1 {v1_top1:.3%}\n"
        f"  Belief v2  : CE {v2_ce:.5f}, Top-1 {v2_top1:.3%}\n"
        f"  Inférence CPU modèle seul: v1 {v1_ms:.4f} ms, "
        f"v2 {v2_ms:.4f} ms par position.",
        flush=True,
    )
    return {
        "targets": target_count,
        "uniform_ce": uniform_ce,
        "uniform_top1": uniform_top1,
        "v1_ce": v1_ce,
        "v1_top1": v1_top1,
        "v2_ce": v2_ce,
        "v2_top1": v2_top1,
        "v1_cpu_ms": v1_ms,
        "v2_cpu_ms": v2_ms,
    }


def _empty_world_metrics():
    return {
        "presence": {
            "V atout": [],
            "9 atout": [],
            "As atout": [],
            "As hors atout": [],
        },
        "trump_abs_error": [],
        "trump_exact": [],
        "auction_exact": [],
        "auction_within_one": [],
        "auction_difference": [],
        "legal": [],
        "generation_ms": [],
    }


def _record_world_metrics(
    metrics,
    worlds,
    true_hands,
    main,
    observer,
    history,
    contract,
    auctions,
    donor,
    rules,
):
    hidden = (
        {(rank, suit) for suit in COULEURS for rank in RANGS}
        - set(main)
        - {card for _, card in history}
    )
    actual_owner = {
        card: player
        for player, hand in enumerate(true_hands)
        for card in hand
    }
    trump = contract["atout"]
    declarer = contract["joueur"]
    actual_trumps = sum(
        card[1] == trump for card in true_hands[declarer]
    )
    key_cards = [
        ("V atout", ("V", trump)),
        ("9 atout", ("9", trump)),
        ("As atout", ("A", trump)),
    ] + [
        ("As hors atout", ("A", suit))
        for suit in COULEURS if suit != trump
    ]
    for category, card in key_cards:
        if card not in hidden:
            continue
        owner = actual_owner[card]
        if owner == observer:
            continue
        metrics["presence"][category].append(
            sum(card in world[owner] for world in worlds) / len(worlds)
        )

    for index, world in enumerate(worlds):
        predicted_trumps = sum(
            card[1] == trump for card in world[declarer]
        )
        error = abs(predicted_trumps - actual_trumps)
        metrics["trump_abs_error"].append(error)
        metrics["trump_exact"].append(error == 0)
        start_hands = [list(hand) for hand in world]
        for player, card in history:
            start_hands[player].append(card)
        random.seed(
            6_120_000 + donor * 100_000 + observer * 10_000
            + len(history) * 100 + index
        )
        replayed = rejouer_encheres(start_hands, donor, rules)
        differences = nb_differences(auctions, replayed)
        metrics["auction_difference"].append(differences)
        metrics["auction_exact"].append(differences == 0)
        metrics["auction_within_one"].append(differences <= 1)
        metrics["legal"].append(
            coherente(world, history, trump, rules)
        )


def _play_audit_deal(deal_id, seed):
    for attempt in range(30):
        game_seed = seed + deal_id * 1_000_003 + attempt * 97_409
        hands = _new_deal(game_seed)
        donor = deal_id % 4
        bots = _WORKER_BOTS
        for bot in bots:
            bot.historique = []
            bot.encheres = []
            bot.belote_declaree = None
        random.seed(game_seed ^ 0x5EED5EED)
        contract = phase_annonces(
            [list(hand) for hand in hands],
            donor,
            bots,
            REGLES_STANDARD,
            afficher=False,
        )
        if contract is None:
            continue
        auctions = list(bots[(donor + 1) % 4].encheres)
        for bot in bots:
            bot.encheres = auctions
            bot.historique = []
            bot.belote_declaree = None

        original_hands = [list(hand) for hand in hands]
        history = []
        trick = []
        leader = (donor + 1) % 4
        snapshots = [
            {
                "moment": "A",
                "hands": [list(hand) for hand in original_hands],
                "history": [],
            }
        ]
        for _ in range(32):
            player = (leader + len(trick)) % 4
            bot = bots[player]
            bot.historique = history
            bot.encheres = auctions
            bot.belote_declaree = None
            legal = cartes_jouables(
                hands[player], trick, contract["atout"], player,
                REGLES_STANDARD,
            )
            card = bot.jouer_carte(
                hands[player], legal, trick, contract, player,
                REGLES_STANDARD,
            )
            if card not in legal:
                raise RuntimeError(f"Carte illégale dans l'audit: {card}")
            hands[player].remove(card)
            trick.append((player, card))
            history.append((player, card))
            if len(trick) == 4:
                leader = gagnant_pli(trick, contract["atout"])[0]
                trick = []
                if len(history) == 8:
                    snapshots.append(
                        {
                            "moment": "B",
                            "hands": [list(hand) for hand in hands],
                            "history": list(history),
                        }
                    )
        if len(snapshots) != 2:
            raise RuntimeError("Les snapshots Pli 1/Pli 3 sont incomplets.")
        return {
            "donor": donor,
            "contract": contract,
            "auctions": auctions,
            "snapshots": snapshots,
        }
    raise RuntimeError(
        f"Aucune donne active trouvée pour l'audit #{deal_id} après 30 essais."
    )


def _audit_chunk(task):
    start_id, count, seed = task
    result = {
        moment: {method: _empty_world_metrics() for method in _AUDIT_METHODS}
        for moment in ("A", "B")
    }
    for offset in range(count):
        deal_id = start_id + offset
        deal = _play_audit_deal(deal_id, seed)
        contract = deal["contract"]
        auctions = deal["auctions"]
        observer = (contract["joueur"] + 1) % 4
        for snapshot in deal["snapshots"]:
            moment = snapshot["moment"]
            history = snapshot["history"]
            true_hands = snapshot["hands"]
            main = true_hands[observer]
            random.seed(
                seed + deal_id * 10_000 + (0 if moment == "A" else 5_000)
            )
            for method in _AUDIT_METHODS:
                started = time.perf_counter()
                if method == _AUDIT_METHODS[0]:
                    worlds = imaginer_hybride_v4(
                        main,
                        observer,
                        history,
                        auctions,
                        contract,
                        REGLES_STANDARD,
                        nb_mondes=10,
                        facteur_pool=5,
                    )
                else:
                    factor = 5 if method == _AUDIT_METHODS[1] else 3
                    worlds = imaginer_hybride_v5(
                        main,
                        observer,
                        [],
                        history,
                        auctions,
                        contract,
                        REGLES_STANDARD,
                        nb_mondes=10,
                        facteur_pool=factor,
                        fichier_belief_v2=str(_V2_BELIEF_MODEL),
                    )
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                current = result[moment][method]
                current["generation_ms"].append(elapsed_ms)
                _record_world_metrics(
                    current,
                    worlds,
                    true_hands,
                    main,
                    observer,
                    history,
                    contract,
                    auctions,
                    deal["donor"],
                    REGLES_STANDARD,
                )
    return result


def _merge_world_metrics(target, source):
    for moment in ("A", "B"):
        for method in _AUDIT_METHODS:
            for key, value in source[moment][method].items():
                if key == "presence":
                    for category, observations in value.items():
                        target[moment][method]["presence"][category].extend(
                            observations
                        )
                else:
                    target[moment][method][key].extend(value)


def _print_world_audit(result, nb_deals):
    categories = ("V atout", "9 atout", "As atout", "As hors atout")
    print(
        f"\nAUDIT QUALITÉ DES MONDES — {nb_deals} donnes actives, "
        f"10 mondes par méthode et position"
    )
    for moment, label in (("A", "Début Pli 1"), ("B", "Début Pli 3")):
        print(f"\n{label}")
        print(
            f"{'Méthode':<27} "
            + " ".join(f"{name:>13}" for name in categories)
            + f" {'MAE atouts':>11} {'Exact':>8}"
            + f" {'Ench. 0':>8} {'Ench. ≤1':>9}"
            + f" {'Légalité':>9} {'10 mondes ms':>14}"
        )
        print("-" * 130)
        for method in _AUDIT_METHODS:
            metrics = result[moment][method]
            category_text = []
            for category in categories:
                values = metrics["presence"][category]
                category_text.append(
                    f"{100 * statistics.mean(values):.1f}%"
                    if values else "n/a"
                )
            row = (
                f"{method:<27} "
                + " ".join(f"{value:>13}" for value in category_text)
                + f" {statistics.mean(metrics['trump_abs_error']):>11.3f}"
                + f" {100 * statistics.mean(metrics['trump_exact']):>7.1f}%"
                + f" {100 * statistics.mean(metrics['auction_exact']):>7.1f}%"
                + f" {100 * statistics.mean(metrics['auction_within_one']):>8.1f}%"
                + f" {100 * statistics.mean(metrics['legal']):>8.1f}%"
                + f" {statistics.mean(metrics['generation_ms']):>14.2f}"
            )
            print(row)
        reference = result[moment][_AUDIT_METHODS[0]]
        print(
            "Présence n — "
            + ", ".join(
                f"{name}: {len(reference['presence'][name])}"
                for name in categories
            )
        )


def _world_quality_audit(nb_deals, workers, seed, v2_model_path):
    global _V2_BELIEF_MODEL
    _V2_BELIEF_MODEL = Path(v2_model_path)
    context = mp.get_context("spawn")
    result = {
        moment: {method: _empty_world_metrics() for method in _AUDIT_METHODS}
        for moment in ("A", "B")
    }
    chunk_size = max(1, math.ceil(nb_deals / (workers * 2)))
    tasks = [
        (start, min(chunk_size, nb_deals - start), seed)
        for start in range(0, nb_deals, chunk_size)
    ]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_worker_init,
        initargs=(str(v2_model_path),),
    ) as executor:
        for completed, partial in enumerate(executor.map(_audit_chunk, tasks), 1):
            _merge_world_metrics(result, partial)
            print(
                f"Audit des mondes : lot {completed}/{len(tasks)} terminé.",
                flush=True,
            )
    _print_world_audit(result, nb_deals)
    return result


def entrainer(
    nb_donnes=120_000,
    epochs=15,
    seed=20261206,
    workers=_DEFAULT_WORKERS,
    crash_test_donnes=200,
    chunk_size=250,
    dataset_cache=_DEFAULT_CACHE,
    model_path=_DEFAULT_MODEL,
    audit_donnes=300,
):
    if nb_donnes < 1:
        raise ValueError("nb_donnes doit être positif.")
    if workers < 1:
        raise ValueError("workers doit être positif.")
    if nb_donnes != 120_000:
        print(
            "Mode non standard : le split validation sera de 5 % "
            "(le défaut reste strictement 114k/6k).",
            flush=True,
        )

    torch.set_num_threads(1)
    if not Path(_V1_MODEL).is_file():
        raise FileNotFoundError(f"Belief v1 introuvable : {_V1_MODEL}")
    if not Path(_V2_CARD_MODEL).is_file():
        raise FileNotFoundError(f"Modèle de cartes V2 introuvable : {_V2_CARD_MODEL}")
    if not (_BASE_DIR / "ia_pli1_pro.pt").is_file():
        raise FileNotFoundError("Modèle Pli1Pro introuvable : ia_pli1_pro.pt")
    if not (_BASE_DIR / "ia_pli2_pro.pt").is_file():
        raise FileNotFoundError("Modèle Pli2Pro introuvable : ia_pli2_pro.pt")

    data = _generate_or_load_cache(
        dataset_cache,
        nb_donnes,
        seed,
        workers,
        crash_test_donnes,
        chunk_size,
    )
    train_rows, validation_rows, validation_deals = _split_by_deal(
        data, nb_donnes, seed
    )
    print(
        f"Split par donne : {nb_donnes - len(validation_deals):,} train / "
        f"{len(validation_deals):,} validation; "
        f"{len(train_rows):,}/{len(validation_rows):,} états.",
        flush=True,
    )

    model, device, best_epoch, best_loss = _train_model(
        data,
        train_rows,
        validation_rows,
        model_path,
        epochs,
        seed,
    )
    neural_results = _neural_validation_audit(
        data, validation_rows, model, device
    )
    world_results = _world_quality_audit(
        audit_donnes,
        workers,
        seed + 50_000_000,
        model_path,
    )
    return {
        "cache": str(dataset_cache),
        "model": str(model_path),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "neural_audit": neural_results,
        "world_audit": world_results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--donnees", type=int, default=120_000)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--workers", type=int, default=_DEFAULT_WORKERS)
    parser.add_argument("--crash-test-donnes", type=int, default=200)
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--dataset-cache", type=Path, default=_DEFAULT_CACHE)
    parser.add_argument("--model-path", type=Path, default=_DEFAULT_MODEL)
    parser.add_argument("--audit-donnes", type=int, default=300)
    args = parser.parse_args()
    _verifier_invariance_rotation_belief_v2()
    print("Invariance de rotation Belief v2 : OK (bit à bit).", flush=True)
    entrainer(
        nb_donnes=args.donnees,
        epochs=args.epochs,
        seed=args.seed,
        workers=args.workers,
        crash_test_donnes=args.crash_test_donnes,
        chunk_size=args.chunk_size,
        dataset_cache=args.dataset_cache,
        model_path=args.model_path,
        audit_donnes=args.audit_donnes,
    )


if __name__ == "__main__":
    from ia_belief_v2 import _verifier_invariance_rotation_belief_v2

    main()
