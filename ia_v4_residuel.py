"""V4 residual policy trained on centered counterfactual advantages."""

import math
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from bot_hybride_cpp import BotHybrideCPP
from bot_mc_ia_v6 import BotMCIAv6
from bench_clean import bench_miroir
from entrainer_v4_plis1_2 import _decision_groups, _load_dataset_cache
from ia_encodage_v2 import encoder_carte_v2
from ia_modele_v2 import (
    FICHIER_V2_DEFAUT,
    JoueurIA_V2,
    charger_v2,
)
from ia_v4_plis1_2 import (
    FICHIER_V4_DEFAUT,
    JoueurV4Plis12,
    encoder_situation_v4,
)


_BASE_DIR = Path(__file__).resolve().parent
_DATASET_PATH = _BASE_DIR / "dataset_v4_plis1_2.npz"
_MODEL_PATH = _BASE_DIR / "ia_v4_residuel.pt"
_CARD_COUNT = 496
_V2_INPUT_COUNT = 324
_V2_SITUATION_END = 290
_V4_CARD_START = 462
_MAX_CANDIDATES = 8
_DEFAULT_SEED = 20261203


class ModeleV4Residuel(nn.Module):
    """V2 score rescaled and corrected by a zero-initialized V4 delta."""

    def __init__(self, scale_init=0.25):
        super().__init__()
        self.delta = nn.Sequential(
            nn.Linear(_CARD_COUNT, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(128, 1),
        )
        self.scale_v2 = nn.Parameter(
            torch.tensor(float(scale_init), dtype=torch.float32)
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, inputs, v2_scores):
        delta = self.delta(inputs).squeeze(-1)
        return self.scale_v2 * v2_scores + delta


def _v2_features_from_v4(features):
    if features.shape[-1] != _CARD_COUNT:
        raise ValueError(
            f"Entrée V4 attendue sur {_CARD_COUNT} colonnes, "
            f"reçu {features.shape}"
        )
    return np.concatenate(
        (
            features[..., :_V2_SITUATION_END],
            features[..., _V4_CARD_START:_CARD_COUNT],
        ),
        axis=-1,
    )


def _compute_v2_scores(features, model, batch_size=2048):
    scores = np.empty(len(features), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            end = min(start + batch_size, len(features))
            inputs = _v2_features_from_v4(features[start:end])
            if inputs.shape[1] != _V2_INPUT_COUNT:
                raise RuntimeError(
                    f"Vue V2 incorrecte: {inputs.shape}, "
                    f"attendu (*, {_V2_INPUT_COUNT})"
                )
            scores[start:end] = (
                model(torch.from_numpy(inputs)).squeeze(1).numpy()
            )
    return scores


def _verify_v2_scores(features, scores, model, batch_size=2048):
    if not len(scores):
        raise ValueError("Le cache de données est vide")
    indices = np.linspace(
        0, len(scores) - 1, num=min(10, len(scores)), dtype=np.int64
    )
    checked_batches = {}
    for index in indices:
        start = (int(index) // batch_size) * batch_size
        end = min(start + batch_size, len(features))
        if start not in checked_batches:
            inputs = _v2_features_from_v4(features[start:end])
            with torch.no_grad():
                checked_batches[start] = (
                    model(torch.from_numpy(inputs)).squeeze(1).numpy()
                )
        recomputed = checked_batches[start]
        local_index = int(index) - start
        if not np.array_equal(recomputed[local_index], scores[index]):
            raise RuntimeError(
                f"Score V2 non identique bit à bit à l'index {index}: "
                f"{recomputed[local_index]} != {scores[index]}"
            )
    print(
        f"Encodage V2 vérifié: 290 + 34 colonnes; "
        f"{len(indices)} scores reproduits bit à bit.",
        flush=True,
    )


def _store_v2_scores(cache_path, scores):
    cache_path = Path(cache_path)
    temporary_path = cache_path.with_name(cache_path.name + ".tmp")
    with np.load(cache_path, allow_pickle=False) as archive:
        if "v2_scores" in archive:
            previous = archive["v2_scores"]
            if not np.array_equal(previous, scores):
                raise RuntimeError(
                    "Les v2_scores déjà présents ne correspondent plus "
                    "au réseau V2 chargé"
                )
            return
        arrays = {
            name: archive[name]
            for name in archive.files
        }
    with temporary_path.open("wb") as stream:
        np.savez(stream, **arrays, v2_scores=scores)
    temporary_path.replace(cache_path)


def _padded_batch(data, scores_v2, groups):
    batch_size = len(groups)
    features = np.zeros(
        (batch_size, _MAX_CANDIDATES, _CARD_COUNT), dtype=np.float32
    )
    targets = np.zeros((batch_size, _MAX_CANDIDATES), dtype=np.float32)
    base_scores = np.zeros_like(targets)
    mask = np.zeros_like(targets)
    for index, rows in enumerate(groups):
        count = len(rows)
        if not 2 <= count <= _MAX_CANDIDATES:
            raise ValueError(
                f"Nombre de candidats invalide dans une décision: {count}"
            )
        features[index, :count] = data["features"][rows]
        targets[index, :count] = data["targets"][rows]
        base_scores[index, :count] = scores_v2[rows]
        mask[index, :count] = 1.0
    return features, targets, base_scores, mask


def _centered_loss(predictions, targets, mask, loss_fn):
    counts = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    centered_predictions = (
        predictions
        - (predictions * mask).sum(dim=1, keepdim=True) / counts
    ) * mask
    centered_targets = (
        targets - (targets * mask).sum(dim=1, keepdim=True) / counts
    ) * mask
    return (
        loss_fn(centered_predictions, centered_targets) * mask
    ).sum() / mask.sum().clamp_min(1.0)


def _initial_scale(data, v2_scores, groups):
    numerator = 0.0
    denominator = 0.0
    for rows in groups:
        scores = v2_scores[rows].astype(np.float64)
        targets = data["targets"][rows].astype(np.float64)
        scores -= scores.mean()
        targets -= targets.mean()
        numerator += float(np.dot(scores, targets))
        denominator += float(np.dot(scores, scores))
    if denominator <= 1e-12:
        return 0.25
    estimate = numerator / denominator
    return float(estimate) if estimate > 0.0 else 0.25


def _train_epoch(
    model, optimizer, data, v2_scores, groups, batch_decisions,
    device, loss_fn, rng,
):
    model.train()
    order = rng.permutation(len(groups))
    total_loss = 0.0
    total_candidates = 0
    for start in range(0, len(order), batch_decisions):
        batch_groups = [
            groups[index]
            for index in order[start:start + batch_decisions]
        ]
        features, targets, base_scores, mask = _padded_batch(
            data, v2_scores, batch_groups
        )
        features = torch.from_numpy(features).to(device)
        targets = torch.from_numpy(targets).to(device)
        base_scores = torch.from_numpy(base_scores).to(device)
        mask = torch.from_numpy(mask).to(device)
        loss = _centered_loss(
            model(features, base_scores), targets, mask, loss_fn
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        count = int(mask.sum().item())
        total_loss += float(loss.item()) * count
        total_candidates += count
    return total_loss / max(total_candidates, 1)


def _evaluate(model, data, v2_scores, groups, batch_decisions, device, loss_fn):
    model.eval()
    total_loss = 0.0
    total_candidates = 0
    regrets = []
    predictions_by_group = []
    with torch.no_grad():
        for start in range(0, len(groups), batch_decisions):
            batch_groups = groups[start:start + batch_decisions]
            features, targets, base_scores, mask = _padded_batch(
                data, v2_scores, batch_groups
            )
            features = torch.from_numpy(features).to(device)
            targets_tensor = torch.from_numpy(targets).to(device)
            base_scores = torch.from_numpy(base_scores).to(device)
            mask_tensor = torch.from_numpy(mask).to(device)
            predictions = model(features, base_scores)
            loss = _centered_loss(
                predictions, targets_tensor, mask_tensor, loss_fn
            )
            count = int(mask_tensor.sum().item())
            total_loss += float(loss.item()) * count
            total_candidates += count
            prediction_values = predictions.cpu().numpy()
            for index, rows in enumerate(batch_groups):
                k = len(rows)
                values = data["targets"][rows]
                chosen = int(prediction_values[index, :k].argmax())
                regrets.append(float(values.max() - values[chosen]))
                predictions_by_group.append(prediction_values[index, :k].copy())
    return (
        total_loss / max(total_candidates, 1),
        float(np.mean(regrets)),
        predictions_by_group,
    )


def _audit(model, data, validation_rows, v2_scores, batch_decisions, device):
    groups = _decision_groups(data, validation_rows)
    _, _, prediction_groups = _evaluate(
        model, data, v2_scores, groups, batch_decisions, device,
        nn.SmoothL1Loss(beta=0.3, reduction="none"),
    )
    metrics = {}
    by_trick = {1: {"V4Res": [], "V2": [], "top1_res": [], "top1_v2": []},
                2: {"V4Res": [], "V2": [], "top1_res": [], "top1_v2": []}}
    for group, predictions in zip(groups, prediction_groups):
        trick = int(data["ply_ids"][group[0]])
        targets = data["targets"][group]
        residual_choice = int(predictions.argmax())
        v2_choice_rows = np.flatnonzero(data["chosen"][group])
        if len(v2_choice_rows) != 1:
            raise RuntimeError("Il faut exactement un coup V2 choisi par décision")
        v2_choice = int(v2_choice_rows[0])
        best = float(targets.max())
        by_trick[trick]["V4Res"].append(
            best - float(targets[residual_choice])
        )
        by_trick[trick]["V2"].append(best - float(targets[v2_choice]))
        by_trick[trick]["top1_res"].append(
            targets[residual_choice] >= best - 1e-4
        )
        by_trick[trick]["top1_v2"].append(
            targets[v2_choice] >= best - 1e-4
        )

    for trick in (1, 2):
        regret_res = np.asarray(by_trick[trick]["V4Res"], dtype=np.float64)
        regret_v2 = np.asarray(by_trick[trick]["V2"], dtype=np.float64)
        differences = regret_res - regret_v2
        margin = (
            1.96 * differences.std(ddof=1) / math.sqrt(len(differences))
            if len(differences) > 1 else 0.0
        )
        ci = (float(differences.mean() - margin),
              float(differences.mean() + margin))
        metrics[trick] = {
            "top1_v4_residuel": float(np.mean(by_trick[trick]["top1_res"])),
            "top1_v2": float(np.mean(by_trick[trick]["top1_v2"])),
            "regret_v4_residuel": float(regret_res.mean()),
            "regret_v2": float(regret_v2.mean()),
            "regret_diff_ci95": ci,
        }
        print(
            f"  Pli {trick} ({len(differences)} décisions): "
            f"Top-1 V4Res {100*metrics[trick]['top1_v4_residuel']:.2f}% ; "
            f"V2 {100*metrics[trick]['top1_v2']:.2f}% ; "
            f"regret V4Res {regret_res.mean():.5f} ; "
            f"V2 {regret_v2.mean():.5f} ; "
            f"V4Res−V2 IC95% [{ci[0]:.5f}, {ci[1]:.5f}]",
            flush=True,
        )

    all_differences = np.concatenate(
        [
            np.asarray(by_trick[trick]["V4Res"], dtype=np.float64)
            - np.asarray(by_trick[trick]["V2"], dtype=np.float64)
            for trick in (1, 2)
        ]
    )
    metrics["global_regret_diff"] = float(all_differences.mean())
    global_margin = (
        1.96 * all_differences.std(ddof=1) / math.sqrt(len(all_differences))
        if len(all_differences) > 1 else 0.0
    )
    metrics["global_regret_diff_ci95"] = (
        metrics["global_regret_diff"] - global_margin,
        metrics["global_regret_diff"] + global_margin,
    )
    p2_ci = metrics[2]["regret_diff_ci95"]
    metrics["benchmark_gate_open"] = bool(
        (
            metrics[1]["regret_diff_ci95"][1] < 0.0
            and metrics[2]["regret_diff_ci95"][1] < 0.0
        )
        or (
            metrics["global_regret_diff"] < 0.0
            and p2_ci[0] <= 0.0
        )
    )
    print(
        f"  Différence globale de regret V4Res−V2: "
        f"{metrics['global_regret_diff']:+.5f}, "
        f"IC95% [{metrics['global_regret_diff_ci95'][0]:+.5f}, "
        f"{metrics['global_regret_diff_ci95'][1]:+.5f}]; "
        f"pas de dégradation significative au pli 2: "
        f"{'oui' if p2_ci[0] <= 0.0 else 'non'}.",
        flush=True,
    )
    return metrics


def entrainer_residuel(
    dataset_cache=_DATASET_PATH,
    output_model=_MODEL_PATH,
    v2_file=FICHIER_V2_DEFAUT,
    batch_decisions=256,
    epochs=15,
    seed=_DEFAULT_SEED,
):
    if batch_decisions < 1 or epochs < 1:
        raise ValueError("batch_decisions et epochs doivent être positifs")
    dataset_cache = Path(dataset_cache)
    started = time.perf_counter()
    data = _load_dataset_cache(
        dataset_cache, expected_donnes=50_000, expected_seed=seed
    )
    unique_deals = np.unique(data["deal_ids"])
    if len(unique_deals) != 50_000:
        raise ValueError(
            f"Le cache doit contenir 50 000 donnes, reçu {len(unique_deals)}"
        )
    print(
        f"Cache chargé en {time.perf_counter()-started:.2f} s: "
        f"{len(unique_deals)} donnes, {len(data['targets'])} cartes candidates.",
        flush=True,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)
    v2_model = charger_v2(v2_file).cpu().eval()
    score_batch_size = 2048
    v2_scores = _compute_v2_scores(
        data["features"], v2_model, batch_size=score_batch_size
    )
    _verify_v2_scores(
        data["features"], v2_scores, v2_model, batch_size=score_batch_size
    )
    _store_v2_scores(dataset_cache, v2_scores)

    validation_deal_count = max(1, int(round(len(unique_deals) * 0.05)))
    validation_deals = np.random.default_rng(seed).choice(
        unique_deals, size=validation_deal_count, replace=False
    )
    validation_rows = np.isin(data["deal_ids"], validation_deals)
    train_groups = _decision_groups(data, ~validation_rows)
    validation_groups = _decision_groups(data, validation_rows)
    if len(train_groups) != 95_000 or len(validation_groups) != 5_000:
        raise RuntimeError(
            "Le split strict attendu est 95 000/5 000 décisions, reçu "
            f"{len(train_groups)}/{len(validation_groups)}"
        )

    scale_init = _initial_scale(data, v2_scores, train_groups)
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
    best_regret = math.inf
    best_epoch = 0
    output_model = Path(output_model)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"Entraînement résiduel sur {device}: "
        f"{len(train_groups)} décisions train / "
        f"{len(validation_groups)} validation, batch {batch_decisions}, "
        f"scale_v2 initial={scale_init:.6g}.",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        train_loss = _train_epoch(
            model, optimizer, data, v2_scores, train_groups,
            batch_decisions, device, loss_fn,
            np.random.default_rng(seed + epoch),
        )
        val_loss, val_regret, _ = _evaluate(
            model, data, v2_scores, validation_groups,
            batch_decisions, device, loss_fn,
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
        f"{best_regret:.5f}, checkpoint {output_model}.",
        flush=True,
    )
    audit = _audit(
        model, data, validation_rows, v2_scores,
        batch_decisions, device,
    )
    return {
        "model": str(output_model),
        "best_epoch": best_epoch,
        "best_validation_regret": best_regret,
        "audit": audit,
    }


@lru_cache(maxsize=None)
def _load_residual_model(path):
    model = ModeleV4Residuel().cpu()
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


class JoueurV4Residuel(JoueurV4Plis12):
    """Use residual V2+V4 action scores in the first two tricks."""

    nom = "Joueur V4 Résiduel"

    def __init__(
        self,
        fichier_residuel=str(_MODEL_PATH),
        fichier_v2=FICHIER_V2_DEFAUT,
    ):
        super().__init__(
            fichier_v4=FICHIER_V4_DEFAUT, fichier_v2=fichier_v2
        )
        self.fichier_residuel = fichier_residuel

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if not jouables:
            raise ValueError("Le joueur a reçu une liste de coups vide")
        if len(jouables) == 1:
            return jouables[0]
        if len(self.historique) >= 8:
            self.ia_v2.historique = list(self.historique)
            self.ia_v2.encheres = list(self.encheres) if self.encheres else []
            self.ia_v2.belote_declaree = self.belote_declaree
            return self.ia_v2.jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        atout = contrat["atout"]
        situation = encoder_situation_v4(
            main, pli, self.historique, contrat, joueur, regles,
            self.encheres, self.belote_declaree,
        )
        defense_purgee = bool(situation[282])
        card_features = np.stack(
            [
                encoder_carte_v2(
                    card, atout, main, self.historique, pli, defense_purgee
                )
                for card in jouables
            ]
        )
        features = np.concatenate(
            (
                np.repeat(situation[None, :], len(jouables), axis=0),
                card_features,
            ),
            axis=1,
        )
        v2_inputs = _v2_features_from_v4(features)
        v2_model = charger_v2(self.fichier_v2).cpu().eval()
        with torch.no_grad():
            scores_v2 = v2_model(torch.from_numpy(v2_inputs)).squeeze(1)
            values = _load_residual_model(self.fichier_residuel)(
                torch.from_numpy(features), scores_v2
            ).numpy()
        selected = jouables[int(values.argmax())]
        return self._arbitrer_equivalentes(
            jouables, selected, main, pli, atout, joueur
        )


class BotV4ResiduelHybrideCPP(BotHybrideCPP):
    """Use V4 residual for tricks one and two, hybrid DDS afterwards."""

    nom = "Bot V4 Résiduel Hybride CPP"

    def __init__(self):
        super().__init__(
            pli_seuil_cpp=3,
            nb_simulations=40,
            facteur_pool=5,
        )
        self.ia_residuel = JoueurV4Residuel()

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


def main():
    result = entrainer_residuel()
    if not result["audit"]["benchmark_gate_open"]:
        print(
            "Audit non concluant au seuil demandé; les duels terrain "
            "ne seront pas lancés.",
            flush=True,
        )
        return

    print("\nDuel 1: V4 Résiduel plis 1-2 vs V2 partout", flush=True)
    duel_1 = bench_miroir(
        lambda: JoueurV4Residuel(),
        lambda: JoueurIA_V2(),
        nb_donnes=1000,
        seed_base=42,
    )
    if duel_1["mean"] <= 0.0:
        print(
            "Le Duel 1 n'est pas positif; le Duel 2 est ignoré.",
            flush=True,
        )
        return

    print("\nDuel 2: V4 Résiduel + Hybride CPP vs BotMCIAv6", flush=True)
    bench_miroir(
        lambda: BotV4ResiduelHybrideCPP(),
        lambda: BotMCIAv6(),
        nb_donnes=200,
        seed_base=42,
    )


if __name__ == "__main__":
    main()
