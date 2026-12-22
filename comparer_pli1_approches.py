"""Train and compare autonomous, residual, and classical-hybrid first-trick policies."""

import concurrent.futures
import math
import multiprocessing as mp
import os
import random
import statistics
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import entrainer_pli1_pro as trainer
from bench_clean import _distribuer
from ia_modele_v2 import JoueurIA_V2
from ia_pli1_pro import (
    FICHIER_PLI1_PRO_DEFAUT,
    JoueurPli1Pro,
    _arbitrer_equivalentes,
    _charger_modele_pli1_pro,
    _score_v2_candidates,
    encoder_pli1_pro,
)
from moteur import cartes_jouables
from partie import jouer_donne
from regles import REGLES_STANDARD


_ROOT = Path(__file__).resolve().parent
_DATASET = _ROOT / "dataset_pli1_pro_250k.npz"
_AUTO_MODEL_PATH = _ROOT / "ia_pli1_autonome.pt"
_PRO_MODEL_PATH = Path(FICHIER_PLI1_PRO_DEFAUT)
_SEED = 20261210
_NB_DEALS = 250_000
_VALIDATION_DEALS = 10_000
_BATCH_DECISIONS = 512
_EPOCHS = 20
_DUEL_DEALS = 10_000
_DUEL_SEED = 20_000
_DUEL_CHUNK = 100
_WORKERS = min(8, os.cpu_count() or 4)

_DUEL_CANDIDATES = None
_DUEL_V2_BOTS = None


class ModelePli1Autonome(nn.Module):
    """Direct action-value model that never consumes a V2 score."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(250, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(384, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(self, inputs):
        return self.network(inputs).squeeze(-1)


@lru_cache(maxsize=4)
def _load_autonomous_model(path):
    model = ModelePli1Autonome().cpu()
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _reset_bot(bot):
    bot.historique = []
    bot.encheres = []
    bot.belote_declaree = None
    if hasattr(bot, "last_scores"):
        bot.last_scores = None
    if hasattr(bot, "lead_decisions"):
        bot.lead_decisions = 0
        bot.deviation_count = 0


def _card_score_map(cards, scores):
    if len(cards) != len(scores):
        raise RuntimeError("Vecteur de scores incompatible avec les coups légaux.")
    return {card: float(score) for card, score in zip(cards, scores)}


def _select_and_arbitrate(
    cards, scores, main, pli, trump, history, player, defensive=True
):
    selected = cards[int(np.argmax(scores))]
    return _arbitrer_equivalentes(
        cards, selected, main, pli, trump, history, player, defensive
    )


def _evaluate_network(kind, path, main, legal, trick, contract, player, bot):
    features = encoder_pli1_pro(
        main, trick, bot.encheres, contract, player, legal, REGLES_STANDARD
    )
    with torch.no_grad():
        if kind == "autonome":
            scores = _load_autonomous_model(str(path))(
                torch.from_numpy(features)
            ).numpy()
        elif kind == "pro":
            v2_scores = _score_v2_candidates(
                main,
                legal,
                trick,
                contract,
                player,
                REGLES_STANDARD,
                bot.historique,
                bot.encheres,
                bot.belote_declaree,
                bot.fichier,
            )
            scores = _charger_modele_pli1_pro(str(path))(
                torch.from_numpy(features),
                torch.from_numpy(v2_scores),
            ).numpy()
        else:
            raise ValueError(f"Type de réseau inconnu: {kind}")
    return np.asarray(scores, dtype=np.float32)


class JoueurPli1Autonome(JoueurIA_V2):
    """Use only the autonomous Pli 1 network on the first trick."""

    nom = "IA Pli1 Autonome"

    def __init__(self, fichier_autonome=_AUTO_MODEL_PATH):
        super().__init__()
        self.fichier_autonome = str(fichier_autonome)

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(self.historique) >= 4 or len(jouables) <= 1:
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )
        features = encoder_pli1_pro(
            main, pli, self.encheres, contrat, joueur, jouables, regles
        )
        with torch.no_grad():
            scores = _load_autonomous_model(self.fichier_autonome)(
                torch.from_numpy(features)
            ).numpy()
        return _select_and_arbitrate(
            jouables,
            scores,
            main,
            pli,
            contrat["atout"],
            self.historique,
            joueur,
            self.arbitrage_defensif,
        )


class JoueurPli1ClassiqueHybride(JoueurIA_V2):
    """Use a classic lead reference, with a thresholded neural override."""

    nom = "IA Pli1 Classique Hybride"

    def __init__(
        self,
        seuil_pts,
        best_kind,
        fichier_autonome=_AUTO_MODEL_PATH,
        fichier_pli1_pro=_PRO_MODEL_PATH,
    ):
        super().__init__()
        if best_kind not in ("autonome", "pro"):
            raise ValueError(f"Réseau best_net inconnu: {best_kind}")
        self.seuil_pts = float(seuil_pts)
        self.best_kind = best_kind
        self.fichier_autonome = str(fichier_autonome)
        self.fichier_pli1_pro = str(fichier_pli1_pro)
        self.lead_decisions = 0
        self.deviation_count = 0
        self.last_scores = None

    def _classic_candidates(self, main, legal, contract, player):
        trump = contract["atout"]
        declarer = int(contract["joueur"])
        teammate = (player + 2) % 4
        enemy_colors = {
            decision[1]
            for seat, decision in self.encheres
            if seat % 2 != player % 2
            and isinstance(decision, tuple)
            and len(decision) == 2
        }
        partner_colors = {
            decision[1]
            for seat, decision in self.encheres
            if seat == teammate
            and isinstance(decision, tuple)
            and len(decision) == 2
        }
        trumps = [card for card in main if card[1] == trump]

        if player == declarer:
            if (
                contract.get("coinche", 0) == 0
                and ("V", trump) in main
                and ("9", trump) in main
                and len(trumps) >= 3
            ):
                return [("V", trump)]
            if ("9", trump) in main and ("V", trump) not in main:
                small_trumps = [
                    card for card in legal
                    if card[1] == trump and card[0] not in ("V", "9")
                ]
                if small_trumps:
                    return small_trumps
            return []

        if player == (declarer + 2) % 4:
            small_trumps = [
                card for card in legal
                if card[1] == trump and card[0] not in ("V", "9")
            ]
            if small_trumps:
                return small_trumps
            if not trumps:
                outside_aces = [
                    card for card in legal
                    if card[0] == "A"
                    and card[1] != trump
                    and card[1] not in enemy_colors
                ]
                if outside_aces:
                    return outside_aces
            return []

        outside_aces = [
            card for card in legal
            if card[0] == "A"
            and card[1] != trump
            and card[1] not in enemy_colors
        ]
        if outside_aces:
            return outside_aces
        partner_suit_cards = [
            card for card in legal if card[1] in partner_colors
        ]
        if partner_suit_cards:
            return partner_suit_cards
        if contract.get("coinche", 0) > 0:
            non_trumps = [card for card in legal if card[1] != trump]
            if non_trumps:
                return non_trumps
        return []

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(self.historique) >= 4 or len(jouables) <= 1:
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        scores = _evaluate_network(
            self.best_kind,
            self.fichier_autonome
            if self.best_kind == "autonome"
            else self.fichier_pli1_pro,
            main,
            jouables,
            pli,
            contrat,
            joueur,
            self,
        )
        score_by_card = _card_score_map(jouables, scores)
        c_ai = _select_and_arbitrate(
            jouables,
            scores,
            main,
            pli,
            contrat["atout"],
            self.historique,
            joueur,
            self.arbitrage_defensif,
        )
        if len(self.historique) != 0 or pli:
            return c_ai

        self.lead_decisions += 1
        classic_candidates = self._classic_candidates(
            main, jouables, contrat, joueur
        )
        if classic_candidates:
            classic_scores = [score_by_card[card] for card in classic_candidates]
            c_classique = _select_and_arbitrate(
                classic_candidates,
                classic_scores,
                main,
                pli,
                contrat["atout"],
                self.historique,
                joueur,
                self.arbitrage_defensif,
            )
        else:
            c_classique = c_ai

        difference_points = (
            score_by_card[c_ai] - score_by_card[c_classique]
        ) * 100.0
        use_ai = difference_points > self.seuil_pts
        if use_ai and c_ai != c_classique:
            self.deviation_count += 1
        self.last_scores = {
            "cards": list(jouables),
            "scores": scores.copy(),
            "c_ai": c_ai,
            "c_classique": c_classique,
            "deviation_points": difference_points,
            "used_ai": use_ai,
        }
        return c_ai if use_ai else c_classique


def _train_autonomous(data, train_groups, validation_groups):
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS est indisponible; l'entraînement autonome demandé exige MPS."
        )
    device = torch.device("mps")
    torch.manual_seed(_SEED + 1)
    np.random.seed(_SEED + 1)
    model = ModelePli1Autonome().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4, weight_decay=2e-3
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=_EPOCHS
    )
    best_regret = math.inf
    best_epoch = 0
    rng = np.random.default_rng(_SEED + 1)
    print(
        f"Entraînement MPS: {len(train_groups):,} décisions train / "
        f"{len(validation_groups):,} validation; "
        f"batch={_BATCH_DECISIONS}; epochs={_EPOCHS}.",
        flush=True,
    )
    for epoch in range(1, _EPOCHS + 1):
        model.train()
        order = rng.permutation(len(train_groups))
        loss_sum = 0.0
        batch_count = 0
        for start in range(0, len(order), _BATCH_DECISIONS):
            batch_groups = [
                train_groups[index]
                for index in order[start:start + _BATCH_DECISIONS]
            ]
            x, y, _, mask = trainer._padded_batch(data, batch_groups)
            x_tensor = torch.from_numpy(x).to(device)
            y_tensor = torch.from_numpy(y).to(device)
            mask_tensor = torch.from_numpy(mask).to(device)
            loss = trainer._centered_mse(
                model(x_tensor), y_tensor, mask_tensor
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
            batch_count += 1

        validation_regrets, _ = _predict_regrets(
            data,
            validation_groups,
            "autonome",
            model,
            device,
        )
        validation_mean = float(validation_regrets.mean()) / 100.0
        scheduler.step()
        if validation_mean < best_regret:
            best_regret = validation_mean
            best_epoch = epoch
            temporary = _AUTO_MODEL_PATH.with_name(
                _AUTO_MODEL_PATH.name + ".tmp"
            )
            torch.save(
                {
                    "model_state_dict": {
                        name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()
                    },
                    "input_dim": 250,
                    "epoch": epoch,
                    "validation_regret": best_regret,
                    "seed": _SEED + 1,
                    "architecture": "250-384-192-96-1",
                },
                temporary,
            )
            temporary.replace(_AUTO_MODEL_PATH)
        print(
            f"Epoch {epoch:02d}/{_EPOCHS} — "
            f"loss {loss_sum / max(batch_count, 1):.6f}, "
            f"regret validation {validation_regrets.mean():.3f} pt, "
            f"lr {scheduler.get_last_lr()[0]:.2e}",
            flush=True,
        )

    if best_epoch == 0 or not _AUTO_MODEL_PATH.is_file():
        raise RuntimeError("Aucun checkpoint autonome de validation produit.")
    model_cpu = _load_autonomous_model(str(_AUTO_MODEL_PATH))
    print(
        f"Meilleur modèle autonome: epoch {best_epoch}, "
        f"regret validation {best_regret * 100.0:.3f} pt; "
        f"sauvegardé dans {_AUTO_MODEL_PATH.name}.",
        flush=True,
    )
    return model_cpu, best_epoch


def _predict_regrets(data, groups, kind, model=None, device=torch.device("cpu")):
    regrets = []
    choices = []
    if kind == "v2":
        for rows in groups:
            chosen = np.flatnonzero(data["chosen_v2"][rows])
            if len(chosen) != 1:
                raise RuntimeError("Choix V2 absent ou multiple.")
            targets = data["targets"][rows]
            choices.append(int(chosen[0]))
            regrets.append(float(targets.max() - targets[int(chosen[0])]) * 100.0)
        return np.asarray(regrets), choices

    if model is None:
        raise ValueError(f"Modèle requis pour le type {kind}.")
    model.eval()
    with torch.no_grad():
        for start in range(0, len(groups), _BATCH_DECISIONS):
            batch_groups = groups[start:start + _BATCH_DECISIONS]
            x, _, v2_scores, _ = trainer._padded_batch(data, batch_groups)
            x_tensor = torch.from_numpy(x).to(device)
            if kind == "autonome":
                predictions = model(x_tensor)
            elif kind == "pro":
                predictions = model(
                    x_tensor,
                    torch.from_numpy(v2_scores).to(device),
                )
            else:
                raise ValueError(f"Type de modèle inconnu: {kind}")
            predictions = predictions.detach().cpu().numpy()
            for offset, rows in enumerate(batch_groups):
                count = len(rows)
                chosen = int(predictions[offset, :count].argmax())
                targets = data["targets"][rows]
                choices.append(chosen)
                regrets.append(
                    float(targets.max() - targets[chosen]) * 100.0
                )
    return np.asarray(regrets, dtype=np.float64), choices


def _validation_split(data):
    unique_deals = np.unique(data["deal_ids"])
    if len(unique_deals) != _NB_DEALS:
        raise ValueError(
            f"Dataset attendu: {_NB_DEALS:,} donnes, trouvé {len(unique_deals):,}."
        )
    validation_deals = np.random.default_rng(_SEED).choice(
        unique_deals, size=_VALIDATION_DEALS, replace=False
    )
    validation_rows = np.isin(data["deal_ids"], validation_deals)
    train_groups = trainer._decision_groups(data, ~validation_rows)
    validation_groups = trainer._decision_groups(data, validation_rows)
    if (
        len(train_groups) != _NB_DEALS - _VALIDATION_DEALS
        or len(validation_groups) != _VALIDATION_DEALS
    ):
        raise RuntimeError(
            f"Split strict incorrect: {len(train_groups):,}/"
            f"{len(validation_groups):,} décisions."
        )
    print(
        f"Split par donne confirmé: {len(train_groups):,} train / "
        f"{len(validation_groups):,} validation.",
        flush=True,
    )
    return train_groups, validation_groups


def _validation_masks(data, groups):
    masks = {
        "Global": [],
        "Entame": [],
        "80–100": [],
        "≥110 ou coinchés": [],
        "Coinchés": [],
    }
    for rows in groups:
        lead = bool(data["is_lead"][rows[0]])
        value = int(data["contract_value"][rows[0]])
        coinched = bool(data["is_coinched"][rows[0]])
        masks["Global"].append(True)
        masks["Entame"].append(lead)
        masks["80–100"].append(80 <= value <= 100)
        masks["≥110 ou coinchés"].append(value >= 110 or coinched)
        masks["Coinchés"].append(coinched)
    return {name: np.asarray(values, dtype=bool) for name, values in masks.items()}


def _print_validation_audit(data, groups, regrets):
    masks = _validation_masks(data, groups)
    print("\n=== Audit validation: regret moyen en points (10 000 décisions) ===")
    print("| Segment | n | V2 | Pli1Pro résiduel | Pli1Autonome |")
    print("|---|---:|---:|---:|---:|")
    for segment, mask in masks.items():
        count = int(mask.sum())
        values = [
            float(regrets[name][mask].mean()) if count else math.nan
            for name in ("v2", "pro", "autonome")
        ]
        print(
            f"| {segment} | {count:,} | {values[0]:.3f} | "
            f"{values[1]:.3f} | {values[2]:.3f} |"
        )


def _nontrump_lead_rates(data, groups, choices):
    selected = []
    for group_index, rows in enumerate(groups):
        if not bool(data["is_lead"][rows[0]]):
            continue
        if bool(data["is_coinched"][rows[0]]):
            continue
        situation = data["features"][rows[0], :202]
        is_declarer = situation[140] >= 0.5
        has_jack = situation[4] >= 0.5
        has_nine = situation[2] >= 0.5
        trump_count = float(situation[:8].sum())
        if is_declarer and has_jack and has_nine and trump_count >= 3:
            selected.append((rows, group_index))
    result = {}
    for name in ("v2", "pro", "autonome"):
        off_trump = 0
        for rows, group_index in selected:
            if name == "v2":
                chosen = int(np.flatnonzero(data["chosen_v2"][rows])[0])
            else:
                chosen = choices[name][group_index]
            card_one_hot = data["features"][rows[chosen], 202:234]
            card_index = int(np.argmax(card_one_hot))
            off_trump += card_index // 8 != 0
        result[name] = (
            len(selected),
            100.0 * off_trump / max(len(selected), 1),
        )
    return result


def _qualitative_examples(auto_model):
    print("\n=== Exemples 4 (120♦ coinché) et 6 (130♠ coinché) ===")
    for case in trainer._case_data():
        legal = cartes_jouables(
            case["main"],
            [],
            case["contract"]["atout"],
            case["player"],
            REGLES_STANDARD,
        )
        pro_bot = JoueurPli1Pro()
        pro_bot.encheres = list(case["auctions"])
        c_pro = pro_bot.jouer_carte(
            case["main"], legal, [], case["contract"], case["player"],
            REGLES_STANDARD,
        )
        v2_choice = pro_bot.last_scores["v2_choice"]
        features = encoder_pli1_pro(
            case["main"],
            [],
            case["auctions"],
            case["contract"],
            case["player"],
            legal,
            REGLES_STANDARD,
        )
        with torch.no_grad():
            auto_scores = auto_model(torch.from_numpy(features)).numpy()
        c_auto = _select_and_arbitrate(
            legal,
            auto_scores,
            case["main"],
            [],
            case["contract"]["atout"],
            [],
            case["player"],
        )
        print(
            f"Exemple {case['number']} — contrat "
            f"{case['contract']['valeur']}{case['contract']['atout']} coinché: "
            f"V2={v2_choice[0]}{v2_choice[1]} | "
            f"Pli1Pro={c_pro[0]}{c_pro[1]} | "
            f"Pli1Autonome={c_auto[0]}{c_auto[1]}",
            flush=True,
        )


def _load_duel_model(kind, auto_path, pro_path):
    return (
        _load_autonomous_model(str(auto_path))
        if kind == "autonome"
        else _charger_modele_pli1_pro(str(pro_path))
    )


def _make_candidate(variant, best_kind, auto_path, pro_path):
    if variant == "Pli1Autonome":
        return JoueurPli1Autonome(auto_path)
    threshold = {
        "Classique strict (9999)": 9999.0,
        "Classique +15": 15.0,
        "Classique +8": 8.0,
    }[variant]
    return JoueurPli1ClassiqueHybride(
        threshold, best_kind, auto_path, pro_path
    )


def _duel_worker_init(best_kind, auto_path, pro_path):
    global _DUEL_CANDIDATES, _DUEL_V2_BOTS
    torch.set_num_threads(1)
    if not Path(auto_path).is_file():
        raise FileNotFoundError(f"Checkpoint autonome absent: {auto_path}")
    if not Path(pro_path).is_file():
        raise FileNotFoundError(f"Checkpoint Pli1Pro absent: {pro_path}")
    _load_duel_model(best_kind, auto_path, pro_path)
    _DUEL_CANDIDATES = {
        variant: [
            _make_candidate(variant, best_kind, auto_path, pro_path)
            for _ in range(2)
        ]
        for variant in (
            "Pli1Autonome",
            "Classique strict (9999)",
            "Classique +15",
            "Classique +8",
        )
    }
    _DUEL_V2_BOTS = [JoueurIA_V2(), JoueurIA_V2()]


def _score_margin(result, team):
    if result is None:
        return 0.0
    scores = result["scores"]
    return float(scores[team] - scores[1 - team])


def _play_duel_chunk(task):
    variant, start, stop, seed_base = task
    if _DUEL_CANDIDATES is None or _DUEL_V2_BOTS is None:
        raise RuntimeError("Workers de duel non initialisés.")
    candidates = _DUEL_CANDIDATES[variant]
    v2_bots = _DUEL_V2_BOTS
    reports = []
    for index in range(start, stop):
        hands = _distribuer(random.Random(seed_base + index))
        dealer = index % 4
        for bot in (*candidates, *v2_bots):
            _reset_bot(bot)
        random.seed(seed_base + 2 * index)
        outbound = jouer_donne(
            dealer,
            [candidates[0], v2_bots[0], candidates[1], v2_bots[1]],
            dict(REGLES_STANDARD),
            mains=hands,
        )
        margin_outbound = _score_margin(outbound, 0)
        lead_count = sum(
            getattr(bot, "lead_decisions", 0) for bot in candidates
        )
        deviation_count = sum(
            getattr(bot, "deviation_count", 0) for bot in candidates
        )

        for bot in (*candidates, *v2_bots):
            _reset_bot(bot)
        random.seed(seed_base + 2 * index + 1)
        returned = jouer_donne(
            dealer,
            [v2_bots[0], candidates[0], v2_bots[1], candidates[1]],
            dict(REGLES_STANDARD),
            mains=hands,
        )
        margin_return = _score_margin(returned, 1)
        lead_count += sum(
            getattr(bot, "lead_decisions", 0) for bot in candidates
        )
        deviation_count += sum(
            getattr(bot, "deviation_count", 0) for bot in candidates
        )
        result = outbound if outbound is not None else returned
        reports.append(
            {
                "deal_id": index,
                "margin": (margin_outbound + margin_return) / 2.0,
                "contract": (
                    None if result is None else dict(result["contrat"])
                ),
                "lead_count": lead_count,
                "deviation_count": deviation_count,
            }
        )
    return variant, reports


def _ci95(values):
    if len(values) < 2:
        return 0.0
    return 1.96 * statistics.stdev(values) / math.sqrt(len(values))


def _sign_p(wins, losses):
    count = wins + losses
    if not count:
        return 1.0
    z = max(0.0, (abs(wins - losses) - 1.0) / math.sqrt(count))
    return math.erfc(z / math.sqrt(2.0))


def _duel_category_summary(reports, label, predicate, has_deviations):
    selected = [
        row for row in reports if predicate(row["contract"])
    ]
    values = [row["margin"] for row in selected]
    if not values:
        print(f"{label}: aucune donne", flush=True)
        return
    mean = statistics.mean(values)
    ci = _ci95(values)
    wins = sum(value > 0 for value in values)
    losses = sum(value < 0 for value in values)
    draws = len(values) - wins - losses
    p_value = _sign_p(wins, losses)
    if has_deviations:
        leads = sum(row["lead_count"] for row in selected)
        deviations = sum(row["deviation_count"] for row in selected)
        deviation_text = (
            f"{100 * deviations / max(leads, 1):.1f}% "
            f"({deviations}/{leads})"
        )
    else:
        deviation_text = "n/a"
    print(
        f"| {label} | {len(values):,} | {deviation_text} | "
        f"{mean:+.2f} ± {ci:.2f} pts | "
        f"{wins}/{losses}/{draws} | {p_value:.4f} |",
        flush=True,
    )


def _run_mirror_duels(best_kind):
    variants = (
        "Pli1Autonome",
        "Classique strict (9999)",
        "Classique +15",
        "Classique +8",
    )
    jobs = [
        (variant, start, min(start + _DUEL_CHUNK, _DUEL_DEALS), _DUEL_SEED)
        for variant in variants
        for start in range(0, _DUEL_DEALS, _DUEL_CHUNK)
    ]
    reports = {variant: [] for variant in variants}
    complete = {variant: 0 for variant in variants}
    started = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=_WORKERS,
        mp_context=mp.get_context("spawn"),
        initializer=_duel_worker_init,
        initargs=(
            best_kind,
            str(_AUTO_MODEL_PATH),
            str(_PRO_MODEL_PATH),
        ),
    ) as executor:
        futures = [
            executor.submit(_play_duel_chunk, job) for job in jobs
        ]
        for future in concurrent.futures.as_completed(futures):
            variant, result = future.result()
            reports[variant].extend(result)
            complete[variant] += len(result)
            if complete[variant] % 1000 == 0 or complete[variant] >= _DUEL_DEALS:
                print(
                    f"{variant}: {min(complete[variant], _DUEL_DEALS):,}/"
                    f"{_DUEL_DEALS:,}",
                    flush=True,
                )
    elapsed = time.perf_counter() - started

    print(
        f"\n=== Comparatif miroir: {_DUEL_DEALS:,} donnes, "
        f"{2 * _DUEL_DEALS:,} manches par candidat, "
        f"seed_base={_DUEL_SEED}, {_WORKERS} workers ===",
        flush=True,
    )
    for variant in variants:
        candidate_reports = sorted(
            reports[variant], key=lambda row: row["deal_id"]
        )
        if len(candidate_reports) != _DUEL_DEALS:
            raise RuntimeError(
                f"Duel {variant} incomplet: "
                f"{len(candidate_reports)}/{_DUEL_DEALS}."
            )
        is_classic = variant != "Pli1Autonome"
        print(f"\n{variant} (best_net={best_kind}):")
        print("| Segment | n | Dérogations à l’entame | Marque nette ± IC95 % | W/L/D | p approx. |")
        print("|---|---:|---:|---:|---:|---:|")
        _duel_category_summary(
            candidate_reports,
            "Global",
            lambda contract: contract is None or "valeur" in contract,
            is_classic,
        )
        _duel_category_summary(
            candidate_reports,
            "80–100 non coinchés",
            lambda contract: (
                contract is not None
                and 80 <= contract["valeur"] <= 100
                and contract.get("coinche", 0) == 0
            ),
            is_classic,
        )
        _duel_category_summary(
            candidate_reports,
            "≥110 ou coinchés",
            lambda contract: (
                contract is not None
                and (
                    contract["valeur"] >= 110
                    or contract.get("coinche", 0) > 0
                )
            ),
            is_classic,
        )
        _duel_category_summary(
            candidate_reports,
            "Coinchés seuls",
            lambda contract: (
                contract is not None and contract.get("coinche", 0) > 0
            ),
            is_classic,
        )
    print(f"\nTemps total des quatre duels: {elapsed:.1f} s.", flush=True)
    return reports


def run_comparison():
    if not _DATASET.is_file():
        raise FileNotFoundError(
            f"Cache requis absent (aucune régénération prévue): {_DATASET}"
        )
    if not _PRO_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint Pli1Pro requis absent: {_PRO_MODEL_PATH}"
        )
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS indisponible; impossible d'exécuter l'entraînement demandé."
        )
    torch.set_num_threads(1)
    random.seed(_SEED)
    np.random.seed(_SEED)
    torch.manual_seed(_SEED)

    print(f"Chargement du cache existant: {_DATASET.name}", flush=True)
    data = trainer._load_cache(_DATASET, _NB_DEALS, _SEED)
    train_groups, validation_groups = _validation_split(data)
    auto_model, _ = _train_autonomous(
        data, train_groups, validation_groups
    )

    residual_model = _charger_modele_pli1_pro(str(_PRO_MODEL_PATH))
    val_regrets = {}
    val_choices = {}
    for name, kind, model in (
        ("v2", "v2", None),
        ("pro", "pro", residual_model),
        ("autonome", "autonome", auto_model),
    ):
        val_regrets[name], val_choices[name] = _predict_regrets(
            data,
            validation_groups,
            kind,
            model,
            torch.device("cpu"),
        )
    _print_validation_audit(data, validation_groups, val_regrets)

    pro_mean = float(val_regrets["pro"].mean())
    auto_mean = float(val_regrets["autonome"].mean())
    best_kind = "autonome" if auto_mean < pro_mean else "pro"
    print(
        f"\nbest_net sélectionné sur le regret global validation: "
        f"{best_kind} ({min(pro_mean, auto_mean):.3f} pt; "
        f"l'autre={max(pro_mean, auto_mean):.3f} pt).",
        flush=True,
    )

    nontrump_rates = _nontrump_lead_rates(
        data, validation_groups, val_choices
    )
    print(
        "\nEntames non-atout sur les décisions de validation "
        "preneur V+9+≥1 atout, non coinchées:"
    )
    for name, label in (
        ("v2", "V2"),
        ("pro", "Pli1Pro"),
        ("autonome", "Pli1Autonome"),
    ):
        count, percent = nontrump_rates[name]
        print(f"  {label:<16} {percent:.1f}% ({count} décisions)", flush=True)

    _qualitative_examples(auto_model)
    del data, train_groups, validation_groups, val_regrets, val_choices
    _run_mirror_duels(best_kind)


if __name__ == "__main__":
    run_comparison()
