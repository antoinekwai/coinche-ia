"""Generate supervised card-location examples and train the belief network."""

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

from contraintes_jeu import deduire_contraintes
from ia_belief import DetecteurBelief, ModeleBelief, encoder_belief
from ia_modele_v2 import JoueurIA_V2
from moteur import (
    COULEURS,
    RANGS,
    cartes_jouables,
    distribuer,
    gagnant_pli,
)
from partie import phase_annonces
from regles import REGLES_STANDARD


MODEL_PATH = Path(__file__).with_name("ia_belief_v1.pt")
CARD_INDEX = {
    (rank, suit): suit_index * 8 + rank_index
    for suit_index, suit in enumerate(COULEURS)
    for rank_index, rank in enumerate(RANGS)
}


def _record_example(
    hands, history, trick, auctions, contract, player, rules,
):
    main = hands[player]
    forbidden, _ = deduire_contraintes(
        main, player, history, contract["atout"], rules
    )
    features = encoder_belief(
        main, trick, history, auctions, contract, player, rules,
        interdit=forbidden,
    )
    valid_mask = ~forbidden.T
    targets = np.full(32, -1, dtype=np.int8)
    known = set(main) | {card for _, card in history}
    owners = {
        card: owner
        for owner, owner_hand in enumerate(hands)
        for card in owner_hand
    }

    for card, index in CARD_INDEX.items():
        if card in known:
            continue
        owner = owners.get(card)
        if owner is None:
            raise RuntimeError(f"Carte inconnue sans propriétaire réel: {card}")
        relative = (owner - player) % 4
        if relative == 0:
            raise RuntimeError("Une carte de la main active a été classée inconnue")
        target = relative - 1
        if not valid_mask[index, target]:
            raise RuntimeError(
                f"Les contraintes excluent le propriétaire réel de {card}"
            )
        targets[index] = target
    return features, valid_mask, targets


def generer_donnees(nb_donnes=40000, seed=20261202, progress_every=2000):
    """Play complete deals with four persistent V2 agents and sample four states."""
    if nb_donnes < 1:
        raise ValueError("nb_donnes doit etre positif")
    random.seed(seed)
    np.random.seed(seed)
    bots = [JoueurIA_V2(fichier="ia_carte_v2_champion.pt") for _ in range(4)]
    max_examples = nb_donnes * 4
    features = np.empty((max_examples, 464), dtype=np.float32)
    masks = np.empty((max_examples, 32, 3), dtype=np.bool_)
    targets = np.empty((max_examples, 32), dtype=np.int8)
    deal_ids = np.empty(max_examples, dtype=np.int32)
    examples = 0
    accepted_deals = 0
    started = time.perf_counter()

    for deal_id in range(nb_donnes):
        hands = distribuer()
        donor = deal_id % 4
        for bot in bots:
            bot.historique = []
            bot.encheres = []
            bot.belote_declaree = None

        contract = phase_annonces(
            hands, donor, bots, REGLES_STANDARD, afficher=False
        )
        if contract is not None:
            accepted_deals += 1
            auctions = max(
                (bot.encheres for bot in bots), key=len, default=[]
            )
            auctions = list(auctions)
            for bot in bots:
                bot.encheres = auctions
                bot.historique = []
                bot.belote_declaree = None

            sample_moves = set(random.sample(range(28), 4))
            history = []
            leader = (donor + 1) % 4
            move_index = 0

            for _ in range(8):
                trick = []
                for offset in range(4):
                    player = (leader + offset) % 4
                    if move_index in sample_moves:
                        x, mask, y = _record_example(
                            hands, history, trick, auctions, contract,
                            player, REGLES_STANDARD,
                        )
                        features[examples] = x
                        masks[examples] = mask
                        targets[examples] = y
                        deal_ids[examples] = deal_id
                        examples += 1

                    bot = bots[player]
                    bot.historique = history
                    bot.encheres = auctions
                    bot.belote_declaree = None
                    legal = cartes_jouables(
                        hands[player], trick, contract["atout"],
                        player, REGLES_STANDARD,
                    )
                    card = bot.jouer_carte(
                        hands[player], legal, trick, contract,
                        player, REGLES_STANDARD,
                    )
                    if card not in legal:
                        raise RuntimeError(
                            f"JoueurIA_V2 a proposé un coup illégal: {card}"
                        )
                    hands[player].remove(card)
                    trick.append((player, card))
                    history.append((player, card))
                    move_index += 1
                leader = gagnant_pli(trick, contract["atout"])[0]

        if (deal_id + 1) % progress_every == 0:
            elapsed = time.perf_counter() - started
            print(
                f"Donnes {deal_id + 1}/{nb_donnes} ; "
                f"non-passées {accepted_deals} ; exemples {examples} ; "
                f"{elapsed:.1f} s",
                flush=True,
            )

    return (
        features[:examples],
        masks[:examples],
        targets[:examples],
        deal_ids[:examples],
        accepted_deals,
    )


def _masked_logits(model, inputs, valid_mask):
    logits = model(inputs)
    return logits.masked_fill(~valid_mask, -1e9)


def _evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    target_count = 0
    with torch.no_grad():
        for inputs, valid_mask, labels in loader:
            inputs = inputs.to(device)
            valid_mask = valid_mask.to(device)
            labels = labels.to(device)
            logits = _masked_logits(model, inputs, valid_mask)
            count = int((labels != -1).sum().item())
            loss = criterion(
                logits.reshape(-1, 3), labels.reshape(-1)
            )
            loss_sum += float(loss.item()) * count
            target_count += count
    return loss_sum / max(target_count, 1)


def entrainer(
    nb_donnes=40000, epochs=18, seed=20261202, model_path=MODEL_PATH,
):
    torch.manual_seed(seed)
    features, masks, targets, deal_ids, accepted = generer_donnees(
        nb_donnes=nb_donnes, seed=seed
    )
    if not len(features):
        raise RuntimeError("Aucun exemple non-passé n'a été généré")

    rng = np.random.default_rng(seed)
    validation_deal_count = max(1, int(round(nb_donnes * 0.05)))
    validation_deals = set(
        rng.choice(nb_donnes, size=validation_deal_count, replace=False).tolist()
    )
    validation_rows = np.fromiter(
        (deal_id in validation_deals for deal_id in deal_ids),
        dtype=np.bool_, count=len(deal_ids),
    )
    train_indices = np.flatnonzero(~validation_rows).tolist()
    validation_indices = np.flatnonzero(validation_rows).tolist()
    if not train_indices or not validation_indices:
        raise RuntimeError("Le split par donne a produit un ensemble vide")

    dataset = TensorDataset(
        torch.from_numpy(features),
        torch.from_numpy(masks),
        torch.from_numpy(targets.astype(np.int64)),
    )
    train_loader = DataLoader(
        Subset(dataset, train_indices), batch_size=512, shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices), batch_size=512, shuffle=False,
        num_workers=0,
    )

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = ModeleBelief().to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    best_validation_loss = math.inf
    best_epoch = 0
    print(
        f"Entraînement {len(features)} exemples / {accepted} donnes non-passées "
        f"sur {device}; split {len(train_indices)}/{len(validation_indices)}.",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_target_count = 0
        for inputs, valid_mask, labels in train_loader:
            inputs = inputs.to(device)
            valid_mask = valid_mask.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = _masked_logits(model, inputs, valid_mask)
            loss = criterion(logits.reshape(-1, 3), labels.reshape(-1))
            loss.backward()
            optimizer.step()

            count = int((labels != -1).sum().item())
            train_loss_sum += float(loss.item()) * count
            train_target_count += count

        train_loss = train_loss_sum / max(train_target_count, 1)
        validation_loss = _evaluate(
            model, validation_loader, criterion, device
        )
        scheduler.step()
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    },
                    "epoch": epoch,
                    "input_dim": 464,
                },
                model_path,
            )
        print(
            f"Epoch {epoch:02d}/{epochs} — loss train {train_loss:.5f}, "
            f"validation {validation_loss:.5f}, "
            f"lr {scheduler.get_last_lr()[0]:.2e}",
            flush=True,
        )

    detector = DetecteurBelief(str(model_path))
    audit_model = detector.model
    audit_model.eval()
    audit_losses = []
    audit_correct = 0
    audit_targets = 0
    baseline_losses = []
    baseline_accuracy = []

    with torch.no_grad():
        for inputs, valid_mask, labels in validation_loader:
            logits = audit_model(inputs)
            logits = logits.masked_fill(~valid_mask, -1e9)
            probabilities = torch.softmax(logits, dim=-1)
            allowed_counts = valid_mask.sum(dim=-1)
            eligible = (labels >= 0) & (allowed_counts > 1)
            if not torch.any(eligible):
                continue
            rows, cards = torch.where(eligible)
            row_logits = logits[rows, cards]
            row_labels = labels[rows, cards]
            row_probs = probabilities[rows, cards]
            audit_losses.extend(
                F.cross_entropy(row_logits, row_labels, reduction="none").tolist()
            )
            audit_correct += int((row_probs.argmax(dim=-1) == row_labels).sum())
            audit_targets += int(row_labels.numel())
            choices = allowed_counts[rows, cards].to(torch.float32)
            baseline_losses.extend(torch.log(choices).tolist())
            baseline_accuracy.extend((1.0 / choices).tolist())

    if audit_targets == 0:
        raise RuntimeError("Aucune cible de validation non forcée pour l'audit")
    model_ce = float(np.mean(audit_losses))
    model_accuracy = audit_correct / audit_targets
    uniform_ce = float(np.mean(baseline_losses))
    uniform_accuracy = float(np.mean(baseline_accuracy))

    cpu_model = audit_model.cpu()
    cpu_input = torch.from_numpy(features[validation_rows][:1])
    for _ in range(20):
        with torch.no_grad():
            cpu_model(cpu_input)
    inference_started = time.perf_counter()
    repeats = 200
    with torch.no_grad():
        for _ in range(repeats):
            cpu_model(cpu_input)
    inference_ms = (time.perf_counter() - inference_started) * 1000.0 / repeats

    print(
        f"\nMeilleur epoch: {best_epoch}, validation loss globale "
        f"{best_validation_loss:.5f}; modèle: {model_path}",
        flush=True,
    )
    print(
        f"Audit cartes inconnues non forcées: {audit_targets} cibles\n"
        f"  Réseau  — CE {model_ce:.5f}, Top-1 {model_accuracy:.3%}\n"
        f"  Uniforme— CE {uniform_ce:.5f}, Top-1 attendu {uniform_accuracy:.3%}\n"
        f"Inférence CPU (un vecteur d'entrée): {inference_ms:.4f} ms/position",
        flush=True,
    )
    return {
        "model_path": model_path,
        "best_epoch": best_epoch,
        "validation_loss": best_validation_loss,
        "audit_targets": audit_targets,
        "model_cross_entropy": model_ce,
        "model_top1": model_accuracy,
        "uniform_cross_entropy": uniform_ce,
        "uniform_top1_expected": uniform_accuracy,
        "cpu_inference_ms": inference_ms,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--donnes", type=int, default=40000)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--seed", type=int, default=20261202)
    arguments = parser.parse_args()
    entrainer(
        nb_donnes=arguments.donnes,
        epochs=arguments.epochs,
        seed=arguments.seed,
    )
