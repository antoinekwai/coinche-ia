"""Explain V7 first-lead choices and publish a priori strategy tables."""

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

from bench_clean import _distribuer
from bot_champion_v7 import (
    BotChampionV7,
    _PLI1_MODEL,
    _joueur_pli1_pro,
)
from entrainer_pli1_pro import _finish_closed_game
from ia_modele_v2 import JoueurIA_V2
from moteur import COULEURS, cartes_jouables, equipe_belote
from partie import phase_annonces
from regles import REGLES_STANDARD


_ROOT = Path(__file__).resolve().parent
_NB_DEALS = 30_000
_SEED_BASE = 50_000
_WORKERS = min(8, os.cpu_count() or 4)
_CHUNK_SIZE = 100
_MIN_LEAF = 80
_MAX_DEPTH = 2
_TABLE_BOTS = None
_ROLLOUT_BOTS = None

_ACTION_CATEGORIES = (
    "Atout fort",
    "Petit atout",
    "As ext",
    "Couleur partenaire",
    "Singlette",
    "Longue >=3",
    "Autre",
)

_ZONE_CONFIG = {
    "preneur_v_sans_9": {
        "labels": ("Atout", "Hors atout"),
        "groups": ("zone1:atout", "zone1:hors"),
    },
    "preneur_v9_secs": {
        "labels": ("Atout (V/9)", "Hors atout"),
        "groups": ("zone2:atout_v9", "zone2:hors"),
    },
    "partenaire_v_ou_9": {
        "labels": ("Atout fort (V/9/A)", "Petit atout", "Hors atout"),
        "groups": (
            "zone3:fort",
            "zone3:petit",
            "zone3:hors",
        ),
    },
    "defenseur_avec_as": {
        "labels": ("Tirer un As ext", "Retenir l'As"),
        "groups": ("zone4:as", "zone4:retenir"),
    },
    "defenseur_sans_as_hors_partenaire": {
        "labels": ("Singlette", "Longue >=3", "Autre"),
        "groups": (
            "zone5:singleton",
            "zone5:longue",
            "zone5:autre",
        ),
    },
}

_FEATURES = (
    "nb_atouts",
    "a_valet",
    "a_9",
    "a_belote",
    "nb_as_ext",
    "as_sec",
    "as_10",
    "as_dans_couleur_adverse",
    "a_singlette_non_as",
    "a_10_sans_as",
    "a_longue_ext_3plus",
    "partenaire_a_soutenu",
    "partenaire_a_nomme_couleur",
    "adversaire_a_nomme_couleur",
    "est_coinche",
    "valeur_contrat",
    "preneur_en_2e",
)

_FEATURE_LABELS = {
    "nb_atouts": "nombre d'atouts",
    "a_valet": "possède le Valet d'atout",
    "a_9": "possède le 9 d'atout",
    "a_belote": "possède la Belote",
    "nb_as_ext": "nombre d'As extérieurs",
    "as_sec": "a un As sec",
    "as_10": "a un As accompagné du 10",
    "as_dans_couleur_adverse": "As dans une couleur annoncée adverse",
    "a_singlette_non_as": "a une singlette hors As",
    "a_10_sans_as": "a un 10 sans As",
    "a_longue_ext_3plus": "a une longue extérieure (>=3)",
    "partenaire_a_soutenu": "partenaire a soutenu l'atout",
    "partenaire_a_nomme_couleur": "partenaire a nommé une couleur",
    "adversaire_a_nomme_couleur": "adversaire a nommé une couleur",
    "est_coinche": "contrat coinché",
    "valeur_contrat": "valeur du contrat",
    "preneur_en_2e": "preneur joue en 2e",
}


def _reset_bot(bot):
    bot.historique = []
    bot.encheres = []
    bot.belote_declaree = None
    nested = getattr(bot, "ia_v2", None)
    if nested is not None:
        nested.historique = []
        nested.encheres = []
        nested.belote_declaree = None


def _role_and_attack(leader, declarer):
    if leader == declarer:
        return "preneur", True
    if leader == (declarer + 2) % 4:
        return "partenaire", True
    if declarer == (leader + 1) % 4:
        return "def_preneur_2e", False
    if declarer == (leader + 3) % 4:
        return "def_preneur_4e", False
    raise RuntimeError(f"Rôles d'entame incohérents: J{leader}, preneur J{declarer}.")


def _properties(hand, trump):
    counts = {
        suit: sum(card_suit == suit for _, card_suit in hand)
        for suit in COULEURS
    }
    trumps = [rank for rank, suit in hand if suit == trump]
    outside_aces = [
        suit for rank, suit in hand if rank == "A" and suit != trump
    ]
    return {
        "counts": counts,
        "trump_count": len(trumps),
        "has_jack": "V" in trumps,
        "has_nine": "9" in trumps,
        "outside_aces": outside_aces,
        "outside_lengths": [
            counts[suit] for suit in COULEURS if suit != trump
        ],
    }


def _opening_subtype(properties):
    count = properties["trump_count"]
    jack = properties["has_jack"]
    nine = properties["has_nine"]
    if jack and nine:
        return "V+9 ≥3 atouts" if count >= 3 else "V+9 secs (2 atouts)"
    if jack:
        return "V sans 9"
    if nine:
        return "9 sans V"
    return "Ni V ni 9"


def _partner_subtype(properties):
    if properties["has_jack"] or properties["has_nine"]:
        return "V ou 9"
    if properties["trump_count"] and properties["outside_aces"]:
        return "Petit atout + As ext"
    if properties["trump_count"]:
        return "Petit atout sans As ext"
    if properties["outside_aces"]:
        return "0 atout + As ext"
    return "0 atout sans As ext"


def _defender_subtype(hand, properties, trump):
    if properties["outside_aces"]:
        return "≥1 As ext"
    counts = properties["counts"]
    singleton = any(
        suit != trump
        and counts[suit] == 1
        and any(rank != "10" and card_suit == suit for rank, card_suit in hand)
        for suit in COULEURS
    )
    if singleton:
        return "Singlette hors As"
    if any(length >= 3 for length in properties["outside_lengths"]):
        return "Couleur longue ≥3"
    return "Reste"


def _auction_suits(auctions, player):
    partner = (player + 2) % 4
    partner_colors = {
        decision[1]
        for seat, decision in auctions
        if seat == partner
        and isinstance(decision, tuple)
        and len(decision) == 2
    }
    enemy_colors = {
        decision[1]
        for seat, decision in auctions
        if seat % 2 != player % 2
        and isinstance(decision, tuple)
        and len(decision) == 2
    }
    return partner_colors, enemy_colors


def _human_features(hand, trump, player, contract, auctions, properties):
    partner_colors, enemy_colors = _auction_suits(auctions, player)
    counts = properties["counts"]
    outside_aces = properties["outside_aces"]
    has_ace_ten = any(
        ("10", suit) in hand for suit in outside_aces
    )
    has_ace_singleton = any(counts[suit] == 1 for suit in outside_aces)
    has_ten_without_ace = any(
        rank == "10" and suit != trump and ("A", suit) not in hand
        for rank, suit in hand
    )
    has_singleton_non_ace = any(
        suit != trump
        and counts[suit] == 1
        and any(
            rank != "A" and card_suit == suit
            for rank, card_suit in hand
        )
        for suit in COULEURS
    )
    partner = (player + 2) % 4
    partner_named = any(
        seat == partner and isinstance(decision, tuple)
        and len(decision) == 2
        for seat, decision in auctions
    )
    partner_supported = any(
        seat == partner and isinstance(decision, tuple)
        and len(decision) == 2 and decision[1] == trump
        for seat, decision in auctions
    )
    return {
        "nb_atouts": properties["trump_count"],
        "a_valet": int(properties["has_jack"]),
        "a_9": int(properties["has_nine"]),
        "a_belote": int(("R", trump) in hand and ("D", trump) in hand),
        "nb_as_ext": len(outside_aces),
        "as_sec": int(has_ace_singleton),
        "as_10": int(has_ace_ten),
        "as_dans_couleur_adverse": int(
            any(suit in enemy_colors for suit in outside_aces)
        ),
        "a_singlette_non_as": int(has_singleton_non_ace),
        "a_10_sans_as": int(has_ten_without_ace),
        "a_longue_ext_3plus": int(
            any(length >= 3 for length in properties["outside_lengths"])
        ),
        "partenaire_a_soutenu": int(partner_supported),
        "partenaire_a_nomme_couleur": int(partner_named),
        "adversaire_a_nomme_couleur": int(bool(enemy_colors)),
        "est_coinche": int(contract.get("coinche", 0) > 0),
        "valeur_contrat": int(contract["valeur"]),
        "preneur_en_2e": int(contract["joueur"] == (player + 1) % 4),
    }


def _action_category(card, trump, properties, partner_colors):
    rank, suit = card
    if suit == trump:
        return "Atout fort" if rank in ("V", "9", "A") else "Petit atout"
    if rank == "A":
        return "As ext"
    if suit in partner_colors:
        return "Couleur partenaire"
    count = properties["counts"][suit]
    if count == 1:
        return "Singlette"
    if count >= 3:
        return "Longue >=3"
    return "Autre"


def _zone_for_hand(role, features):
    if role == "preneur":
        if features["a_valet"] and not features["a_9"]:
            return "preneur_v_sans_9"
        if (
            features["a_valet"] and features["a_9"]
            and features["nb_atouts"] == 2
        ):
            return "preneur_v9_secs"
    elif role == "partenaire":
        if features["a_valet"] or features["a_9"]:
            return "partenaire_v_ou_9"
    else:
        if features["nb_as_ext"] > 0:
            return "defenseur_avec_as"
        return "defenseur_sans_as_hors_partenaire"
    return None


def _make_group_candidates(
    hand, legal, choice, role, properties, features, trump,
    partner_colors, enemy_colors, contract,
):
    groups = {
        f"action:{category}": [
            card for card in legal
            if _action_category(card, trump, properties, partner_colors)
            == category
        ]
        for category in _ACTION_CATEGORIES
    }
    zone = _zone_for_hand(role, features)
    zone_actual = None

    if zone == "preneur_v_sans_9":
        groups["zone1:atout"] = [card for card in legal if card[1] == trump]
        groups["zone1:hors"] = [card for card in legal if card[1] != trump]
        zone_actual = "Atout" if choice[1] == trump else "Hors atout"
    elif zone == "preneur_v9_secs":
        groups["zone2:atout_v9"] = [
            card for card in legal
            if card[1] == trump and card[0] in ("V", "9")
        ]
        groups["zone2:hors"] = [card for card in legal if card[1] != trump]
        zone_actual = (
            "Atout (V/9)"
            if choice[1] == trump and choice[0] in ("V", "9")
            else "Hors atout"
        )
    elif zone == "partenaire_v_ou_9":
        groups["zone3:fort"] = [
            card for card in legal
            if card[1] == trump and card[0] in ("V", "9", "A")
        ]
        groups["zone3:petit"] = [
            card for card in legal
            if card[1] == trump and card[0] not in ("V", "9", "A")
        ]
        groups["zone3:hors"] = [card for card in legal if card[1] != trump]
        if choice[1] != trump:
            zone_actual = "Hors atout"
        elif choice[0] in ("V", "9", "A"):
            zone_actual = "Atout fort (V/9/A)"
        else:
            zone_actual = "Petit atout"
    elif zone == "defenseur_avec_as":
        groups["zone4:as"] = [
            card for card in legal if card[0] == "A" and card[1] != trump
        ]
        groups["zone4:retenir"] = [
            card for card in legal
            if not (card[0] == "A" and card[1] != trump)
        ]
        zone_actual = (
            "Tirer un As ext"
            if choice[0] == "A" and choice[1] != trump
            else "Retenir l'As"
        )
    elif zone == "defenseur_sans_as_hors_partenaire":
        non_partner = [
            card for card in legal if card[1] not in partner_colors
        ]
        if choice[1] in partner_colors:
            zone_actual = None
        else:
            groups["zone5:singleton"] = [
                card for card in non_partner
                if card[1] != trump
                and properties["counts"][card[1]] == 1
            ]
            groups["zone5:longue"] = [
                card for card in non_partner
                if card[1] != trump
                and properties["counts"][card[1]] >= 3
            ]
            groups["zone5:autre"] = [
                card for card in non_partner
                if card not in groups["zone5:singleton"]
                and card not in groups["zone5:longue"]
            ]
            if choice[1] == trump:
                zone_actual = "Autre"
            elif properties["counts"][choice[1]] == 1:
                zone_actual = "Singlette"
            elif properties["counts"][choice[1]] >= 3:
                zone_actual = "Longue >=3"
            else:
                zone_actual = "Autre"

    modifier_groups = {}
    modifier_eligible = {}
    is_defense = role.startswith("def_")
    is_attack = not is_defense
    if is_defense and partner_colors:
        modifier_groups.update({
            "mod1:partenaire": [
                card for card in legal if card[1] in partner_colors
            ],
            "mod1:as": [
                card for card in legal
                if card[0] == "A" and card[1] != trump
                and card[1] not in partner_colors
            ],
            "mod1:autre": [
                card for card in legal
                if card[1] not in partner_colors
                and not (card[0] == "A" and card[1] != trump)
            ],
        })
        modifier_eligible["mod1"] = True
    if is_attack and enemy_colors:
        modifier_groups.update({
            "mod2:as_adverse": [
                card for card in legal
                if card[0] == "A" and card[1] != trump
                and card[1] in enemy_colors
            ],
            "mod2:atout": [card for card in legal if card[1] == trump],
            "mod2:autre": [
                card for card in legal
                if card[1] != trump and card[1] not in enemy_colors
                and card[0] != "A"
            ],
        })
        modifier_eligible["mod2"] = True
    if is_defense and contract.get("coinche", 0) > 0:
        modifier_groups.update({
            "mod3:as": [
                card for card in legal
                if card[0] == "A" and card[1] != trump
            ],
            "mod3:atout": [card for card in legal if card[1] == trump],
            "mod3:autre": [
                card for card in legal
                if card[1] != trump and card[0] != "A"
            ],
        })
        modifier_eligible["mod3"] = True

    if (
        is_defense
        and (contract["valeur"] >= 120 or contract.get("capot", False))
    ):
        def aggressive(card):
            return (
                card[0] == "A" and card[1] != trump
            ) or (
                card[1] == trump and card[0] in ("V", "9", "A")
            )

        modifier_groups.update({
            "mod4:agressif": [card for card in legal if aggressive(card)],
            "mod4:neutre": [card for card in legal if not aggressive(card)],
        })
        modifier_eligible["mod4"] = True

    groups.update(modifier_groups)
    return groups, zone, zone_actual, modifier_eligible


def _collect_active(deal_id, attempt_seed):
    if _TABLE_BOTS is None or _ROLLOUT_BOTS is None:
        raise RuntimeError("Workers de collecte non initialisés.")
    hands = _distribuer(random.Random(attempt_seed))
    dealer = deal_id % 4
    random.seed(attempt_seed + 1_000_003)
    for bot in _TABLE_BOTS:
        _reset_bot(bot)
    contract = phase_annonces(
        [list(hand) for hand in hands],
        dealer,
        _TABLE_BOTS,
        dict(REGLES_STANDARD),
        afficher=False,
    )
    if contract is None:
        return None

    auctions = list(_TABLE_BOTS[(dealer + 1) % 4].encheres)
    leader = (dealer + 1) % 4
    for bot in _TABLE_BOTS:
        bot.encheres = list(auctions)
        bot.historique = []
        bot.belote_declaree = None

    hand = list(hands[leader])
    trump = contract["atout"]
    legal = cartes_jouables(hand, [], trump, leader, REGLES_STANDARD)
    policy = _joueur_pli1_pro(_PLI1_MODEL)
    policy.last_scores = None
    choice = _TABLE_BOTS[leader].jouer_carte(
        hand, legal, [], contract, leader, REGLES_STANDARD
    )
    if choice not in legal:
        raise RuntimeError(f"BotChampionV7 a joué illégalement {choice!r}.")

    if len(legal) == 1:
        card_scores = {legal[0]: 0.0}
    else:
        last_scores = policy.last_scores
        if last_scores is None:
            raise RuntimeError("Les scores a priori Pli1Pro sont absents.")
        card_scores = {
            card: float(score)
            for card, score in zip(
                last_scores["cards"], last_scores["pli1_pro"]
            )
        }

    properties = _properties(hand, trump)
    partner_colors, enemy_colors = _auction_suits(auctions, leader)
    role, attacking = _role_and_attack(leader, contract["joueur"])
    features = _human_features(
        hand, trump, leader, contract, auctions, properties
    )
    groups, zone, zone_action, modifier_eligible = _make_group_candidates(
        hand,
        legal,
        choice,
        role,
        properties,
        features,
        trump,
        partner_colors,
        enemy_colors,
        contract,
    )
    group_cards = {}
    group_scores = {}
    for name, candidates in groups.items():
        if candidates:
            selected = max(candidates, key=card_scores.__getitem__)
            group_cards[name] = selected
            group_scores[name] = card_scores[selected]

    candidate_cards = list(dict.fromkeys(group_cards.values()))
    if not candidate_cards:
        raise RuntimeError("Aucun représentant a priori n'a été sélectionné.")

    state = {
        "mains": [list(cards) for cards in hands],
        "historique": [],
        "pli": [],
        "joueur": leader,
        "jouables": list(legal),
    }
    belote_team = equipe_belote(hands, trump)
    action_targets = {}
    zone_targets = {}
    modifier_targets = {}
    targets_by_card = {}
    for candidate in candidate_cards:
        final_scores = _finish_closed_game(
            state,
            candidate,
            contract,
            auctions,
            _ROLLOUT_BOTS,
            belote_team,
        )
        targets_by_card[candidate] = float(
            final_scores[leader % 2] - final_scores[1 - leader % 2]
        )

    for category in _ACTION_CATEGORIES:
        key = f"action:{category}"
        if key in group_cards:
            action_targets[category] = targets_by_card[group_cards[key]]

    if zone is not None and zone_action is not None:
        zone_config = _ZONE_CONFIG[zone]
        for label, key in zip(zone_config["labels"], zone_config["groups"]):
            if key in group_cards:
                zone_targets[label] = targets_by_card[group_cards[key]]

    for name, card in group_cards.items():
        if name.startswith("mod"):
            modifier_targets[name] = targets_by_card[card]

    modifier_choice = {}
    for modifier in modifier_eligible:
        if modifier == "mod1":
            chosen = (
                "partenaire"
                if choice[1] in partner_colors
                else "as"
                if choice[0] == "A" and choice[1] != trump
                else "autre"
            )
        elif modifier == "mod2":
            chosen = (
                "as_adverse"
                if choice[0] == "A" and choice[1] in enemy_colors
                else "atout"
                if choice[1] == trump
                else "autre"
            )
        elif modifier == "mod3":
            chosen = (
                "as"
                if choice[0] == "A" and choice[1] != trump
                else "atout"
                if choice[1] == trump
                else "autre"
            )
        else:
            is_aggressive = (
                (choice[0] == "A" and choice[1] != trump)
                or (
                    choice[1] == trump
                    and choice[0] in ("V", "9", "A")
                )
            )
            chosen = "agressif" if is_aggressive else "neutre"
        modifier_choice[modifier] = chosen

    subtype = (
        _opening_subtype(properties)
        if role == "preneur"
        else _partner_subtype(properties)
        if role == "partenaire"
        else _defender_subtype(hand, properties, trump)
    )
    return {
        "deal_id": deal_id,
        "role": role,
        "attacking": attacking,
        "subtype": subtype,
        "trump": trump,
        "leader": leader,
        "declarer": int(contract["joueur"]),
        "contract_value": int(contract["valeur"]),
        "coinche": int(contract.get("coinche", 0)),
        "capot": bool(contract.get("capot", False)),
        "auctions": auctions,
        "choice": choice,
        "choice_category": _action_category(
            choice, trump, properties, partner_colors
        ),
        "features": features,
        "zone": zone,
        "zone_action": zone_action,
        "action_targets": action_targets,
        "action_scores": {
            label: group_scores[f"action:{label}"]
            for label in action_targets
        },
        "zone_targets": zone_targets,
        "zone_scores": {
            label: group_scores[key]
            for label, key in zip(
                _ZONE_CONFIG[zone]["labels"],
                _ZONE_CONFIG[zone]["groups"],
            )
            if zone is not None and key in group_scores
        } if zone is not None else {},
        "modifier_targets": modifier_targets,
        "modifier_choice": modifier_choice,
        "modifier_eligible": tuple(modifier_eligible),
    }


def _table_worker_init():
    global _TABLE_BOTS, _ROLLOUT_BOTS
    torch.set_num_threads(1)
    _TABLE_BOTS = [BotChampionV7() for _ in range(4)]
    _ROLLOUT_BOTS = [JoueurIA_V2() for _ in range(4)]


def _table_chunk(task):
    chunk_id, deal_start, active_goal, seed_base = task
    records = []
    attempts = 0
    max_attempts = max(100, active_goal * 20)
    while len(records) < active_goal:
        if attempts >= max_attempts:
            raise RuntimeError(
                f"Lot {chunk_id}: {len(records)}/{active_goal} donnes actives "
                f"après {attempts} tentatives."
            )
        attempt_seed = seed_base + chunk_id * 1_000_000 + attempts
        deal_id = deal_start + len(records)
        record = _collect_active(deal_id, attempt_seed)
        attempts += 1
        if record is not None:
            records.append(record)
    return records, attempts


def _generate_records():
    jobs = []
    start = 0
    chunk_id = 0
    while start < _NB_DEALS:
        count = min(_CHUNK_SIZE, _NB_DEALS - start)
        jobs.append((chunk_id, start, count, _SEED_BASE))
        start += count
        chunk_id += 1

    records = []
    attempts = 0
    started = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=_WORKERS,
        mp_context=mp.get_context("spawn"),
        initializer=_table_worker_init,
    ) as executor:
        futures = [executor.submit(_table_chunk, job) for job in jobs]
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            chunk_records, chunk_attempts = future.result()
            records.extend(chunk_records)
            attempts += chunk_attempts
            completed += len(chunk_records)
            if completed % 1000 == 0 or completed >= _NB_DEALS:
                elapsed = time.perf_counter() - started
                print(
                    f"Collecte: {min(completed, _NB_DEALS):,}/"
                    f"{_NB_DEALS:,} donnes actives "
                    f"({completed / max(elapsed, 1e-9):.1f}/s; "
                    f"{elapsed:.1f} s)",
                    flush=True,
                )
    records.sort(key=lambda row: row["deal_id"])
    if len(records) != _NB_DEALS:
        raise RuntimeError(
            f"Collecte incomplète: {len(records)}/{_NB_DEALS} donnes."
        )
    elapsed = time.perf_counter() - started
    print(
        f"Collecte terminée: {len(records):,} donnes actives, "
        f"{attempts:,} tentatives, {elapsed:.1f} s, {_WORKERS} workers.",
        flush=True,
    )
    return records


def _ci95(values):
    if len(values) < 2:
        return 0.0
    return 1.96 * statistics.stdev(values) / math.sqrt(len(values))


def _mean_ci(values):
    if not values:
        return 0.0, 0.0
    return statistics.mean(values), _ci95(values)


def _action_distribution(records):
    total = max(len(records), 1)
    counts = {
        category: sum(row["choice_category"] == category for row in records)
        for category in _ACTION_CATEGORIES
    }
    return " / ".join(
        f"{counts[category] * 100.0 / total:.1f}%"
        for category in _ACTION_CATEGORIES
    )


def _best_action_comparison(records):
    means = {}
    for category in _ACTION_CATEGORIES:
        values = [
            row["action_targets"][category]
            for row in records
            if category in row["action_targets"]
        ]
        if values:
            means[category] = statistics.mean(values)
    ranked = sorted(means, key=means.get, reverse=True)
    if not ranked:
        return "—", "—", None
    best = ranked[0]
    if len(ranked) == 1:
        return best, "—", None
    second = ranked[1]
    differences = [
        row["action_targets"][best] - row["action_targets"][second]
        for row in records
        if best in row["action_targets"] and second in row["action_targets"]
    ]
    if not differences:
        return best, second, None
    mean, ci = _mean_ci(differences)
    return best, second, (mean, ci, len(differences))


def _print_role_table(title, records, role, subtypes):
    selected = [row for row in records if row["role"] == role]
    print(f"\n{title} — {len(selected):,} donnes")
    print(
        "| Sous-type | n | % rôle | Choix V7 [atout fort/petit/As ext/"
        "couleur partenaire/singlette/longue/autre] | Meilleure option "
        "a priori (pts) | 2e option | Δ ± IC95 % |"
    )
    covered = 0
    for subtype in subtypes:
        group = [row for row in selected if row["subtype"] == subtype]
        covered += len(group)
        best, second, comparison = _best_action_comparison(group)
        if comparison is None:
            best_text, gap = f"{best} n/a", "n/a"
        else:
            mean, ci, n = comparison
            best_values = [
                row["action_targets"][best]
                for row in group if best in row["action_targets"]
            ]
            best_text = f"{best} {statistics.mean(best_values):+.1f}"
            gap = f"{mean:+.1f} ± {ci:.1f} (n={n})"
        pct = 100.0 * len(group) / max(len(selected), 1)
        print(
            f"| {subtype} | {len(group):,} | {pct:.1f}% | "
            f"{_action_distribution(group)} | {best_text} | {second} | {gap} |"
        )
    coverage = 100.0 * covered / max(len(selected), 1)
    print(
        f"Couverture exclusive : {covered:,}/{len(selected):,} "
        f"({coverage:.1f} %).",
        flush=True,
    )
    if covered != len(selected):
        raise RuntimeError(f"Couverture non exhaustive dans {title}.")


def _print_defender_tables(records):
    subtypes = (
        "≥1 As ext",
        "Singlette hors As",
        "Couleur longue ≥3",
        "Reste",
    )
    for role, seat in (
        ("def_preneur_2e", "preneur en 2e"),
        ("def_preneur_4e", "preneur en 4e"),
    ):
        _print_role_table(
            f"Tableau 3 — Défenseur entame ({seat})",
            records,
            role,
            subtypes,
        )


def _modifier_stats(records, modifier, first, second):
    eligible = [
        row for row in records if modifier in row["modifier_eligible"]
    ]
    selected = [
        row for row in eligible
        if f"{modifier}:{first}" in row["modifier_targets"]
        and f"{modifier}:{second}" in row["modifier_targets"]
    ]
    differences = [
        row["modifier_targets"][f"{modifier}:{first}"]
        - row["modifier_targets"][f"{modifier}:{second}"]
        for row in selected
    ]
    actual_first = sum(
        row["modifier_choice"][modifier] == first for row in eligible
    )
    mean, ci = _mean_ci(differences)
    return len(eligible), len(selected), actual_first, mean, ci


def _print_modifier_table(records):
    definitions = (
        (
            "mod1",
            "Défense: couleur annoncée partenaire",
            (("partenaire", "as"), ("partenaire", "autre")),
        ),
        (
            "mod2",
            "Attaque: As dans couleur annoncée adverse",
            (("as_adverse", "atout"), ("as_adverse", "autre")),
        ),
        (
            "mod3",
            "Défense: contrat coinché",
            (("as", "atout"), ("autre", "atout")),
        ),
        (
            "mod4",
            "Défense: contrat ≥120 ou capot",
            (("agressif", "neutre"),),
        ),
    )
    print("\nTableau 4 — Modificateurs d'enchère (choix a priori)")
    print(
        "| Signal et comparaison | % des donnes | n apparié | "
        "% choix V7 option 1 | Δ Marque nette option 1 − 2 ± IC95 % |"
    )
    for modifier, title, comparisons in definitions:
        for first, second in comparisons:
            n_eligible, n_paired, actual_first, mean, ci = _modifier_stats(
                records, modifier, first, second
            )
            coverage = 100.0 * n_eligible / max(len(records), 1)
            choice_rate = 100.0 * actual_first / max(n_eligible, 1)
            print(
                f"| {title}: {first} vs {second} | {coverage:.1f}% "
                f"({n_eligible:,}) | {n_paired:,} | {choice_rate:.1f}% | "
                f"{mean:+.2f} ± {ci:.2f} |"
            )


def _print_strategy_tables(records):
    print(
        "\nScores comparés : dans chaque famille, le représentant est choisi "
        "par le score Pli1Pro avant tout rollout; la cible est la Marque "
        "Nette officielle obtenue à cartes fermées avec V2 pour la suite.",
        flush=True,
    )
    _print_role_table(
        "Tableau 1 — Preneur entame",
        records,
        "preneur",
        (
            "V+9 ≥3 atouts",
            "V+9 secs (2 atouts)",
            "V sans 9",
            "9 sans V",
            "Ni V ni 9",
        ),
    )
    _print_role_table(
        "Tableau 2 — Partenaire du preneur entame",
        records,
        "partenaire",
        (
            "V ou 9",
            "Petit atout + As ext",
            "Petit atout sans As ext",
            "0 atout + As ext",
            "0 atout sans As ext",
        ),
    )
    _print_defender_tables(records)
    _print_modifier_table(records)


def _gini(counts):
    total = int(np.sum(counts))
    if total == 0:
        return 0.0
    probabilities = counts / total
    return float(1.0 - np.sum(probabilities * probabilities))


def _best_split(matrix, labels, indices, min_leaf):
    classes = int(labels.max()) + 1
    total_counts = np.bincount(labels[indices], minlength=classes)
    best = None
    best_impurity = math.inf
    for feature_index in range(matrix.shape[1]):
        values = matrix[indices, feature_index]
        order_local = np.argsort(values, kind="stable")
        ordered_values = values[order_local]
        if len(ordered_values) < 2 * min_leaf:
            continue
        boundaries = np.flatnonzero(
            ordered_values[:-1] < ordered_values[1:]
        ) + 1
        boundaries = boundaries[
            (boundaries >= min_leaf)
            & (boundaries <= len(indices) - min_leaf)
        ]
        if not len(boundaries):
            continue
        ordered_labels = labels[indices[order_local]]
        one_hot = np.eye(classes, dtype=np.int64)[ordered_labels]
        cumulative = np.cumsum(one_hot, axis=0)
        for boundary in boundaries:
            left_counts = cumulative[boundary - 1]
            right_counts = total_counts - left_counts
            impurity = (
                boundary * _gini(left_counts)
                + (len(indices) - boundary) * _gini(right_counts)
            ) / len(indices)
            if impurity < best_impurity - 1e-12:
                threshold = float(
                    (ordered_values[boundary - 1] + ordered_values[boundary])
                    / 2.0
                )
                best_impurity = impurity
                best = (feature_index, threshold, order_local, boundary)
    if best is None:
        return None

    feature_index, threshold, _, _ = best
    selected_values = matrix[indices, feature_index]
    left = indices[selected_values <= threshold]
    right = indices[selected_values > threshold]
    if len(left) < min_leaf or len(right) < min_leaf:
        return None
    return feature_index, threshold, left, right, best_impurity


def _build_tree(matrix, labels, indices, depth=0):
    counts = np.bincount(labels[indices], minlength=int(labels.max()) + 1)
    if depth >= _MAX_DEPTH or np.count_nonzero(counts) <= 1:
        return {"indices": indices}
    split = _best_split(matrix, labels, indices, _MIN_LEAF)
    if split is None:
        return {"indices": indices}
    feature_index, threshold, left, right, _ = split
    return {
        "feature": feature_index,
        "threshold": threshold,
        "left": _build_tree(matrix, labels, left, depth + 1),
        "right": _build_tree(matrix, labels, right, depth + 1),
    }


def _tree_leaves(tree, path=()):
    if "indices" in tree:
        yield path, tree["indices"]
        return
    feature = tree["feature"]
    threshold = tree["threshold"]
    yield from _tree_leaves(
        tree["left"], path + ((feature, threshold, False),)
    )
    yield from _tree_leaves(
        tree["right"], path + ((feature, threshold, True),)
    )


def _format_threshold(feature, threshold, goes_right):
    label = _FEATURE_LABELS[feature]
    if feature in ("a_valet", "a_9", "a_belote", "as_sec", "as_10",
                   "as_dans_couleur_adverse", "a_singlette_non_as",
                   "a_10_sans_as", "a_longue_ext_3plus",
                   "partenaire_a_soutenu", "partenaire_a_nomme_couleur",
                   "adversaire_a_nomme_couleur", "est_coinche",
                   "preneur_en_2e"):
        expected = 1 if goes_right else 0
        return f"{label} = {expected}"
    if float(threshold).is_integer():
        low = int(threshold)
        high = low + 1
    else:
        low = math.floor(threshold)
        high = low + 1
    return f"{label} {'>=' if goes_right else '<='} {high if goes_right else low}"


def _leaf_rule(path):
    if not path:
        return "Toutes les donnes de la zone"
    return " ET ".join(
        _format_threshold(_FEATURES[feature], threshold, right)
        for feature, threshold, right in path
    )


def _zone_tree(records, zone):
    config = _ZONE_CONFIG[zone]
    selected = [
        row for row in records
        if row["zone"] == zone and row["zone_action"] in config["labels"]
    ]
    zone_population = sum(row["zone"] == zone for row in records)
    if not selected:
        print(f"\n{zone}: aucun exemple exploitable.")
        return
    labels = config["labels"]
    class_to_id = {label: index for index, label in enumerate(labels)}
    y = np.asarray([class_to_id[row["zone_action"]] for row in selected])
    matrix = np.asarray(
        [[row["features"][feature] for feature in _FEATURES] for row in selected],
        dtype=np.float64,
    )
    root_counts = np.bincount(y, minlength=len(labels))
    root_purity = float(root_counts.max() / len(y))
    tree = _build_tree(matrix, y, np.arange(len(y)))
    leaves = list(_tree_leaves(tree))
    leaf_correct = sum(
        int(np.bincount(y[indices], minlength=len(labels)).max())
        for _, indices in leaves
    )
    final_purity = leaf_correct / len(y)

    print(f"\n=== Zone nuancée : {zone.replace('_', ' ')} ===")
    print(
        f"Répartition initiale: "
        + " / ".join(
            f"{label} {100.0 * root_counts[index] / len(y):.1f}%"
            for index, label in enumerate(labels)
        )
    )
    print(
        f"Pureté initiale (majorité globale): {root_purity * 100:.1f}%; "
        f"pureté pondérée après arbre (profondeur ≤{_MAX_DEPTH}): "
        f"{final_purity * 100:.1f}% "
        f"(n={len(selected):,}; {zone_population - len(selected):,} choix "
        "dans la couleur du partenaire exclus de cette zone)."
    )

    for path, leaf_indices in leaves:
        leaf_counts = np.bincount(y[leaf_indices], minlength=len(labels))
        winner_id = int(np.argmax(leaf_counts))
        winner = labels[winner_id]
        purity = float(leaf_counts[winner_id] / len(leaf_indices))
        group = [selected[int(index)] for index in leaf_indices]
        delta_values = []
        for row in group:
            targets = row["zone_targets"]
            scores = row["zone_scores"]
            if winner not in targets:
                continue
            alternatives = [
                label for label in labels
                if label != winner and label in targets and label in scores
            ]
            if not alternatives:
                continue
            alternative = max(alternatives, key=scores.__getitem__)
            delta_values.append(targets[winner] - targets[alternative])
        delta, ci = _mean_ci(delta_values)
        if purity > 0.75 and delta_values and delta > 0:
            verdict = "RÈGLE TACTIQUE CLAIRE"
        elif 0.45 <= purity <= 0.55:
            verdict = "ZONE D'INDIFFÉRENCE (~50/50)"
        else:
            verdict = "ZONE NUANCÉE — règle non tranchée"
        delta_text = (
            f"{delta:+.2f} ± {ci:.2f} pts (n={len(delta_values)})"
            if delta_values
            else "non calculable (aucune alternative disponible; n=0)"
        )
        print(
            f"- Si {_leaf_rule(path)} -> {winner} à {purity * 100:.1f}% "
            f"(n={len(leaf_indices)}); "
            f"Δ {winner} − meilleure alternative a priori = "
            f"{delta_text}: "
            f"{verdict}."
        )


def _explain_zones(records):
    print(
        "\n=== Arbres Gini NumPy — profondeur max 2, "
        f"min_samples_leaf={_MIN_LEAF} ==="
    )
    for zone in _ZONE_CONFIG:
        _zone_tree(records, zone)


def main():
    torch.set_num_threads(1)
    if not Path(_PLI1_MODEL).is_file():
        raise FileNotFoundError(f"Modèle Pli1Pro absent: {_PLI1_MODEL}")
    records = _generate_records()
    _explain_zones(records)
    _print_strategy_tables(records)
    print("\nRapport explicatif terminé.", flush=True)


if __name__ == "__main__":
    main()
