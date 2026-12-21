"""Statistical and qualitative audit of JoueurIA_V2's opening lead."""

import math
import multiprocessing as mp
import random
import statistics
import time
from pathlib import Path

import torch

from detective_hybride import imaginer_hybride_v4
from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2
from moteur import (
    COULEURS,
    RANGS,
    cartes_jouables,
    decompte,
    equipe_belote,
    gagnant_pli,
    points,
    texte_main,
)
from partie import phase_annonces
from regles import REGLES_STANDARD


_SEED = 20261205
_N_ACTIVE_DEALS = 2000
_N_WORKERS = 8
_QUAL_DEALS_PER_ROLE = 20
_QUAL_WORLDS = 30
_DISCOVERY_WORLDS = _QUAL_WORLDS // 2
_ROLE_NAMES = (
    "Preneur",
    "Partenaire du preneur",
    "Défenseur (preneur en 2e)",
    "Défenseur (preneur en 4e)",
)
_CATEGORY_NAMES = (
    "Atout fort (V/9/A)",
    "Petit atout (autre atout)",
    "As extérieur (hors atout)",
    "Singlette hors atout (non-As)",
    "10 protégé ou sec (sans As)",
    "Autre hors atout",
)
_WORKER_BOTS = None


def _init_worker():
    global _WORKER_BOTS
    torch.set_num_threads(1)
    _WORKER_BOTS = [
        JoueurIA_V2(fichier=FICHIER_V2_DEFAUT)
        for _ in range(4)
    ]


def _deal(seed):
    rng = random.Random(seed)
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    rng.shuffle(deck)
    return [deck[index * 8:(index + 1) * 8] for index in range(4)]


def _reset_bots(bots):
    for bot in bots:
        bot.historique = []
        bot.encheres = []
        bot.belote_declaree = None


def _role(leader, declarer):
    if leader == declarer:
        return 0
    if leader == (declarer + 2) % 4:
        return 1
    if declarer == (leader + 1) % 4:
        return 2
    if declarer == (leader + 3) % 4:
        return 3
    raise RuntimeError(
        f"Rôle indéterminé: entameur J{leader}, preneur J{declarer}"
    )


def _card_category(card, hand, trump):
    rank, suit = card
    if suit == trump:
        if rank in ("V", "9", "A"):
            return 0
        return 1
    if rank == "A":
        return 2
    suit_cards = [candidate for candidate in hand if candidate[1] == suit]
    if rank == "10" and ("A", suit) not in hand:
        return 4
    if len(suit_cards) == 1:
        return 3
    return 5


def _auction_text(auctions):
    rendered = []
    for player, decision in auctions:
        if isinstance(decision, tuple):
            rendered.append(f"J{player}: {decision[0]} {decision[1]}")
        else:
            rendered.append(f"J{player}: {decision}")
    return " → ".join(rendered)


def _run_closed_world(hands, leader, contract, auctions, forced_card, bots):
    """Play one complete closed-information game with one forced opening."""
    atout = contract["atout"]
    copied_hands = [list(hand) for hand in hands]
    belote_team = equipe_belote(copied_hands, atout)
    if forced_card not in copied_hands[leader]:
        raise ValueError(f"Carte d'entame absente de la main: {forced_card}")

    _reset_bots(bots)
    for bot in bots:
        bot.encheres = list(auctions)

    first = leader
    trick = []
    history = []
    points_by_team = [0, 0]
    tricks_by_team = [0, 0]
    last_winner = None

    copied_hands[leader].remove(forced_card)
    trick.append((leader, forced_card))
    history.append((leader, forced_card))

    while len(history) < 32:
        player = first if not trick else (trick[-1][0] + 1) % 4
        legal = cartes_jouables(
            copied_hands[player], trick, atout, player, REGLES_STANDARD
        )
        for bot in bots:
            bot.historique = history
            bot.encheres = list(auctions)
            bot.belote_declaree = None
        card = bots[player].jouer_carte(
            copied_hands[player], legal, trick, contract, player,
            REGLES_STANDARD,
        )
        if card not in legal:
            raise RuntimeError(
                f"V2 joue illégalement {card} au joueur J{player}"
            )
        copied_hands[player].remove(card)
        trick.append((player, card))
        history.append((player, card))

        if len(trick) == 4:
            last_winner = gagnant_pli(trick, atout)[0]
            team = last_winner % 2
            points_by_team[team] += sum(
                points(played_card, atout) for _, played_card in trick
            )
            tricks_by_team[team] += 1
            if len(history) == 32:
                points_by_team[team] += REGLES_STANDARD["dix_de_der"]
            else:
                first = last_winner
                trick = []

    if last_winner is None or len(history) != 32:
        raise RuntimeError("La simulation n'a pas terminé les huit plis")
    scores, _ = decompte(
        contract,
        points_by_team,
        tricks_by_team,
        belote_team,
        REGLES_STANDARD,
        der_equipe=last_winner % 2,
    )
    team = leader % 2
    return scores[team] - scores[1 - team]


def _play_active_deal(seed, deal_id, bots):
    hands = _deal(seed)
    dealer = deal_id % 4
    _reset_bots(bots)
    random.seed(seed + 13)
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
    leader = (dealer + 1) % 4
    opening_hand = list(hands[leader])
    legal = cartes_jouables(
        opening_hand, [], contract["atout"], leader, REGLES_STANDARD
    )
    bots[leader].historique = []
    bots[leader].encheres = list(auctions)
    bots[leader].belote_declaree = None
    v2_choice = bots[leader].jouer_carte(
        opening_hand, legal, [], contract, leader, REGLES_STANDARD
    )
    if v2_choice not in legal:
        raise RuntimeError("V2 a choisi une carte illégale à l'entame")

    marks = []
    categories = []
    for card in legal:
        marks.append(
            _run_closed_world(
                hands, leader, contract, auctions, card, bots
            )
        )
        categories.append(
            _card_category(card, opening_hand, contract["atout"])
        )

    return {
        "deal_id": deal_id,
        "hands": hands,
        "leader": leader,
        "contract": dict(contract),
        "auctions": auctions,
        "opening_hand": opening_hand,
        "legal": list(legal),
        "v2_choice": v2_choice,
        "marks": marks,
        "categories": categories,
        "role": _role(leader, contract["joueur"]),
        "trump_count": sum(
            card[1] == contract["atout"] for card in opening_hand
        ),
    }


def _quantitative_worker(task):
    worker_id, active_goal, seed_base, deal_offset = task
    torch.set_num_threads(1)
    bots = _WORKER_BOTS
    if bots is None:
        _init_worker()
        bots = _WORKER_BOTS

    records = []
    attempts = 0
    while len(records) < active_goal:
        seed = seed_base + worker_id * 10_000_019 + attempts * 7_919
        deal_id = deal_offset + len(records)
        record = _play_active_deal(seed, deal_id, bots)
        attempts += 1
        if record is not None:
            records.append(record)
            if len(records) % 50 == 0:
                print(
                    f"Worker {worker_id}: {len(records)}/{active_goal} "
                    f"donnes actives",
                    flush=True,
                )
    return worker_id, records, attempts


def _role_stats(records):
    print(
        "Note: les 10 hors-atout sans As sont classés avant la catégorie "
        "singlette (catégories exclusives)."
    )
    for role, role_name in enumerate(_ROLE_NAMES):
        subset = [record for record in records if record["role"] == role]
        print(f"\n{role_name} — {len(subset)} donnes actives")
        print(
            f"{'Catégorie':<42} {'Nb donnes':>9} {'Choisie V2':>12} "
            f"{'Écart moyen':>13}"
        )
        for category, name in enumerate(_CATEGORY_NAMES):
            available = []
            for record in subset:
                cat_indices = [
                    index for index, value in enumerate(record["categories"])
                    if value == category
                ]
                if cat_indices:
                    available.append((record, cat_indices))
            if not available:
                print(f"{name:<42} {0:>9} {'—':>12} {'—':>13}")
                continue
            chosen_count = 0
            differences = []
            for record, candidates in available:
                choice_index = record["legal"].index(record["v2_choice"])
                chosen_count += choice_index in candidates
                category_mark = max(
                    record["marks"][index] for index in candidates
                )
                differences.append(
                    category_mark - record["marks"][choice_index]
                )
            print(
                f"{name:<42} {len(available):>9} "
                f"{100*chosen_count/len(available):>11.1f}% "
                f"{statistics.mean(differences):>+12.2f}"
            )

        regrets = []
        for record in subset:
            selected = record["marks"][
                record["legal"].index(record["v2_choice"])
            ]
            regrets.append(max(record["marks"]) - selected)
        print(
            f"  Regret moyen global V2: "
            f"{statistics.mean(regrets):.2f} pts "
            f"(n={len(regrets)} donne)"
        )


def _singleton_defense_stats(records):
    defenders = [
        record for record in records if record["role"] in (2, 3)
    ]
    print("\nSinglette en défense — selon le nombre d'atouts en main")
    print(
        f"{'Atouts':<12} {'Donnes disponibles':>19} {'Choisie V2':>12} "
        f"{'Écart singlette':>17} {'Regret global':>15}"
    )
    for label, predicate in (
        ("≤ 2", lambda count: count <= 2),
        ("≥ 3", lambda count: count >= 3),
    ):
        subset = [
            record for record in defenders
            if predicate(record["trump_count"])
            and 3 in record["categories"]
        ]
        if not subset:
            print(f"{label:<12} {0:>19} {'—':>12} {'—':>17} {'—':>15}")
            continue
        chosen = 0
        deltas = []
        regrets = []
        for record in subset:
            chosen_index = record["legal"].index(record["v2_choice"])
            singleton_indices = [
                i for i, category in enumerate(record["categories"])
                if category == 3
            ]
            chosen += chosen_index in singleton_indices
            v2_mark = record["marks"][chosen_index]
            deltas.append(
                max(record["marks"][i] for i in singleton_indices) - v2_mark
            )
            regrets.append(max(record["marks"]) - v2_mark)
        print(
            f"{label:<12} {len(subset):>19} "
            f"{100*chosen/len(subset):>11.1f}% "
            f"{statistics.mean(deltas):>+16.2f} "
            f"{statistics.mean(regrets):>+14.2f}"
        )


def _select_qualitative(records, seed):
    rng = random.Random(seed)
    chosen = []
    for role in range(4):
        candidates = [record for record in records if record["role"] == role]
        if len(candidates) < _QUAL_DEALS_PER_ROLE:
            raise RuntimeError(
                f"Seulement {len(candidates)} donnes pour "
                f"{_ROLE_NAMES[role]}, impossible d'en choisir 20."
            )
        chosen.extend(rng.sample(candidates, _QUAL_DEALS_PER_ROLE))
    return chosen


def _qualitative_worker(task):
    index, record, seed = task
    torch.set_num_threads(1)
    bots = _WORKER_BOTS
    if bots is None:
        _init_worker()
        bots = _WORKER_BOTS
    random.seed(seed)
    worlds = imaginer_hybride_v4(
        record["opening_hand"],
        record["leader"],
        [],
        record["auctions"],
        record["contract"],
        REGLES_STANDARD,
        nb_mondes=_QUAL_WORLDS,
        facteur_pool=4,
    )
    if len(worlds) != _QUAL_WORLDS:
        raise RuntimeError(
            f"Le détective a renvoyé {len(worlds)} mondes au lieu de "
            f"{_QUAL_WORLDS}"
        )

    action_returns = {
        card: [] for card in record["legal"]
    }
    for world in worlds:
        for card in record["legal"]:
            action_returns[card].append(
                _run_closed_world(
                    world,
                    record["leader"],
                    record["contract"],
                    record["auctions"],
                    card,
                    bots,
                )
            )

    means = {
        card: statistics.mean(values)
        for card, values in action_returns.items()
    }
    v2_card = record["v2_choice"]
    alternatives = [
        card for card in record["legal"] if card != v2_card
    ]
    best_alternative = max(alternatives, key=lambda card: means[card])
    discovery_means = {
        card: statistics.mean(values[:_DISCOVERY_WORLDS])
        for card, values in action_returns.items()
    }
    discovery_alternative = max(
        alternatives, key=lambda card: discovery_means[card]
    )
    discovery_gap = (
        discovery_means[discovery_alternative] - discovery_means[v2_card]
    )
    paired_differences = [
        alternative - chosen
        for alternative, chosen in zip(
            action_returns[discovery_alternative][_DISCOVERY_WORLDS:],
            action_returns[v2_card][_DISCOVERY_WORLDS:],
        )
    ]
    mean_gap = statistics.mean(paired_differences)
    standard_error = (
        statistics.stdev(paired_differences) / math.sqrt(len(paired_differences))
        if len(paired_differences) > 1 else 0.0
    )
    interval = (
        mean_gap - 1.96 * standard_error,
        mean_gap + 1.96 * standard_error,
    )
    nonzero = [difference for difference in paired_differences if difference]
    positive = sum(difference > 0 for difference in nonzero)
    sign_p_value = (
        sum(math.comb(len(nonzero), count) for count in range(
            positive, len(nonzero) + 1
        )) / (2 ** len(nonzero))
        if nonzero else 1.0
    )
    return {
        "record": record,
        "world_count": len(worlds),
        "v2_card": v2_card,
        "v2_mean": means[v2_card],
        "alternative": best_alternative,
        "alternative_mean": means[best_alternative],
        "full_gap": means[best_alternative] - means[v2_card],
        "discovery_alternative": discovery_alternative,
        "discovery_gap": discovery_gap,
        "validation_alternative_mean": statistics.mean(
            action_returns[discovery_alternative][_DISCOVERY_WORLDS:]
        ),
        "validation_v2_mean": statistics.mean(
            action_returns[v2_card][_DISCOVERY_WORLDS:]
        ),
        "validation_gap": mean_gap,
        "validation_gap_ci95": interval,
        "validation_positive": positive,
        "validation_nonzero": len(nonzero),
        "validation_sign_p": sign_p_value,
        "certified": sign_p_value < 0.05 / 8,
    }


def _format_hand(hand, trump):
    suit_order = [trump] + [suit for suit in COULEURS if suit != trump]
    ordered = sorted(
        hand,
        key=lambda card: (
            suit_order.index(card[1]), RANGS.index(card[0])
        ),
    )
    return " ".join(f"{rank}{suit}" for rank, suit in ordered)


def _print_qualitative_examples(results):
    ranked = sorted(
        results, key=lambda item: item["discovery_gap"], reverse=True
    )[:8]
    print(
        "\nHuit plus grands écarts de découverte "
        "(15 mondes; confirmation indépendante sur les 15 autres)"
    )
    for rank, result in enumerate(ranked, start=1):
        record = result["record"]
        contract = record["contract"]
        role_name = _ROLE_NAMES[record["role"]]
        status = (
            "ÉCART POSITIF, IC95% > 0"
            if result["certified"]
            else "non certifié à 95%"
        )
        print(
            f"\n{rank}. {role_name} — donne {record['deal_id']} — "
            f"{status}"
        )
        print(
            f"   Contrat: {contract['valeur']} {contract['atout']}, "
            f"preneur J{contract['joueur']}, "
            f"coinche={contract['coinche']}, capot={contract['capot']}"
        )
        print(f"   Enchères: {_auction_text(record['auctions'])}")
        print(
            f"   Main de J{record['leader']}: "
            f"{_format_hand(record['opening_hand'], contract['atout'])}"
        )
        print(
            f"   V2: {result['v2_card'][0]}{result['v2_card'][1]} — "
            f"E[marque nette]={result['v2_mean']:+.2f}"
        )
        print(
            f"   Meilleure alternative: {result['alternative'][0]}"
            f"{result['alternative'][1]} — "
            f"E[marque nette]={result['alternative_mean']:+.2f}; "
            f"écart 30 mondes={result['full_gap']:+.2f} pts"
        )
        print(
            f"   Confirmation indépendante de "
            f"{result['discovery_alternative'][0]}"
            f"{result['discovery_alternative'][1]} "
            f"(sélection sur 15 mondes): V2="
            f"{result['validation_v2_mean']:+.2f}, "
            f"alternative={result['validation_alternative_mean']:+.2f}, "
            f"écart={result['validation_gap']:+.2f} pts "
            f"(IC95% descriptif "
            f"[{result['validation_gap_ci95'][0]:+.2f}, "
            f"{result['validation_gap_ci95'][1]:+.2f}]); "
            f"sign-test={result['validation_positive']}/"
            f"{result['validation_nonzero']} mondes positifs, "
            f"p={result['validation_sign_p']:.4f}"
        )


def run_audit():
    if not Path(FICHIER_V2_DEFAUT).exists():
        raise FileNotFoundError(
            f"Réseau V2 manquant: {FICHIER_V2_DEFAUT}"
        )
    print(
        f"Audit entame Pli 1: {_N_ACTIVE_DEALS} donnes actives, "
        f"seed={_SEED}, {_N_WORKERS} workers.",
        flush=True,
    )
    worker_goal = _N_ACTIVE_DEALS // _N_WORKERS
    if worker_goal * _N_WORKERS != _N_ACTIVE_DEALS:
        raise ValueError("Le nombre de donnes doit être divisible par 8")

    started = time.perf_counter()
    context = mp.get_context("spawn")
    with context.Pool(
        processes=_N_WORKERS, initializer=_init_worker
    ) as pool:
        tasks = [
            (
                worker,
                worker_goal,
                _SEED,
                worker * worker_goal,
            )
            for worker in range(_N_WORKERS)
        ]
        records = []
        attempts = 0
        for worker_id, batch, worker_attempts in pool.imap_unordered(
            _quantitative_worker, tasks
        ):
            records.extend(batch)
            attempts += worker_attempts
            print(
                f"Worker {worker_id} terminé: {len(batch)} donnes actives "
                f"en {worker_attempts} tentatives; "
                f"total {len(records)}/{_N_ACTIVE_DEALS}.",
                flush=True,
            )
        if len(records) != _N_ACTIVE_DEALS:
            raise RuntimeError(
                f"{len(records)} donnes actives générées au lieu de "
                f"{_N_ACTIVE_DEALS}"
            )
        records.sort(key=lambda record: record["deal_id"])
        print(
            f"\nStatistiques calculées sur {len(records)} donnes actives "
            f"({attempts} tentatives) en "
            f"{time.perf_counter()-started:.1f} s.",
            flush=True,
        )
        _role_stats(records)
        _singleton_defense_stats(records)

        qualitative = _select_qualitative(records, _SEED + 1)
        print(
            f"\nInspection qualitative: {len(qualitative)} donnes "
            f"(20 par rôle), { _QUAL_WORLDS } mondes par donne.",
            flush=True,
        )
        qual_tasks = [
            (index, record, _SEED + 50_000 + index)
            for index, record in enumerate(qualitative)
        ]
        results = []
        for index, result in enumerate(
            pool.imap_unordered(_qualitative_worker, qual_tasks), start=1
        ):
            results.append(result)
            if index % 10 == 0 or index == len(qual_tasks):
                print(
                    f"Inspection: {index}/{len(qual_tasks)} donnes.",
                    flush=True,
                )

    _print_qualitative_examples(results)
    top_eight = sorted(
        results, key=lambda item: item["discovery_gap"], reverse=True
    )[:8]
    certified_count = sum(result["certified"] for result in top_eight)
    positive_count = sum(result["full_gap"] > 0 for result in results)
    print(
        f"\nBilan qualitatif: {positive_count}/80 meilleures alternatives "
        f"ont un écart moyen positif sur les 30 mondes; "
        f"{certified_count}/8 des exemples inspectés passent le sign-test "
        f"indépendant avec "
        f"correction de Bonferroni pour 8 exemples (p < 0,00625).",
        flush=True,
    )


if __name__ == "__main__":
    mp.freeze_support()
    run_audit()
