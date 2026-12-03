"""Scientific audit of hidden-hand samplers against played JoueurIA_V2 deals."""

import random
import statistics
import time

import numpy as np

from contraintes_jeu import tirer_mondes_contraints
from detective_v2 import coherente
from detective_v3 import imaginer_v3, nb_differences, rejouer_encheres
from detective_hybride import imaginer_hybride_v4
from ia_belief import DetecteurBelief
from ia_modele_v2 import JoueurIA_V2
from moteur import (
    COULEURS,
    RANGS,
    cartes_jouables,
    gagnant_pli,
    texte_main,
)
from partie import phase_annonces
from regles import REGLES_STANDARD


NB_DONNES = 300
NB_MONDES = 10
GRAINE = 20261203
FICHIER_CARTE = "ia_carte_v2_champion.pt"
FICHIER_BELIEF = "ia_belief_v1.pt"
METHODES = (
    "Uniforme + Contraintes",
    "Détective v3",
    "Belief v1",
    "Hybride v4",
)
CARD_INDEX = {
    (rank, suit): suit_index * 8 + rank_index
    for suit_index, suit in enumerate(COULEURS)
    for rank_index, rank in enumerate(RANGS)
}


def _nouvelle_donne(rng):
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    rng.shuffle(deck)
    return [deck[index * 8:(index + 1) * 8] for index in range(4)]


def _decisions_encheres(ench):
    rendered = []
    for player, decision in ench:
        if isinstance(decision, tuple):
            value, suit = decision
            text = "CAPOT" if value >= 250 else str(value)
            rendered.append(f"J{player}:{text} {suit}")
        else:
            rendered.append(f"J{player}:{decision}")
    return " | ".join(rendered)


def _monde_depart(monde, historique):
    start_hands = [list(hand) for hand in monde]
    for player, card in historique:
        start_hands[player].append(card)
    return start_hands


def _jouer_donne_active(mains_depart, donneur, bots, regles):
    hands = [list(hand) for hand in mains_depart]
    for bot in bots:
        bot.historique = []
        bot.encheres = []
        bot.belote_declaree = None

    contract = phase_annonces(
        [list(hand) for hand in mains_depart], donneur, bots, regles
    )
    if contract is None:
        return None

    auctions = list(bots[(donneur + 1) % 4].encheres)
    history = []
    leader = (donneur + 1) % 4
    snapshots = []

    for trick_number in range(8):
        trick = []
        for offset in range(4):
            player = (leader + offset) % 4
            bot = bots[player]
            bot.historique = history
            bot.encheres = auctions
            bot.belote_declaree = None
            legal = cartes_jouables(
                hands[player], trick, contract["atout"], player, regles
            )
            card = bot.jouer_carte(
                hands[player], legal, trick, contract, player, regles
            )
            if card not in legal:
                raise RuntimeError(
                    f"JoueurIA_V2 a joué une carte illégale: {card}"
                )
            hands[player].remove(card)
            trick.append((player, card))
            history.append((player, card))

        leader = gagnant_pli(trick, contract["atout"])[0]
        if trick_number == 0:
            snapshots.append(
                {
                    "moment": "A",
                    "hands": [list(hand) for hand in mains_depart],
                    "history": [],
                }
            )
        elif trick_number == 1:
            snapshots.append(
                {
                    "moment": "B",
                    "hands": [list(hand) for hand in hands],
                    "history": list(history),
                }
            )

    return {
        "contract": contract,
        "auctions": auctions,
        "donneur": donneur,
        "snapshots": snapshots,
        "mains_depart": [list(hand) for hand in mains_depart],
    }


def _choisir_mondes(
    method, main, observer, history, contract, auctions, regles, detector,
    seed,
):
    atout = contract["atout"]
    random.seed(seed)

    if method == METHODES[0]:
        probabilities = np.ones((3, 32), dtype=np.float32)
        worlds = tirer_mondes_contraints(
            main, observer, history, atout, regles, probabilities,
            nb_mondes=NB_MONDES,
        )
        return worlds, None

    if method == METHODES[1]:
        worlds = [
            imaginer_v3(
                main, observer, history, auctions, atout, regles,
            )
            for _ in range(NB_MONDES)
        ]
        return worlds, None

    if method == METHODES[3]:
        worlds = imaginer_hybride_v4(
            main, observer, history, auctions, contract, regles,
            nb_mondes=NB_MONDES, facteur_pool=6, tolerance=0.15,
        )
        return worlds, None

    probabilities, forbidden = detector.predire(
        main, [], history, auctions, contract, observer, regles
    )
    worlds = tirer_mondes_contraints(
        main, observer, history, atout, regles, probabilities,
        nb_mondes=NB_MONDES,
    )
    return worlds, (probabilities, forbidden)


def _empty_metrics():
    return {
        "presence": {
            "V atout": [],
            "9 atout": [],
            "As atout": [],
            "As hors atout": [],
        },
        "trump_abs_error": [],
        "trump_exact": [],
        "trump_within_one": [],
        "auction_differences": [],
        "coherent": [],
        "generation_ms": [],
    }


def _record_world_metrics(
    metrics, worlds, true_hands, main, observer, history, contract,
    auctions, donneur, regles,
):
    hidden = set(
        (rank, suit)
        for suit in COULEURS
        for rank in RANGS
    ) - set(main) - {card for _, card in history}
    actual_owner = {
        card: player
        for player, hand in enumerate(true_hands)
        for card in hand
    }
    atout = contract["atout"]
    declarant = contract["joueur"]
    actual_trump_count = sum(
        card[1] == atout for card in true_hands[declarant]
    )

    key_cards = [
        ("V atout", ("V", atout)),
        ("9 atout", ("9", atout)),
        ("As atout", ("A", atout)),
    ]
    key_cards.extend(
        ("As hors atout", ("A", suit))
        for suit in COULEURS if suit != atout
    )

    for category, card in key_cards:
        if card not in hidden:
            continue
        owner = actual_owner[card]
        if owner == observer:
            continue
        hits = 0
        for world in worlds:
            if card in world[owner]:
                hits += 1
        metrics["presence"][category].append(hits / len(worlds))

    for world_index, world in enumerate(worlds):
        predicted_trumps = sum(
            card[1] == atout for card in world[declarant]
        )
        error = abs(predicted_trumps - actual_trump_count)
        metrics["trump_abs_error"].append(error)
        metrics["trump_exact"].append(error == 0)
        metrics["trump_within_one"].append(error <= 1)

        start_hands = _monde_depart(world, history)
        random.seed(
            GRAINE + 7_000_000
            + donneur * 100_000
            + observer * 10_000
            + len(history) * 100
            + world_index
        )
        replayed = rejouer_encheres(start_hands, donneur, regles)
        differences = nb_differences(auctions, replayed)
        metrics["auction_differences"].append(differences)

        if len(history) == 8:
            metrics["coherent"].append(
                coherente(world, history, atout, regles)
            )


def _print_table(moment, metrics_by_method):
    categories = ("V atout", "9 atout", "As atout", "As hors atout")
    print(f"\nMOMENT {moment}")
    print(
        f"{'Méthode':<25} "
        + " ".join(f"{category:>15}" for category in categories)
        + f" {'MAE atouts':>12} {'Exact':>9} {'±1':>9}"
        + f" {'Ench. 0':>9} {'Ench. ≤1':>10} {'Diff moy.':>10}"
        + (f" {'Cohérente':>11}" if moment == "B" else "")
        + f" {'10 mondes ms':>14}"
    )
    print("-" * (116 if moment == "A" else 128))

    for method in METHODES:
        metrics = metrics_by_method[method]
        presence_text = []
        for category in categories:
            observations = metrics["presence"][category]
            presence_text.append(
                f"{100 * statistics.mean(observations):.1f}%"
                if observations else "n/a"
            )
        differences = metrics["auction_differences"]
        row = (
            f"{method:<25} "
            + " ".join(f"{value:>15}" for value in presence_text)
            + f" {statistics.mean(metrics['trump_abs_error']):>12.3f}"
            + f" {100 * statistics.mean(metrics['trump_exact']):>8.1f}%"
            + f" {100 * statistics.mean(metrics['trump_within_one']):>8.1f}%"
            + f" {100 * sum(value == 0 for value in differences) / len(differences):>8.1f}%"
            + f" {100 * sum(value <= 1 for value in differences) / len(differences):>9.1f}%"
            + f" {statistics.mean(differences):>10.3f}"
        )
        if moment == "B":
            row += (
                f" {100 * statistics.mean(metrics['coherent']):>10.1f}%"
            )
        row += f" {statistics.mean(metrics['generation_ms']):>14.2f}"
        print(row)

    reference = metrics_by_method[METHODES[0]]["presence"]
    denominators = ", ".join(
        f"{category}: n={len(reference[category])}"
        for category in categories
    )
    print(f"Présence (positions-carte admissibles): {denominators}")


def _print_exemple(example, detector, regles):
    contract = example["contract"]
    observer = example["observer"]
    auctions = example["auctions"]
    history = []
    atout = contract["atout"]
    main = example["mains_depart"][observer]
    probabilities, forbidden = detector.predire(
        main, [], history, auctions, contract, observer, regles
    )
    declarant = contract["joueur"]
    partner = (declarant + 2) % 4
    actual_hands = example["mains_depart"]

    print(
        f"\n--- {example['label']} — donne active #{example['deal_index'] + 1} ---"
    )
    print(
        f"Contrat: {contract['valeur']} {atout}, preneur J{declarant}; "
        f"observateur défense J{observer}; donneur J{example['donneur']}"
    )
    print(f"Enchères réelles: {_decisions_encheres(auctions)}")
    print(f"Main observateur J{observer}: {texte_main(main)}")
    print("Vraies mains:")
    for player, hand in enumerate(actual_hands):
        print(f"  J{player}: {texte_main(hand)}")

    key_cards = [("V", atout), ("9", atout)]
    key_cards.extend(("A", suit) for suit in COULEURS)
    print("Probabilités Belief v1 — preneur / partenaire:")
    for card in key_cards:
        index = CARD_INDEX[card]
        owner_values = []
        for owner in (declarant, partner):
            if owner == observer:
                probability = "main observée"
            elif (owner - observer) % 4 == 0:
                probability = "main observée"
            elif forbidden[(owner - observer) % 4 - 1, index]:
                probability = "0.0% (interdit)"
            else:
                probability = (
                    f"{100 * probabilities[(owner - observer) % 4 - 1, index]:.1f}%"
                )
            owner_values.append(probability)
        print(
            f"  {card[0]}{card[1]}: preneur {owner_values[0]}, "
            f"partenaire {owner_values[1]}"
        )

    for label, world in (
        ("Belief v1", example["belief_world"]),
        ("Détective v3", example["v3_world"]),
        ("Hybride v4", example["hybride_world"]),
    ):
        start_hands = _monde_depart(world, [])
        replayed = rejouer_encheres(
            start_hands, example["donneur"], regles
        )
        differences = nb_differences(auctions, replayed)
        print(
            f"Monde {label}: "
            + " | ".join(
                f"J{player}:{texte_main(hand)}"
                for player, hand in enumerate(world)
            )
        )
        print(
            f"  Enchères rejouées: {_decisions_encheres(replayed)} "
            f"(nb_differences={differences})"
        )


def _category_for_example(contract, auctions):
    decisions = [decision for _, decision in auctions]
    if any(decision == "coinche" for decision in decisions):
        return "disputed"
    bid_teams = {
        player % 2
        for player, decision in auctions
        if isinstance(decision, tuple)
    }
    if len(bid_teams) > 1:
        return "disputed"
    if contract["valeur"] >= 110:
        return "high"
    if contract["valeur"] in (80, 90):
        return "simple"
    return None


def audit(
    nb_donnes=NB_DONNES, seed=GRAINE, fichier_carte=FICHIER_CARTE,
    fichier_belief=FICHIER_BELIEF,
):
    if nb_donnes < 1:
        raise ValueError("nb_donnes doit etre positif")

    regles = dict(REGLES_STANDARD)
    detector = DetecteurBelief(fichier_belief)
    bots = [JoueurIA_V2(fichier=fichier_carte) for _ in range(4)]
    metrics = {
        moment: {method: _empty_metrics() for method in METHODES}
        for moment in ("A", "B")
    }
    examples = {}
    deal_index = 0
    candidate_index = 0
    started = time.perf_counter()
    generation_seed = seed

    while deal_index < nb_donnes:
        if candidate_index >= nb_donnes * 20:
            raise RuntimeError(
                f"Seulement {deal_index}/{nb_donnes} donnes actives "
                "après 20 essais par donne."
            )
        mains = _nouvelle_donne(random.Random(seed + candidate_index))
        donneur = candidate_index % 4
        random.seed(seed + 1_000_000 + candidate_index)
        deal = _jouer_donne_active(mains, donneur, bots, regles)
        candidate_index += 1
        if deal is None:
            continue

        category = _category_for_example(
            deal["contract"], deal["auctions"]
        )
        for snapshot in deal["snapshots"]:
            moment = snapshot["moment"]
            observer = (deal["contract"]["joueur"] + 1) % 4
            main = snapshot["hands"][observer]
            history = snapshot["history"]
            true_hands = snapshot["hands"]
            sampled_worlds = {}

            for method_index, method in enumerate(METHODES):
                method_seed = (
                    generation_seed
                    + deal_index * 10_000
                    + (0 if moment == "A" else 5_000)
                    + method_index * 1_000
                )
                generation_started = time.perf_counter()
                worlds, _ = _choisir_mondes(
                    method, main, observer, history, deal["contract"],
                    deal["auctions"], regles, detector, method_seed,
                )
                elapsed_ms = (
                    time.perf_counter() - generation_started
                ) * 1000.0
                current_metrics = metrics[moment][method]
                current_metrics["generation_ms"].append(elapsed_ms)
                _record_world_metrics(
                    current_metrics, worlds, true_hands, main, observer,
                    history, deal["contract"], deal["auctions"],
                    deal["donneur"], regles,
                )

                if moment == "A" and category is not None:
                    sampled_worlds[method] = worlds[0]

            if (
                moment == "A"
                and category is not None
                and category not in examples
            ):
                examples[category] = {
                    "label": {
                        "simple": "Ouverture simple 80/90",
                        "high": "Enchère haute ou soutenue",
                        "disputed": "Séquence disputée ou coinchée",
                    }[category],
                    "deal_index": deal_index,
                    "contract": deal["contract"],
                    "auctions": deal["auctions"],
                    "donneur": deal["donneur"],
                    "observer": observer,
                    "mains_depart": deal["mains_depart"],
                    "belief_world": sampled_worlds[METHODES[2]],
                    "v3_world": sampled_worlds[METHODES[1]],
                    "hybride_world": sampled_worlds[METHODES[3]],
                }

        deal_index += 1
        if deal_index % 25 == 0 or deal_index == nb_donnes:
            elapsed = time.perf_counter() - started
            print(
                f"Donnes actives {deal_index}/{nb_donnes} "
                f"(candidates {candidate_index}, {elapsed:.1f} s)",
                flush=True,
            )

    elapsed = time.perf_counter() - started
    print(
        f"\nAUDIT BELIEF — {nb_donnes} donnes actives, "
        f"{2 * nb_donnes} positions, {NB_MONDES} mondes/méthode/position"
    )
    print(
        f"Graine: {seed}; donne candidates examinées: {candidate_index}; "
        f"durée totale: {elapsed:.1f} s"
    )
    print(
        "Présence = fréquence d'affectation au vrai détenteur parmi les "
        "mondes échantillonnés; cartes du défenseur et cartes jouées exclues."
    )
    for moment in ("A", "B"):
        _print_table(moment, metrics[moment])

    print(
        "\nCompatibilité aux enchères: comparer les décisions réelles "
        "à detective_v3.rejouer_encheres après reconstitution des mains "
        "de départ."
    )
    print(
        "Cohérence: detective_v2.coherente, calculée au Moment B seulement."
    )

    print("\nINSPECTION QUALITATIVE — début du Pli 1")
    labels = ("simple", "high", "disputed")
    for label in labels:
        if label in examples:
            _print_exemple(examples[label], detector, regles)
        else:
            print(f"\nExemple {label}: aucun cas trouvé parmi ces donnes.")
    return metrics


if __name__ == "__main__":
    audit()
