"""Exact card-location constraints and Hall-feasible weighted deal sampling."""

import random
import time

import numpy as np

from moteur import (
    COULEURS,
    RANGS,
    ORDRE_ATOUT,
    ORDRE_NON_ATOUT,
    cartes_jouables,
    gagnant_pli,
)


_CARTE_INDEX = {
    (rang, couleur): couleur_index * 8 + rang_index
    for couleur_index, couleur in enumerate(COULEURS)
    for rang_index, rang in enumerate(RANGS)
}


def _interdire_couleur(interdit, relatif, couleur):
    couleur_index = COULEURS.index(couleur)
    interdit[relatif, couleur_index * 8:(couleur_index + 1) * 8] = True


def _interdire_atouts_superieurs(interdit, relatif, atout, plus_fort):
    couleur_index = COULEURS.index(atout)
    ordre = ORDRE_ATOUT
    debut = couleur_index * 8
    for rang in RANGS:
        if ordre[rang] > plus_fort:
            interdit[relatif, debut + RANGS.index(rang)] = True


def deduire_contraintes(main, joueur, historique, atout, regles):
    """Return forbidden relative opponents x card flags and their hand capacities."""
    interdit = np.zeros((3, 32), dtype=np.bool_)
    cartes_connues = set(main)
    cartes_jouees = set()
    comptes_jouees = [0, 0, 0, 0]
    for player, card in historique:
        cartes_jouees.add(card)
        comptes_jouees[player] += 1
    cartes_connues.update(cartes_jouees)

    for card in cartes_connues:
        index = _CARTE_INDEX[card]
        interdit[:, index] = True

    for start in range(0, len(historique), 4):
        trick = []
        for player, card in historique[start:start + 4]:
            if trick and player != joueur:
                lead_suit = trick[0][1][1]
                partner_master = (
                    gagnant_pli(trick, atout)[0] == (player + 2) % 4
                )
                must_cut = (
                    not partner_master
                    or regles["couper_si_partenaire_maitre"]
                )
                prior_trumps = [
                    ORDRE_ATOUT[played_card[0]]
                    for _, played_card in trick
                    if played_card[1] == atout
                ]
                highest_trump = max(prior_trumps, default=-1)
                relative = (player - joueur) % 4 - 1

                if card[1] != lead_suit:
                    _interdire_couleur(interdit, relative, lead_suit)

                    if lead_suit != atout:
                        if card[1] != atout and must_cut:
                            _interdire_couleur(interdit, relative, atout)
                        elif (
                            card[1] == atout
                            and must_cut
                            and highest_trump >= 0
                            and ORDRE_ATOUT[card[0]] <= highest_trump
                        ):
                            _interdire_atouts_superieurs(
                                interdit, relative, atout, highest_trump
                            )
                elif lead_suit == atout and card[1] == atout:
                    must_overtrump = (
                        regles["monter_si_partenaire_maitre"]
                        or not partner_master
                    )
                    if (
                        must_overtrump
                        and highest_trump >= 0
                        and ORDRE_ATOUT[card[0]] <= highest_trump
                    ):
                        _interdire_atouts_superieurs(
                            interdit, relative, atout, highest_trump
                        )

            trick.append((player, card))

    nb_cartes_a_placer = [
        8 - comptes_jouees[(joueur + relatif) % 4]
        for relatif in (1, 2, 3)
    ]
    if any(count < 0 for count in nb_cartes_a_placer):
        raise ValueError("L'historique contient plus de 8 cartes pour un joueur")

    unknown = 32 - len(cartes_connues)
    if sum(nb_cartes_a_placer) != unknown:
        raise ValueError(
            "Position incohérente: capacités restantes différentes des cartes inconnues"
        )
    return interdit, nb_cartes_a_placer


def _hall_feasible(cards, capacities, allowed_masks):
    active_players = sum(
        (1 << player) for player, capacity in enumerate(capacities) if capacity > 0
    )
    masks = [allowed_masks[card] & active_players for card in cards]
    if any(mask == 0 for mask in masks):
        return False

    for subset in range(1, 8):
        forced = sum((mask & ~subset) == 0 for mask in masks)
        capacity = sum(
            capacities[player]
            for player in range(3)
            if subset & (1 << player)
        )
        if forced > capacity:
            return False
    return sum(capacities) == len(cards)


def _sample_one(main, joueur, historique, interdit, capacities, probabilities):
    known = set(main) | {card for _, card in historique}
    unknown_cards = [
        _CARTE_INDEX[(rang, couleur)]
        for couleur in COULEURS
        for rang in RANGS
        if (rang, couleur) not in known
    ]
    allowed_masks = []
    for card_index in range(32):
        mask = 0
        for relative in range(3):
            if not interdit[relative, card_index]:
                mask |= 1 << relative
        allowed_masks.append(mask)

    remaining = list(unknown_cards)
    remaining_capacities = list(capacities)
    if not _hall_feasible(remaining, remaining_capacities, allowed_masks):
        raise ValueError("Les contraintes de cartes ne satisfont pas la condition de Hall")

    assignments = [[], [], []]
    while remaining:
        active_players = sum(
            (1 << player)
            for player, capacity in enumerate(remaining_capacities)
            if capacity > 0
        )
        card_options = {
            card: allowed_masks[card] & active_players
            for card in remaining
        }
        card = min(
            remaining,
            key=lambda candidate: (
                card_options[candidate].bit_count(),
                candidate,
            ),
        )
        options = card_options[card]
        viable_players = []
        weights = []
        rest = [candidate for candidate in remaining if candidate != card]

        for player in range(3):
            if not options & (1 << player):
                continue
            next_capacities = list(remaining_capacities)
            next_capacities[player] -= 1
            if _hall_feasible(rest, next_capacities, allowed_masks):
                viable_players.append(player)
                weights.append(max(float(probabilities[player, card]), 1e-6))

        if not viable_players:
            raise RuntimeError("État Hall-feasible sans affectation suivante")
        selected = random.choices(viable_players, weights=weights, k=1)[0]
        assignments[selected].append(card)
        remaining_capacities[selected] -= 1
        remaining = rest

    if any(remaining_capacities):
        raise RuntimeError("Le tirage a laissé des capacités non remplies")

    hands = [[] for _ in range(4)]
    hands[joueur] = list(main)
    for relative, assigned_cards in enumerate(assignments, start=1):
        absolute_player = (joueur + relative) % 4
        hands[absolute_player] = [
            (RANGS[card & 7], COULEURS[card >> 3])
            for card in assigned_cards
        ]
    return hands


def tirer_mondes_contraints(
    main, joueur, historique, atout, regles, probs_3x32, nb_mondes=40,
):
    """Sample valid hidden deals with weighted MRV assignment and Hall pruning."""
    probabilities = np.asarray(probs_3x32, dtype=np.float64)
    if probabilities.shape != (3, 32):
        raise ValueError("probs_3x32 doit avoir la forme (3, 32)")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("Les probabilités doivent être finies et positives")
    if nb_mondes < 0:
        raise ValueError("nb_mondes ne peut pas être négatif")

    interdit, capacities = deduire_contraintes(
        main, joueur, historique, atout, regles
    )
    probabilities = np.maximum(probabilities, 1e-6)
    probabilities[interdit] = 0.0
    return [
        _sample_one(
            main, joueur, historique, interdit, capacities, probabilities
        )
        for _ in range(nb_mondes)
    ]


def _position_aleatoire(rng, cartes_jouees, regles):
    deck = [(rang, couleur) for couleur in COULEURS for rang in RANGS]
    rng.shuffle(deck)
    hands = [deck[index * 8:(index + 1) * 8] for index in range(4)]
    atout = rng.choice(COULEURS)
    joueur_vu = rng.randrange(4)
    premier = rng.randrange(4)
    historique = []

    for _ in range(cartes_jouees):
        joueur = (premier + len(historique) % 4) % 4
        debut_pli = (len(historique) // 4) * 4
        pli = historique[debut_pli:]
        jouables = cartes_jouables(
            hands[joueur], pli, atout, joueur, regles
        )
        carte = rng.choice(jouables)
        hands[joueur].remove(carte)
        historique.append((joueur, carte))
        if len(pli) == 3:
            premier = gagnant_pli(historique[debut_pli:], atout)[0]

    return hands[joueur_vu], joueur_vu, historique, atout


if __name__ == "__main__":
    from detective_v2 import coherente
    from regles import REGLES_STANDARD

    rng = random.Random(20261202)
    random.seed(20261203)
    probabilities = np.ones((3, 32), dtype=np.float64)
    positions = 200
    worlds_per_position = 40
    valid = 0
    started = time.perf_counter()

    for index in range(positions):
        regles = dict(REGLES_STANDARD)
        regles["monter_si_partenaire_maitre"] = bool(rng.getrandbits(1))
        regles["couper_si_partenaire_maitre"] = bool(rng.getrandbits(1))
        played = rng.randrange(25)
        main, joueur, historique, atout = _position_aleatoire(
            rng, played, regles
        )
        worlds = tirer_mondes_contraints(
            main, joueur, historique, atout, regles,
            probabilities, nb_mondes=worlds_per_position,
        )
        for world in worlds:
            if not coherente(world, historique, atout, regles):
                raise AssertionError(
                    f"Monde incohérent à la position {index}: {world}"
                )
            valid += 1

    elapsed = time.perf_counter() - started
    total = positions * worlds_per_position
    print(
        f"Validation Hall: {valid}/{total} mondes valides "
        f"({100.0 * valid / total:.1f} %)."
    )
    print(f"Temps moyen: {1000.0 * elapsed / total:.3f} ms/monde.")
