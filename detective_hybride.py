"""Auction-aware hidden-hand sampler using the trained belief network."""

import random

from contraintes_jeu import tirer_mondes_contraints
from detective_v3 import nb_differences, rejouer_encheres
from ia_belief import DetecteurBelief


_DETECTEUR_BELIEF = None


def _get_detecteur():
    global _DETECTEUR_BELIEF
    if _DETECTEUR_BELIEF is None:
        _DETECTEUR_BELIEF = DetecteurBelief("ia_belief_v1.pt")
    return _DETECTEUR_BELIEF


def _signature_monde(monde):
    return tuple(tuple(sorted(hand)) for hand in monde)


def _tirage_pondere_sans_remplacement(candidats, nombre, tolerance):
    restants = list(candidats)
    choisis = []
    while restants and len(choisis) < nombre:
        poids = [tolerance ** difference for _, _, difference in restants]
        if not any(poids):
            meilleure_difference = min(
                difference for _, _, difference in restants
            )
            indices = [
                index
                for index, (_, _, difference) in enumerate(restants)
                if difference == meilleure_difference
            ]
            index = random.choice(indices)
        else:
            index = random.choices(
                range(len(restants)), weights=poids, k=1
            )[0]
        choisis.append(restants.pop(index))
    return choisis


def imaginer_hybride_v4(
    main, joueur, historique, encheres, contrat, regles, nb_mondes=40,
    facteur_pool=5, tolerance=0.15,
):
    """Sample legal worlds from belief probabilities, weighted by auction fit."""
    if not isinstance(nb_mondes, int) or nb_mondes < 1:
        raise ValueError("nb_mondes doit être un entier positif")
    if not isinstance(facteur_pool, int) or facteur_pool < 1:
        raise ValueError("facteur_pool doit être un entier positif")
    if not 0.0 <= tolerance <= 1.0:
        raise ValueError("tolerance doit être comprise entre 0 et 1")

    detector = _get_detecteur()
    probabilities, _ = detector.predire(
        main, [], historique, encheres, contrat, joueur, regles
    )
    atout = contrat["atout"]
    if not encheres:
        return tirer_mondes_contraints(
            main, joueur, historique, atout, regles, probabilities,
            nb_mondes=nb_mondes,
        )

    pool_size = nb_mondes * facteur_pool
    pool = tirer_mondes_contraints(
        main, joueur, historique, atout, regles, probabilities,
        nb_mondes=pool_size,
    )
    donneur = (encheres[0][0] - 1) % 4
    uniques = {}

    for world in pool:
        signature = _signature_monde(world)
        if signature in uniques:
            continue
        start_hands = [list(hand) for hand in world]
        for player, card in historique:
            start_hands[player].append(card)
        replayed = rejouer_encheres(start_hands, donneur, regles)
        difference = nb_differences(encheres, replayed)
        uniques[signature] = (signature, world, difference)

    candidates = list(uniques.values())
    exact = [candidate for candidate in candidates if candidate[2] == 0]
    if len(exact) >= nb_mondes:
        selected = _tirage_pondere_sans_remplacement(
            exact, nb_mondes, tolerance
        )
    else:
        selected = list(exact)
        remaining = [
            candidate for candidate in candidates if candidate[2] != 0
        ]
        selected.extend(
            _tirage_pondere_sans_remplacement(
                remaining, nb_mondes - len(selected), tolerance
            )
        )

    if len(selected) < nb_mondes:
        weights = [tolerance ** difference for _, _, difference in candidates]
        if not any(weights):
            best_difference = min(
                difference for _, _, difference in candidates
            )
            best = [
                candidate for candidate in candidates
                if candidate[2] == best_difference
            ]
            selected.extend(
                random.choices(
                    best, weights=[1.0] * len(best),
                    k=nb_mondes - len(selected),
                )
            )
        else:
            selected.extend(
                random.choices(
                    candidates, weights=weights,
                    k=nb_mondes - len(selected),
                )
            )

    return [world for _, world, _ in selected]
