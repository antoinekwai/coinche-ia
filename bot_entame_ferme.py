"""Closed-information opening-lead rollout, otherwise identical to JoueurIA_V2."""

import statistics

from detective_hybride import imaginer_hybride_v4
from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2
from moteur import (
    cartes_jouables,
    decompte,
    equipe_belote,
    gagnant_pli,
    points,
)


def _rank_order(suit, trump):
    if suit == trump:
        return ["7", "8", "D", "R", "10", "A", "9", "V"]
    return ["7", "8", "9", "V", "D", "R", "10", "A"]


def _opening_equivalence_groups(cards, trump):
    """Group adjacent equal-point cards of one suit for a lead."""
    groups = []
    by_suit = {}
    for card in cards:
        by_suit.setdefault(card[1], []).append(card)

    for suit, suited_cards in by_suit.items():
        order = _rank_order(suit, trump)
        ordered = sorted(suited_cards, key=lambda card: order.index(card[0]))
        current = []
        previous_index = None
        previous_points = None
        for card in ordered:
            rank_index = order.index(card[0])
            card_points = points(card, trump)
            if (
                current
                and (
                    rank_index != previous_index + 1
                    or card_points != previous_points
                )
            ):
                groups.append(current)
                current = []
            current.append(card)
            previous_index = rank_index
            previous_points = card_points
        if current:
            groups.append(current)
    return groups


def _play_closed_world(
    world, leader, contract, auctions, opening_card, simulation_bots, regles,
):
    hands = [list(hand) for hand in world]
    trump = contract["atout"]
    belote_team = equipe_belote(hands, trump)
    if opening_card not in hands[leader]:
        raise ValueError(f"Carte d'entame absente de la main: {opening_card}")

    for bot in simulation_bots:
        bot.historique = []
        bot.encheres = list(auctions)
        bot.belote_declaree = None

    first = leader
    trick = []
    history = []
    points_by_team = [0, 0]
    tricks_by_team = [0, 0]
    last_winner = None

    hands[leader].remove(opening_card)
    trick.append((leader, opening_card))
    history.append((leader, opening_card))

    while len(history) < 32:
        player = first if not trick else (trick[-1][0] + 1) % 4
        legal = cartes_jouables(hands[player], trick, trump, player, regles)
        for bot in simulation_bots:
            bot.historique = history
            bot.encheres = list(auctions)
            bot.belote_declaree = None
        card = simulation_bots[player].jouer_carte(
            hands[player], legal, trick, contract, player, regles
        )
        if card not in legal:
            raise RuntimeError(
                f"V2 simulée illégale: {card}, joueur J{player}"
            )
        hands[player].remove(card)
        trick.append((player, card))
        history.append((player, card))

        if len(trick) == 4:
            last_winner = gagnant_pli(trick, trump)[0]
            team = last_winner % 2
            points_by_team[team] += sum(
                points(card_played, trump) for _, card_played in trick
            )
            tricks_by_team[team] += 1
            if len(history) == 32:
                points_by_team[team] += regles["dix_de_der"]
            else:
                first = last_winner
                trick = []

    if last_winner is None or len(history) != 32:
        raise RuntimeError("Rollout fermé incomplet")
    scores, _ = decompte(
        contract,
        points_by_team,
        tricks_by_team,
        belote_team,
        regles,
        der_equipe=last_winner % 2,
    )
    team = leader % 2
    return scores[team] - scores[1 - team]


class BotEntameFerme(JoueurIA_V2):
    """Use V2 as-is except targeted first leads, scored by closed rollouts."""

    nom = "Bot Entame Fermée"

    def __init__(
        self,
        nb_mondes=40,
        facteur_pool=4,
        seuil_valeur=80,
        seulement_coinche=False,
        marge_bascule=0.0,
        fichier=FICHIER_V2_DEFAUT,
    ):
        super().__init__(fichier=fichier)
        if not isinstance(nb_mondes, int) or nb_mondes < 1:
            raise ValueError("nb_mondes doit être un entier positif")
        if not isinstance(facteur_pool, int) or facteur_pool < 1:
            raise ValueError("facteur_pool doit être un entier positif")
        if not isinstance(seuil_valeur, int) or seuil_valeur < 1:
            raise ValueError("seuil_valeur doit être un entier positif")
        if marge_bascule < 0:
            raise ValueError("marge_bascule ne peut pas être négative")

        self.nb_mondes = nb_mondes
        self.facteur_pool = facteur_pool
        self.seuil_valeur = seuil_valeur
        self.seulement_coinche = seulement_coinche
        self.marge_bascule = marge_bascule
        self._simulation_bots = [
            JoueurIA_V2(fichier=fichier) for _ in range(4)
        ]
        self.entame_stats = {"triggered": 0, "changed": 0}
        self.last_entame = None

    def reset_entame_stats(self):
        self.entame_stats = {"triggered": 0, "changed": 0}
        self.last_entame = None

    def _triggered(self, pli, jouables, contrat):
        return (
            len(self.historique) == 0
            and len(pli) == 0
            and len(jouables) > 1
            and (
                contrat.get("coinche", 0) > 0
                or (
                    not self.seulement_coinche
                    and contrat["valeur"] >= self.seuil_valeur
                )
            )
        )

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if not self._triggered(pli, jouables, contrat):
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        v2_card = super().jouer_carte(
            main, jouables, pli, contrat, joueur, regles
        )
        worlds = imaginer_hybride_v4(
            main,
            joueur,
            [],
            self.encheres,
            contrat,
            regles,
            nb_mondes=self.nb_mondes,
            facteur_pool=self.facteur_pool,
        )
        if len(worlds) != self.nb_mondes:
            raise RuntimeError(
                f"Hybride v4 a fourni {len(worlds)} mondes au lieu de "
                f"{self.nb_mondes}"
            )

        groups = _opening_equivalence_groups(jouables, contrat["atout"])
        representative_for = {
            card: group[0]
            for group in groups
            for card in group
        }
        representatives = [group[0] for group in groups]
        returns = {card: [] for card in representatives}
        for world in worlds:
            for candidate in representatives:
                returns[candidate].append(
                    _play_closed_world(
                        world,
                        joueur,
                        contrat,
                        self.encheres,
                        candidate,
                        self._simulation_bots,
                        regles,
                    )
                )

        mean_scores = {
            card: statistics.mean(values)
            for card, values in returns.items()
        }
        v2_representative = representative_for[v2_card]
        best_card = max(representatives, key=mean_scores.__getitem__)
        switched = (
            mean_scores[best_card]
            > mean_scores[v2_representative] + self.marge_bascule
        )
        selected = best_card if switched else v2_card
        self.entame_stats["triggered"] += 1
        self.entame_stats["changed"] += int(switched)
        self.last_entame = {
            "v2_card": v2_card,
            "selected_card": selected,
            "best_card": best_card,
            "v2_score": mean_scores[v2_representative],
            "best_score": mean_scores[best_card],
            "changed": switched,
        }
        return selected
