"""Legality smoke test and paired mirror benchmarks for the belief-C++ bot."""

import random
import time

from bot_belief_cpp import BotBeliefCPP
from bot_mc_ia_v6 import BotMCIAv6
from bench_clean import bench_miroir
from moteur import COULEURS, RANGS, cartes_jouables, gagnant_pli
from regles import REGLES_STANDARD


def _random_deal(rng):
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    rng.shuffle(deck)
    return [deck[index * 8:(index + 1) * 8] for index in range(4)]


def verifier_legalite(nb_donnes=20, seed_base=7300):
    """Exercise all stages of BotBeliefCPP and assert every chosen card is legal."""
    rng = random.Random(seed_base)
    rules = dict(REGLES_STANDARD)
    bot = BotBeliefCPP(nb_simulations=40, pli_seuil_cpp=4)
    started = time.perf_counter()

    for deal_index in range(nb_donnes):
        hands = _random_deal(rng)
        trump = rng.choice(COULEURS)
        contract = {
            "atout": trump,
            "joueur": rng.randrange(4),
            "dernier_encherisseur": rng.randrange(4),
            "valeur": 100,
            "coinche": 0,
            "capot": False,
        }
        bot.historique = []
        bot.encheres = []
        bot.belote_declaree = None
        leader = rng.randrange(4)
        history = []

        for _ in range(8):
            trick = []
            for offset in range(4):
                player = (leader + offset) % 4
                bot.historique = history
                legal = cartes_jouables(
                    hands[player], trick, trump, player, rules
                )
                card = bot.jouer_carte(
                    hands[player], legal, trick, contract, player, rules
                )
                if card not in legal:
                    raise AssertionError(
                        f"Coup illégal à la donne {deal_index}, joueur {player}: "
                        f"{card}; légaux={legal}"
                    )
                hands[player].remove(card)
                trick.append((player, card))
                history.append((player, card))
            leader = gagnant_pli(trick, trump)[0]

    elapsed = time.perf_counter() - started
    print(
        f"Contrôle de légalité: {nb_donnes}/{nb_donnes} donnes, "
        f"aucun coup illégal ni erreur d'index ({elapsed:.2f} s).",
        flush=True,
    )


def main():
    verifier_legalite()
    print(
        "\nDuel 1 : annonces V6 identiques, "
        "jeu Belief+CPP à partir du pli 4.",
        flush=True,
    )
    bench_miroir(
        lambda: BotBeliefCPP(nb_simulations=40, pli_seuil_cpp=4),
        lambda: BotMCIAv6(nb_simulations=40),
        nb_donnes=200,
        seed_base=42,
    )

    print(
        "\nDuel 2 : Belief+CPP dès le pli 3 contre Belief+CPP dès le pli 4.",
        flush=True,
    )
    bench_miroir(
        lambda: BotBeliefCPP(nb_simulations=40, pli_seuil_cpp=3),
        lambda: BotBeliefCPP(nb_simulations=40, pli_seuil_cpp=4),
        nb_donnes=400,
        seed_base=42,
    )


if __name__ == "__main__":
    main()
