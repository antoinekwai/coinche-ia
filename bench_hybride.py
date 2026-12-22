"""Legality checks and mirror benchmarks for the hybrid C++ bot."""

import random
import sys
import time
from contextlib import redirect_stdout

from bench_clean import bench_miroir
from bot_hybride_cpp import BotHybrideCPP
from bot_mc_ia_v6 import BotMCIAv6
from moteur import COULEURS, RANGS, cartes_jouables, gagnant_pli
from regles import REGLES_STANDARD


def _random_deal(rng):
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    rng.shuffle(deck)
    return [deck[index * 8:(index + 1) * 8] for index in range(4)]


def verifier_legalite(nb_donnes=10, seed_base=7300):
    """Run random full deals through the Pli 3+ and Pli 2+ bot thresholds."""
    regles = dict(REGLES_STANDARD)
    configurations = (
        {"pli_seuil_cpp": 3, "nb_sim_pli2": 20, "nb_simulations": 40},
        {"pli_seuil_cpp": 2, "nb_sim_pli2": 20, "nb_simulations": 40},
    )

    for config_index, configuration in enumerate(configurations):
        bot = BotHybrideCPP(**configuration)
        for deal_index in range(nb_donnes):
            hands = _random_deal(
                random.Random(seed_base + config_index * 100_000 + deal_index)
            )
            trump = COULEURS[(deal_index + config_index) % len(COULEURS)]
            declarer = (deal_index + config_index) % 4
            donor = (declarer - 1) % 4
            auctions = [
                (declarer, (100, trump)),
                ((declarer + 1) % 4, "passe"),
                ((declarer + 2) % 4, "passe"),
                ((declarer + 3) % 4, "passe"),
            ]
            contract = {
                "atout": trump,
                "joueur": declarer,
                "dernier_encherisseur": declarer,
                "valeur": 100,
                "coinche": 0,
                "capot": False,
            }
            bot.historique = []
            bot.encheres = auctions
            bot.belote_declaree = None
            bot.ia_v2.historique = []
            bot.ia_v2.encheres = []
            bot.ia_v2.belote_declaree = None
            random.seed(seed_base + 200_000 + config_index * 100_000 + deal_index)

            leader = (donor + 1) % 4
            history = []
            for _ in range(8):
                trick = []
                for offset in range(4):
                    player = (leader + offset) % 4
                    bot.historique = history
                    legal = cartes_jouables(
                        hands[player], trick, trump, player, regles
                    )
                    card = bot.jouer_carte(
                        hands[player], legal, trick, contract, player, regles
                    )
                    if card not in legal:
                        raise AssertionError(
                            f"Coup illégal, seuil {configuration['pli_seuil_cpp']}, "
                            f"donne {deal_index}, joueur {player}: {card}"
                        )
                    hands[player].remove(card)
                    trick.append((player, card))
                    history.append((player, card))
                leader = gagnant_pli(trick, trump)[0]

        print(
            f"Légalité seuil pli {configuration['pli_seuil_cpp']}+: "
            f"{nb_donnes}/{nb_donnes} donnes complètes, aucun crash ni coup illégal."
        )


class _ProgressWriter:
    def __init__(self, stream, started):
        self.stream = stream
        self.started = started
        self.pending = ""

    @property
    def encoding(self):
        return getattr(self.stream, "encoding", None)

    def isatty(self):
        return self.stream.isatty()

    def write(self, text):
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            if line.startswith("Donnes miroir:"):
                elapsed = time.perf_counter() - self.started
                line += f" — {elapsed:.1f} s écoulées"
            self.stream.write(line + "\n")
        return len(text)

    def flush(self):
        if self.pending:
            self.stream.write(self.pending)
            self.pending = ""
        self.stream.flush()


def _run_duel(title, bot_a, bot_b, nb_donnes=200, seed_base=42):
    print(f"\n{title}", flush=True)
    started = time.perf_counter()
    writer = _ProgressWriter(sys.stdout, started)
    with redirect_stdout(writer):
        report = bench_miroir(
            bot_a, bot_b, nb_donnes=nb_donnes, seed_base=seed_base
        )
    writer.flush()
    matches = 2 * nb_donnes
    mean_match = report["elapsed_seconds"] / matches
    print(
        f"  Temps moyen par manche : {mean_match:.3f} s "
        f"({1000.0 * mean_match:.1f} ms)"
    )
    return report


def main():
    verifier_legalite(nb_donnes=10)

    _run_duel(
        "Duel 1 : Hybride CPP pli 3+ contre BotMCIAv6",
        lambda: BotHybrideCPP(
            pli_seuil_cpp=3, nb_simulations=40,
        ),
        lambda: BotMCIAv6(nb_simulations=40),
        nb_donnes=200,
        seed_base=42,
    )
    _run_duel(
        "Duel 2 : Hybride CPP pli 2+ contre Hybride CPP pli 3+",
        lambda: BotHybrideCPP(
            pli_seuil_cpp=2, nb_sim_pli2=20, nb_simulations=40,
        ),
        lambda: BotHybrideCPP(
            pli_seuil_cpp=3, nb_simulations=40,
        ),
        nb_donnes=200,
        seed_base=42,
    )


if __name__ == "__main__":
    main()
