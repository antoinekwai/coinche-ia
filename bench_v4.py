"""Mirror benchmarks for V4 early-trick play and its hybrid C++ integration."""

import sys
import time
from contextlib import redirect_stdout
from functools import lru_cache

from bench_clean import bench_miroir
from bot_hybride_cpp import BotHybrideCPP
from bot_mc_ia_v6 import BotMCIAv6
from ia_modele_v2 import JoueurIA_V2
from ia_v4_plis1_2 import JoueurV4Plis12


@lru_cache(maxsize=None)
def _joueur_v4_singleton():
    return JoueurV4Plis12(
        fichier_v4="ia_v4_plis1_2.pt",
        fichier_v2="ia_carte_v2_champion.pt",
    )


class BotV4HybrideCPP(BotHybrideCPP):
    """Keep V6 bidding, use V4 for tricks one and two, then hybrid DDS."""

    nom = "Bot-V4-Hybride-CPP"

    def __init__(self):
        super().__init__(
            pli_seuil_cpp=3,
            nb_sim_pli2=20,
            nb_simulations=40,
            facteur_pool=5,
        )
        self.ia_v4 = _joueur_v4_singleton()

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(self.historique) < 8:
            self.ia_v4.historique = list(self.historique)
            self.ia_v4.encheres = list(self.encheres) if self.encheres else []
            self.ia_v4.belote_declaree = self.belote_declaree
            return self.ia_v4.jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )
        return super().jouer_carte(
            main, jouables, pli, contrat, joueur, regles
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


def _run_duel(title, bot_a, bot_b, nb_donnes, seed_base=42):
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
    _run_duel(
        "Duel 1 : JoueurV4Plis12 contre JoueurIA_V2 — "
        "1 000 donnes miroir",
        lambda: JoueurV4Plis12(
            fichier_v4="ia_v4_plis1_2.pt",
            fichier_v2="ia_carte_v2_champion.pt",
        ),
        lambda: JoueurIA_V2(fichier="ia_carte_v2_champion.pt"),
        nb_donnes=1000,
    )

    _run_duel(
        "Duel 2 : BotV4HybrideCPP contre BotHybrideCPP — "
        "200 donnes miroir",
        BotV4HybrideCPP,
        lambda: BotHybrideCPP(
            pli_seuil_cpp=3,
            nb_simulations=40,
            facteur_pool=5,
        ),
        nb_donnes=200,
    )


if __name__ == "__main__":
    main()
