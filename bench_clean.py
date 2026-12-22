"""Miroir Aller/Retour benchmark for two Belote Coinchee bot constructors."""

import math
import random
import statistics
import time

from moteur import COULEURS, RANGS, decompte
from partie import jouer_donne
from regles import REGLES_STANDARD


def _distribuer(rng):
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    rng.shuffle(deck)
    return [deck[index * 8:(index + 1) * 8] for index in range(4)]


def _reset_bot(bot):
    bot.historique = []
    bot.encheres = []
    bot.belote_declaree = None
    ia_v2 = getattr(bot, "ia_v2", None)
    if ia_v2 is not None:
        ia_v2.historique = []
        ia_v2.encheres = []
        ia_v2.belote_declaree = None


def _marge_equipe(resultat, equipe):
    if resultat is None:
        return 0
    scores = resultat["scores"]
    return scores[equipe] - scores[1 - equipe]


def bench_miroir(
    bot_A, bot_B, nb_donnes=200, seed_base=42, regles=None,
):
    """Run paired mirror deals; bot_A and bot_B must be zero-argument constructors."""
    if nb_donnes < 1:
        raise ValueError("nb_donnes doit etre positif")

    regles = dict(REGLES_STANDARD if regles is None else regles)
    started = time.perf_counter()
    bots_a = [bot_A(), bot_A()]
    bots_b = [bot_B(), bot_B()]
    differences = []

    for index in range(nb_donnes):
        mains = _distribuer(random.Random(seed_base + index))
        donneur = index % 4
        for bot in (*bots_a, *bots_b):
            _reset_bot(bot)

        random.seed(seed_base + 2 * index)
        resultat_aller = jouer_donne(
            donneur, [bots_a[0], bots_b[0], bots_a[1], bots_b[1]],
            regles, mains=mains,
        )
        marge_aller = _marge_equipe(resultat_aller, 0)

        for bot in (*bots_a, *bots_b):
            _reset_bot(bot)
        random.seed(seed_base + 2 * index + 1)
        resultat_retour = jouer_donne(
            donneur, [bots_b[0], bots_a[0], bots_b[1], bots_a[1]],
            regles, mains=mains,
        )
        marge_retour = _marge_equipe(resultat_retour, 1)
        differences.append((marge_aller + marge_retour) / 2.0)

        if (index + 1) % 25 == 0:
            print(f"Donnes miroir: {index + 1}/{nb_donnes}", flush=True)

    elapsed = time.perf_counter() - started
    mean = statistics.mean(differences)
    stddev = statistics.stdev(differences) if len(differences) > 1 else 0.0
    ci95 = 1.96 * stddev / math.sqrt(len(differences))
    wins_a = sum(value > 0 for value in differences)
    wins_b = sum(value < 0 for value in differences)
    draws = len(differences) - wins_a - wins_b

    report = {
        "nb_donnes": nb_donnes,
        "mean": mean,
        "stddev": stddev,
        "ci95": ci95,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,
        "elapsed_seconds": elapsed,
        "differences": differences,
    }
    print(
        f"\n{getattr(bots_a[0], 'nom', bot_A.__name__)} vs "
        f"{getattr(bots_b[0], 'nom', bot_B.__name__)} — {nb_donnes} donnes miroir\n"
        f"  Marque nette A : {mean:+.2f} ± {ci95:.2f} pts (IC95%, "
        f"écart-type {stddev:.2f})\n"
        f"  W/L/D          : {wins_a}/{wins_b}/{draws}\n"
        f"  Temps total    : {elapsed:.2f} s",
        flush=True,
    )
    return report


def verifier_dix_de_der():
    regles_ffb = dict(REGLES_STANDARD, mode_score="contrat_plus_points")
    contrat = {
        "joueur": 0, "coinche": 0, "capot": False, "valeur": 60,
    }
    points_cartes = [65, 97]
    plis = [4, 4]
    scores_der_attaque, _ = decompte(
        contrat, points_cartes, plis, None, regles_ffb, der_equipe=0
    )
    scores_der_defense, _ = decompte(
        contrat, points_cartes, plis, None, regles_ffb, der_equipe=1
    )
    if scores_der_attaque != [130, 90] or scores_der_defense != [120, 100]:
        raise AssertionError(
            "Arrondi FFB incorrect: "
            f"der attaque={scores_der_attaque}, der défense={scores_der_defense}"
        )
    print("Dix de Der FFB : arrondis distincts vérifiés.")


if __name__ == "__main__":
    from bot_mc_cpp import BotMCPPClean
    from bot_mc_ia_v6 import BotMCIAv6

    verifier_dix_de_der()
    bench_miroir(
        lambda: BotMCPPClean(pli_seuil_cpp=4),
        lambda: BotMCIAv6(),
        nb_donnes=150,
        seed_base=42,
    )
    bench_miroir(
        lambda: BotMCPPClean(pli_seuil_cpp=3),
        lambda: BotMCPPClean(pli_seuil_cpp=4),
        nb_donnes=150,
        seed_base=42,
    )
