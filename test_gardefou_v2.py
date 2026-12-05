"""Duplicate test for the two targeted BotChampionV7 Pli 1 guard relaxations."""

import concurrent.futures
import math
import multiprocessing as mp
import os
import random
import statistics
import time
from pathlib import Path

import torch

from bot_champion_v7 import (
    _PLI1_MODEL,
    _arbitrer_equivalentes,
    _classic_lead_candidates,
    _joueur_pli1_pro,
)
from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2
from moteur import (
    COULEURS,
    RANGS,
    cartes_jouables,
    decompte,
    equipe_belote,
    gagnant_pli,
    points,
)
from partie import phase_annonces
from regles import REGLES_STANDARD


_ROOT = Path(__file__).resolve().parent
_SEED_BASE = 80_000
_NB_DEALS = 10_000
_CHUNK_SIZE = 100
_WORKERS = min(8, os.cpu_count() or 4)
_WORKER_BOTS = None


class JoueurGardeFou(JoueurIA_V2):
    """Run V2 after the opening lead, with a selectable opening guard."""

    def __init__(self, version):
        super().__init__(fichier=str(_ROOT / FICHIER_V2_DEFAUT))
        if version not in ("v1", "v2"):
            raise ValueError(f"Garde-fou inconnu : {version}")
        self.version = version
        self.premiere_entame = None

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if self.historique or pli:
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        trump = contrat["atout"]
        declarer = int(contrat["joueur"])
        partner = (declarer + 2) % 4
        trumps = [card for card in main if card[1] == trump]
        classic_candidates = _classic_lead_candidates(
            main, jouables, contrat, joueur, self.encheres or []
        )
        outside_aces = [
            card for card in classic_candidates
            if card[0] == "A" and card[1] != trump
        ]
        small_trumps_only = (
            joueur == partner
            and ("V", trump) not in main
            and ("9", trump) not in main
            and any(card[1] == trump for card in classic_candidates)
        )
        defender_ace_long_trump = (
            joueur % 2 != declarer % 2
            and joueur != partner
            and bool(outside_aces)
            and len(trumps) >= 3
            and contrat.get("coinche", 0) == 0
        )
        lead_group = None
        if small_trumps_only and contrat["valeur"] == 80:
            lead_group = "A"
        elif defender_ace_long_trump:
            lead_group = "B"

        if len(jouables) == 1:
            choice = jouables[0]
            self.premiere_entame = {
                "choice": choice,
                "group": lead_group,
                "contract": dict(contrat),
            }
            return choice

        policy = _joueur_pli1_pro(_PLI1_MODEL)
        policy.historique = list(self.historique)
        policy.encheres = list(self.encheres) if self.encheres else []
        policy.belote_declaree = self.belote_declaree
        ai_choice = policy.jouer_carte(
            main, jouables, pli, contrat, joueur, regles
        )
        last_scores = policy.last_scores
        if last_scores is None:
            raise RuntimeError("Les scores Pli1Pro de l'entame sont absents.")
        score_by_card = {
            card: float(score)
            for card, score in zip(
                last_scores["cards"], last_scores["pli1_pro"]
            )
        }

        if self.version == "v2":
            if small_trumps_only and contrat["valeur"] < 90:
                classic_candidates = []
            if defender_ace_long_trump:
                classic_candidates = []

        if not classic_candidates:
            choice = ai_choice
        else:
            classic_best = max(
                classic_candidates, key=score_by_card.__getitem__
            )
            classic_choice = _arbitrer_equivalentes(
                classic_candidates,
                classic_best,
                main,
                pli,
                trump,
                self.historique,
                joueur,
                policy.arbitrage_defensif,
            )
            advantage_points = (
                score_by_card[ai_choice] - score_by_card[classic_choice]
            ) * 100.0
            choice = (
                ai_choice if advantage_points > 8.0 else classic_choice
            )

        self.premiere_entame = {
            "choice": choice,
            "group": lead_group,
            "contract": dict(contrat),
        }
        return choice


def _deal(rng):
    deck = [(rank, suit) for suit in COULEURS for rank in RANGS]
    rng.shuffle(deck)
    return [deck[index * 8:(index + 1) * 8] for index in range(4)]


def _reset_bot(bot):
    bot.historique = []
    bot.encheres = []
    bot.belote_declaree = None
    bot.premiere_entame = None


def _play_deal(dealer, bots, dealt_hands):
    hands = [list(hand) for hand in dealt_hands]
    contract = phase_annonces(
        hands, dealer, bots, dict(REGLES_STANDARD), afficher=False
    )
    if contract is None:
        return {"scores": [0, 0], "contract": None, "lead": None}

    auction = next(
        (list(bot.encheres) for bot in bots if bot.encheres),
        [],
    )
    for bot in bots:
        bot.encheres = list(auction)

    trump = contract["atout"]
    belote_team = equipe_belote(dealt_hands, trump)
    points_by_team = [0, 0]
    tricks_by_team = [0, 0]
    history = []
    leader = (dealer + 1) % 4
    opening_leader = leader
    final_trick_team = None

    for trick_number in range(1, 9):
        trick = []
        for offset in range(4):
            player = (leader + offset) % 4
            legal = cartes_jouables(
                hands[player], trick, trump, player, REGLES_STANDARD
            )
            bot = bots[player]
            bot.historique = list(history)
            chosen = bot.jouer_carte(
                hands[player], legal, trick, contract, player, REGLES_STANDARD
            )
            if chosen not in legal:
                raise AssertionError(
                    f"{bot.nom} a joué {chosen!r}, coup illégal parmi {legal!r}."
                )
            hands[player].remove(chosen)
            trick.append((player, chosen))
            history.append((player, chosen))

        winner = gagnant_pli(trick, trump)[0]
        team = winner % 2
        points_by_team[team] += sum(points(card, trump) for _, card in trick)
        tricks_by_team[team] += 1
        if trick_number == 8:
            points_by_team[team] += REGLES_STANDARD["dix_de_der"]
            final_trick_team = team
        leader = winner

    scores, _ = decompte(
        contract,
        points_by_team,
        tricks_by_team,
        belote_team,
        REGLES_STANDARD,
        der_equipe=final_trick_team,
    )
    return {
        "scores": scores,
        "contract": dict(contract),
        "lead": bots[opening_leader].premiere_entame,
    }


def _margin(result, team):
    return float(result["scores"][team] - result["scores"][1 - team])


def _worker_init():
    global _WORKER_BOTS
    torch.set_num_threads(1)
    _WORKER_BOTS = {
        "v1": [JoueurGardeFou("v1"), JoueurGardeFou("v1")],
        "v2": [JoueurGardeFou("v2"), JoueurGardeFou("v2")],
    }


def _play_mirror_chunk(bounds):
    if _WORKER_BOTS is None:
        raise RuntimeError("Worker non initialisé.")
    start, stop, seed_base = bounds
    bots_v1 = _WORKER_BOTS["v1"]
    bots_v2 = _WORKER_BOTS["v2"]
    rows = []

    for index in range(start, stop):
        hands = _deal(random.Random(seed_base + index))
        dealer = index % 4

        for bot in (*bots_v1, *bots_v2):
            _reset_bot(bot)
        random.seed(seed_base + 2 * index)
        outbound = _play_deal(
            dealer,
            [bots_v2[0], bots_v1[0], bots_v2[1], bots_v1[1]],
            hands,
        )

        for bot in (*bots_v1, *bots_v2):
            _reset_bot(bot)
        random.seed(seed_base + 2 * index)
        returned = _play_deal(
            dealer,
            [bots_v1[0], bots_v2[0], bots_v1[1], bots_v2[1]],
            hands,
        )

        if outbound["contract"] != returned["contract"]:
            raise RuntimeError(
                f"Les enchères ont divergé sur la donne {index}: "
                f"{outbound['contract']} != {returned['contract']}"
            )
        margin_outbound = _margin(outbound, 0)
        margin_return = _margin(returned, 1)
        lead_out = outbound["lead"]
        lead_back = returned["lead"]
        choices_differ = (
            lead_out is not None
            and lead_back is not None
            and lead_out["choice"] != lead_back["choice"]
        )
        lead_group = (
            None if lead_out is None else lead_out["group"]
        )
        rows.append({
            "deal_id": index,
            "active": outbound["contract"] is not None,
            "margin": (margin_outbound + margin_return) / 2.0,
            "choices_differ": choices_differ,
            "group": lead_group,
        })
    return rows


def _ci95(values):
    if len(values) < 2:
        return 0.0
    return 1.96 * statistics.stdev(values) / math.sqrt(len(values))


def _summary(label, rows):
    margins = [row["margin"] for row in rows]
    wins = sum(value > 0 for value in margins)
    losses = sum(value < 0 for value in margins)
    draws = len(margins) - wins - losses
    mean = statistics.mean(margins) if margins else 0.0
    ci = _ci95(margins)
    print(
        f"| {label} | {len(margins):,} | {mean:+.2f} ± {ci:.2f} pts | "
        f"{wins}/{losses}/{draws} |",
        flush=True,
    )
    return mean


def main():
    missing = [
        path for path in (_ROOT / "ia_pli1_pro.pt", _ROOT / FICHIER_V2_DEFAUT)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Modèles nécessaires absents: " + ", ".join(map(str, missing))
        )

    jobs = [
        (start, min(start + _CHUNK_SIZE, _NB_DEALS), _SEED_BASE)
        for start in range(0, _NB_DEALS, _CHUNK_SIZE)
    ]
    reports = []
    started = time.perf_counter()
    completed = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=_WORKERS,
        mp_context=mp.get_context("spawn"),
        initializer=_worker_init,
    ) as executor:
        futures = [executor.submit(_play_mirror_chunk, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            chunk = future.result()
            reports.extend(chunk)
            completed += len(chunk)
            print(
                f"Comparatif: {completed:,}/{_NB_DEALS:,} donnes "
                f"({time.perf_counter() - started:.1f} s)",
                flush=True,
            )

    reports.sort(key=lambda row: row["deal_id"])
    if len(reports) != _NB_DEALS:
        raise RuntimeError(
            f"Comparatif incomplet: {len(reports)}/{_NB_DEALS} donnes."
        )

    elapsed = time.perf_counter() - started
    different = [row for row in reports if row["choices_differ"]]
    subset_a = [row for row in different if row["group"] == "A"]
    subset_b = [row for row in different if row["group"] == "B"]
    combined = subset_a + subset_b
    print(
        f"\n=== Garde-Fou v2 vs v1 : {_NB_DEALS:,} donnes miroir, "
        f"{2 * _NB_DEALS:,} manches, seed_base={_SEED_BASE}, "
        f"{_WORKERS} workers; {elapsed:.1f} s ===",
        flush=True,
    )
    print(
        f"Donnes avec contrat actif : {sum(row['active'] for row in reports):,}.",
        flush=True,
    )
    print(
        f"Choix d'entame différents : {len(different):,}/{_NB_DEALS:,} donnes.",
        flush=True,
    )
    print("| Segment | n | Marque nette v2 − v1 ± IC95 % | W/L/D |")
    print("|---|---:|---:|---:|")
    global_mean = _summary("Global", reports)
    mean_a = _summary("A — Partenaire à 80, choix différent", subset_a)
    mean_b = _summary(
        "B — Défenseur As + ≥3 atouts non coinché, choix différent",
        subset_b,
    )
    mean_ab = _summary("A+B — Sous-ensembles combinés", combined)
    combined_mean = (
        mean_ab if combined else 0.0
    )
    accepted = global_mean > 0 and (mean_b > 0 or combined_mean > 0)
    print(
        "\nDécision selon la règle stricte : "
        + (
            "résultat positif — les deux assouplissements sont candidats à validation."
            if accepted
            else "condition non remplie — ne pas modifier bot_champion_v7.py."
        ),
        flush=True,
    )
    if accepted:
        print(
            "Le script n'édite pas automatiquement le bot : appliquer les deux "
            "conditions validées puis lancer le contrôle de légalité sur 5 donnes.",
            flush=True,
        )


if __name__ == "__main__":
    main()
