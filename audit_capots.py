"""
audit_capots.py
Mesure le gisement réel des capots (annoncés vs réalisés) sur 10 000 donnes actives
et estime le rapport Gain / Coût de la convention 110 (As opposés) / 120 (As même couleur).
"""
import multiprocessing as mp
import os
import random
import time
from collections import Counter

import torch

from ia_modele_v2 import JoueurIA_V2
from moteur import COULEURS, RANGS
from partie import jouer_manche, phase_annonces
from regles import REGLES_STANDARD

MEME_COULEUR = {"♠": "♣", "♣": "♠", "♥": "♦", "♦": "♥"}
COULEURS_OPPOSEES = {
    "♠": ("♥", "♦"),
    "♣": ("♥", "♦"),
    "♥": ("♠", "♣"),
    "♦": ("♠", "♣"),
}

_BOTS = None


def _init_worker():
    global _BOTS
    torch.set_num_threads(1)
    _BOTS = [JoueurIA_V2() for _ in range(4)]


def _reset_bots():
    for b in _BOTS:
        b.historique = []
        b.encheres = []
        b.belote_declaree = None


def _distribuer(rng):
    paquet = [(r, c) for c in COULEURS for r in RANGS]
    rng.shuffle(paquet)
    return [paquet[i * 8:(i + 1) * 8] for i in range(4)]


def _worker_chunk(args):
    start_idx, count, seed_base = args
    stats = Counter()
    par_valeur = Counter()
    rng_seed = seed_base + start_idx * 17
    donnes_actives = 0
    tentatives = 0

    while donnes_actives < count:
        rng = random.Random(rng_seed + tentatives)
        tentatives += 1
        mains_init = _distribuer(rng)
        donneur = tentatives % 4

        _reset_bots()
        contrat = phase_annonces([m[:] for m in mains_init], donneur, _BOTS, REGLES_STANDARD, afficher=False)
        if contrat is None:
            continue

        donnes_actives += 1
        encheres = list(_BOTS[(donneur + 1) % 4].encheres)

        # Repérer la 1ère ouverture de la donne (coût potentiel de 110/120 naturels)
        for j_enc, dec in encheres:
            if isinstance(dec, tuple):
                if dec[0] == 110:
                    stats["ouverture_nat_110"] += 1
                elif dec[0] == 120:
                    stats["ouverture_nat_120"] += 1
                break

        # Jouer la manche réelle
        _reset_bots()
        for b in _BOTS:
            b.encheres = encheres
        pts_eq, plis_eq = jouer_manche(
            [m[:] for m in mains_init], contrat, (donneur + 1) % 4, _BOTS, REGLES_STANDARD
        )
        att = contrat["joueur"] % 2
        capot_fait = (plis_eq[att] == 8)

        if contrat["capot"]:
            stats["capots_annonces"] += 1
            if capot_fait:
                stats["capots_annonces_reussis"] += 1
        elif capot_fait:
            stats["capots_non_annonces"] += 1
            par_valeur[contrat["valeur"]] += 1

            # Test anti-biais : tient-il encore si la défense sait que c'est un Capot ?
            contrat_capot = dict(contrat, valeur=250, capot=True, coinche=0)
            _reset_bots()
            for b in _BOTS:
                b.encheres = encheres
            _, plis_test = jouer_manche(
                [m[:] for m in mains_init], contrat_capot, (donneur + 1) % 4, _BOTS, REGLES_STANDARD
            )
            tient_en_capot = (plis_test[att] == 8)
            if tient_en_capot:
                stats["capots_non_annonces_qui_tiennent"] += 1

            # Analyse du gisement 110 / 120 sur l'ouvreur (preneur)
            preneur = contrat["joueur"]
            partenaire = (preneur + 2) % 4
            atout = contrat["atout"]
            m_pr = mains_init[preneur]
            m_pa = mains_init[partenaire]

            atouts_pr = [c for c in m_pr if c[1] == atout]
            a_v9 = ("V", atout) in m_pr and ("9", atout) in m_pr
            if a_v9 and len(atouts_pr) >= 4:
                stats["capots_caches_main_forte_v9_4plus"] += 1
                as_meme = ("A", MEME_COULEUR[atout])
                as_opp = [("A", c) for c in COULEURS_OPPOSEES[atout]]

                manque_meme = as_meme not in m_pr and as_meme in m_pa
                manque_opp = any(a not in m_pr and a in m_pa for a in as_opp)
                if manque_opp and not manque_meme:
                    stats["gisement_110_oppose"] += 1
                    if tient_en_capot:
                        stats["gisement_110_qui_tient"] += 1
                elif manque_meme and not manque_opp:
                    stats["gisement_120_meme"] += 1
                    if tient_en_capot:
                        stats["gisement_120_qui_tient"] += 1
                elif manque_meme and manque_opp:
                    stats["gisement_les_deux"] += 1

    return stats, par_valeur, donnes_actives


def main(nb_donnes=10_000, seed_base=130_000):
    t0 = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    chunk = nb_donnes // n_workers
    tasks = [(i, chunk, seed_base) for i in range(n_workers)]

    total_stats = Counter()
    total_vals = Counter()
    total_donnes = 0
    with mp.Pool(n_workers, initializer=_init_worker) as pool:
        for st, vals, n in pool.imap_unordered(_worker_chunk, tasks):
            total_stats += st
            total_vals += vals
            total_donnes += n

    dt = time.perf_counter() - t0
    print(f"=== AUDIT CAPOTS SUR {total_donnes:,} DONNES ACTIVES ({dt:.1f} s) ===")
    ca = total_stats["capots_annonces"]
    car = total_stats["capots_annonces_reussis"]
    cna = total_stats["capots_non_annonces"]
    cnat = total_stats["capots_non_annonces_qui_tiennent"]

    print(f"\n1. Capots annoncés aujourd'hui : {ca} ({100*ca/total_donnes:.2f} %)")
    if ca:
        print(f"   dont réussis                : {car}/{ca} ({100*car/ca:.1f} %)")
    print(f"2. Capots réalisés NON annoncés: {cna} ({100*cna/total_donnes:.2f} %)")
    print(f"   qui tiennent si Capot annoncé: {cnat} ({100*cnat/total_donnes:.2f} %)")
    print(f"   Répartition par palier joué : {dict(sorted(total_vals.items()))}")

    print("\n3. Gisement potentiel de la convention 110 (As opposés) / 120 (As même couleur) :")
    print(f"   Capots cachés avec Preneur V-9 + >=4 atouts : {total_stats['capots_caches_main_forte_v9_4plus']} ({100*total_stats['capots_caches_main_forte_v9_4plus']/total_donnes:.2f} %)")
    print(f"   - Cible 110 (partenaire couvre As opposé)   : {total_stats['gisement_110_oppose']} (tiennent: {total_stats['gisement_110_qui_tient']})")
    print(f"   - Cible 120 (partenaire couvre As même coul): {total_stats['gisement_120_meme']} (tiennent: {total_stats['gisement_120_qui_tient']})")
    print(f"   - Manque dans les deux camps                : {total_stats['gisement_les_deux']}")

    print("\n4. Coût potentiel (ouvertures naturelles déplacées vers 100) :")
    o110 = total_stats["ouverture_nat_110"]
    o120 = total_stats["ouverture_nat_120"]
    print(f"   Ouvertures naturelles à 110 : {o110} ({100*o110/total_donnes:.2f} %)")
    print(f"   Ouvertures naturelles à 120 : {o120} ({100*o120/total_donnes:.2f} %)")
    print(f"   TOTAL ouvertures impactées  : {o110 + o120} ({100*(o110+o120)/total_donnes:.2f} %)")


if __name__ == "__main__":
    main()
