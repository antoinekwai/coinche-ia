"""
audit_mondes_poubelles.py
Quantifie la part de mondes incompatibles avec les enchères ("poubelles", d >= 2)
au Pli 3 sur 200 donnes actives (Global + Contrats >= 120), en comparant sur les
MÊMES pools de 200 mondes :
  - Ancienne sélection (sans remplacement, nb_differences binaire)
  - Nouvelle sélection (Importance Sampling + distance graduée)
"""
import random
import time

import torch

from contraintes_jeu import tirer_mondes_contraints
from detective_v3 import nb_differences, rejouer_encheres
from ia_belief_v2 import _get_detecteur_belief_v2, _signature_monde, _tirage_pondere_sans_remplacement
from ia_modele_v2 import JoueurIA_V2
from moteur import COULEURS, RANGS, cartes_jouables, gagnant_pli
from partie import phase_annonces
from regles import REGLES_STANDARD


def _distance_encheres(vraies, rejouees):
    dist = 0.0
    for (j1, a1), (j2, a2) in zip(vraies, rejouees):
        if j1 == j2 and a1 == a2:
            continue
        if j1 == j2 and isinstance(a1, tuple) and isinstance(a2, tuple) and a1[1] == a2[1]:
            v1 = 170 if a1[0] >= 250 else a1[0]
            v2 = 170 if a2[0] >= 250 else a2[0]
            dist += 0.2 + min(0.8, abs(v1 - v2) / 80.0)
        else:
            dist += 2.5
    dist += 1.0 * abs(len(vraies) - len(rejouees))
    return dist


def _select_ancien(candidates, nb_mondes=40, tol=0.15):
    c3 = [(c[0], c[1], c[2]) for c in candidates]
    exact = [c for c in c3 if c[2] == 0]
    if len(exact) >= nb_mondes:
        sel = _tirage_pondere_sans_remplacement(exact, nb_mondes, tol)
    else:
        sel = list(exact)
        rem = [c for c in c3 if c[2] != 0]
        sel.extend(_tirage_pondere_sans_remplacement(rem, nb_mondes - len(sel), tol))
    if len(sel) < nb_mondes:
        w = [tol ** c[2] for c in c3]
        sel.extend(random.choices(c3, weights=w if any(w) else None, k=nb_mondes - len(sel)))
    return sel


def _select_nouveau(candidates, nb_mondes=40, tol=0.15):
    min_d = min(c[3] for c in candidates)
    poids = [tol ** (c[3] - min_d) for c in candidates]
    if not any(poids):
        best = [c for c in candidates if c[3] == min_d]
        return random.choices(best, k=nb_mondes)
    return random.choices(candidates, weights=poids, k=nb_mondes)


def _eval_selection(sel, true_hands, observer, atout):
    n = len(sel)
    exact = sum(1 for c in sel if c[2] == 0) / n
    poubelle = sum(1 for c in sel if c[2] >= 2) / n
    uniques = len({c[0] for c in sel})

    # Précision sur V d'atout et As extérieurs cachés
    v_card = ("V", atout)
    v_owner = next((p for p in range(4) if p != observer and v_card in true_hands[p]), None)
    v_hit = (sum(1 for c in sel if v_card in c[1][v_owner]) / n) if v_owner is not None else None

    as_hits = []
    for coul in COULEURS:
        if coul == atout:
            continue
        a_card = ("A", coul)
        a_owner = next((p for p in range(4) if p != observer and a_card in true_hands[p]), None)
        if a_owner is not None:
            as_hits.append(sum(1 for c in sel if a_card in c[1][a_owner]) / n)
    return exact, poubelle, uniques, v_hit, as_hits


def main(nb_donnes=200, seed_base=250000):
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    bots = [JoueurIA_V2() for _ in range(4)]
    detector = _get_detecteur_belief_v2()

    res = {
        "Global": {"ancien": [], "nouveau": []},
        "Hauts (>=120)": {"ancien": [], "nouveau": []},
    }

    actives = 0
    essai = 0
    while actives < nb_donnes:
        rng = random.Random(seed_base + essai)
        essai += 1
        paquet = [(r, c) for c in COULEURS for r in RANGS]
        rng.shuffle(paquet)
        mains = [paquet[i * 8:(i + 1) * 8] for i in range(4)]
        donneur = essai % 4

        for b in bots:
            b.historique = []; b.encheres = []; b.belote_declaree = None
        contrat = phase_annonces([m[:] for m in mains], donneur, bots, REGLES_STANDARD, afficher=False)
        if contrat is None:
            continue
        actives += 1
        encheres = list(bots[(donneur + 1) % 4].encheres)
        atout = contrat["atout"]

        # Jouer les 2 premiers plis pour arriver au début du Pli 3
        m_cur = [m[:] for m in mains]
        hist = []
        meneur = (donneur + 1) % 4
        for _ in range(2):
            pli = []
            for off in range(4):
                j = (meneur + off) % 4
                bots[j].historique = hist
                bots[j].encheres = encheres
                jouables = cartes_jouables(m_cur[j], pli, atout, j, REGLES_STANDARD)
                c = bots[j].jouer_carte(m_cur[j], jouables, pli, contrat, j, REGLES_STANDARD)
                m_cur[j].remove(c)
                pli.append((j, c))
                hist.append((j, c))
            meneur = gagnant_pli(pli, atout)[0]

        obs = (contrat["joueur"] + 1) % 4
        probs, _ = detector.predire(m_cur[obs], [], hist, encheres, contrat, obs, REGLES_STANDARD)
        pool = tirer_mondes_contraints(m_cur[obs], obs, hist, atout, REGLES_STANDARD, probs, nb_mondes=200)

        uniques = {}
        for w in pool:
            sig = _signature_monde(w)
            if sig in uniques:
                continue
            start = [list(h) for h in w]
            for p, card in hist:
                start[p].append(card)
            rej = rejouer_encheres(start, donneur, REGLES_STANDARD)
            uniques[sig] = (sig, w, nb_differences(encheres, rej), _distance_encheres(encheres, rej))

        cands = list(uniques.values())
        sel_old = _select_ancien(cands, 40)
        sel_new = _select_nouveau(cands, 40)

        m_old = _eval_selection(sel_old, m_cur, obs, atout)
        m_new = _eval_selection(sel_new, m_cur, obs, atout)
        res["Global"]["ancien"].append(m_old)
        res["Global"]["nouveau"].append(m_new)
        if contrat["valeur"] >= 120:
            res["Hauts (>=120)"]["ancien"].append(m_old)
            res["Hauts (>=120)"]["nouveau"].append(m_new)

    print(f"=== AUDIT MONDES POUBELLES AU PLI 3 ({actives} donnes actives, {time.perf_counter()-t0:.1f} s) ===")
    for seg in ("Global", "Hauts (>=120)"):
        n_seg = len(res[seg]["ancien"])
        print(f"\n--- {seg} (n = {n_seg}) ---")
        print(f"{'Méthode':<18} | {'Exacts (d=0)':>12} | {'Poubelles (d>=2)':>16} | {'Uniques/40':>10} | {'V atout':>8} | {'As ext':>8}")
        for nom in ("ancien", "nouveau"):
            rows = res[seg][nom]
            ex = 100 * sum(r[0] for r in rows) / n_seg
            pb = 100 * sum(r[1] for r in rows) / n_seg
            uq = sum(r[2] for r in rows) / n_seg
            vs = [r[3] for r in rows if r[3] is not None]
            v_pct = 100 * sum(vs) / len(vs) if vs else 0.0
            ass = [x for r in rows for x in r[4]]
            a_pct = 100 * sum(ass) / len(ass) if ass else 0.0
            print(f"{nom:<18} | {ex:11.1f}% | {pb:15.1f}% | {uq:10.1f} | {v_pct:7.1f}% | {a_pct:7.1f}%")


if __name__ == "__main__":
    main()
