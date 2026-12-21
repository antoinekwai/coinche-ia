"""
entrainer_encheres_v10.py
Brique 1 de Champion V10 — Self-Play Tour 2 (League Training 70 % V9 / 30 % Système v2).
Produit ia_encheres_pro_v2.pt sans jamais écraser ia_encheres_pro.pt.
"""
import math
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ia_encheres_pro import (
    DIM_ENCHERES_PRO,
    FICHIER_ENCHERES_PRO_DEFAUT,
    JoueurDialogueCapotBase,
    JoueurEncheresPro,
    ModeleEncheresPro,
    candidats_encheres_chaudes,
    encoder_enchere_pro,
    est_situation_chaude,
)
from ia_modele_v2 import JoueurIA_V2
from moteur import COULEURS, RANGS, decompte, equipe_belote
from partie import _jouer_manche_avec_der, annonce_valide, phase_annonces, premier_declarant_couleur
from regles import REGLES_STANDARD, VARIANTE_POINTS_FAITS

CACHE_V10 = Path("dataset_encheres_v10_120k.npz")
MODEL_V10 = Path("ia_encheres_pro_v2.pt")
NB_DECISIONS_CIBLE = 120_000
RATIO_SELFPLAY_V9 = 0.70
SEED_GEN = 20261221

_W_BOTS_V9 = None
_W_BOTS_SYS = None
_W_CARDS = None


def _init_worker():
    global _W_BOTS_V9, _W_BOTS_SYS, _W_CARDS
    torch.set_num_threads(1)
    _W_BOTS_V9 = [
        JoueurEncheresPro(
            fichier_encheres_pro=FICHIER_ENCHERES_PRO_DEFAUT,
            marge_derogation_pts=5.0,
        )
        for _ in range(4)
    ]
    _W_BOTS_SYS = [JoueurDialogueCapotBase() for _ in range(4)]
    _W_CARDS = [JoueurIA_V2() for _ in range(4)]


def _distribuer(rng):
    paquet = [(r, c) for c in COULEURS for r in RANGS]
    rng.shuffle(paquet)
    return [paquet[i * 8:(i + 1) * 8] for i in range(4)]


def _appliquer_et_terminer_encheres(
    mains, donneur, joueurs, regles, contrat_init, encheres_init, passes_init, joueur_actif, action
):
    """Applique `action` pour `joueur_actif`, puis termine la phase d'enchères normalement."""
    contrat = dict(contrat_init) if contrat_init is not None else None
    encheres = list(encheres_init)
    passes = passes_init
    j = joueur_actif

    # 1. Appliquer l'action candidate
    if action == "surcoinche" and contrat is not None:
        contrat["coinche"] = 2
        return contrat, encheres
    if action == "passe_surcoinche" and contrat is not None:
        return contrat, encheres

    if action == "coinche" and contrat is not None and contrat["joueur"] % 2 != j % 2:
        contrat["coinche"] = 1
        encheres.append((j, "coinche"))
        for i in range(1, 4):
            p = (j + i) % 4
            if p % 2 == contrat["joueur"] % 2:
                joueurs[p].encheres = encheres
                if joueurs[p].surcoincher(mains[p], p, contrat, regles):
                    contrat["coinche"] = 2
                    break
        return contrat, encheres
    elif isinstance(action, tuple) and annonce_valide(action, contrat, regles):
        val, coul = action
        capot = regles["capot_autorise"] and val == regles["valeur_capot"]
        declarant = premier_declarant_couleur(encheres, j, coul)
        contrat = {
            "valeur": val, "atout": coul, "joueur": declarant,
            "dernier_encherisseur": j, "coinche": 0, "capot": capot,
        }
        passes = 0
        encheres.append((j, action))
    else:
        passes += 1
        encheres.append((j, "passe"))

    if contrat is None and passes >= 4:
        return None, encheres
    if contrat is not None and passes >= 3:
        return contrat, encheres

    # 2. Continuer jusqu'à la fin des enchères
    j = (j + 1) % 4
    while True:
        joueurs[j].encheres = encheres
        dec = joueurs[j].annoncer(mains[j], j, contrat, regles)
        if dec == "coinche" and contrat is not None and contrat["joueur"] % 2 != j % 2:
            contrat["coinche"] = 1
            encheres.append((j, "coinche"))
            for i in range(1, 4):
                p = (j + i) % 4
                if p % 2 == contrat["joueur"] % 2:
                    joueurs[p].encheres = encheres
                    if joueurs[p].surcoincher(mains[p], p, contrat, regles):
                        contrat["coinche"] = 2
                        break
            return contrat, encheres
        elif isinstance(dec, tuple) and annonce_valide(dec, contrat, regles):
            val, coul = dec
            capot = regles["capot_autorise"] and val == regles["valeur_capot"]
            declarant = premier_declarant_couleur(encheres, j, coul)
            contrat = {
                "valeur": val, "atout": coul, "joueur": declarant,
                "dernier_encherisseur": j, "coinche": 0, "capot": capot,
            }
            passes = 0
            encheres.append((j, dec))
        else:
            passes += 1
            encheres.append((j, "passe"))

        if contrat is None and passes >= 4:
            return None, encheres
        if contrat is not None and passes >= 3:
            return contrat, encheres
        j = (j + 1) % 4


def _collecter_situations_donne(mains, donneur, joueurs, regles):
    """Déroule une enchère de référence et collecte les situations chaudes rencontrées."""
    contrat = None
    j = (donneur + 1) % 4
    passes = 0
    encheres = []
    etats = []

    while True:
        joueurs[j].encheres = encheres
        # Base Système v2 (via super de JoueurDialogueCapotBase)
        _W_BOTS_SYS[j].encheres = encheres
        dec_base = _W_BOTS_SYS[j].annoncer(mains[j], j, contrat, regles)

        if est_situation_chaude(mains[j], j, contrat, encheres, dec_base):
            cands = list(candidats_encheres_chaudes(
                mains[j], j, contrat, encheres, dec_base, regles
            ))
            if len(cands) >= 2:
                etats.append({
                    "player": j,
                    "contract": dict(contrat) if contrat is not None else None,
                    "auctions": list(encheres),
                    "passes": passes,
                    "decision_base": dec_base,
                    "candidates": cands,
                    "is_surcoinche": False,
                })

        dec = joueurs[j].annoncer(mains[j], j, contrat, regles)
        if dec == "coinche" and contrat is not None and contrat["joueur"] % 2 != j % 2:
            contrat["coinche"] = 1
            encheres.append((j, "coinche"))
            for i in range(1, 4):
                p = (j + i) % 4
                if p % 2 == contrat["joueur"] % 2:
                    etats.append({
                        "player": p,
                        "contract": dict(contrat),
                        "auctions": list(encheres),
                        "passes": passes,
                        "decision_base": "passe",
                        "candidates": ["passe", "surcoinche"],
                        "is_surcoinche": True,
                    })
                    joueurs[p].encheres = encheres
                    if joueurs[p].surcoincher(mains[p], p, contrat, regles):
                        contrat["coinche"] = 2
                        break
            return etats
        elif isinstance(dec, tuple) and annonce_valide(dec, contrat, regles):
            val, coul = dec
            capot = regles["capot_autorise"] and val == regles["valeur_capot"]
            declarant = premier_declarant_couleur(encheres, j, coul)
            contrat = {
                "valeur": val, "atout": coul, "joueur": declarant,
                "dernier_encherisseur": j, "coinche": 0, "capot": capot,
            }
            passes = 0
            encheres.append((j, dec))
        else:
            passes += 1
            encheres.append((j, "passe"))

        if contrat is None and passes >= 4:
            return etats
        if contrat is not None and passes >= 3:
            return etats
        j = (j + 1) % 4


def _worker_generer(args):
    worker_id, nb_cible, seed_base = args
    rng = random.Random(seed_base + worker_id * 1_000_003)

    feats_list = []
    t_std_list = []
    t_ffb_list = []
    dec_ids_list = []
    deal_ids_list = []

    nb_dec = 0
    deal_counter = worker_id * 500_000

    while nb_dec < nb_cible:
        deal_counter += 1
        mains = _distribuer(rng)
        donneur = deal_counter % 4

        # League Training : 70 % tables V9, 30 % tables Système v2
        use_v9 = (rng.random() < RATIO_SELFPLAY_V9)
        joueurs = _W_BOTS_V9 if use_v9 else _W_BOTS_SYS
        regles_enc = REGLES_STANDARD if (deal_counter % 2 == 0) else VARIANTE_POINTS_FAITS

        etats = _collecter_situations_donne(mains, donneur, joueurs, regles_enc)
        if not etats:
            continue

        etat = rng.choice(etats)
        p = etat["player"]
        eq = p % 2
        cands = etat["candidates"]

        rows = encoder_enchere_pro(
            mains[p], p, etat["contract"], etat["auctions"],
            cands, regles_enc, decision_base=etat["decision_base"],
        )

        # Évaluation contrefactuelle de chaque action candidate
        dec_id = deal_counter
        for idx_c, act in enumerate(cands):
            act_exec = "passe_surcoinche" if (etat["is_surcoinche"] and act == "passe") else act
            c_fin, enc_fin = _appliquer_et_terminer_encheres(
                mains, donneur, joueurs, regles_enc,
                etat["contract"], etat["auctions"], etat["passes"], p, act_exec,
            )
            if c_fin is None:
                val_std = 0.0
                val_ffb = 0.0
            else:
                bel = equipe_belote(mains, c_fin["atout"])
                for b in _W_CARDS:
                    b.historique = []
                    b.encheres = enc_fin
                    b.belote_declaree = None
                pts, plis, der = _jouer_manche_avec_der(
                    [m[:] for m in mains], c_fin, (donneur + 1) % 4,
                    _W_CARDS, REGLES_STANDARD, afficher=False,
                )
                s_std, _ = decompte(c_fin, pts, plis, bel, REGLES_STANDARD, der_equipe=der)
                s_ffb, _ = decompte(c_fin, pts, plis, bel, VARIANTE_POINTS_FAITS, der_equipe=der)
                val_std = (s_std[eq] - s_std[1 - eq]) / 100.0
                val_ffb = (s_ffb[eq] - s_ffb[1 - eq]) / 100.0

            feats_list.append(rows[idx_c].astype(np.float16))
            t_std_list.append(val_std)
            t_ffb_list.append(val_ffb)
            dec_ids_list.append(dec_id)
            deal_ids_list.append(deal_counter)

        nb_dec += 1

    return (
        np.stack(feats_list, axis=0),
        np.asarray(t_std_list, dtype=np.float32),
        np.asarray(t_ffb_list, dtype=np.float32),
        np.asarray(dec_ids_list, dtype=np.int64),
        np.asarray(deal_ids_list, dtype=np.int64),
    )


def generer_ou_charger_cache(nb_decisions=NB_DECISIONS_CIBLE):
    if CACHE_V10.is_file():
        t0 = time.perf_counter()
        with np.load(CACHE_V10, allow_pickle=False) as z:
            data = {k: z[k] for k in ("features", "targets_std", "targets_ffb", "decision_ids", "deal_ids")}
        print(f"Cache rechargé ({CACHE_V10}) en {time.perf_counter()-t0:.2f}s : {data['features'].shape}", flush=True)
        return data

    n_workers = min(8, os.cpu_count() or 4)

    # Crash-test 200 décisions
    t_ct = time.perf_counter()
    with mp.Pool(n_workers, initializer=_init_worker) as pool:
        ct_res = pool.map(_worker_generer, [(i, 25, SEED_GEN - 999) for i in range(n_workers)])
    dt_ct = time.perf_counter() - t_ct
    n_ct = sum(len(np.unique(r[3])) for r in ct_res)
    debit = n_ct / dt_ct
    print(f"Crash-test : {n_ct} décisions en {dt_ct:.1f}s ({debit:.1f} déc/s) -> estimation ~{nb_decisions/debit/60:.1f} min", flush=True)

    # Génération complète par lots de 8 000 décisions pour afficher la progression
    t0 = time.perf_counter()
    lot_par_worker = 1_000
    nb_lots = math.ceil(nb_decisions / (lot_par_worker * n_workers))
    all_f, all_ts, all_tf, all_di, all_de = [], [], [], [], []
    fait = 0

    with mp.Pool(n_workers, initializer=_init_worker) as pool:
        for lot in range(nb_lots):
            tasks = [(lot * n_workers + w, lot_par_worker, SEED_GEN) for w in range(n_workers)]
            for f, ts, tf, di, de in pool.map(_worker_generer, tasks):
                all_f.append(f); all_ts.append(ts); all_tf.append(tf)
                all_di.append(di); all_de.append(de)
                fait += len(np.unique(di))
            dt = time.perf_counter() - t0
            print(f"  Génération V10 : {fait:,}/{nb_decisions:,} décisions ({dt:.0f}s, {fait/dt:.1f} déc/s)", flush=True)

    data = {
        "features": np.concatenate(all_f, axis=0),
        "targets_std": np.concatenate(all_ts, axis=0),
        "targets_ffb": np.concatenate(all_tf, axis=0),
        "decision_ids": np.concatenate(all_di, axis=0),
        "deal_ids": np.concatenate(all_de, axis=0),
    }
    np.savez_compressed(CACHE_V10, **data)
    print(f"Dataset sauvegardé dans {CACHE_V10} ({CACHE_V10.stat().st_size/1e6:.1f} Mo).", flush=True)
    return data


def _construire_groupes(decision_ids):
    order = np.argsort(decision_ids, kind="stable")
    sorted_ids = decision_ids[order]
    _, starts, counts = np.unique(sorted_ids, return_index=True, return_counts=True)
    return [order[s:s + c] for s, c in zip(starts, counts)]


def _batch_padde(data, groups, device):
    bs = len(groups)
    max_k = max(len(g) for g in groups)
    x = np.zeros((bs, max_k, DIM_ENCHERES_PRO), dtype=np.float32)
    y_std = np.zeros((bs, max_k), dtype=np.float32)
    y_ffb = np.zeros((bs, max_k), dtype=np.float32)
    mask = np.zeros((bs, max_k), dtype=np.float32)
    for i, g in enumerate(groups):
        k = len(g)
        x[i, :k] = data["features"][g].astype(np.float32)
        y_std[i, :k] = data["targets_std"][g]
        y_ffb[i, :k] = data["targets_ffb"][g]
        mask[i, :k] = 1.0
    return (
        torch.from_numpy(x).to(device),
        torch.from_numpy(y_std).to(device),
        torch.from_numpy(y_ffb).to(device),
        torch.from_numpy(mask).to(device),
    )


def _loss_avantage_centre(pred, target, mask):
    cnt = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    p_mean = (pred * mask).sum(dim=1, keepdim=True) / cnt
    t_mean = (target * mask).sum(dim=1, keepdim=True) / cnt
    diff = ((pred - p_mean) - (target - t_mean)) * mask
    return (diff * diff).sum() / mask.sum().clamp(min=1.0)


@torch.no_grad()
def _regrets_val(model, data, val_groups, device, batch_size=512):
    model.eval()
    reg_std, reg_ffb = [], []
    for i in range(0, len(val_groups), batch_size):
        batch = val_groups[i:i + batch_size]
        x, ys, yf, m = _batch_padde(data, batch, device)
        bs, mk, dim = x.shape
        ps, pf = model(x.view(bs * mk, dim))
        ps = ps.view(bs, mk).masked_fill(m == 0, -1e9)
        pf = pf.view(bs, mk).masked_fill(m == 0, -1e9)
        ys_m = ys.masked_fill(m == 0, -1e9)
        yf_m = yf.masked_fill(m == 0, -1e9)
        idx_s = ps.argmax(dim=1)
        idx_f = pf.argmax(dim=1)
        rows = torch.arange(bs, device=device)
        reg_std.extend(((ys_m.max(dim=1).values - ys[rows, idx_s]) * 100.0).cpu().tolist())
        reg_ffb.extend(((yf_m.max(dim=1).values - yf[rows, idx_f]) * 100.0).cpu().tolist())
    return float(np.mean(reg_std)), float(np.mean(reg_ffb))


def entrainer_modele(data, epochs=12, batch_size=512):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n=== ENTRAÎNEMENT IA ENCHÈRES PRO V2 (WARM-START V9) SUR {device} ===", flush=True)

    deals = np.unique(data["deal_ids"])
    rng = np.random.default_rng(SEED_GEN)
    val_deals = set(rng.choice(deals, size=int(len(deals) * 0.06), replace=False).tolist())
    is_val = np.isin(data["deal_ids"], list(val_deals))

    train_groups = _construire_groupes(data["decision_ids"][~is_val])
    # Remapper les indices train/val vers les indices globaux
    idx_train = np.flatnonzero(~is_val)
    idx_val = np.flatnonzero(is_val)
    train_groups = [idx_train[g] for g in train_groups]
    val_groups = [idx_val[g] for g in _construire_groupes(data["decision_ids"][is_val])]
    print(f"Split strict : {len(train_groups):,} décisions train / {len(val_groups):,} validation", flush=True)

    model = ModeleEncheresPro().to(device)
    ckpt_v9 = torch.load(FICHIER_ENCHERES_PRO_DEFAUT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt_v9["model_state_dict"])

    r_s0, r_f0 = _regrets_val(model, data, val_groups, device)
    print(f"Epoch  0 (V9 initial) | Regret Std: {r_s0:6.2f} pts | Regret FFB: {r_f0:6.2f} pts | Moy: {(r_s0+r_f0)/2:6.2f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_moy = (r_s0 + r_f0) / 2.0
    torch.save({"model_state_dict": model.state_dict(), "input_dim": DIM_ENCHERES_PRO}, MODEL_V10)

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(train_groups)
        losses = []
        for i in range(0, len(train_groups), batch_size):
            batch = train_groups[i:i + batch_size]
            x, ys, yf, m = _batch_padde(data, batch, device)
            bs, mk, dim = x.shape
            opt.zero_grad()
            ps, pf = model(x.view(bs * mk, dim))
            loss = _loss_avantage_centre(ps.view(bs, mk), ys, m) + 0.5 * _loss_avantage_centre(pf.view(bs, mk), yf, m)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        rs, rf = _regrets_val(model, data, val_groups, device)
        moy = (rs + rf) / 2.0
        mark = ""
        if moy < best_moy:
            best_moy = moy
            torch.save({"model_state_dict": model.state_dict(), "input_dim": DIM_ENCHERES_PRO}, MODEL_V10)
            mark = "  <-- BEST"
        print(f"Epoch {ep:2d} | Loss: {np.mean(losses):.4f} | Regret Std: {rs:6.2f} | Regret FFB: {rf:6.2f} | Moy: {moy:6.2f}{mark}", flush=True)


def _worker_duel(args):
    adv_type, start, count, seed_base, regles = args
    torch.set_num_threads(1)
    bots_a = [JoueurEncheresPro(fichier_encheres_pro=str(MODEL_V10), marge_derogation_pts=5.0) for _ in range(2)]
    if adv_type == "v9":
        bots_b = [JoueurEncheresPro(fichier_encheres_pro=FICHIER_ENCHERES_PRO_DEFAUT, marge_derogation_pts=5.0) for _ in range(2)]
    else:
        bots_b = [JoueurIA_V2(), JoueurIA_V2()]

    def _jouer(mains, donneur, js):
        for b in js:
            b.historique = []; b.encheres = []; b.belote_declaree = None
        c = phase_annonces([m[:] for m in mains], donneur, js, regles, afficher=False)
        if c is None:
            return [0, 0]
        enc = list(js[(donneur + 1) % 4].encheres)
        bel = equipe_belote(mains, c["atout"])
        for b in js:
            b.historique = []; b.encheres = enc; b.belote_declaree = None
        pts, plis, der = _jouer_manche_avec_der(
            [m[:] for m in mains], c, (donneur + 1) % 4, js, regles, afficher=False
        )
        scores, _ = decompte(c, pts, plis, bel, regles, der_equipe=der)
        return scores

    diffs = []
    for i in range(start, start + count):
        mains = _distribuer(random.Random(seed_base + i))
        donneur = i % 4
        s1 = _jouer(mains, donneur, [bots_a[0], bots_b[0], bots_a[1], bots_b[1]])
        s2 = _jouer(mains, donneur, [bots_b[0], bots_a[0], bots_b[1], bots_a[1]])
        diffs.append(((s1[0] - s1[1]) + (s2[1] - s2[0])) / 2.0)
    return diffs


def lancer_duel(titre, adv_type, regles, nb_donnes=2000, seed_base=310000):
    t0 = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    chunk = nb_donnes // n_workers
    tasks = [(adv_type, i * chunk, chunk, seed_base, regles) for i in range(n_workers)]
    diffs = []
    with mp.Pool(n_workers) as pool:
        for d in pool.map(_worker_duel, tasks):
            diffs.extend(d)
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    se = math.sqrt(var / n)
    ci95 = 1.96 * se
    pval = math.erfc(abs(mean) / se / math.sqrt(2.0)) if se > 0 else 1.0
    w = sum(1 for x in diffs if x > 0)
    l = sum(1 for x in diffs if x < 0)
    print(f"{titre:<36} | {mean:+6.2f} ± {ci95:4.2f} pts | W/L/D {w:3d}/{l:3d}/{n-w-l:4d} | p={pval:.2e} | {time.perf_counter()-t0:.1f}s", flush=True)


def test_donne_est_coinche():
    """Vérifie si V10 corrige la coinche trop confiante d'Est avec 10♦ D♦ sur 130 ♦."""
    main_est = [("R","♥"),("9","♥"),("8","♥"),("7","♥"),("10","♣"),("D","♣"),("10","♦"),("D","♦")]
    encheres = [
        (0,(80,"♦")),(1,(90,"♠")),(2,(100,"♦")),(3,"passe"),
        (0,(110,"♦")),(1,(120,"♠")),(2,(130,"♦")),
    ]
    c = {"valeur":130,"atout":"♦","joueur":0,"dernier_encherisseur":2,"coinche":0,"capot":False}
    b9 = JoueurEncheresPro(fichier_encheres_pro=FICHIER_ENCHERES_PRO_DEFAUT, marge_derogation_pts=5.0)
    b10 = JoueurEncheresPro(fichier_encheres_pro=str(MODEL_V10), marge_derogation_pts=5.0)
    b9.encheres = list(encheres); b10.encheres = list(encheres)
    print("\n=== TEST QUALITATIF (Est avec 10♦ D♦ sur 130 ♦) ===")
    print("  Décision V9  :", b9.annoncer(main_est, 3, c, REGLES_STANDARD))
    print("  Décision V10 :", b10.annoncer(main_est, 3, c, REGLES_STANDARD))


if __name__ == "__main__":
    data = generer_ou_charger_cache(NB_DECISIONS_CIBLE)
    entrainer_modele(data, epochs=12, batch_size=512)
    test_donne_est_coinche()
    print("\n=== DOUBLE JUGE DE PAIX (2 000 DONNES MIROIR = 4 000 MANCHES CHACUN) ===", flush=True)
    lancer_duel("V10 vs V9 (STANDARD)", "v9", REGLES_STANDARD)
    lancer_duel("V10 vs V9 (FFB)", "v9", VARIANTE_POINTS_FAITS)
    lancer_duel("V10 vs Système v2 (STANDARD)", "sys", REGLES_STANDARD)
    lancer_duel("V10 vs Système v2 (FFB)", "sys", VARIANTE_POINTS_FAITS)
