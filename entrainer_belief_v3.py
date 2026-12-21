"""
entrainer_belief_v3.py
Brique 2 de Champion V10 — Entraînement de Belief v3 (ia_belief_v3.pt)
par warm-start depuis ia_belief_v2.pt sur 100 000 parties League (70 % V10 / 30 % Système v2)
jouées avec Pli1Pro (Pli 1) + Pli2Pro (Pli 2) + V2 (Plis 3-8).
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

from contraintes_jeu import deduire_contraintes
from ia_belief_v2 import (
    DIM_BELIEF_V2,
    FICHIER_BELIEF_V2_DEFAUT,
    DetecteurBeliefV2,
    ModeleBeliefV2,
    encoder_belief_v2,
)
from ia_encheres_pro import JoueurDialogueCapotBase, JoueurEncheresPro
from ia_modele_v2 import JoueurIA_V2
from ia_pli1_pro import JoueurPli1Pro, carte_canon_idx
from ia_pli2_pro import JoueurPli2Pro
from moteur import COULEURS, RANGS, cartes_jouables, gagnant_pli
from partie import phase_annonces
from regles import REGLES_STANDARD, VARIANTE_POINTS_FAITS
from solveur_cpp import carte_vers_index

CACHE_V3 = Path("dataset_belief_v3_100k.npz")
MODEL_V3 = Path("ia_belief_v3.pt")
MODEL_ENC_V10 = "ia_encheres_pro_v2.pt"
NB_DONNES_CIBLE = 100_000
RATIO_V10 = 0.70
SEED_GEN = 20261222

_W_ENC_V10 = None
_W_ENC_SYS = None
_W_PLI1 = None
_W_PLI2 = None
_W_V2 = None


def _init_worker():
    global _W_ENC_V10, _W_ENC_SYS, _W_PLI1, _W_PLI2, _W_V2
    torch.set_num_threads(1)
    _W_ENC_V10 = [
        JoueurEncheresPro(fichier_encheres_pro=MODEL_ENC_V10, marge_derogation_pts=5.0)
        for _ in range(4)
    ]
    _W_ENC_SYS = [JoueurDialogueCapotBase() for _ in range(4)]
    _W_PLI1 = JoueurPli1Pro()
    _W_PLI2 = JoueurPli2Pro()
    _W_V2 = JoueurIA_V2()


def _distribuer(rng):
    paquet = [(r, c) for c in COULEURS for r in RANGS]
    rng.shuffle(paquet)
    return [paquet[i * 8:(i + 1) * 8] for i in range(4)]


def _choisir_carte_rapide(main, jouables, pli, hist, encheres, contrat, joueur, regles):
    if len(jouables) == 1:
        return jouables[0]
    n_hist = len(hist)
    if n_hist < 4:
        bot = _W_PLI1
    elif n_hist < 8:
        bot = _W_PLI2
    else:
        bot = _W_V2
    bot.historique = hist
    bot.encheres = encheres
    bot.belote_declaree = None
    return bot.jouer_carte(main, jouables, pli, contrat, joueur, regles)


def _encoder_exemple(mains_cur, true_owner, pli, hist, encheres, contrat, joueur, regles):
    atout = contrat["atout"]
    atout_idx = COULEURS.index(atout)
    main = mains_cur[joueur]
    hist_complet = list(hist)
    interdit, _ = deduire_contraintes(main, joueur, hist_complet, atout, regles)
    x = encoder_belief_v2(
        main, pli, hist_complet, encheres, contrat, joueur, regles, interdit=interdit
    )

    mask_valide_canon = np.zeros((32, 3), dtype=bool)
    y_canon = np.full(32, -1, dtype=np.int8)
    vues = set(main) | {c for _, c in hist_complet}

    for s_idx, coul in enumerate(COULEURS):
        for r_idx, rang in enumerate(RANGS):
            card = (rang, coul)
            raw_idx = s_idx * 8 + r_idx
            can_idx = carte_canon_idx(rang, coul, atout_idx)
            for rel in range(3):
                mask_valide_canon[can_idx, rel] = not interdit[rel, raw_idx]
            if card not in vues:
                owner = true_owner[raw_idx]
                rel_owner = ((owner - joueur) % 4) - 1
                y_canon[can_idx] = rel_owner

    return x.astype(np.float16), mask_valide_canon, y_canon


def _worker_generer(args):
    worker_id, nb_cible, seed_base = args
    rng = random.Random(seed_base + worker_id * 1_000_033)

    xs, masks, ys, deal_ids = [], [], [], []
    actives = 0
    deal_id = worker_id * 500_000

    while actives < nb_cible:
        deal_id += 1
        mains_init = _distribuer(rng)
        donneur = deal_id % 4
        regles = REGLES_STANDARD if (deal_id % 2 == 0) else VARIANTE_POINTS_FAITS
        bots_enc = _W_ENC_V10 if (rng.random() < RATIO_V10) else _W_ENC_SYS
        for b in bots_enc:
            b.encheres = []

        contrat = phase_annonces([m[:] for m in mains_init], donneur, bots_enc, regles, afficher=False)
        if contrat is None:
            continue
        actives += 1
        encheres = list(bots_enc[(donneur + 1) % 4].encheres)
        atout = contrat["atout"]

        true_owner = {}
        for p in range(4):
            for c in mains_init[p]:
                true_owner[carte_vers_index(*c)] = p

        # 4 instants échantillonnés : Pli 1, Pli 2, Pli 3/4, Pli 5/6
        steps_cibles = {
            rng.randint(0, 3),
            rng.randint(4, 7),
            rng.randint(8, 15),
            rng.randint(16, 23),
        }

        mains_cur = [m[:] for m in mains_init]
        hist = []
        meneur = (donneur + 1) % 4
        step = 0

        for _ in range(7):
            pli = []
            for off in range(4):
                j = (meneur + off) % 4
                if step in steps_cibles:
                    x, m_val, y_c = _encoder_exemple(
                        mains_cur, true_owner, pli, hist, encheres, contrat, j, regles
                    )
                    xs.append(x)
                    masks.append(m_val)
                    ys.append(y_c)
                    deal_ids.append(deal_id)
                jouables = cartes_jouables(mains_cur[j], pli, atout, j, regles)
                carte = _choisir_carte_rapide(
                    mains_cur[j], jouables, pli, hist, encheres, contrat, j, regles
                )
                mains_cur[j].remove(carte)
                pli.append((j, carte))
                hist.append((j, carte))
                step += 1
            meneur = gagnant_pli(pli, atout)[0]

    return (
        np.stack(xs, axis=0),
        np.stack(masks, axis=0),
        np.stack(ys, axis=0),
        np.asarray(deal_ids, dtype=np.int32),
    )


def generer_ou_charger_cache(nb_donnes=NB_DONNES_CIBLE):
    if CACHE_V3.is_file():
        t0 = time.perf_counter()
        with np.load(CACHE_V3, allow_pickle=False) as z:
            data = {k: z[k] for k in ("x", "mask_valide_canon", "y_canon", "deal_ids")}
        print(f"Cache rechargé ({CACHE_V3}) en {time.perf_counter()-t0:.2f}s : {data['x'].shape}", flush=True)
        return data

    n_workers = min(8, os.cpu_count() or 4)

    # Crash-test 200 donnes
    t_ct = time.perf_counter()
    with mp.Pool(n_workers, initializer=_init_worker) as pool:
        ct = pool.map(_worker_generer, [(i, 25, SEED_GEN - 999) for i in range(n_workers)])
    dt_ct = time.perf_counter() - t_ct
    n_ct = sum(len(np.unique(r[3])) for r in ct)
    debit = n_ct / dt_ct
    print(f"Crash-test : {n_ct} donnes en {dt_ct:.1f}s ({debit:.1f} donnes/s) -> estimation ~{nb_donnes/debit/60:.1f} min", flush=True)

    t0 = time.perf_counter()
    lot_par_worker = 1_250
    nb_lots = math.ceil(nb_donnes / (lot_par_worker * n_workers))
    all_x, all_m, all_y, all_d = [], [], [], []
    fait = 0

    with mp.Pool(n_workers, initializer=_init_worker) as pool:
        for lot in range(nb_lots):
            tasks = [(lot * n_workers + w, lot_par_worker, SEED_GEN) for w in range(n_workers)]
            for x, m, y, d in pool.map(_worker_generer, tasks):
                all_x.append(x); all_m.append(m); all_y.append(y); all_d.append(d)
                fait += len(np.unique(d))
            dt = time.perf_counter() - t0
            print(f"  Génération Belief v3 : {fait:,}/{nb_donnes:,} donnes ({dt:.0f}s, {fait/dt:.1f} donnes/s)", flush=True)

    data = {
        "x": np.concatenate(all_x, axis=0),
        "mask_valide_canon": np.concatenate(all_m, axis=0),
        "y_canon": np.concatenate(all_y, axis=0),
        "deal_ids": np.concatenate(all_d, axis=0),
    }
    np.savez_compressed(CACHE_V3, **data)
    print(f"Dataset sauvegardé dans {CACHE_V3} ({CACHE_V3.stat().st_size/1e6:.1f} Mo).", flush=True)
    return data


@torch.no_grad()
def _evaluer_modele(model, data, indices, device, batch_size=1024):
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_correct = 0
    total_non_forces = 0
    unif_loss = 0.0
    unif_acc_sum = 0.0

    for i in range(0, len(indices), batch_size):
        idx = indices[i:i + batch_size]
        x = torch.from_numpy(data["x"][idx].astype(np.float32)).to(device)
        m = torch.from_numpy(data["mask_valide_canon"][idx]).to(device)
        y = torch.from_numpy(data["y_canon"][idx].astype(np.int64)).to(device)

        logits = model(x).masked_fill(~m, -1e9)
        non_forces = (y >= 0) & (m.sum(dim=-1) > 1)
        if not non_forces.any():
            continue

        l_nf = logits[non_forces]
        y_nf = y[non_forces]
        m_nf = m[non_forces]

        total_loss += crit(l_nf, y_nf).item()
        total_correct += (l_nf.argmax(dim=-1) == y_nf).sum().item()
        total_non_forces += y_nf.numel()

        k_valid = m_nf.sum(dim=-1).float()
        unif_loss += torch.log(k_valid).sum().item()
        unif_acc_sum += (1.0 / k_valid).sum().item()

    return (
        total_loss / total_non_forces,
        100.0 * total_correct / total_non_forces,
        unif_loss / total_non_forces,
        100.0 * unif_acc_sum / total_non_forces,
        total_non_forces,
    )


def entrainer(data, epochs=12, batch_size=512):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n=== ENTRAÎNEMENT BELIEF V3 (WARM-START V2) SUR {device} ===", flush=True)

    deals = np.unique(data["deal_ids"])
    rng = np.random.default_rng(SEED_GEN)
    val_deals = set(rng.choice(deals, size=int(len(deals) * 0.06), replace=False).tolist())
    is_val = np.isin(data["deal_ids"], list(val_deals))
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)
    print(f"Split strict : {len(train_idx):,} états train / {len(val_idx):,} états val", flush=True)

    model = ModeleBeliefV2().to(device)
    ckpt_v2 = torch.load(FICHIER_BELIEF_V2_DEFAUT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt_v2["model_state_dict"])

    ce0, acc0, ce_u, acc_u, n_nf = _evaluer_modele(model, data, val_idx, device)
    print(f"Baseline Uniforme ({n_nf:,} cartes non forcées) | CE: {ce_u:.5f} | Top-1: {acc_u:.2f} %", flush=True)
    print(f"Epoch  0 (Belief v2 initial)                   | CE: {ce0:.5f} | Top-1: {acc0:.2f} %", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(ignore_index=-1)
    best_ce = ce0
    torch.save({"model_state_dict": model.state_dict(), "epoch": 0, "input_dim": DIM_BELIEF_V2}, MODEL_V3)

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(train_idx)
        losses = []
        for i in range(0, len(train_idx), batch_size):
            idx = train_idx[i:i + batch_size]
            x = torch.from_numpy(data["x"][idx].astype(np.float32)).to(device)
            m = torch.from_numpy(data["mask_valide_canon"][idx]).to(device)
            y = torch.from_numpy(data["y_canon"][idx].astype(np.int64)).to(device)

            opt.zero_grad()
            logits = model(x).masked_fill(~m, -1e9)
            loss = crit(logits.view(-1, 3), y.view(-1))
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        ce, acc, _, _, _ = _evaluer_modele(model, data, val_idx, device)
        mark = ""
        if ce < best_ce:
            best_ce = ce
            torch.save({
                "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "epoch": ep,
                "input_dim": DIM_BELIEF_V2,
            }, MODEL_V3)
            mark = "  <-- BEST"
        print(f"Epoch {ep:2d} | Train Loss: {np.mean(losses):.5f} | Val CE: {ce:.5f} | Val Top-1: {acc:.2f} %{mark}", flush=True)


def test_qualitatif_150():
    """Compare Belief v2 vs Belief v3 sur ta donne 120♥ -> 150♥ au Pli 3."""
    hist = [(2,("V","♥")),(3,("9","♠")),(0,("9","♣")),(1,("R","♥")),(2,("9","♥")),(3,("9","♦")),(0,("V","♠")),(1,("A","♥"))]
    main_nord = [("10","♥"),("D","♥"),("8","♥"),("7","♥"),("8","♣"),("8","♦")]
    enc = [(2,(120,"♥")),(3,"passe"),(0,(150,"♥")),(1,"passe"),(2,"passe"),(3,"passe")]
    c = {"valeur":150,"atout":"♥","joueur":2,"dernier_encherisseur":0,"coinche":0,"capot":False}
    print("\n=== TEST QUALITATIF DONNE 120♥ -> 150♥ (Proba des 3 As chez Sud) ===")
    for nom, path in (("Belief v2", FICHIER_BELIEF_V2_DEFAUT), ("Belief v3", str(MODEL_V3))):
        probs, _ = DetecteurBeliefV2(path).predire(main_nord, [], hist, enc, c, 2, REGLES_STANDARD)
        vals = [f"A{s}: {100*probs[1, carte_vers_index('A', s)]:.1f}%" for s in ("♠","♣","♦")]
        print(f"  {nom} : " + " | ".join(vals))


if __name__ == "__main__":
    data = generer_ou_charger_cache(NB_DONNES_CIBLE)
    entrainer(data, epochs=12, batch_size=512)
    test_qualitatif_150()
