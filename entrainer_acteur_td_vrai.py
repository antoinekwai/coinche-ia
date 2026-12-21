"""
entrainer_acteur_td_vrai.py
VRAI APPRENTISSAGE PAR RENFORCEMENT TD-ACTOR-CRITIC :
- Transitions officielles résolues par moteur.py (zéro carte disparue).
- Dualité zéro-somme : delta = V_mon_camp(s') - V(s).
- Mise à jour de l'Acteur V3 (335 entrées).
Sortie : ia_carte_v3_td_certifie.pt
"""
import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from ia_joueur import JoueurIA
from bot_mc_ia_v6 import BotMCIAv6
from ia_modele_v3 import creer_reseau_v3, charger_v3
from ia_encodage_v3 import encoder_situation_v3, encoder_carte_v3, TAILLE_SITUATION_V3
from ia_encodage_v2 import encoder_situation_v2, TAILLE_SITUATION_V2

# 1. Architecture du Critique de Valeur (290 entrées)
def creer_reseau_critique():
    return nn.Sequential(
        nn.Linear(TAILLE_SITUATION_V2, 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(),
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, 1),
        nn.Tanh()
    )

NB_DONNES = int(os.environ.get("NB_DONNES_TD", 600))  # 600 donnes certifiées (~8 min)
FICHIER_SORTIE = "ia_carte_v3_td_certifie.pt"
GRAINE_BASE = 880_000
regles = REGLES_STANDARD

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("=" * 80)
print(f"VRAI APPRENTISSAGE TD SUR TRAJECTOIRES OFFICIELLES ({NB_DONNES} DONNES)")
print(f"Périphérique d'entraînement : {device}")
print("=" * 80)

critique = creer_reseau_critique()
critique.load_state_dict(torch.load("ia_critique_valeur.pt", map_location="cpu"))
critique.to(device)
critique.eval()

def valeur_pour_joueur(sit_290):
    with torch.no_grad():
        return critique(torch.from_numpy(sit_290).unsqueeze(0).to(device)).item()

X_list = []
Y_list = []

t0 = time.time()
donnes_faites = 0
total_transitions = 0

for g in range(GRAINE_BASE, GRAINE_BASE + NB_DONNES * 2):
    if donnes_faites >= NB_DONNES:
        break
    random.seed(g); np.random.seed(g % 2**32); torch.manual_seed(g)
    mains_init = distribuer()
    donneur = g % 4
    bots_ench = [JoueurIA() for _ in range(4)]
    contrat = phase_annonces(mains_init, donneur, bots_ench, regles, afficher=False)
    if not contrat:
        continue

    donnes_faites += 1
    premier_parle = (donneur + 1) % 4
    encheres = list(bots_ench[premier_parle].encheres)
    atout = contrat["atout"]
    camp_att = contrat["joueur"] % 2

    bot_jeu = BotMCIAv6(nb_simulations=15)
    mains = [list(m) for m in mains_init]
    hist = []
    prem = (donneur + 1) % 4

    for num_pli in range(1, 9):
        pli = []
        for step in range(4):
            j = (prem + step) % 4
            jbs = cartes_jouables(mains[j], pli, atout, j, regles)

            # État pour le Critique (290)
            sit_critique_avant = encoder_situation_v2(mains[j], pli, hist, contrat, j, regles, encheres)
            v_avant = valeur_pour_joueur(sit_critique_avant)

            # État pour l'Acteur V3 (300)
            sit_acteur_v3 = encoder_situation_v3(
                mains[j], pli, hist, contrat, j, regles, encheres,
                belote_declaree=getattr(bot_jeu, 'belote_declaree', None)
            )

            bot_jeu.historique = list(hist)
            bot_jeu.encheres = list(encheres)
            c = bot_jeu.jouer_carte(mains[j], jbs, pli, contrat, j, regles)
            if c not in jbs: c = jbs[0]

            mains[j].remove(c)
            pli.append((j, c))
            hist.append((j, c))

            # Résolution de l'état suivant
            if len(pli) < 4:
                prochain_j = (j + 1) % 4
                pli_suivant = list(pli)
            else:
                gagnant = gagnant_pli(pli, atout)[0]
                prochain_j = gagnant
                pli_suivant = []

            # Évaluation de l'état suivant
            if len(hist) < 32:
                sit_critique_apres = encoder_situation_v2(mains[prochain_j], pli_suivant, hist, contrat, prochain_j, regles, encheres)
                v_proch = valeur_pour_joueur(sit_critique_apres)
                meme_camp = (prochain_j % 2 == j % 2)
                v_apres = v_proch if meme_camp else -v_proch
            else:
                bel = equipe_belote(mains_init, atout)
                p_eq, pl_eq = [0, 0], [0, 0]
                # Bilan des plis
                for k in range(8):
                    pl_k = hist[k*4 : k*4+4]
                    g_k = gagnant_pli(pl_k, atout)[0]
                    p_eq[g_k % 2] += sum(points(carte, atout) for _, carte in pl_k)
                    pl_eq[g_k % 2] += 1
                p_eq[gagnant % 2] += regles["dix_de_der"]
                _, reussi = decompte(contrat, p_eq, pl_eq, bel, regles)
                gagne_j = reussi if (j % 2 == camp_att) else not reussi
                v_apres = 1.0 if gagne_j else -1.0

            # L'Avantage temporel propre
            delta = v_apres - v_avant

            if len(jbs) >= 2:
                def_purgee = bool(sit_acteur_v3[282] == 1.0)
                for cand in jbs:
                    vec_c = encoder_carte_v3(cand, atout, mains[j] + [c], hist[:-1], pli[:-1], def_purgee)
                    x_complet = np.concatenate([sit_acteur_v3, vec_c])
                    
                    if cand == c:
                        # La carte jouée reçoit son avantage temporel réel borné
                        cible = float(np.clip(delta * 1.5, -1.0, 1.0))
                    else:
                        # Les cartes non choisies reçoivent un malus relatif
                        cible = float(np.clip(-abs(delta) * 0.5 - 0.2, -1.0, 1.0))

                    X_list.append(x_complet)
                    Y_list.append(cible)
                    total_transitions += 1

        g = gagnant_pli(pli, atout)[0]
        prem = g

    if donnes_faites % 100 == 0:
        elapsed = time.time() - t0
        print(f"  [{donnes_faites:4d}/{NB_DONNES}] {total_transitions:6d} transitions TD calculées ({elapsed/60:4.1f} min)...", flush=True)

X_arr = np.array(X_list, dtype=np.float32)
Y_arr = np.array(Y_list, dtype=np.float32).reshape(-1, 1)

print(f"\n✅ {len(X_arr):,} transitions réelles collectées en {(time.time()-t0)/60:.1f} min !")

# =========================================================================
# ENTRAÎNEMENT PYTORCH SUR GPU M1
# =========================================================================
print("\n" + "=" * 80)
print(f"ENTRAÎNEMENT DE L'ACTEUR V3 -> {FICHIER_SORTIE}")
print("=" * 80)

n_total = len(X_arr)
n_val = int(0.12 * n_total)
n_train = n_total - n_val
indices = np.random.RandomState(42).permutation(n_total)

X_tr = torch.from_numpy(X_arr[indices[:n_train]]).to(device)
Y_tr = torch.from_numpy(Y_arr[indices[:n_train]]).to(device)
X_va = torch.from_numpy(X_arr[indices[n_train:]]).to(device)
Y_va = torch.from_numpy(Y_arr[indices[n_train:]]).to(device)

train_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=512, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_va, Y_va), batch_size=512, shuffle=False)

acteur = creer_reseau_v3().to(device)
# Warm Start depuis notre modèle V3 intact qui faisait match nul à 475/500 !
acteur.load_state_dict(torch.load("ia_carte_v3_champion.pt", map_location=device))
print("✅ Démarrage à chaud depuis ia_carte_v3_champion.pt !")

criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(acteur.parameters(), lr=8e-5, weight_decay=1e-4) # LR très doux pour ne pas brusquer
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8)

meilleure_loss = float("inf")
t_train = time.time()

for ep in range(1, 9):
    acteur.train()
    tr_loss = 0.0
    for bx, by in train_loader:
        optimizer.zero_grad()
        pred = acteur(bx)
        loss = criterion(pred, by)
        loss.backward()
        optimizer.step()
        tr_loss += loss.item() * len(bx)
    scheduler.step()
    tr_loss /= n_train

    acteur.eval()
    va_loss = 0.0
    with torch.no_grad():
        for bx, by in val_loader:
            pred = acteur(bx)
            va_loss += criterion(pred, by).item() * len(bx)
    va_loss /= n_val

    is_b = ""
    if va_loss < meilleure_loss:
        meilleure_loss = va_loss
        modele_cpu = {k: v.cpu() for k, v in acteur.state_dict().items()}
        torch.save(modele_cpu, FICHIER_SORTIE)
        is_b = " ⭐ (Modèle sauvegardé)"

    print(f"Époque {ep:2d}/8 | Loss Train: {tr_loss:.4f} | Loss Val: {va_loss:.4f}{is_b}", flush=True)

print(f"\n🎉 ACTEUR V3-TD ENTRAÎNÉ AVEC SUCCÈS : {FICHIER_SORTIE} en {(time.time()-t_train)/60:.1f} min !")
