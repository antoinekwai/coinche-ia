"""
nuit_entrainement_v3.py
PIPELINE DE DISTILLATION V3 — NOUVELLE GÉNÉRATION NEURONALE :
Phase 1 : Génération de 2 500 donnes d'élite par BotMCIAv6 (avec bilan_passe réparé)
Phase 2 : Fine-tuning de ia_carte_v2_champion.pt -> ia_carte_v3_champion.pt
Phase 3 : Benchmark de qualification automatique en miroir : V6(V2) vs V6(V3)
"""
import os
import sys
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
from ia_modele_v2 import creer_reseau_v2, JoueurIA_V2
from ia_encodage_v2 import encoder_situation_v2, encoder_carte_v2

NB_DONNES_GEN = int(os.environ.get("NB_DONNES_GEN", 2500))
FICHIER_NPZ = "donnees_v6_distillation.npz"
MODELE_BASE = "ia_carte_v2_champion.pt"
MODELE_SORTIE = "ia_carte_v3_champion.pt"
NB_DONNES_BENCHMARK = int(os.environ.get("NB_DONNES_BENCH", 200))
SIMULS_MC_GEN = 20  # 20 simulations pour une distillation vive et propre
GRAINE_BASE_GEN = 60_000_000
GRAINE_BASE_BENCH = 70_000_000

# =========================================================================
# PHASE 1 : GÉNÉRATION DU DATASET PAR LE CHAMPION V6.1 (AVEC BILAN_PASSE)
# =========================================================================
print("=" * 80)
print(f"PHASE 1 : GÉNÉRATION DE {NB_DONNES_GEN:,} DONNES PAR LE CHAMPION V6.1")
print(f"Simulateur : Monte-Carlo avec mémoire du score (bilan_passe)")
print(f"Fichier de données cible : {FICHIER_NPZ}")
print("=" * 80)

X_list, Y_list = [], []
t_debut_gen = time.time()
donnes_faites = 0
total_exemples = 0

for g in range(GRAINE_BASE_GEN, GRAINE_BASE_GEN + NB_DONNES_GEN * 3):
    if donnes_faites >= NB_DONNES_GEN:
        break

    random.seed(g); np.random.seed(g % 2**32); torch.manual_seed(g)
    mains = distribuer()
    donneur = g % 4
    joueurs_ench = [JoueurIA() for _ in range(4)]
    contrat = phase_annonces(mains, donneur, joueurs_ench, REGLES_STANDARD, afficher=False)
    if contrat is None:
        continue

    donnes_faites += 1
    premier_parle = (donneur + 1) % 4
    encheres = list(joueurs_ench[premier_parle].encheres)
    atout = contrat["atout"]

    bots = [BotMCIAv6(nb_simulations=SIMULS_MC_GEN) for _ in range(4)]
    mains_courantes = [list(m) for m in mains]
    historique = []
    premier = (donneur + 1) % 4

    while len(historique) < 32:
        pli = []
        for step in range(4):
            j = (premier + step) % 4
            jbs = cartes_jouables(mains_courantes[j], pli, atout, j, REGLES_STANDARD)

            bot = bots[j]
            bot.historique = list(historique)
            bot.encheres = list(encheres)
            c_choisie = bot.jouer_carte(mains_courantes[j], jbs, pli, contrat, j, REGLES_STANDARD)

            # Enregistrer la décision si le bot avait un vrai choix tactique
            if len(jbs) >= 2:
                sit = encoder_situation_v2(mains_courantes[j], pli, historique, contrat, j, REGLES_STANDARD, encheres)
                def_purgee = bool(sit[282] == 1.0)
                for cand in jbs:
                    vec_c = encoder_carte_v2(cand, atout, mains_courantes[j], historique, pli, def_purgee)
                    x_complet = np.concatenate([sit, vec_c])
                    cible = 1.0 if (cand == c_choisie) else -1.0
                    X_list.append(x_complet)
                    Y_list.append(cible)
                    total_exemples += 1

            mains_courantes[j].remove(c_choisie)
            pli.append((j, c_choisie))
            historique.append((j, c_choisie))

        gagnant = gagnant_pli(pli, atout)[0]
        premier = gagnant

    if donnes_faites % 100 == 0:
        ecoule = time.time() - t_debut_gen
        vitesse = donnes_faites / max(1e-5, ecoule)
        reste = (NB_DONNES_GEN - donnes_faites) / vitesse
        print(f"  [{donnes_faites:5d}/{NB_DONNES_GEN}] {total_exemples:7d} exemples | écoulé {ecoule/60:4.1f} min | reste ≈ {reste/60:4.1f} min", flush=True)

print("\nCompression des matrices en format .npz...")
X_arr = np.array(X_list, dtype=np.float32)
Y_arr = np.array(Y_list, dtype=np.float32)
np.savez_compressed(FICHIER_NPZ, X=X_arr, Y=Y_arr)
duree_gen = time.time() - t_debut_gen
print(f"✅ Phase 1 terminée en {duree_gen/60:.1f} minutes !")
print(f"   • Exemples d'élite générés : {total_exemples:,}")
print(f"   • Fichier compressé       : {FICHIER_NPZ} ({os.path.getsize(FICHIER_NPZ)/(1024*1024):.1f} Mo)")

# =========================================================================
# PHASE 2 : ENTRAÎNEMENT PYTORCH DU RÉSEAU V3 (AVEC ACCÉLÉRATION MPS)
# =========================================================================
print("\n" + "=" * 80)
print(f"PHASE 2 : ENTRAÎNEMENT DU RÉSEAU V3 ({MODELE_BASE} -> {MODELE_SORTIE})")
print("=" * 80)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Accélération matérielle : {device}")

n_total = len(X_arr)
n_val = int(0.10 * n_total)
n_train = n_total - n_val
indices = np.random.RandomState(42).permutation(n_total)
idx_train, idx_val = indices[:n_train], indices[n_train:]

X_train = torch.from_numpy(X_arr[idx_train]).to(device)
Y_train = torch.from_numpy(Y_arr[idx_train]).unsqueeze(1).to(device)
X_val   = torch.from_numpy(X_arr[idx_val]).to(device)
Y_val   = torch.from_numpy(Y_arr[idx_val]).unsqueeze(1).to(device)

train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=1024, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_val, Y_val), batch_size=1024, shuffle=False)

modele = creer_reseau_v2().to(device)
if os.path.exists(MODELE_BASE):
    modele.load_state_dict(torch.load(MODELE_BASE, map_location=device))
    print(f"Poids V2 chargés avec succès depuis {MODELE_BASE} (Warm Start d'élite) !")
else:
    print("Démarrage de zéro.")

criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(modele.parameters(), lr=1.5e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12)

meilleure_loss = float("inf")
t_debut_train = time.time()

for ep in range(1, 13):
    t_ep = time.time()
    modele.train()
    tr_loss = 0.0
    for bx, by in train_loader:
        optimizer.zero_grad()
        pred = modele(bx)
        loss = criterion(pred, by)
        loss.backward()
        optimizer.step()
        tr_loss += loss.item() * len(bx)
    scheduler.step()
    tr_loss /= n_train

    modele.eval()
    va_loss = 0.0
    with torch.no_grad():
        for bx, by in val_loader:
            pred = modele(bx)
            loss = criterion(pred, by)
            va_loss += loss.item() * len(bx)
    va_loss /= n_val

    is_best = ""
    if va_loss < meilleure_loss:
        meilleure_loss = va_loss
        # Sauvegarde sur CPU pour compatibilité totale
        modele_cpu = {k: v.cpu() for k, v in modele.state_dict().items()}
        torch.save(modele_cpu, MODELE_SORTIE)
        is_best = " ⭐ (Nouveau record validé)"

    print(f"Époque {ep:2d}/12 [{time.time()-t_ep:4.1f}s] | Loss Train: {tr_loss:.4f} | Loss Val: {va_loss:.4f}{is_best}", flush=True)

print(f"\n✅ Réseau V3 entraîné et sauvegardé dans {MODELE_SORTIE} en {(time.time()-t_debut_train)/60:.1f} minutes (Loss: {meilleure_loss:.4f}) !")

# =========================================================================
# PHASE 3 : BENCHMARK DE QUALIFICATION EN MIROIR : V6.1(V2) vs V6.1(V3)
# =========================================================================
print("\n" + "=" * 80)
print(f"PHASE 3 : BENCHMARK DE QUALIFICATION OFFICIEL ({NB_DONNES_BENCHMARK} DONNES EN MIROIR)")
print(f"Duel : Champion V6.1 (Réseau V2) vs Candidat V6.1 (Réseau V3)")
print("=" * 80)

class BotV6_V2(BotMCIAv6):
    nom = "V6_Réseau_V2"
    def __init__(self):
        super().__init__(nb_simulations=20, fichier_reseau=MODELE_BASE)

class BotV6_V3(BotMCIAv6):
    nom = "V6_Réseau_V3"
    def __init__(self):
        super().__init__(nb_simulations=20, fichier_reseau=MODELE_SORTIE)

def jouer_manche_duel(mains_depart, contrat, donneur, bots, regles):
    atout = contrat["atout"]
    mains = [list(m) for m in mains_depart]
    p_eq = [0, 0]
    pl_eq = [0, 0]
    hist = []
    prem = (donneur + 1) % 4
    for num_pli in range(1, 9):
        pli = []
        for k in range(4):
            j = (prem + k) % 4
            jbs = cartes_jouables(mains[j], pli, atout, j, regles)
            bots[j].historique = list(hist)
            bots[j].encheres = []
            c = bots[j].jouer_carte(mains[j], jbs, pli, contrat, j, regles)
            if c not in jbs: c = jbs[0]
            mains[j].remove(c)
            pli.append((j, c))
            hist.append((j, c))
        g = gagnant_pli(pli, atout)[0]
        prem = g
        pts = sum(points(c, atout) for _, c in pli)
        if num_pli == 8: pts += regles["dix_de_der"]
        p_eq[g % 2] += pts
        pl_eq[g % 2] += 1
    return p_eq, pl_eq

def evaluer_match(mains, donneur, bot_ns, bot_eo):
    bots = [bot_ns, bot_eo, bot_ns, bot_eo]
    contrat = phase_annonces(mains, donneur, bots, REGLES_STANDARD, afficher=False)
    if contrat is None: return 0
    bel = equipe_belote(mains, contrat["atout"])
    p_eq, pl_eq = jouer_manche_duel(mains, contrat, donneur, bots, REGLES_STANDARD)
    scores, reussi = decompte(contrat, p_eq, pl_eq, bel, REGLES_STANDARD)
    return scores[0] - scores[1]

gains_v3_vs_v2 = []
t_debut_bench = time.time()
donnes_bench_faites = 0

for num in range(1, NB_DONNES_BENCHMARK * 2):
    if donnes_bench_faites >= NB_DONNES_BENCHMARK:
        break
    graine = GRAINE_BASE_BENCH + num * 10 + 7
    random.seed(graine)
    mains_brutes = distribuer()
    donneur = num % 4

    bot_v2 = BotV6_V2()
    bot_v3 = BotV6_V3()

    # ALLER : V3 en Nord/Sud, V2 en Est/Ouest
    m1 = [list(m) for m in mains_brutes]
    mq_aller = evaluer_match(m1, donneur, bot_v3, bot_v2)

    # RETOUR : V2 en Nord/Sud, V3 en Est/Ouest
    m2 = [list(m) for m in mains_brutes]
    mq_retour = evaluer_match(m2, donneur, bot_v2, bot_v3)

    donnes_bench_faites += 1
    gain = mq_aller - mq_retour
    gains_v3_vs_v2.append(gain)

    if donnes_bench_faites % 25 == 0:
        elapsed = time.time() - t_debut_bench
        m_cumul = np.mean(gains_v3_vs_v2)
        print(f"  [{donnes_bench_faites:3d}/{NB_DONNES_BENCHMARK}] {elapsed/60:4.1f} min | Gain net moyen V3 vs V2 : {m_cumul:+5.1f} pts/donne", flush=True)

arr_bench = np.array(gains_v3_vs_v2, dtype=float)
marge = 1.96 * arr_bench.std(ddof=1) / np.sqrt(len(arr_bench))
moyenne = arr_bench.mean()

print("\n" + "=" * 80)
print("VERDICT DU GRAND BENCHMARK DE QUALIFICATION (V3 vs V2) :")
print("=" * 80)
print(f"Écart moyen du Réseau V3 vs Réseau V2 : {moyenne:+5.1f} ± {marge:4.1f} points de marque par donne")
print(f"Détail : V3 gagne {sum(1 for g in arr_bench if g > 0)} | Nuls {sum(1 for g in arr_bench if g == 0)} | V2 gagne {sum(1 for g in arr_bench if g < 0)}")
print("-" * 80)

if moyenne > 2.0 and (moyenne - marge) > 0:
    print("🏆 SACRE OFFICIEL : Le Réseau V3 détrône officiellement le Réseau V2 !")
    print(f"Fichier prêt pour la production : {MODELE_SORTIE}")
else:
    print("🤝 RÉSULTAT : Le Réseau V3 fait jeu égal avec V2.")
print("=" * 80)
print(f"TEMPS TOTAL DU PIPELINE DE NUIT : {(time.time()-t_debut_gen)/60:.1f} MINUTES !")
