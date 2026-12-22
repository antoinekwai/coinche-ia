"""
test_vrai_policy_gradient.py
Validation du vrai Policy Gradient (A2C / DouZero) :
- Collecte des décisions groupées : (situation, [cartes_legales], idx_jouee, delta).
- Perte : Loss = -delta * log_softmax(logits)[idx_jouee].
- Duel Flash de 3 secondes contre V2 pour mesurer l'impact immédiat !
"""
import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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

NB_DONNES = 150  # 150 donnes de test (~2 min)
FICHIER_SORTIE = "ia_carte_v3_pg_test.pt"
GRAINE_BASE = 450_000
regles = REGLES_STANDARD

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("=" * 80)
print(f"TEST DE VALIDATION POLICY GRADIENT (A2C PUR) : {NB_DONNES} DONNES")
print(f"Périphérique : {device}")
print("=" * 80)

critique = creer_reseau_critique()
critique.load_state_dict(torch.load("ia_critique_valeur.pt", map_location="cpu"))
critique.to(device)
critique.eval()

def valeur_pour_joueur(sit_290):
    with torch.no_grad():
        return critique(torch.from_numpy(sit_290).unsqueeze(0).to(device)).item()

# Liste des décisions : chaque élément est un dict avec :
# {"sit_300": array, "vec_cartes": array (K x 35), "idx_jouee": int, "delta": float}
decisions_collectees = []

t0 = time.time()
donnes_faites = 0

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

            sit_critique_avant = encoder_situation_v2(mains[j], pli, hist, contrat, j, regles, encheres)
            v_avant = valeur_pour_joueur(sit_critique_avant)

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
                for k in range(8):
                    pl_k = hist[k*4 : k*4+4]
                    g_k = gagnant_pli(pl_k, atout)[0]
                    p_eq[g_k % 2] += sum(points(carte, atout) for _, carte in pl_k)
                    pl_eq[g_k % 2] += 1
                p_eq[gagnant % 2] += regles["dix_de_der"]
                _, reussi = decompte(contrat, p_eq, pl_eq, bel, regles)
                gagne_j = reussi if (j % 2 == camp_att) else not reussi
                v_apres = 1.0 if gagne_j else -1.0

            delta = v_apres - v_avant

            # ENREGISTREMENT GROUPÉ PROPRE DE LA DÉCISION
            if len(jbs) >= 2:
                def_purgee = bool(sit_acteur_v3[282] == 1.0)
                vec_cartes = np.stack([
                    encoder_carte_v3(cand, atout, mains[j] + [c], hist[:-1], pli[:-1], def_purgee)
                    for cand in jbs
                ])
                idx_jouee = jbs.index(c)
                decisions_collectees.append({
                    "sit_300": sit_acteur_v3,
                    "vec_cartes": vec_cartes,
                    "idx_jouee": idx_jouee,
                    "delta": float(np.clip(delta * 2.0, -2.0, 2.0))
                })

        g = gagnant_pli(pli, atout)[0]
        prem = g

    if donnes_faites % 50 == 0:
        elapsed = time.time() - t0
        print(f"  [{donnes_faites:3d}/{NB_DONNES}] {len(decisions_collectees):5d} décisions groupées collectées ({elapsed:4.1f}s)...", flush=True)

print(f"\n✅ {len(decisions_collectees):,} décisions groupées collectées en {time.time()-t0:.1f}s !")

# =========================================================================
# ENTRAÎNEMENT PAR POLICY GRADIENT PROPRE
# =========================================================================
print("\n" + "=" * 80)
print(f"ENTRAÎNEMENT POLICY GRADIENT -> {FICHIER_SORTIE}")
print("=" * 80)

acteur = creer_reseau_v3().to(device)
# Warm Start depuis notre modèle V3 sain (celui à 475 nuls sur 500 !)
acteur.load_state_dict(torch.load("ia_carte_v3_champion.pt", map_location=device))
print("✅ Démarrage à chaud depuis ia_carte_v3_champion.pt !")

# Learning rate doux pour ne pas déséquilibrer les poids
optimizer = torch.optim.AdamW(acteur.parameters(), lr=5e-5, weight_decay=1e-4)

EPOQUES = 6
BATCH_SIZE = 128
n_dec = len(decisions_collectees)

for ep in range(1, EPOQUES + 1):
    acteur.train()
    random.shuffle(decisions_collectees)
    perte_totale = 0.0
    nb_batches = 0

    for i in range(0, n_dec, BATCH_SIZE):
        batch = decisions_collectees[i : i + BATCH_SIZE]
        optimizer.zero_grad()
        loss_batch = 0.0

        for d in batch:
            sit = d["sit_300"]
            vec_c = d["vec_cartes"]
            K = len(vec_c)
            idx_j = d["idx_jouee"]
            delta = d["delta"]

            # Concaténation : K cartes x 335 entrées
            s_rep = np.repeat(sit[None, :], K, axis=0)
            x_in = np.concatenate([s_rep, vec_c], axis=1)

            t_x = torch.from_numpy(x_in).to(device)
            logits = acteur(t_x).squeeze(1) # K logits pour les K cartes

            log_probs = F.log_softmax(logits, dim=0)

            # VRAIE PERTE POLICY GRADIENT : - delta * log_prob
            # Si delta > 0 : minimise la perte -> pousse la probabilité vers le haut !
            # Si delta < 0 : minimise la perte -> écrase la probabilité vers le bas !
            perte_decision = -delta * log_probs[idx_j]
            loss_batch += perte_decision

        loss_batch = loss_batch / len(batch)
        loss_batch.backward()
        optimizer.step()

        perte_totale += loss_batch.item()
        nb_batches += 1

    perte_moy = perte_totale / nb_batches
    print(f"Époque {ep:2d}/{EPOQUES} | Loss PG Moyenne: {perte_moy:+.4f}", flush=True)

# Sauvegarde
modele_cpu = {k: v.cpu() for k, v in acteur.state_dict().items()}
torch.save(modele_cpu, FICHIER_SORTIE)
print(f"\n✅ Modèle PG sauvegardé : {FICHIER_SORTIE} !")

# =========================================================================
# DUEL FLASH IMMÉDIAT (500 DONNES EN MIROIR = 1 000 MANCHES)
# =========================================================================
print("\n" + "=" * 80)
print("DUEL FLASH IMMÉDIAT (1 000 MANCHES) : V2 CHAMPION vs V3-PG")
print("=" * 80)

from ia_modele_v2 import JoueurIA_V2
from ia_modele_v3 import JoueurIA_V3

def jouer_manche_pure(mains_depart, contrat, donneur, bots):
    atout = contrat["atout"]
    mains = [list(m) for m in mains_depart]
    p_eq, pl_eq, hist = [0, 0], [0, 0], []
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

gains = []
t_duel = time.time()
for num in range(1, 501):
    graine = 666_000 + num * 10 + 7
    random.seed(graine)
    mains = distribuer()
    donneur = num % 4

    bot_v2 = JoueurIA_V2(fichier="ia_carte_v2_champion.pt")
    bot_v3 = JoueurIA_V3(fichier=FICHIER_SORTIE)

    # Aller
    c1 = phase_annonces(mains, donneur, [bot_v3, bot_v2, bot_v3, bot_v2], regles, afficher=False)
    if not c1: continue
    bel1 = equipe_belote(mains, c1["atout"])
    p1, pl1 = jouer_manche_pure(mains, c1, donneur, [bot_v3, bot_v2, bot_v3, bot_v2])
    sc1, _ = decompte(c1, p1, pl1, bel1, regles)

    # Retour
    c2 = phase_annonces(mains, donneur, [bot_v2, bot_v3, bot_v2, bot_v3], regles, afficher=False)
    if not c2: continue
    bel2 = equipe_belote(mains, c2["atout"])
    p2, pl2 = jouer_manche_pure(mains, c2, donneur, [bot_v2, bot_v3, bot_v2, bot_v3])
    sc2, _ = decompte(c2, p2, pl2, bel2, regles)

    gain = (sc1[0] - sc1[1]) - (sc2[0] - sc2[1])
    gains.append(gain)

arr = np.array(gains, dtype=float)
marge = 1.96 * arr.std(ddof=1) / np.sqrt(len(arr))
print(f"Verdict Duel Flash ({time.time()-t_duel:.1f}s) :")
print(f"Écart moyen V3-PG vs V2 Champion : {arr.mean():+5.2f} ± {marge:4.2f} pts / donne")
print(f"Victoires V3-PG : {sum(1 for g in arr if g > 0)} | Nuls : {sum(1 for g in arr if g == 0)} | Victoires V2 : {sum(1 for g in arr if g < 0)}")
print("=" * 80)
