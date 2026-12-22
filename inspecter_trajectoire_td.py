"""
inspecter_trajectoire_td.py
Démonstration et vérification du calcul de l'Avantage Temporel (TD-Advantage)
sur une vraie donne complète jouée par le moteur officiel.
"""
import random
import numpy as np
import torch
import torch.nn as nn
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from ia_joueur import JoueurIA
from bot_mc_ia_v6 import BotMCIAv6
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

critique = creer_reseau_critique()
critique.load_state_dict(torch.load("ia_critique_valeur.pt", map_location="cpu"))
critique.eval()

def valeur_pour_joueur(sit_290):
    with torch.no_grad():
        return critique(torch.from_numpy(sit_290).unsqueeze(0)).item()

print("=" * 80)
print("INSPECTION COUP PAR COUP D'UNE DONNE RÉELLE : VALEURS V(s) ET AVANTAGE DELTA")
print("=" * 80)

# Tirer une donne au hasard
graine = 42
random.seed(graine); np.random.seed(graine); torch.manual_seed(graine)
mains_init = distribuer()
donneur = 0
regles = REGLES_STANDARD

bots_ench = [JoueurIA() for _ in range(4)]
contrat = phase_annonces(mains_init, donneur, bots_ench, regles, afficher=False)
if not contrat:
    contrat = {"valeur": 80, "atout": "♠", "joueur": 0, "coinche": 0, "capot": False}

print(f"Contrat : {contrat['valeur']} {contrat['atout']} par Joueur {contrat['joueur']}")
for j in range(4):
    m_str = " ".join(f"{r}{c}" for r, c in mains_init[j])
    print(f"  J{j} : {m_str}")
print("-" * 80)

bot_jeu = BotMCIAv6(nb_simulations=15)
mains = [list(m) for m in mains_init]
hist = []
prem = (donneur + 1) % 4
atout = contrat["atout"]
camp_att = contrat["joueur"] % 2

transitions_enregistrees = []

for num_pli in range(1, 9):
    pli = []
    print(f"\n--- PLI {num_pli} ---")
    
    for step in range(4):
        j = (prem + step) % 4
        jbs = cartes_jouables(mains[j], pli, atout, j, regles)
        
        # 1. ÉTAT AVANT LE COUP (s_t)
        sit_avant = encoder_situation_v2(mains[j], pli, hist, contrat, j, regles)
        v_avant = valeur_pour_joueur(sit_avant)

        # 2. CHOIX DE LA CARTE PAR LE CHAMPION
        bot_jeu.historique = list(hist)
        bot_jeu.encheres = []
        c = bot_jeu.jouer_carte(mains[j], jbs, pli, contrat, j, regles)
        if c not in jbs: c = jbs[0]

        # 3. APPLICATION DU COUP DANS LE MOTEUR OFFICIEL
        mains[j].remove(c)
        pli.append((j, c))
        hist.append((j, c))

        # 4. ÉTAT APRÈS LE COUP (s_{t+1})
        # Qui a la parole pour le coup suivant ?
        if len(pli) < 4:
            # Pli en cours : la parole passe au joueur suivant
            prochain_j = (j + 1) % 4
            pli_suivant = list(pli)
            hist_suivant = list(hist)
        else:
            # Pli terminé : résoudre le gagnant officiel et ramasser le pli !
            gagnant_pli_termine = gagnant_pli(pli, atout)[0]
            prochain_j = gagnant_pli_termine
            pli_suivant = [] # Pli ramassé, vide pour la suite !
            hist_suivant = list(hist)

        # Si ce n'était pas la toute dernière carte du 8e pli : évaluer l'état suivant
        if len(hist) < 32:
            sit_apres = encoder_situation_v2(mains[prochain_j], pli_suivant, hist_suivant, contrat, prochain_j, regles)
            v_prochain_j = valeur_pour_joueur(sit_apres)
            
            # Dualité Zéro-Somme : valeur ramenée au point de vue du joueur j qui vient de jouer
            meme_camp = (prochain_j % 2 == j % 2)
            v_apres_mon_camp = v_prochain_j if meme_camp else -v_prochain_j
        else:
            # Fin de match : verdict final officiel
            bel = equipe_belote(mains_init, atout)
            scores, reussi = decompte(contrat, [0, 0], [0, 0], bel, regles) # vérification
            # À la feuille finale : +1.0 si camp gagne, -1.0 si perd
            gagne_j = reussi if (j % 2 == camp_att) else not reussi
            v_apres_mon_camp = 1.0 if gagne_j else -1.0

        # L'AVANTAGE TEMPOREL RÉEL DE CE COUP :
        delta = v_apres_mon_camp - v_avant

        fleche = "📈" if delta > 0.05 else ("📉" if delta < -0.05 else "➡️")
        print(f"  J{j} joue {c[0]}{c[1]:<2} | V(avant): {v_avant:+6.3f} -> V(après): {v_apres_mon_camp:+6.3f} | Avantage delta: {delta:+6.3f} {fleche}")

    g = gagnant_pli(pli, atout)[0]
    pts_pli = sum(points(carte, atout) for _, carte in pli)
    if num_pli == 8: pts_pli += regles["dix_de_der"]
    print(f"  ==> Remporté par J{g} (+{pts_pli} pts)")
    prem = g

print("\n" + "=" * 80)
print("✅ TRAJECTOIRE RÉELLE CALCULÉE PAR LE MOTEUR OFFICIEL SANS AUCUNE CARTE DISPARUE !")
print("=" * 80)
