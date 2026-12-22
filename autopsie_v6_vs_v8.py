"""
Autopsie des donnes où V8 et V6.1 ont divergé :
Affiche la donne, les cartes jouées au Pli 5/6/7/8 et le score exact.
"""
import random
import numpy as np
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from bot_mc_ia_v6 import BotMCIAv6
from bot_mc_ia_v8_dds import BotMCIAv8DDS

GRAINE_BASE = 888_000
regles = REGLES_STANDARD

def autopsier_donne(graine, num_donne):
    random.seed(graine)
    mains_init = distribuer()
    donneur = num_donne % 4

    bots_ench = [BotMCIAv6(nb_simulations=1) for _ in range(4)]
    contrat = phase_annonces(mains_init, donneur, bots_ench, regles, afficher=False)
    if not contrat: return

    # Comparer coup par coup à partir du Pli 5
    v6 = BotMCIAv6(nb_simulations=20)
    v8 = BotMCIAv8DDS(nb_simulations=20)

    for nom_bot, bot in [("V6.1", v6), ("V8_DDS", v8)]:
        random.seed(graine * 10 + 7)
        m = [list(carte) for carte in mains_init]
        hist = []
        prem = (donneur + 1) % 4
        p_eq = [0, 0]
        pl_eq = [0, 0]

        print(f"\n--- Déroulement avec {nom_bot} ---")
        for num_pli in range(1, 9):
            pli = []
            for k in range(4):
                j = (prem + k) % 4
                jbs = cartes_jouables(m[j], pli, contrat["atout"], j, regles)
                bot.historique = list(hist)
                bot.encheres = []
                c = bot.jouer_carte(m[j], jbs, pli, contrat, j, regles)
                if c not in jbs: c = jbs[0]
                m[j].remove(c)
                pli.append((j, c))
                hist.append((j, c))
            g = gagnant_pli(pli, contrat["atout"])[0]
            prem = g
            pts = sum(points(c, contrat["atout"]) for _, c in pli)
            if num_pli == 8: pts += regles["dix_de_der"]
            p_eq[g % 2] += pts
            pl_eq[g % 2] += 1
            if num_pli >= 5:
                pli_str = " ".join(f"J{j}:{c[0]}{c[1]}" for j, c in pli)
                print(f"  Pli {num_pli} : {pli_str} -> Gagnant J{g} (+{pts} pts)")

        bel = equipe_belote(mains_init, contrat["atout"])
        sc, reussi = decompte(contrat, p_eq, pl_eq, bel, regles)
        cp = contrat["joueur"] % 2
        print(f"Total points faits : {p_eq[cp]} | Contrat {contrat['valeur']} : {'RÉUSSI' if reussi else 'CHUTÉ'} | Marque : {sc}")

print("=" * 70)
print("AUTOPSIE DE LA PREMIÈRE DONNE DIVERGENTE (Donne 1 du duel)")
print("=" * 70)
autopsier_donne(GRAINE_BASE + 1 * 10 + 7, 1)
