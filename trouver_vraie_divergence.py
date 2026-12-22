"""
Trouve la première donne du duel où la marque finale V8 vs V6.1 diffère réellement.
Affiche les mains, les enchères, et le film comparé des plis.
"""
import random
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from bot_mc_ia_v6 import BotMCIAv6
from bot_mc_ia_v8_dds import BotMCIAv8DDS

GRAINE_BASE = 888_000
regles = REGLES_STANDARD

def jouer_manche_trace(mains_depart, contrat, donneur, bot_classe):
    atout = contrat["atout"]
    mains = [list(m) for m in mains_depart]
    bot = bot_classe(nb_simulations=20)
    p_eq = [0, 0]
    pl_eq = [0, 0]
    hist = []
    prem = (donneur + 1) % 4
    plis_film = []

    for num_pli in range(1, 9):
        pli = []
        for k in range(4):
            j = (prem + k) % 4
            jbs = cartes_jouables(mains[j], pli, atout, j, regles)
            bot.historique = list(hist)
            bot.encheres = []
            c = bot.jouer_carte(mains[j], jbs, pli, contrat, j, regles)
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
        plis_film.append((num_pli, list(pli), g, pts))

    bel = equipe_belote(mains_depart, atout)
    scores, reussi = decompte(contrat, p_eq, pl_eq, bel, regles)
    return scores[0] - scores[1], p_eq, reussi, plis_film

print("Recherche de la première donne avec divergence de marque finale...")

for num in range(1, 101):
    graine = GRAINE_BASE + num * 10 + 7
    random.seed(graine)
    mains_brutes = distribuer()
    donneur = num % 4

    bots_ench = [BotMCIAv6(nb_simulations=1) for _ in range(4)]
    contrat = phase_annonces(mains_brutes, donneur, bots_ench, regles, afficher=False)
    if not contrat:
        continue

    # ALLER : V8 en NS (camp 0), V6 en EO (camp 1)
    # Pour isoler le coup de V8 vs V6 : on fait jouer V8 aux 4 places vs V6 aux 4 places
    random.seed(graine * 10 + 7)
    mq_v6, pts_v6, reussi_v6, film_v6 = jouer_manche_trace(mains_brutes, contrat, donneur, BotMCIAv6)

    random.seed(graine * 10 + 7)
    mq_v8, pts_v8, reussi_v8, film_v8 = jouer_manche_trace(mains_brutes, contrat, donneur, BotMCIAv8DDS)

    if mq_v8 != mq_v6 or reussi_v8 != reussi_v6:
        print("=" * 75)
        print(f"DIVERGENCE TROUVÉE À LA DONNE {num} (Graine {graine}) !")
        print(f"Contrat : {contrat['valeur']} {contrat['atout']} par Joueur {contrat['joueur']}")
        print(f"Résultat V6.1 : Marque NS = {mq_v6:+4d} | Pts faits = {pts_v6} | {'RÉUSSI' if reussi_v6 else 'CHUTÉ'}")
        print(f"Résultat V8   : Marque NS = {mq_v8:+4d} | Pts faits = {pts_v8} | {'RÉUSSI' if reussi_v8 else 'CHUTÉ'}")
        print("=" * 75)

        # Afficher les mains de départ
        for j in range(4):
            m_str = " ".join(f"{r}{c}" for r, c in mains_brutes[j])
            print(f"  Main J{j} : {m_str}")

        print("\n--- COMPARAISON PLI PAR PLI ---")
        for p_idx in range(8):
            num_p, p_v6, g_v6, pts_6 = film_v6[p_idx]
            _,      p_v8, g_v8, pts_8 = film_v8[p_idx]

            str_v6 = " ".join(f"J{j}:{c[0]}{c[1]}" for j, c in p_v6)
            str_v8 = " ".join(f"J{j}:{c[0]}{c[1]}" for j, c in p_v8)

            diverge = " 💥 DIVERGENCE !" if p_v6 != p_v8 else ""
            print(f"Pli {num_p} V6.1 : {str_v6} -> J{g_v6} (+{pts_6} pts){diverge}")
            if p_v6 != p_v8:
                print(f"Pli {num_p} V8   : {str_v8} -> J{g_v8} (+{pts_8} pts)")
                print(f"   --> Première carte différente au Pli {num_p} !")
        break
