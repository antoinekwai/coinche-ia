"""
autopsie_divergences_v2_v3.py
Isole et décortique les donnes où V3 (335) et V2 (324) divergent.
Affiche le pli exact du décrochage et le gain/perte associé.
"""
import random
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from ia_modele_v2 import JoueurIA_V2
from ia_modele_v3 import JoueurIA_V3

GRAINE_BASE = 444_000
regles = REGLES_STANDARD

bot_v2 = JoueurIA_V2(fichier="ia_carte_v2_champion.pt")
bot_v3 = JoueurIA_V3(fichier="ia_carte_v3_soft.pt")

def rejouer_donne_trace(mains_depart, contrat, donneur, bot_classe, fichier_poids):
    atout = contrat["atout"]
    mains = [list(m) for m in mains_depart]
    bot = bot_classe(fichier=fichier_poids)
    hist = []
    prem = (donneur + 1) % 4
    film = []
    p_eq = [0, 0]
    pl_eq = [0, 0]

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
        pts = sum(points(carte, atout) for _, carte in pli)
        if num_pli == 8: pts += regles["dix_de_der"]
        p_eq[g % 2] += pts
        pl_eq[g % 2] += 1
        film.append((num_pli, list(pli), g, pts))

    bel = equipe_belote(mains_depart, atout)
    scores, reussi = decompte(contrat, p_eq, pl_eq, bel, regles)
    return scores[0] - scores[1], p_eq, reussi, film

victoires_v3 = []
victoires_v2 = []

for num in range(1, 300):
    if len(victoires_v3) >= 2 and len(victoires_v2) >= 2:
        break
    graine = GRAINE_BASE + num * 10 + 7
    random.seed(graine)
    mains = distribuer()
    donneur = num % 4

    contrat = phase_annonces(mains, donneur, [bot_v2, bot_v2, bot_v2, bot_v2], regles, afficher=False)
    if not contrat: continue

    # Match aller : V3 aux 4 places vs V2 aux 4 places
    random.seed(graine * 10 + 7)
    mq_v3, pts_v3, r_v3, film_v3 = rejouer_donne_trace(mains, contrat, donneur, JoueurIA_V3, "ia_carte_v3_soft.pt")
    random.seed(graine * 10 + 7)
    mq_v2, pts_v2, r_v2, film_v2 = rejouer_donne_trace(mains, contrat, donneur, JoueurIA_V2, "ia_carte_v2_champion.pt")

    diff = mq_v3 - mq_v2
    if diff > 0 and len(victoires_v3) < 2:
        victoires_v3.append((num, graine, contrat, mains, donneur, mq_v3, mq_v2, pts_v3, pts_v2, r_v3, r_v2, film_v3, film_v2))
    elif diff < 0 and len(victoires_v2) < 2:
        victoires_v2.append((num, graine, contrat, mains, donneur, mq_v3, mq_v2, pts_v3, pts_v2, r_v3, r_v2, film_v3, film_v2))

def afficher_cas(titre, cas_liste):
    print("=" * 80)
    print(titre)
    print("=" * 80)
    for c in cas_liste:
        num, graine, contrat, mains, donneur, mq_v3, mq_v2, pts_v3, pts_v2, r_v3, r_v2, film_v3, film_v2 = c
        cp = contrat["joueur"] % 2
        print(f"\n--- Donne #{num} (Graine {graine}) | Contrat: {contrat['valeur']} {contrat['atout']} par J{contrat['joueur']} ---")
        print(f"  V3   : Marque NS = {mq_v3:+4d} | Pts preneur = {pts_v3[cp]} | {'RÉUSSI' if r_v3 else 'CHUTÉ'}")
        print(f"  V2   : Marque NS = {mq_v2:+4d} | Pts preneur = {pts_v2[cp]} | {'RÉUSSI' if r_v2 else 'CHUTÉ'}")

        # Trouver le premier pli divergent
        for p_idx in range(8):
            num_p, p_v3, g_v3, pts_3 = film_v3[p_idx]
            _,      p_v2, g_v2, pts_2 = film_v2[p_idx]
            if p_v3 != p_v2:
                print(f"  💥 Premier décrochage au Pli {num_p} :")
                # Identifier quelle carte a divergé
                for k in range(4):
                    j_3, c_3 = p_v3[k]
                    j_2, c_2 = p_v2[k]
                    if c_3 != c_2:
                        print(f"     Joueur J{j_3} : V3 a joué {c_3[0]}{c_3[1]}  vs  V2 a joué {c_2[0]}{c_2[1]}")
                        break
                print(f"     Pli V3 : {' '.join(f'J{j}:{c[0]}{c[1]}' for j, c in p_v3)} -> J{g_v3}")
                print(f"     Pli V2 : {' '.join(f'J{j}:{c[0]}{c[1]}' for j, c in p_v2)} -> J{g_v2}")
                break

afficher_cas("CAS OÙ V3 (335) BAT V2 (324) :", victoires_v3)
afficher_cas("CAS OÙ V2 (324) BAT V3 (335) :", victoires_v2)
