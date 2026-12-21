"""
autopsie_v3_contraste_erreurs.py
Isole les 3 premières donnes où V2 bat V3_contraste.
Affiche les mains, le pli divergent, les notes détaillées de chaque carte,
et les valeurs des descripteurs pour comprendre la cause racine !
"""
import random
import torch
import numpy as np
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from ia_modele_v2 import JoueurIA_V2, charger_v2
from ia_modele_v3 import JoueurIA_V3, charger_v3
from ia_encodage_v2 import encoder_situation_v2, encoder_carte_v2
from ia_encodage_v3 import encoder_situation_v3, encoder_carte_v3

NB_CAS = 3
GRAINE_BASE = 123_000
regles = REGLES_STANDARD

bot_v2 = JoueurIA_V2(fichier="ia_carte_v2_champion.pt")
bot_v3 = JoueurIA_V3(fichier="ia_carte_v3_contraste.pt")

def rejouer_partie(mains_depart, c, donneur, bot_inst, ench):
    atout = c["atout"]
    m = [list(carte) for carte in mains_depart]
    prem = (donneur + 1) % 4
    hist, film, p_eq = [], [], [0, 0]
    for num_p in range(1, 9):
        pli = []
        for k in range(4):
            j = (prem + k) % 4
            jbs = cartes_jouables(m[j], pli, atout, j, regles)
            bot_inst.historique = list(hist)
            bot_inst.encheres = list(ench)
            carte = bot_inst.jouer_carte(m[j], jbs, pli, c, j, regles)
            if carte not in jbs: carte = jbs[0]
            m[j].remove(carte)
            pli.append((j, carte))
            hist.append((j, carte))
        g = gagnant_pli(pli, atout)[0]
        pts = sum(points(carte, atout) for _, carte in pli)
        if num_p == 8: pts += regles["dix_de_der"]
        p_eq[g % 2] += pts
        film.append((num_p, list(pli), g, pts))
        prem = g
    bel = equipe_belote(mains_depart, atout)
    sc, r = decompte(c, p_eq, [0, 0], bel, regles)
    return sc[0] - sc[1], r, film, p_eq

trouvees = 0
for num in range(1, 300):
    graine = GRAINE_BASE + num * 10 + 7
    random.seed(graine)
    mains = distribuer()
    donneur = num % 4
    
    # Enchères
    c = phase_annonces(mains, donneur, [bot_v2]*4, regles, afficher=False)
    if not c: continue
    ench = list(bot_v2.encheres) if hasattr(bot_v2, "encheres") else []

    sc_v3, r_v3, film_v3, pts_v3 = rejouer_partie(mains, c, donneur, bot_v3, ench)
    sc_v2, r_v2, film_v2, pts_v2 = rejouer_partie(mains, c, donneur, bot_v2, ench)

    # Condition : V2 réussit (ou fait chuter), V3 échoue
    if sc_v2 > sc_v3:
        trouvees += 1
        atout = c["atout"]
        cp = c["joueur"] % 2
        print("=" * 80)
        print(f"CAS #{trouvees} : DONNE #{num} (Graine {graine})")
        print(f"Contrat : {c['valeur']} {atout} par J{c['joueur']}")
        print(f"Résultat V2 : Marque = {sc_v2:+4d} ({'RÉUSSI' if r_v2 else 'CHUTÉ'}) | Pts = {pts_v2}")
        print(f"Résultat V3 : Marque = {sc_v3:+4d} ({'RÉUSSI' if r_v3 else 'CHUTÉ'}) | Pts = {pts_v3}")
        print("-" * 80)
        for p_idx in range(4):
            print(f"  Main J{p_idx} : " + " ".join(f"{r}{co}" for r, co in mains[p_idx]))
        
        # Trouver le premier pli où les coups divergent
        for p in range(8):
            _, p_v3, g3, _ = film_v3[p]
            _, p_v2, g2, _ = film_v2[p]
            if p_v3 != p_v2:
                # Identifier quel joueur a divergé en premier
                for step in range(4):
                    j3, c3 = p_v3[step]
                    j2, c2 = p_v2[step]
                    if c3 != c2:
                        print(f"\n💥 DÉCROCHAGE AU PLI {p+1} (Coup joué par J{j3}) :")
                        print(f"   V2 a joué : {c2[0]}{c2[1]}")
                        print(f"   V3 a joué : {c3[0]}{c3[1]}")
                        
                        # Reconstituer l'état exact à ce moment précis pour inspecter les notes
                        hist_jusqu_ici = []
                        for prev_p in range(p):
                            for j_hist, c_hist in film_v2[prev_p][1]:
                                hist_jusqu_ici.append((j_hist, c_hist))
                        pli_jusqu_ici = list(p_v2[:step])
                        
                        cartes_jouees_j = [carte for j_c, carte in hist_jusqu_ici if j_c == j3] + [carte for j_c, carte in pli_jusqu_ici if j_c == j3]
                        main_j_moment = [carte for carte in mains[j3] if carte not in cartes_jouees_j]
                        jbs = cartes_jouables(main_j_moment, pli_jusqu_ici, atout, j3, regles)

                        # Évaluer toutes les cartes avec V2
                        s2 = encoder_situation_v2(main_j_moment, pli_jusqu_ici, hist_jusqu_ici, c, j3, regles, ench)
                        v2_vecs = np.stack([encoder_carte_v2(cand, atout, main_j_moment, hist_jusqu_ici, pli_jusqu_ici, bool(s2[282]==1.0)) for cand in jbs])
                        with torch.no_grad():
                            notes2 = charger_v2("ia_carte_v2_champion.pt")(torch.from_numpy(np.concatenate([np.repeat(s2[None,:], len(jbs), axis=0), v2_vecs], axis=1))).squeeze(1).numpy()

                        # Évaluer toutes les cartes avec V3
                        s3 = encoder_situation_v3(main_j_moment, pli_jusqu_ici, hist_jusqu_ici, c, j3, regles, ench)
                        v3_vecs = np.stack([encoder_carte_v3(cand, atout, main_j_moment, hist_jusqu_ici, pli_jusqu_ici, bool(s3[282]==1.0)) for cand in jbs])
                        with torch.no_grad():
                            notes3 = charger_v3("ia_carte_v3_contraste.pt")(torch.from_numpy(np.concatenate([np.repeat(s3[None,:], len(jbs), axis=0), v3_vecs], axis=1))).squeeze(1).numpy()

                        print("\n   Tableau comparatif des notes du réseau à ce carrefour :")
                        print(f"   {'Carte':<8} | {'Note V2 (324)':>15} | {'Note V3 (341)':>15}")
                        print("   " + "-" * 45)
                        for idx_jb, cand in enumerate(jbs):
                            cand_s = f"{cand[0]}{cand[1]}"
                            top2 = " 🌟" if cand == c2 else ""
                            top3 = " 🌟" if cand == c3 else ""
                            print(f"   {cand_s:<8} | {notes2[idx_jb]:+13.4f}{top2:<2} | {notes3[idx_jb]:+13.4f}{top3:<2}")

                        print(f"\n   Valeurs descripteurs V3 clés :")
                        print(f"   • Pts manquants (case 290) : {s3[290]*160:.1f} pts")
                        print(f"   • Matrice Croyance Atout   : {[round(float(x),2) for x in s3[291:295]]}")
                        break
                print("\n   Pli complet V2 : " + " ".join(f"J{j}:{carte[0]}{carte[1]}" for j, carte in p_v2))
                print("   Pli complet V3 : " + " ".join(f"J{j}:{carte[0]}{carte[1]}" for j, carte in p_v3))
                break
        
        if trouvees >= NB_CAS:
            break
