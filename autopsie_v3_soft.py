"""
Autopsie des donnes où V3-Soft perd contre V2.
"""
import random
import numpy as np
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from ia_modele_v2 import JoueurIA_V2
from ia_modele_v3 import JoueurIA_V3

regles = REGLES_STANDARD
bot_v2 = JoueurIA_V2(fichier="ia_carte_v2_champion.pt")
bot_v3 = JoueurIA_V3(fichier="ia_carte_v3_soft_champion.pt")


def rejouer(mains_depart, c, donneur, bot_inst, ench):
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
            if carte not in jbs:
                carte = jbs[0]
            m[j].remove(carte)
            pli.append((j, carte))
            hist.append((j, carte))
        g = gagnant_pli(pli, atout)[0]
        pts = sum(points(carte, atout) for _, carte in pli)
        if num_p == 8:
            pts += regles["dix_de_der"]
        p_eq[g % 2] += pts
        film.append((num_p, list(pli), g, pts))
        prem = g
    bel = equipe_belote(mains_depart, atout)
    sc, r = decompte(c, p_eq, [0, 0], bel, regles)
    return sc[0] - sc[1], r, film


trouvees = 0
for num in range(1, 200):
    graine = 123_000 + num * 10 + 7
    random.seed(graine)
    mains = distribuer()
    donneur = num % 4
    c = phase_annonces(mains, donneur, [bot_v2] * 4, regles, afficher=False)
    if not c:
        continue
    prem_parle = (donneur + 1) % 4
    ench = list(bot_v2.encheres) if hasattr(bot_v2, "encheres") else []

    sc_v3, r_v3, f_v3 = rejouer(mains, c, donneur, bot_v3, ench)
    sc_v2, r_v2, f_v2 = rejouer(mains, c, donneur, bot_v2, ench)

    if sc_v2 > sc_v3:
        trouvees += 1
        val_c = c["valeur"]
        at_c = c["atout"]
        j_c = c["joueur"]
        print("=" * 70)
        print(f"DONNE #{num} | Contrat: {val_c} {at_c} par J{j_c}")
        print(f"Marque V2: {sc_v2:+4d} ({r_v2}) vs Marque V3: {sc_v3:+4d} ({r_v3})")
        for p in range(8):
            _, p_v3, g3, _ = f_v3[p]
            _, p_v2, g2, _ = f_v2[p]
            if p_v3 != p_v2:
                # Identifier qui a joué différemment en premier
                for step in range(4):
                    j3, c3 = p_v3[step]
                    j2, c2 = p_v2[step]
                    if c3 != c2:
                        print(f"  Pli {p+1} premier coup divergent par J{j3} :")
                        print(f"     V2 a joué : {c2[0]}{c2[1]}")
                        print(f"     V3 a joué : {c3[0]}{c3[1]}")
                        break
                print("     Pli complet V2 : " + " ".join(f"J{j}:{carte[0]}{carte[1]}" for j, carte in p_v2) + f" -> J{g2}")
                print("     Pli complet V3 : " + " ".join(f"J{j}:{carte[0]}{carte[1]}" for j, carte in p_v3) + f" -> J{g3}")
                break
        if trouvees >= 3:
            break
