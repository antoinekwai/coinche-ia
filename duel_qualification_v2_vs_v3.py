"""
DUEL DE QUALIFICATION OFFICIEL HYBRIDE :
Champion V6.1-V2 (324 entrées) vs Prétendant V6.1-V3 (341 entrées avec Matrice de Croyance)
Plis 1 à 3 en IA pure respective, Plis 4 à 8 en Monte-Carlo 20 simuls avec simulateur interne respectif.
Format : 100 donnes en miroir parfait (200 manches complètes).
"""
import random
import time
import numpy as np
import torch
from regles import REGLES_STANDARD
from moteur import distribuer, cartes_jouables, gagnant_pli, points, equipe_belote, decompte
from partie import phase_annonces
from bot_mc_ia_v6 import BotMCIAv6, FICHIER_V6_RESEAU
from ia_modele_v3 import JoueurIA_V3, charger_v3, FICHIER_V3_DEFAUT
from ia_encodage_v3 import encoder_situation_v3, encoder_carte_v3
from detective_v3 import imaginer_v3
from montecarlo import belote_imaginee, contrat_reussi, bilan_passe

NB_DONNES = 250
SIMULS = 20
GRAINE_BASE = 888_000
regles = REGLES_STANDARD

# Classe Bot Hybride motorisé par le Réseau V3 (341 entrées)
class BotMCIAv6_V3(BotMCIAv6):
    nom = "V6.1_Réseau_V3 (341 entrées)"

    def __init__(self, nb_simulations=SIMULS, fichier_reseau=FICHIER_V3_DEFAUT):
        super().__init__(nb_simulations=nb_simulations, fichier_reseau=fichier_reseau)
        self.ia_v3 = JoueurIA_V3(fichier=fichier_reseau)

    def simuler_avec_ia_v2(self, mains_virtuelles, pli_actuel, atout, contrat, joueur, carte, regles):
        """Redirige les simulations d'annonces >= 130 vers le simulateur V3 !"""
        return self.simuler_avec_ia_v3(mains_virtuelles, pli_actuel, atout, contrat, joueur, carte, regles)


    def simuler_avec_ia_v3(self, mains_virtuelles, pli_actuel, atout, contrat, joueur, carte, regles):
        reseau = charger_v3(self.fichier_reseau)
        m = [list(main_p) for main_p in mains_virtuelles]
        m[joueur].remove(carte)
        pli = list(pli_actuel) + [(joueur, carte)]
        hist = list(self.historique) + [(joueur, carte)]
        prochain = (joueur + 1) % 4

        pts_faits, plis_faits = bilan_passe(self.historique, atout)
        pts_eq = list(pts_faits)
        plis_eq = list(plis_faits)

        while len(hist) < 32:
            while len(pli) < 4:
                j = prochain
                jouables = cartes_jouables(m[j], pli, atout, j, regles)
                if not jouables: break
                if len(jouables) == 1:
                    c = jouables[0]
                else:
                    s = encoder_situation_v3(m[j], pli, hist, contrat, j, regles, self.encheres, belote_declaree=self.belote_declaree)
                    def_purgee = bool(s[282] == 1.0)
                    vec_c = np.stack([
                        encoder_carte_v3(cand, atout, m[j], hist, pli, def_purgee)
                        for cand in jouables
                    ])
                    s_rep = np.repeat(s[None, :], len(jouables), axis=0)
                    x = np.concatenate([s_rep, vec_c], axis=1)
                    with torch.no_grad():
                        notes = reseau(torch.from_numpy(x)).squeeze(1).numpy()
                    c = jouables[int(notes.argmax())]
                m[j].remove(c)
                pli.append((j, c))
                hist.append((j, c))
                prochain = (j + 1) % 4
            if not pli: break
            gagnant, _ = gagnant_pli(pli, atout)
            pts_pli = sum(points(c, atout) for _, c in pli)
            if len(hist) == 32: pts_pli += regles["dix_de_der"]
            eq_gagnant = gagnant % 2
            pts_eq[eq_gagnant] += pts_pli
            plis_eq[eq_gagnant] += 1
            pli = []
            prochain = gagnant
        return pts_eq, plis_eq

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        if len(jouables) == 1:
            return jouables[0]

        # Plis 1 à 3 en IA V3 pure
        if len(self.historique) < 12:
            self.ia_v3.historique = list(self.historique)
            self.ia_v3.encheres = list(self.encheres) if self.encheres else []
            self.ia_v3.belote_declaree = self.belote_declaree
            return self.ia_v3.jouer_carte(main, jouables, pli, contrat, joueur, regles)

        # Plis 4 à 8 : Monte-Carlo 20 simuls avec simulateur V3
        atout = contrat["atout"]
        eq, attaque = joueur % 2, contrat["joueur"] % 2
        mains_ech = [imaginer_v3(main, joueur, self.historique, self.encheres, atout, regles) for _ in range(self.nb_simulations)]

        scores = {c: 0.0 for c in jouables}
        for m_sim in mains_ech:
            bel = belote_imaginee(m_sim, self.historique, atout)
            for c in jouables:
                pts_t, pl_t = self.simuler_avec_ia_v3(m_sim, pli, atout, contrat, joueur, c, regles)
                reussi = contrat_reussi(contrat, pts_t[attaque], pl_t[attaque], bel == attaque, regles)
                gagne = reussi if (eq == attaque) else not reussi
                score_coup = (1000.0 if gagne else -1000.0) + (pts_t[eq] - pts_t[1 - eq])
                scores[c] += score_coup
        return max(jouables, key=scores.get)

def jouer_manche_duel(mains_depart, contrat, donneur, bots):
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
    contrat = phase_annonces(mains, donneur, bots, regles, afficher=False)
    if contrat is None: return 0
    bel = equipe_belote(mains, contrat["atout"])
    p_eq, pl_eq = jouer_manche_duel(mains, contrat, donneur, bots)
    scores, reussi = decompte(contrat, p_eq, pl_eq, bel, regles)
    return scores[0] - scores[1]

print("=" * 80)
print(f"DUEL OFFICIEL HYBRIDE : V6.1(V2) vs V6.1(V3) — {NB_DONNES} DONNES EN MIROIR")
print("Moteur complet : Plis 1-3 IA pure, Plis 4-8 MC 20s avec simulateur interne respectif")
print("=" * 80)

gains_v3_vs_v2 = []
t0 = time.time()
donnes_jouees = 0

for num in range(1, NB_DONNES + 1):
    graine = GRAINE_BASE + num * 10 + 7
    random.seed(graine)
    mains_brutes = distribuer()
    donneur = num % 4

    bot_v2 = BotMCIAv6(nb_simulations=SIMULS)
    bot_v3 = BotMCIAv6_V3(nb_simulations=SIMULS)

    # ALLER : V3 en Nord/Sud, V2 en Est/Ouest
    m1 = [list(m) for m in mains_brutes]
    mq_aller = evaluer_match(m1, donneur, bot_v3, bot_v2)

    # RETOUR : V2 en Nord/Sud, V3 en Est/Ouest
    m2 = [list(m) for m in mains_brutes]
    mq_retour = evaluer_match(m2, donneur, bot_v2, bot_v3)

    gain = mq_aller - mq_retour
    gains_v3_vs_v2.append(gain)
    donnes_jouees += 1

    if donnes_jouees % 20 == 0:
        elapsed = time.time() - t0
        m_cumul = np.mean(gains_v3_vs_v2)
        print(f"  [{donnes_jouees:3d}/{NB_DONNES}] {elapsed/60:4.1f} min | Gain net moyen V3 vs V2 : {m_cumul:+5.1f} pts/donne", flush=True)

arr = np.array(gains_v3_vs_v2, dtype=float)
marge = 1.96 * arr.std(ddof=1) / np.sqrt(len(arr))
moyenne = arr.mean()

print("\n" + "=" * 80)
print(f"VERDICT DU DUEL OFFICIEL HYBRIDE ({donnes_jouees} donnes, {(time.time()-t0)/60:.1f} min) :")
print("=" * 80)
print(f"Écart moyen V6.1(V3) vs V6.1(V2) : {moyenne:+5.1f} ± {marge:4.1f} points de marque par donne")
print(f"Détail : V3 gagne {sum(1 for g in arr if g > 0)} | Nuls {sum(1 for g in arr if g == 0)} | V2 gagne {sum(1 for g in arr if g < 0)}")
print("-" * 80)

if moyenne > 2.0 and (moyenne - marge) > 0:
    print("🏆 SACRE OFFICIEL : Le Réseau V3 (341 entrées) surpasse officiellement V2 !")
else:
    print("🤝 RÉSULTAT : Examen du score comparé.")
print("=" * 80)
