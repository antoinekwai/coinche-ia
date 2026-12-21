"""
test_capot_110_120.py
Mesure en duplicate (3 000 donnes miroir) :
1. Le coût exact de redescendre les ouvertures naturelles 110/120 à 100 ("Taxe 100").
2. La performance réelle de la convention Capot 110 (As opposés) / 120 (As même couleur).
"""
import math
import multiprocessing as mp
import os
import random
import time

import torch

from ia_modele_v2 import JoueurIA_V2
from moteur import COULEURS, RANGS, decompte, equipe_belote
from partie import _jouer_manche_avec_der, phase_annonces
from regles import REGLES_STANDARD, VARIANTE_POINTS_FAITS

MEME_COULEUR = {"♠": "♣", "♣": "♠", "♥": "♦", "♦": "♥"}
COULEURS_OPPOSEES = {
    "♠": ("♥", "♦"),
    "♣": ("♥", "♦"),
    "♥": ("♠", "♣"),
    "♦": ("♠", "♣"),
}


class BotTaxe100(JoueurIA_V2):
    """Redescend uniquement les ouvertures naturelles 110/120 à 100."""
    nom = "Bot-Taxe-100"

    def annoncer(self, main, joueur, contrat, regles):
        dec = super().annoncer(main, joueur, contrat, regles)
        if contrat is None and isinstance(dec, tuple) and dec[0] in (110, 120):
            return (100, dec[1])
        return dec


class BotConvCapot(JoueurIA_V2):
    """
    Convention Capot 110/120 à l'ouverture (quand personne n'a encore parlé) :
    - 110 : main forte (V-9 + >=4 atouts, max 1 perdante hors atout) demandant les As opposés.
    - 120 : idem demandant l'As de la même couleur.
    - Réponse partenaire : +10 par As demandé (130 sur 120 si As même couleur), sinon passe.
    - 2e tour ouvreur : si tous les As manquants sont couverts -> Capot (250).
    - Toutes les autres ouvertures naturelles 110/120 descendent à 100.
    """
    nom = "Bot-Conv-110-120"

    @staticmethod
    def _detecter_demande_capot(main):
        """Retourne (110 ou 120, atout) si la main vise le capot via un/des As manquants."""
        for atout in COULEURS:
            if ("V", atout) not in main or ("9", atout) not in main:
                continue
            atouts = [c for c in main if c[1] == atout]
            if len(atouts) < 4:
                continue
            # Il faut une main quasi-maîtresse à l'atout (ex: 5+ atouts ou 4 atouts avec A/10)
            if len(atouts) == 4 and ("A", atout) not in main and ("10", atout) not in main:
                continue

            c_meme = MEME_COULEUR[atout]
            c_opp1, c_opp2 = COULEURS_OPPOSEES[atout]

            # Une couleur extérieure est "couverte" si on a l'As ou si on est chicane
            def couverte(coul):
                return ("A", coul) in main or all(c[1] != coul for c in main)

            def perdantes_sans_as(coul):
                cartes = [r for r, c in main if c == coul]
                if not cartes or "A" in cartes:
                    return 0
                return len(cartes)

            # Ne demander un As que si on n'a pas de perdantes non-As ailleurs (ex: 10-7 sans As)
            manque_meme = not couverte(c_meme)
            manque_opp = [c for c in (c_opp1, c_opp2) if not couverte(c)]

            # Cas 120 : il ne manque QUE l'As de la même couleur (et au plus 2 cartes dans cette couleur)
            if manque_meme and not manque_opp and perdantes_sans_as(c_meme) <= 2:
                return (120, atout)

            # Cas 110 : il ne manque QUE 1 ou 2 As opposés (et pas de longue trouée)
            if not manque_meme and len(manque_opp) in (1, 2):
                if all(perdantes_sans_as(c) <= 2 for c in manque_opp):
                    return (110, atout)

        return None

    @staticmethod
    def _premiere_ouverture(encheres):
        for j, d in encheres:
            if isinstance(d, tuple):
                return j, d[0], d[1]
        return None

    def annoncer(self, main, joueur, contrat, regles):
        # 1. Ouverture (personne n'a encore parlé)
        if contrat is None:
            demande = self._detecter_demande_capot(main)
            if demande is not None:
                return demande
            dec = super().annoncer(main, joueur, contrat, regles)
            if isinstance(dec, tuple) and dec[0] in (110, 120):
                return (100, dec[1])
            return dec

        ouv = self._premiere_ouverture(self.encheres)
        if ouv is not None:
            j_ouv, val_ouv, atout_ouv = ouv
            partenaire = (joueur + 2) % 4

            # 2. Réponse du partenaire sur une ouverture conventionnelle 110 ou 120
            if j_ouv == partenaire and val_ouv in (110, 120) and contrat["valeur"] == val_ouv and contrat["atout"] == atout_ouv:
                if val_ouv == 110:
                    nb_as_opp = sum(1 for c in COULEURS_OPPOSEES[atout_ouv] if ("A", c) in main)
                    if nb_as_opp >= 1:
                        return (110 + 10 * nb_as_opp, atout_ouv)
                    return "passe"
                else:  # 120 : demande l'As de la même couleur
                    if ("A", MEME_COULEUR[atout_ouv]) in main:
                        return (130, atout_ouv)
                    return "passe"

            # 3. 2e tour de l'ouvreur après réponse positive du partenaire
            if j_ouv == joueur and val_ouv in (110, 120) and contrat["atout"] == atout_ouv and contrat["dernier_encherisseur"] == partenaire:
                if val_ouv == 120 and contrat["valeur"] == 130:
                    return (regles["valeur_capot"], atout_ouv)
                if val_ouv == 110:
                    nb_as_promis = (contrat["valeur"] - 110) // 10
                    manque_opp = sum(
                        1 for c in COULEURS_OPPOSEES[atout_ouv]
                        if ("A", c) not in main and any(x[1] == c for x in main)
                    )
                    if nb_as_promis >= manque_opp:
                        return (regles["valeur_capot"], atout_ouv)
                return "passe"

        return super().annoncer(main, joueur, contrat, regles)


def _distribuer(rng):
    paquet = [(r, c) for c in COULEURS for r in RANGS]
    rng.shuffle(paquet)
    return [paquet[i * 8:(i + 1) * 8] for i in range(4)]


def _jouer_manche_complete(mains, donneur, joueurs, regles):
    for j in joueurs:
        j.historique = []
        j.encheres = []
        j.belote_declaree = None
    contrat = phase_annonces([m[:] for m in mains], donneur, joueurs, regles, afficher=False)
    if contrat is None:
        return [0, 0], None, False
    belote = equipe_belote(mains, contrat["atout"])
    pts_eq, plis_eq, der_eq = _jouer_manche_avec_der(
        [m[:] for m in mains], contrat, (donneur + 1) % 4, joueurs, regles, afficher=False
    )
    scores, reussi = decompte(contrat, pts_eq, plis_eq, belote, regles, der_equipe=der_eq)
    return scores, contrat, reussi


def _worker_duel(args):
    cls_name, start, count, seed_base, regles = args
    torch.set_num_threads(1)
    cls_a = BotTaxe100 if cls_name == "taxe" else BotConvCapot
    bots_a = [cls_a(), cls_a()]
    bots_b = [JoueurIA_V2(), JoueurIA_V2()]

    diffs = []
    capots_a = capots_a_ok = 0
    capots_b = capots_b_ok = 0
    for i in range(start, start + count):
        mains = _distribuer(random.Random(seed_base + i))
        donneur = i % 4

        # Aller : A en 0/2, B en 1/3
        s1, c1, r1 = _jouer_manche_complete(mains, donneur, [bots_a[0], bots_b[0], bots_a[1], bots_b[1]], regles)
        # Retour : B en 0/2, A en 1/3
        s2, c2, r2 = _jouer_manche_complete(mains, donneur, [bots_b[0], bots_a[0], bots_b[1], bots_a[1]], regles)

        if c1 and c1["capot"]:
            if c1["joueur"] % 2 == 0:
                capots_a += 1; capots_a_ok += int(r1)
            else:
                capots_b += 1; capots_b_ok += int(r1)
        if c2 and c2["capot"]:
            if c2["joueur"] % 2 == 1:
                capots_a += 1; capots_a_ok += int(r2)
            else:
                capots_b += 1; capots_b_ok += int(r2)

        diff = ((s1[0] - s1[1]) + (s2[1] - s2[0])) / 2.0
        diffs.append(diff)

    return diffs, capots_a, capots_a_ok, capots_b, capots_b_ok


def lancer_duel(titre, cls_name, regles, nb_donnes=3000, seed_base=140000):
    t0 = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    chunk = nb_donnes // n_workers
    tasks = [(cls_name, i * chunk, chunk, seed_base, regles) for i in range(n_workers)]

    diffs = []
    ca = ca_ok = cb = cb_ok = 0
    with mp.Pool(n_workers) as pool:
        for d, a1, a2, b1, b2 in pool.map(_worker_duel, tasks):
            diffs.extend(d)
            ca += a1; ca_ok += a2; cb += b1; cb_ok += b2

    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    ci95 = 1.96 * math.sqrt(var / n)
    w = sum(1 for x in diffs if x > 0)
    l = sum(1 for x in diffs if x < 0)
    d = n - w - l
    dt = time.perf_counter() - t0
    print(f"\n=== {titre} ({n} donnes miroir, {dt:.1f} s) ===")
    print(f"  Marque nette A : {mean:+.2f} ± {ci95:.2f} pts  |  W/L/D = {w}/{l}/{d}")
    print(f"  Capots annoncés A : {ca} (réussis: {ca_ok})  |  B : {cb} (réussis: {cb_ok})")


if __name__ == "__main__":
    lancer_duel("DUEL 1 — Taxe 100 seule vs V2 (STANDARD)", "taxe", REGLES_STANDARD)
    lancer_duel("DUEL 2 — Convention Capot 110/120 vs V2 (STANDARD)", "conv", REGLES_STANDARD)
    lancer_duel("DUEL 3 — Taxe 100 seule vs V2 (FFB)", "taxe", VARIANTE_POINTS_FAITS)
    lancer_duel("DUEL 4 — Convention Capot 110/120 vs V2 (FFB)", "conv", VARIANTE_POINTS_FAITS)
