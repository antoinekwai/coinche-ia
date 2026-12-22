"""
test_encheres_capot_v2.py
Test en duplicate (5 000 donnes miroir, Standard + FFB) de 3 variantes Enchères 2.0 (Capot) :
  - Variante A : Dialogue au 2e tour seul (sondage +10 -> réponse As d'atout ou As-10 -> Capot)
  - Variante B : Convention 110 (As opposés) / 120 (As même couleur) STRICTE (0 perdante restante)
  - Variante C : Combinaison A + B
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


def _analyser_main_capot(main, atout):
    """
    Analyse stricte d'une main pour le Capot dans `atout`.
    Retourne None si la tenue d'atout est insuffisante, sinon un dict précis :
      - nb_atouts, a_as_atout
      - couleurs_manque_as : liste des couleurs extérieures non chicanes où l'As manque
      - perdantes_hors_as : nb de cartes perdantes qui restent MÊME SI le partenaire a l'As
                            (ex: un 2e petit dans une couleur sans As ni 10, ou un R/D derrière un As sans 10)
    """
    if ("V", atout) not in main or ("9", atout) not in main:
        return None
    atouts = [r for r, c in main if c == atout]
    nb_atouts = len(atouts)
    a_as_atout = "A" in atouts
    # Exige au moins 5 atouts, ou 4 atouts avec l'As (ou V-9-10-x)
    if nb_atouts < 4:
        return None
    if nb_atouts == 4 and not a_as_atout and "10" not in atouts:
        return None

    couleurs_manque_as = []
    perdantes_hors_as = 0
    for coul in COULEURS:
        if coul == atout:
            continue
        rangs = [r for r, c in main if c == coul]
        if not rangs:
            continue
        if "A" in rangs:
            # A seul ou A-10 : 0 perdante ; A-x (sans 10) : 1 perdante potentielle (le 10)
            if len(rangs) == 1:
                pass
            elif len(rangs) == 2 and "10" in rangs:
                pass
            elif len(rangs) == 3 and "10" in rangs and "R" in rangs:
                pass
            else:
                perdantes_hors_as += len(rangs) - (2 if "10" in rangs else 1)
        else:
            couleurs_manque_as.append(coul)
            # Sans l'As : si on a 1 carte (ou 10-x), l'As du partenaire couvre la 1re ;
            # s'il y a 2+ cartes sans le 10, il reste au moins 1 perdante même avec l'As chez le partenaire !
            if len(rangs) >= 2:
                perdantes_hors_as += (len(rangs) - 1) if "10" not in rangs else (len(rangs) - 2)

    return {
        "nb_atouts": nb_atouts,
        "a_as_atout": a_as_atout,
        "couleurs_manque_as": couleurs_manque_as,
        "perdantes_hors_as": perdantes_hors_as,
    }


def _est_silence_adverse(encheres, camp):
    for j, d in encheres:
        if j % 2 != camp and d != "passe":
            return False
    return True


def _premiere_ouverture(encheres):
    for j, d in encheres:
        if isinstance(d, tuple):
            return j, d[0], d[1]
    return None


class BotCapotV2(JoueurIA_V2):
    def __init__(self, mode="A"):
        super().__init__()
        self.mode = mode  # "A" (dialogue 2e tour), "B" (110/120 strict), "C" (A+B)
        self.nom = f"Bot-Capot-{mode}"

    def _detecter_110_120_strict(self, main):
        """Convention 110/120 stricte : 0 perdante hors As manquant, tenue d'atout béton."""
        for atout in COULEURS:
            info = _analyser_main_capot(main, atout)
            if info is None:
                continue
            # Exige 0 perdante résiduelle hors As manquant, et au moins 5 atouts ou As d'atout
            if info["perdantes_hors_as"] > 0:
                continue
            if info["nb_atouts"] == 4 and not info["a_as_atout"]:
                continue

            manque = info["couleurs_manque_as"]
            c_meme = MEME_COULEUR[atout]
            c_opps = COULEURS_OPPOSEES[atout]

            # 120 : il ne manque STRICTEMENT que l'As de la même couleur
            if manque == [c_meme]:
                return (120, atout)
            # 110 : il ne manque STRICTEMENT que 1 ou 2 As de couleurs opposées
            if len(manque) in (1, 2) and all(c in c_opps for c in manque):
                return (110, atout)
        return None

    def annoncer(self, main, joueur, contrat, regles):
        use_dialogue = self.mode in ("A", "C")
        use_110_120 = self.mode in ("B", "C")
        camp = joueur % 2
        partenaire = (joueur + 2) % 4

        # --- 1. OUVERTURE (personne n'a encore parlé) ---
        if contrat is None:
            if use_110_120:
                dem = self._detecter_110_120_strict(main)
                if dem is not None:
                    return dem
                dec = super().annoncer(main, joueur, contrat, regles)
                if isinstance(dec, tuple) and dec[0] in (110, 120):
                    return (100, dec[1])
                return dec
            return super().annoncer(main, joueur, contrat, regles)

        # Les dialogues Capot ne s'activent qu'en silence adverse
        if not _est_silence_adverse(self.encheres, camp):
            return super().annoncer(main, joueur, contrat, regles)

        ouv = _premiere_ouverture(self.encheres)
        if ouv is None:
            return super().annoncer(main, joueur, contrat, regles)
        j_ouv, val_ouv, atout_ouv = ouv
        if contrat["atout"] != atout_ouv or contrat["capot"]:
            return super().annoncer(main, joueur, contrat, regles)

        # Compter combien d'annonces (non passe) notre camp a déjà faites
        annonces_camp = [(j, d[0]) for j, d in self.encheres if j % 2 == camp and isinstance(d, tuple)]

        # --- 2. CONVENTION 110 / 120 STRICTE (Modes B et C) ---
        if use_110_120 and val_ouv in (110, 120):
            # Réponse du partenaire (2e annonce du camp)
            if len(annonces_camp) == 1 and j_ouv == partenaire:
                if val_ouv == 110:
                    nb_as_opp = sum(1 for c in COULEURS_OPPOSEES[atout_ouv] if ("A", c) in main)
                    return (110 + 10 * nb_as_opp, atout_ouv) if nb_as_opp >= 1 else "passe"
                else:  # 120
                    return (130, atout_ouv) if ("A", MEME_COULEUR[atout_ouv]) in main else "passe"

            # Conclusion de l'ouvreur (3e annonce du camp)
            if len(annonces_camp) == 2 and j_ouv == joueur:
                info = _analyser_main_capot(main, atout_ouv)
                if info and info["perdantes_hors_as"] == 0:
                    if val_ouv == 120 and contrat["valeur"] == 130:
                        return (regles["valeur_capot"], atout_ouv)
                    if val_ouv == 110:
                        nb_as_promis = (contrat["valeur"] - 110) // 10
                        if nb_as_promis >= len(info["couleurs_manque_as"]):
                            return (regles["valeur_capot"], atout_ouv)
                return "passe"

        # --- 3. DIALOGUE AU 2e TOUR (Modes A et C) ---
        if use_dialogue:
            # Tour 2 de l'ouvreur (après 1er soutien du partenaire : ex 100 -> 110 -> ?)
            if len(annonces_camp) == 2 and j_ouv == joueur and annonces_camp[1][0] == partenaire:
                val_soutien = annonces_camp[1][1]
                nb_as_promis = (val_soutien - val_ouv) // 10
                info = _analyser_main_capot(main, atout_ouv)
                if info is not None and nb_as_promis >= 1:
                    as_encore_manquants = max(0, len(info["couleurs_manque_as"]) - nb_as_promis)
                    # Cas 1 : déjà 0 perdante et 0 As manquant (avec As d'atout ou 5+ atouts) -> Capot direct !
                    if as_encore_manquants == 0 and info["perdantes_hors_as"] == 0:
                        if info["a_as_atout"] or info["nb_atouts"] >= 5:
                            return (regles["valeur_capot"], atout_ouv)
                    # Cas 2 : exactement 1 incertitude (soit l'As d'atout avec 4 atouts, soit 1 perdante hors As) -> Sondage +10 !
                    incertitudes = (0 if info["a_as_atout"] or info["nb_atouts"] >= 5 else 1) + info["perdantes_hors_as"]
                    if as_encore_manquants == 0 and incertitudes == 1 and val_soutien + 10 <= regles["annonce_max"]:
                        return (val_soutien + 10, atout_ouv)

            # Réponse du partenaire au sondage +10 (4e annonce du camp : ex 100 -> 110 -> 120 -> ?)
            if len(annonces_camp) == 3 and j_ouv == partenaire and annonces_camp[2][0] == partenaire:
                a_as_atout = ("A", atout_ouv) in main
                a_as_10_ext = any(
                    c != atout_ouv and ("A", c) in main and ("10", c) in main
                    for c in COULEURS
                )
                val_sondage = annonces_camp[2][1]
                if (a_as_atout or a_as_10_ext) and val_sondage + 10 <= regles["annonce_max"]:
                    return (val_sondage + 10, atout_ouv)
                return "passe"

            # Conclusion de l'ouvreur après réponse positive au sondage (5e annonce : -> Capot !)
            if len(annonces_camp) == 4 and j_ouv == joueur and annonces_camp[3][0] == partenaire:
                return (regles["valeur_capot"], atout_ouv)

        return super().annoncer(main, joueur, contrat, regles)


def _distribuer(rng):
    paquet = [(r, c) for c in COULEURS for r in RANGS]
    rng.shuffle(paquet)
    return [paquet[i * 8:(i + 1) * 8] for i in range(4)]


def _jouer_manche(mains, donneur, joueurs, regles):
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


def _worker(args):
    mode, start, count, seed_base, regles = args
    torch.set_num_threads(1)
    bots_a = [BotCapotV2(mode), BotCapotV2(mode)]
    bots_b = [JoueurIA_V2(), JoueurIA_V2()]

    diffs = []
    ca = ca_ok = cb = cb_ok = 0
    for i in range(start, start + count):
        mains = _distribuer(random.Random(seed_base + i))
        donneur = i % 4
        s1, c1, r1 = _jouer_manche(mains, donneur, [bots_a[0], bots_b[0], bots_a[1], bots_b[1]], regles)
        s2, c2, r2 = _jouer_manche(mains, donneur, [bots_b[0], bots_a[0], bots_b[1], bots_a[1]], regles)
        if c1 and c1["capot"]:
            if c1["joueur"] % 2 == 0:
                ca += 1; ca_ok += int(r1)
            else:
                cb += 1; cb_ok += int(r1)
        if c2 and c2["capot"]:
            if c2["joueur"] % 2 == 1:
                ca += 1; ca_ok += int(r2)
            else:
                cb += 1; cb_ok += int(r2)
        diffs.append(((s1[0] - s1[1]) + (s2[1] - s2[0])) / 2.0)
    return diffs, ca, ca_ok, cb, cb_ok


def lancer_duel(titre, mode, regles, nb_donnes=5000, seed_base=150000):
    t0 = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    chunk = nb_donnes // n_workers
    tasks = [(mode, i * chunk, chunk, seed_base, regles) for i in range(n_workers)]

    diffs = []
    ca = ca_ok = cb = cb_ok = 0
    with mp.Pool(n_workers) as pool:
        for d, a1, a2, b1, b2 in pool.map(_worker, tasks):
            diffs.extend(d)
            ca += a1; ca_ok += a2; cb += b1; cb_ok += b2

    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    ci95 = 1.96 * math.sqrt(var / n)
    w = sum(1 for x in diffs if x > 0)
    l = sum(1 for x in diffs if x < 0)
    d = n - w - l
    taux = f"{100 * ca_ok / ca:.1f} %" if ca else "n/a"
    print(
        f"{titre:<42} | {mean:+6.2f} ± {ci95:4.2f} pts | W/L/D {w:3d}/{l:3d}/{d:4d} "
        f"| Capots A: {ca:3d} (réussis {ca_ok:3d} = {taux}) | {time.perf_counter()-t0:.1f}s"
    )


if __name__ == "__main__":
    print("=== BENCHMARK ENCHÈRES 2.0 (CAPOT) — 5 000 DONNES MIROIR ===")
    for nom_bar, regles in [("STANDARD", REGLES_STANDARD), ("FFB", VARIANTE_POINTS_FAITS)]:
        print(f"\n--- Barème {nom_bar} ---")
        lancer_duel(f"Var A (Dialogue 2e tour seul) [{nom_bar}]", "A", regles)
        lancer_duel(f"Var B (110/120 strict seul)   [{nom_bar}]", "B", regles)
        lancer_duel(f"Var C (Combinaison A + B)     [{nom_bar}]", "C", regles)
