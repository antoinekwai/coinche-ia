"""
test_capot_tour2_v8.py
Teste le déclenchement de la simulation Capot V8 au 2e tour de l'ouvreur
(après soutien du partenaire à >= 110), vs V8 actuel, sur 2 000 donnes actives.
"""
import math
import multiprocessing as mp
import os
import random
import time
from collections import Counter

import torch

from bot_champion_v8 import BotChampionV8, _evaluer_contrat_v8
from ia_modele_v2 import JoueurIA_V2
from moteur import COULEURS, RANGS, decompte, equipe_belote
from partie import _jouer_manche_avec_der, phase_annonces
from regles import REGLES_STANDARD, VARIANTE_POINTS_FAITS


class BotV8CapotTour2(BotChampionV8):
    """Ajoute le test Capot au 2e tour de l'ouvreur quand le partenaire a soutenu à >= 110."""

    def __init__(self, seuil_capot=0.82, activer_tour2=True):
        super().__init__(
            nb_simulations=1, facteur_pool=1,
            nb_mondes_encheres=35, facteur_pool_encheres=4,
        )
        self.seuil_capot = seuil_capot
        self.activer_tour2 = activer_tour2
        self._v2_rapide = JoueurIA_V2()

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        self._v2_rapide.historique = list(self.historique)
        self._v2_rapide.encheres = list(self.encheres) if self.encheres else []
        self._v2_rapide.belote_declaree = self.belote_declaree
        return self._v2_rapide.jouer_carte(main, jouables, pli, contrat, joueur, regles)

    def annoncer(self, main, joueur, contrat, regles):
        dec = super().annoncer(main, joueur, contrat, regles)
        if not self.activer_tour2 or not regles.get("capot_autorise", True):
            return dec
        if contrat is not None and (contrat.get("capot") or contrat.get("coinche", 0) > 0):
            return dec

        # Identifier la couleur candidate au Capot (notre annonce >= 100, ou le contrat >= 100 de notre camp)
        atout = None
        val_ref = None
        if isinstance(dec, tuple) and dec[0] >= 100 and dec[0] < regles["valeur_capot"]:
            val_ref, atout = dec
        elif dec == "passe" and contrat is not None and contrat["joueur"] % 2 == joueur % 2 and contrat["valeur"] >= 100:
            val_ref, atout = contrat["valeur"], contrat["atout"]

        if atout is None:
            return dec

        atouts = [r for r, c in main if c == atout]
        if len(atouts) < 3 or ("V" not in atouts and "9" not in atouts):
            return dec

        seuil = 0.86 if regles.get("mode_score") != "contrat" else 0.82
        c_norm = {
            "valeur": val_ref, "atout": atout, "joueur": joueur,
            "dernier_encherisseur": joueur, "coinche": 0, "capot": False,
        }
        c_cap = dict(c_norm, valeur=regles["valeur_capot"], capot=True)
        _, m_norm = _evaluer_contrat_v8(
            main, joueur, self.encheres, c_norm, regles,
            nb_mondes=self.nb_mondes_encheres,
            facteur_pool=self.facteur_pool_encheres,
        )
        taux_cap, m_cap = _evaluer_contrat_v8(
            main, joueur, self.encheres, c_cap, regles,
            nb_mondes=self.nb_mondes_encheres,
            facteur_pool=self.facteur_pool_encheres,
        )
        if taux_cap >= seuil and m_cap > m_norm + 15.0:
            return (regles["valeur_capot"], atout)
        return dec


def _distribuer(rng):
    paquet = [(r, c) for c in COULEURS for r in RANGS]
    rng.shuffle(paquet)
    return [paquet[i * 8:(i + 1) * 8] for i in range(4)]


def _jouer(mains, donneur, joueurs, regles):
    for j in joueurs:
        j.historique = []
        j.encheres = []
        j.belote_declaree = None
    contrat = phase_annonces([m[:] for m in mains], donneur, joueurs, regles, afficher=False)
    if contrat is None:
        return [0, 0], None, False
    bel = equipe_belote(mains, contrat["atout"])
    pts, plis, der = _jouer_manche_avec_der(
        [m[:] for m in mains], contrat, (donneur + 1) % 4, joueurs, regles, afficher=False
    )
    scores, ok = decompte(contrat, pts, plis, bel, regles, der_equipe=der)
    return scores, contrat, ok


def _worker(args):
    start, count, seed_base, regles = args
    torch.set_num_threads(1)
    bots_a = [BotV8CapotTour2(activer_tour2=True), BotV8CapotTour2(activer_tour2=True)]
    bots_b = [BotV8CapotTour2(activer_tour2=False), BotV8CapotTour2(activer_tour2=False)]

    diffs = []
    st = Counter()
    for i in range(start, start + count):
        mains = _distribuer(random.Random(seed_base + i))
        donneur = i % 4
        s1, c1, r1 = _jouer(mains, donneur, [bots_a[0], bots_b[0], bots_a[1], bots_b[1]], regles)
        s2, c2, r2 = _jouer(mains, donneur, [bots_b[0], bots_a[0], bots_b[1], bots_a[1]], regles)
        for c, r, camp_a in ((c1, r1, 0), (c2, r2, 1)):
            if c and c["capot"]:
                if c["joueur"] % 2 == camp_a:
                    st["ca"] += 1; st["ca_ok"] += int(r)
                else:
                    st["cb"] += 1; st["cb_ok"] += int(r)
        diffs.append(((s1[0] - s1[1]) + (s2[1] - s2[0])) / 2.0)
    return diffs, st


def lancer(nom, regles, nb_donnes=1500, seed_base=170000):
    t0 = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    chunk = nb_donnes // n_workers
    tasks = [(i * chunk, chunk, seed_base, regles) for i in range(n_workers)]
    diffs = []
    st = Counter()
    with mp.Pool(n_workers) as pool:
        for d, s in pool.map(_worker, tasks):
            diffs.extend(d)
            st += s
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    ci95 = 1.96 * math.sqrt(var / n)
    w = sum(1 for x in diffs if x > 0)
    l = sum(1 for x in diffs if x < 0)
    ta = f"{100*st['ca_ok']/st['ca']:.1f} %" if st["ca"] else "n/a"
    tb = f"{100*st['cb_ok']/st['cb']:.1f} %" if st["cb"] else "n/a"
    print(f"\n=== CAPOT TOUR 2 V8 vs V8 ACTUEL — {nom} ({n} donnes miroir, {time.perf_counter()-t0:.1f}s) ===")
    print(f"  Marque nette A : {mean:+.2f} ± {ci95:.2f} pts | W/L/D = {w}/{l}/{n-w-l}")
    print(f"  Capots A (avec Tour 2) : {st['ca']} (réussis {st['ca_ok']} = {ta}) | B (actuel) : {st['cb']} (réussis {st['cb_ok']} = {tb})")


if __name__ == "__main__":
    lancer("STANDARD", REGLES_STANDARD)
    lancer("FFB", VARIANTE_POINTS_FAITS)
