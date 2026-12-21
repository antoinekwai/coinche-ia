"""
audit_capot_v8.py
Mesure sur 2 000 donnes actives (Standard + FFB) :
1. Combien de Capots BotChampionV8 annonce déjà aujourd'hui et son % de réussite réel.
2. Combien de Capots supplémentaires débloquerait l'élargissement du filtre à V-9-A (3 atouts).
"""
import multiprocessing as mp
import os
import random
import time
from collections import Counter

import torch

from bot_champion_v8 import BotChampionV8
from ia_belief_v2 import imaginer_hybride_v5
from ia_modele_v2 import JoueurIA_V2
from moteur import COULEURS, RANGS, decompte, equipe_belote
from partie import _jouer_manche_avec_der, phase_annonces
from regles import REGLES_STANDARD, VARIANTE_POINTS_FAITS

_FAST_BOTS = None


class BotV8EncheresRapide(BotChampionV8):
    """Enchères exactes de BotChampionV8, jeu de la carte rapide V2 pour l'audit."""

    def __init__(self, nb_mondes_encheres=30, facteur_pool_encheres=3):
        super().__init__(
            nb_simulations=1,
            facteur_pool=1,
            nb_mondes_encheres=nb_mondes_encheres,
            facteur_pool_encheres=facteur_pool_encheres,
        )
        self._v2_rapide = JoueurIA_V2()

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        self._v2_rapide.historique = list(self.historique)
        self._v2_rapide.encheres = list(self.encheres) if self.encheres else []
        self._v2_rapide.belote_declaree = self.belote_declaree
        return self._v2_rapide.jouer_carte(main, jouables, pli, contrat, joueur, regles)


def _distribuer(rng):
    paquet = [(r, c) for c in COULEURS for r in RANGS]
    rng.shuffle(paquet)
    return [paquet[i * 8:(i + 1) * 8] for i in range(4)]


def _evaluer_v9a_capot(main, joueur, encheres, val_norm, atout, regles):
    """Teste si une main V-9-A (3 atouts) sur un contrat >=120 passerait le filtre Capot V8."""
    contrat_norm = {
        "valeur": val_norm, "atout": atout, "joueur": joueur,
        "dernier_encherisseur": joueur, "coinche": 0, "capot": False,
    }
    contrat_capot = dict(contrat_norm, valeur=regles["valeur_capot"], capot=True)
    mondes = imaginer_hybride_v5(
        main, joueur, [], [], encheres, contrat_norm, regles,
        nb_mondes=30, facteur_pool=3,
    )
    premier = encheres[0][0] if encheres else joueur
    eq = joueur % 2

    reussites_capot = 0
    somme_capot = 0.0
    somme_norm = 0.0
    for m_sim in mondes:
        bel = equipe_belote(m_sim, atout)
        for is_capot, c_obj in ((False, contrat_norm), (True, contrat_capot)):
            for b in _FAST_BOTS:
                b.historique = []
                b.encheres = list(encheres)
                b.belote_declaree = None
            pts, plis, der = _jouer_manche_avec_der(
                [h[:] for h in m_sim], c_obj, premier, _FAST_BOTS, regles, afficher=False
            )
            scores, ok = decompte(c_obj, pts, plis, bel, regles, der_equipe=der)
            net = scores[eq] - scores[1 - eq]
            if is_capot:
                reussites_capot += int(ok)
                somme_capot += net
            else:
                somme_norm += net

    n = len(mondes)
    taux = reussites_capot / n
    return taux >= 0.82 and (somme_capot / n) > (somme_norm / n) + 15.0


def _worker(args):
    global _FAST_BOTS
    start, count, seed_base, regles = args
    torch.set_num_threads(1)
    bots = [BotV8EncheresRapide() for _ in range(4)]
    _FAST_BOTS = [JoueurIA_V2() for _ in range(4)]

    st = Counter()
    actives = 0
    essai = 0
    while actives < count:
        mains = _distribuer(random.Random(seed_base + start * 1000 + essai))
        donneur = essai % 4
        essai += 1

        for b in bots:
            b.historique = []
            b.encheres = []
            b.belote_declaree = None
        contrat = phase_annonces([m[:] for m in mains], donneur, bots, regles, afficher=False)
        if contrat is None:
            continue
        actives += 1
        encheres = list(bots[(donneur + 1) % 4].encheres)
        bel = equipe_belote(mains, contrat["atout"])

        for b in bots:
            b.historique = []
            b.encheres = encheres
            b.belote_declaree = None
        pts, plis, der = _jouer_manche_avec_der(
            [m[:] for m in mains], contrat, (donneur + 1) % 4, bots, regles, afficher=False
        )
        _, reussi = decompte(contrat, pts, plis, bel, regles, der_equipe=der)
        att = contrat["joueur"] % 2
        capot_fait = (plis[att] == 8)

        if contrat["capot"]:
            st["capots_v8_annonces"] += 1
            st["capots_v8_reussis"] += int(reussi)
        else:
            if capot_fait:
                st["capots_non_annonces"] += 1
            # Vérifier l'angle mort V-9-A (exactement 3 atouts) sur un contrat >= 120
            if contrat["valeur"] >= 120 and contrat["coinche"] == 0:
                pr = contrat["joueur"]
                atout = contrat["atout"]
                m_pr = mains[pr]
                atouts_pr = [r for r, c in m_pr if c == atout]
                if len(atouts_pr) == 3 and all(r in atouts_pr for r in ("V", "9", "A")):
                    st["cas_v9a_120plus"] += 1
                    if _evaluer_v9a_capot(m_pr, pr, encheres, contrat["valeur"], atout, regles):
                        st["v9a_capots_detectes"] += 1
                        # Vérifier s'il réussit vraiment en mode Capot !
                        c_cap = dict(contrat, valeur=regles["valeur_capot"], capot=True)
                        for b in _FAST_BOTS:
                            b.historique = []
                            b.encheres = encheres
                            b.belote_declaree = None
                        _, plis_c, _ = _jouer_manche_avec_der(
                            [m[:] for m in mains], c_cap, (donneur + 1) % 4, _FAST_BOTS, regles, afficher=False
                        )
                        st["v9a_capots_reussis"] += int(plis_c[att] == 8)

    return st, actives


def lancer_audit(nom, regles, nb_donnes=2000, seed_base=160000):
    t0 = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    chunk = nb_donnes // n_workers
    tasks = [(i, chunk, seed_base, regles) for i in range(n_workers)]

    total = Counter()
    n = 0
    with mp.Pool(n_workers) as pool:
        for st, c in pool.map(_worker, tasks):
            total += st
            n += c

    ca = total["capots_v8_annonces"]
    cr = total["capots_v8_reussis"]
    taux = f"{100 * cr / ca:.1f} %" if ca else "n/a"
    va = total["v9a_capots_detectes"]
    vr = total["v9a_capots_reussis"]
    taux_v = f"{100 * vr / va:.1f} %" if va else "n/a"
    print(f"\n=== AUDIT CAPOT BotChampionV8 — {nom} ({n} donnes actives, {time.perf_counter()-t0:.1f} s) ===")
    print(f"  Capots annoncés par V8 actuel : {ca} ({100*ca/n:.2f} %) | réussis : {cr}/{ca} ({taux})")
    print(f"  Capots réalisés non annoncés  : {total['capots_non_annonces']} ({100*total['capots_non_annonces']/n:.2f} %)")
    print(f"  Cas V-9-A (3 atouts) à 120+   : {total['cas_v9a_120plus']} | capots débloqués : {va} (réussis : {vr}/{va} = {taux_v})")


if __name__ == "__main__":
    lancer_audit("STANDARD", REGLES_STANDARD)
    lancer_audit("FFB", VARIANTE_POINTS_FAITS)
