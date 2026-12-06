"""V8 auction decisions evaluated with closed-card V2 rollouts."""

from __future__ import annotations

from statistics import mean

from detective_hybride import imaginer_hybride_v4
from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2
from moteur import cartes_jouables, decompte, equipe_belote, gagnant_pli, points
from partie import annonce_valide, premier_declarant_couleur


def _evaluer_contrat_mc(
    main,
    joueur,
    encheres,
    contrat_candidat,
    regles,
    nb_mondes=40,
    facteur_pool=4,
):
    """Return attack success rate and expected net score for ``joueur``'s team."""
    premier = encheres[0][0] if encheres else joueur
    mondes = imaginer_hybride_v4(
        main,
        joueur,
        [],
        encheres,
        contrat_candidat,
        regles,
        nb_mondes=nb_mondes,
        facteur_pool=facteur_pool,
    )
    if not mondes:
        raise RuntimeError("Le détective hybride n'a généré aucun monde.")

    joueurs_v2 = [JoueurIA_V2(fichier=FICHIER_V2_DEFAUT) for _ in range(4)]
    succes = []
    marques_nettes = []
    equipe_nous = joueur % 2
    atout = contrat_candidat["atout"]

    for monde in mondes:
        mains = [list(hand) for hand in monde]
        belote = equipe_belote(mains, atout)
        historique = []
        points_eq = [0, 0]
        plis_eq = [0, 0]
        der_equipe = None
        meneur = premier

        for numero_pli in range(8):
            pli = []
            for offset in range(4):
                acteur = (meneur + offset) % 4
                bot = joueurs_v2[acteur]
                bot.historique = historique
                bot.encheres = encheres
                bot.belote_declaree = None

                jouables = cartes_jouables(
                    mains[acteur], pli, atout, acteur, regles
                )
                carte = bot.jouer_carte(
                    mains[acteur], jouables, pli, contrat_candidat, acteur, regles
                )
                if carte not in jouables:
                    raise RuntimeError(
                        f"JoueurIA_V2 a proposé une carte illégale: {carte!r}"
                    )
                mains[acteur].remove(carte)
                pli.append((acteur, carte))
                historique.append((acteur, carte))

            gagnant = gagnant_pli(pli, atout)[0]
            equipe_gagnante = gagnant % 2
            plis_eq[equipe_gagnante] += 1
            points_eq[equipe_gagnante] += sum(
                points(carte, atout) for _, carte in pli
            )
            if numero_pli == 7:
                points_eq[equipe_gagnante] += regles["dix_de_der"]
                der_equipe = equipe_gagnante
            meneur = gagnant

        scores, reussi = decompte(
            contrat_candidat,
            points_eq,
            plis_eq,
            belote,
            regles,
            der_equipe=der_equipe,
        )
        succes.append(bool(reussi))
        marques_nettes.append(scores[equipe_nous] - scores[1 - equipe_nous])

    return mean(succes), mean(marques_nettes)


class MixinEncheresV8:
    """Auction-policy overlay that leaves ordinary 80–120 bids unchanged."""

    def __init__(
        self,
        *args,
        nb_mondes_eval=40,
        facteur_pool_eval=4,
        activer_veto_coinche=True,
        activer_coinche_opportuniste=True,
        activer_130_capot=True,
        activer_surcoinche=True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.nb_mondes_eval = nb_mondes_eval
        self.facteur_pool_eval = facteur_pool_eval
        self.activer_veto_coinche = activer_veto_coinche
        self.activer_coinche_opportuniste = activer_coinche_opportuniste
        self.activer_130_capot = activer_130_capot
        self.activer_surcoinche = activer_surcoinche

    def _evaluer(self, main, joueur, contrat, regles):
        return _evaluer_contrat_mc(
            main,
            joueur,
            list(getattr(self, "encheres", [])),
            contrat,
            regles,
            nb_mondes=self.nb_mondes_eval,
            facteur_pool=self.facteur_pool_eval,
        )

    def annoncer(self, main, joueur, contrat, regles):
        decision = super().annoncer(main, joueur, contrat, regles)

        if (
            self.activer_130_capot
            and isinstance(decision, tuple)
            and decision[0] >= 130
        ):
            valeur, atout = decision
            declarant = premier_declarant_couleur(
                getattr(self, "encheres", []), joueur, atout
            )
            candidat = {
                "valeur": valeur,
                "atout": atout,
                "joueur": declarant,
                "dernier_encherisseur": joueur,
                "coinche": 0,
                "capot": bool(
                    regles["capot_autorise"]
                    and valeur == regles["valeur_capot"]
                ),
            }
            taux_reussite, marque_nette = self._evaluer(
                main, joueur, candidat, regles
            )
            seuil = 0.80 if candidat["capot"] else 0.75
            if taux_reussite < seuil or marque_nette <= 0:
                repli = (120, atout)
                return repli if annonce_valide(repli, contrat, regles) else "passe"
            return decision

        if (
            decision == "coinche"
            and self.activer_veto_coinche
            and contrat is not None
            and contrat["joueur"] % 2 != joueur % 2
        ):
            taux_reussite, _ = self._evaluer(
                main, joueur, dict(contrat), regles
            )
            return "coinche" if 1.0 - taux_reussite >= 0.58 else "passe"

        if (
            decision == "passe"
            and self.activer_coinche_opportuniste
            and contrat is not None
            and contrat["joueur"] % 2 != joueur % 2
            and contrat["valeur"] >= 90
        ):
            atout = contrat["atout"]
            nb_atouts = sum(couleur == atout for _, couleur in main)
            nb_as = sum(rang == "A" and couleur != atout for rang, couleur in main)
            a_honneur_atout = ("V", atout) in main or ("9", atout) in main
            force_defensive = (
                (nb_atouts >= 2 and a_honneur_atout)
                or nb_atouts >= 3
                or nb_as >= 2
            )
            if force_defensive:
                taux_reussite, _ = self._evaluer(
                    main, joueur, dict(contrat), regles
                )
                if 1.0 - taux_reussite >= 0.68:
                    return "coinche"

        return decision

    def surcoincher(self, main, joueur, contrat, regles):
        if not self.activer_surcoinche:
            return super().surcoincher(main, joueur, contrat, regles)
        taux_reussite, _ = self._evaluer(
            main, joueur, dict(contrat), regles
        )
        return taux_reussite >= 0.82


class BotEncheresV8(MixinEncheresV8, JoueurIA_V2):
    """V8 bidding policy with V2 card play."""

    nom = "Bot Enchères V8 + IA V2"
