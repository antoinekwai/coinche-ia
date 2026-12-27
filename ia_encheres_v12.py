"""
V12 — Brique 1 : Ensemble de Q-Networks d'enchères (5 membres) avec borne inférieure
de confiance LCB (mu - lambda * sigma) pour éliminer le biais d'optimisme
et les hallucinations hors-distribution (ex: 120♣ sans Valet ni 9).
"""

import os
import numpy as np
import torch

from ia_encheres_pro import (
    JoueurEncheresPro,
    ModeleEncheresPro,
    encoder_enchere_pro,
)

_BASE = os.path.dirname(os.path.abspath(__file__))
FICHIER_ENSEMBLE_V12 = os.path.join(_BASE, "ia_encheres_v12_ens5.pt")

MARGE_SURCOINCHE_FFB = 140.0
MARGE_SURCOINCHE_STANDARD = 20.0


class _ChargeurEnsembleV12:
    _cache = {}

    @classmethod
    def charger(cls, fichier: str):
        if fichier not in cls._cache:
            ckpt = torch.load(fichier, map_location="cpu", weights_only=False)
            membres = []
            for sd in ckpt["members"]:
                m = ModeleEncheresPro()
                m.load_state_dict(sd)
                m.eval()
                membres.append(m)
            cls._cache[fichier] = membres
        return cls._cache[fichier]


class JoueurEncheresV12(JoueurEncheresPro):
    """
    Remplace le Q-Network unique par un ensemble de K=5 Q-Networks centrés
    avec pénalité d'incertitude LCB : score(a) = mu(a) - lambda_lcb * sigma(a).
    """

    def __init__(
        self,
        fichier_ensemble: str = FICHIER_ENSEMBLE_V12,
        fichier_v2: str = "ia_carte_v2_champion.pt",
        lambda_lcb: float = 1.0,
        marge_derogation_pts: float = 20.0,
        marge_surcoinche_pts: float | None = None,
        mode_score=None,
    ):
        super().__init__(
            fichier_encheres_pro=os.path.join(_BASE, "ia_encheres_pro_v2.pt"),
            fichier_v2=fichier_v2,
            marge_derogation_pts=marge_derogation_pts,
            mode_score=mode_score,
        )
        self.fichier_ensemble = fichier_ensemble
        self.lambda_lcb = float(lambda_lcb)
        self.marge_surcoinche_pts = marge_surcoinche_pts
        self.last_ensemble_stats = None  # (candidats, mu_pts, sigma_pts, lcb_pts)

    @torch.inference_mode()
    def _modele_decision(
        self, main, joueur, contrat, encheres, candidats, regles, decision_base
    ):
        features = encoder_enchere_pro(
            main, joueur, contrat, encheres, candidats, regles, decision_base=decision_base
        )
        x = torch.from_numpy(np.asarray(features, dtype=np.float32))
        membres = _ChargeurEnsembleV12.charger(self.fichier_ensemble)

        mode = self.mode_score or regles.get("mode_score", "contrat")
        use_ffb = mode != "contrat"

        preds = []
        for m in membres:
            s_std, s_ffb = m(x)
            s = (s_ffb if use_ffb else s_std).numpy().astype(np.float64)
            # Centrage par membre : sigma mesure le désaccord réel sur l'avantage relatif
            s = s - s.mean()
            preds.append(s)

        mat = np.stack(preds, axis=0)  # (K, N_cand)
        mu = mat.mean(axis=0)
        sigma = mat.std(axis=0)
        lcb = mu - self.lambda_lcb * sigma
        self.last_ensemble_stats = (list(candidats), mu * 100.0, sigma * 100.0, lcb * 100.0)
        return lcb.astype(np.float32)

    def surcoincher(self, main, joueur, contrat, regles):
        marge = self.marge_surcoinche_pts
        if marge is None:
            # Marge calibrée par barème : FFB (hors "contrat") 140, Standard 20.
            mode = self.mode_score or regles.get("mode_score", "contrat")
            marge = MARGE_SURCOINCHE_FFB if mode != "contrat" else MARGE_SURCOINCHE_STANDARD
        old = self.marge_derogation_pts
        self.marge_derogation_pts = marge
        try:
            return super().surcoincher(main, joueur, contrat, regles)
        finally:
            self.marge_derogation_pts = old
