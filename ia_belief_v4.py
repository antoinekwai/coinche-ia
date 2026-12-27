"""
Belief v4 : Modele bayésien autorégressif sur les 32 cartes (V11 - Pilier A).
Capture les corrélations intra-main (longueur d'atout, chicanes, Belote, As)
avec légalité 100 % garantie par Condition de Hall à chaque étape.
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from moteur import COULEURS, RANGS
from contraintes_jeu import deduire_contraintes, _hall_feasible
from ia_belief_v2 import (
    encoder_belief_v2,
    _canonicalize_forbidden,
    _merge_history_and_pli,
    _filtrer_pool_encheres,
)

# Ordre autorégressif canonique (atout = couleur 0) :
# 1) 8 atouts : V, 9, A, 10, R, D, 8, 7
# 2) 3 As hors atout, puis 3 Dix hors atout
# 3) Petites cartes hors atout couleur par couleur : R, D, V, 9, 8, 7
_ORDRE_ATOUT = [4, 2, 7, 3, 6, 5, 1, 0]
_ORDRE_PETITES = [6, 5, 4, 2, 1, 0]

ORDRE_CANON = (
    [0 * 8 + r for r in _ORDRE_ATOUT]
    + [c * 8 + 7 for c in (1, 2, 3)]
    + [c * 8 + 3 for c in (1, 2, 3)]
    + [c * 8 + r for c in (1, 2, 3) for r in _ORDRE_PETITES]
)
assert len(ORDRE_CANON) == 32 and len(set(ORDRE_CANON)) == 32

ORDRE_SUIT = [c // 8 for c in ORDRE_CANON]
ORDRE_CANON_T = torch.tensor(ORDRE_CANON, dtype=torch.long)
ORDRE_SUIT_T = torch.tensor(ORDRE_SUIT, dtype=torch.long)


class ModeleBeliefV4(nn.Module):
    """Encodeur contexte (606 -> 192) + GRU causal 2 couches sur les 32 cartes."""

    def __init__(self, dim_in: int = 606, dim_ctx: int = 192, dim_h: int = 192, dropout: float = 0.1):
        super().__init__()
        self.dim_ctx = dim_ctx
        self.dim_h = dim_h

        self.ctx_encoder = nn.Sequential(
            nn.Linear(dim_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, dim_ctx),
            nn.LayerNorm(dim_ctx),
            nn.GELU(),
        )
        self.card_emb = nn.Embedding(32, 32)
        # Entrée par étape t :
        #   card_emb (32) + mask_valide (3) + is_unknown (1)
        #   + assign_prev (4 : joueurs 0,1,2 ou connue/début)
        #   + cum_total_prev (3) + cum_suit_prev (3) + cap_rest_prev (3)
        #   + ctx (dim_ctx)
        dim_step = 32 + 3 + 1 + 4 + 3 + 3 + 3 + dim_ctx
        self.step_proj = nn.Sequential(
            nn.Linear(dim_step, dim_h),
            nn.LayerNorm(dim_h),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=dim_h,
            hidden_size=dim_h,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(dim_h, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )
        self.register_buffer("ordre_idx", ORDRE_CANON_T.clone())
        self.register_buffer("ordre_suit", ORDRE_SUIT_T.clone())

    def encode_context(self, x: torch.Tensor) -> torch.Tensor:
        return self.ctx_encoder(x)

    def forward_teacher_forcing(
        self,
        x: torch.Tensor,
        mask_valide_canon: torch.Tensor,
        y_canon: torch.Tensor,
    ) -> torch.Tensor:
        """
        Entraînement 100 % vectorisé (1 passe forward par batch).
        Retourne logits_ord de forme (B, 32, 3) dans l'ordre ORDRE_CANON.
        """
        B = x.shape[0]
        device = x.device
        idx = self.ordre_idx  # (32,)
        suits = self.ordre_suit  # (32,)

        ctx = self.ctx_encoder(x)  # (B, dim_ctx)
        mask_ord = mask_valide_canon[:, idx, :].float()  # (B, 32, 3)
        y_ord = y_canon[:, idx].long()  # (B, 32) valeurs dans {-1, 0, 1, 2}
        is_unk = (y_ord >= 0).float().unsqueeze(-1)  # (B, 32, 1)

        # Capacités totales par joueur caché (connu en partie réelle)
        total_cap = torch.stack([(y_canon == p).sum(dim=1) for p in range(3)], dim=-1).float()  # (B, 3)

        # Assignation courante en one-hot (B, 32, 4) : 0,1,2 = joueur, 3 = carte connue
        y_cls = torch.where(y_ord >= 0, y_ord, torch.full_like(y_ord, 3))
        assign_cur = F.one_hot(y_cls, num_classes=4).float()  # (B, 32, 4)

        # Décalage causal à droite de 1 pas (avant de prédire la carte t)
        assign_prev = torch.zeros_like(assign_cur)
        assign_prev[:, 1:, :] = assign_cur[:, :-1, :]

        # Comptes cumulatifs totaux avant l'étape t
        assign_players_prev = assign_prev[:, :, :3]  # (B, 32, 3)
        cum_total_prev = torch.cumsum(assign_players_prev, dim=1)  # (B, 32, 3)
        cap_rest_prev = (total_cap.unsqueeze(1) - cum_total_prev).clamp(min=0.0) / 8.0

        # Comptes cumulatifs dans la couleur de la carte t avant l'étape t
        suit_oh = F.one_hot(suits, num_classes=4).float()  # (32, 4)
        # (B, 32, 4, 3) -> cumsum sur dim=1 -> sélection de la couleur de chaque pas t
        assign_by_suit_prev = torch.zeros(B, 32, 4, 3, device=device)
        assign_by_suit_prev[:, 1:, :, :] = (
            assign_cur[:, :-1, :3].unsqueeze(2) * suit_oh[:-1].unsqueeze(0).unsqueeze(-1)
        )
        cum_by_suit = torch.cumsum(assign_by_suit_prev, dim=1)  # (B, 32, 4, 3)
        cum_suit_prev = (cum_by_suit * suit_oh.unsqueeze(0).unsqueeze(-1)).sum(dim=2)  # (B, 32, 3)

        card_e = self.card_emb(idx).unsqueeze(0).expand(B, -1, -1)  # (B, 32, 32)
        ctx_exp = ctx.unsqueeze(1).expand(-1, 32, -1)  # (B, 32, dim_ctx)

        step_in = torch.cat(
            [
                card_e,
                mask_ord,
                is_unk,
                assign_prev,
                cum_total_prev / 8.0,
                cum_suit_prev / 8.0,
                cap_rest_prev,
                ctx_exp,
            ],
            dim=-1,
        )
        h_in = self.step_proj(step_in)
        out, _ = self.gru(h_in)
        return self.head(out)  # (B, 32, 3)

    @torch.no_grad()
    def step(
        self,
        t: int,
        ctx_batch: torch.Tensor,
        mask_t: torch.Tensor,
        is_unk_t: torch.Tensor,
        assign_prev: torch.Tensor,
        cum_total_prev: torch.Tensor,
        cum_suit_prev: torch.Tensor,
        cap_rest_prev: torch.Tensor,
        h_state: torch.Tensor | None,
    ):
        """1 étape autorégressive sur un batch de M mondes."""
        M = ctx_batch.shape[0]
        card_id = self.ordre_idx[t]
        card_e = self.card_emb(card_id).unsqueeze(0).expand(M, -1)
        step_in = torch.cat(
            [
                card_e,
                mask_t,
                is_unk_t,
                assign_prev,
                cum_total_prev / 8.0,
                cum_suit_prev / 8.0,
                cap_rest_prev / 8.0,
                ctx_batch,
            ],
            dim=-1,
        )
        h_in = self.step_proj(step_in).unsqueeze(1)  # (M, 1, dim_h)
        out, h_next = self.gru(h_in, h_state)
        logits = self.head(out.squeeze(1))  # (M, 3)
        return logits, h_next


class DetecteurBeliefV4:
    """Singleton léger chargeant ia_belief_v4.pt sur CPU pour l'inférence."""

    _cache = {}

    def __init__(self, fichier: str | None = None):
        if fichier is None:
            fichier = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ia_belief_v4.pt")
        self.fichier = fichier
        if fichier not in self._cache:
            ckpt = torch.load(fichier, map_location="cpu", weights_only=False)
            model = ModeleBeliefV4(
                dim_in=ckpt.get("dim_in", 606),
                dim_ctx=ckpt.get("dim_ctx", 192),
                dim_h=ckpt.get("dim_h", 192),
                dropout=0.0,
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._cache[fichier] = model
        self.model: ModeleBeliefV4 = self._cache[fichier]

    @torch.inference_mode()
    def generer_mondes(
        self,
        main,
        joueur: int,
        pli,
        historique,
        encheres,
        contrat,
        regles,
        nb_mondes: int = 40,
        temperature: float = 1.0,
    ):
        """
        Génère `nb_mondes` mondes 100 % légaux par tirage autorégressif
        avec vérification de la Condition de Hall à chaque carte inconnue.
        """
        atout = contrat["atout"]
        atout_idx = COULEURS.index(atout)
        hist_complet = _merge_history_and_pli(historique, pli)

        interdit, capacities = deduire_contraintes(main, joueur, hist_complet, atout, regles)
        features = encoder_belief_v2(
            main, pli, historique, encheres, contrat, joueur, regles, interdit=interdit
        )

        # Canonisation de l'interdit : (3, 32) -> mask_valide (32, 3)
        interdit_canon = _canonicalize_forbidden(interdit, atout_idx)
        mask_valide_canon = ~np.transpose(interdit_canon, (1, 0))  # (32, 3) bool

        # Cartes connues (main du joueur + cartes déjà jouées) en index canonique
        connues_canon = set()
        for r, c in main:
            c_canon = (COULEURS.index(c) - atout_idx) % 4
            connues_canon.add(c_canon * 8 + RANGS.index(r))
        for _, (r, c) in hist_complet:
            c_canon = (COULEURS.index(c) - atout_idx) % 4
            connues_canon.add(c_canon * 8 + RANGS.index(r))

        inconnues_ord = [c for c in ORDRE_CANON if c not in connues_canon]
        # Pré-calcul des masques bitmask par carte canonique pour Hall
        allowed_masks = [0] * 32
        for c in range(32):
            m_bits = 0
            for p in range(3):
                if mask_valide_canon[c, p]:
                    m_bits |= (1 << p)
            allowed_masks[c] = m_bits

        # Encodage contexte UNE seule fois
        x_t = torch.from_numpy(features.astype(np.float32)).unsqueeze(0)
        ctx_one = self.model.encode_context(x_t)  # (1, dim_ctx)
        M = nb_mondes
        ctx_batch = ctx_one.expand(M, -1)

        # Tenseurs de travail pré-alloués (aucune allocation dans la boucle t)
        mask_all = torch.from_numpy(mask_valide_canon.astype(np.float32))  # (32, 3)
        unk_flag = (torch.zeros(M, 1), torch.ones(M, 1))
        assign_prev = torch.zeros(M, 4, dtype=torch.float32)
        cum_total = torch.zeros(M, 3, dtype=torch.float32)
        cum_suit = torch.zeros(M, 4, 3, dtype=torch.float32)
        cap_rest = torch.tensor(capacities, dtype=torch.float32).unsqueeze(0).expand(M, -1).clone()
        rows = torch.arange(M)
        h_state = None

        # État Python léger pour la vérification Hall par monde
        caps_py = [list(capacities) for _ in range(M)]
        assigns_py = [[[] for _ in range(3)] for _ in range(M)]

        # contraint_apres[k] : une carte de inconnues_ord[k:] a une interdiction active.
        # Sinon, tout candidat avec cap > 0 est légal (Hall trivialement satisfait).
        contraint_apres = [False] * (len(inconnues_ord) + 1)
        for k in range(len(inconnues_ord) - 1, -1, -1):
            contraint_apres[k] = contraint_apres[k + 1] or allowed_masks[inconnues_ord[k]] != 7

        unk_pos = 0
        for t in range(32):
            c_canon = ORDRE_CANON[t]
            suit_c = ORDRE_SUIT[t]
            is_unk = c_canon not in connues_canon

            logits, h_state = self.model.step(
                t=t,
                ctx_batch=ctx_batch,
                mask_t=mask_all[c_canon].expand(M, -1),
                is_unk_t=unk_flag[is_unk],
                assign_prev=assign_prev,
                cum_total_prev=cum_total,
                cum_suit_prev=cum_suit[:, suit_c, :],
                cap_rest_prev=cap_rest,
                h_state=h_state,
            )

            if not is_unk:
                assign_prev.zero_()
                assign_prev[:, 3] = 1.0
                continue

            unk_pos += 1
            verifier_hall = contraint_apres[unk_pos]
            remaining_cards = inconnues_ord[unk_pos:]
            if temperature != 1.0:
                logits = logits / temperature
            probs = F.softmax(logits, dim=-1).tolist()

            # Décanonisation de la carte courante
            real_suit = (suit_c + atout_idx) % 4
            real_card = (RANGS[c_canon % 8], COULEURS[real_suit])
            mask_c_bits = allowed_masks[c_canon]
            joueurs_ok = [p for p in range(3) if mask_c_bits & (1 << p)]

            choisis = []
            for m in range(M):
                cap_m = caps_py[m]
                # Candidats basiques : autorisé par interdit ET capacité > 0
                cands = [p for p in joueurs_ok if cap_m[p] > 0]
                if len(cands) == 1:
                    chosen = cands[0]
                else:
                    valid_cands = cands
                    if verifier_hall:
                        # Vérification Hall exacte si plusieurs candidats
                        valid_cands = []
                        for p in cands:
                            cap_m[p] -= 1
                            if _hall_feasible(remaining_cards, cap_m, allowed_masks):
                                valid_cands.append(p)
                            cap_m[p] += 1
                        if not valid_cands:
                            valid_cands = cands
                    if len(valid_cands) == 1:
                        chosen = valid_cands[0]
                    else:
                        pm = probs[m]
                        w = [pm[p] for p in valid_cands]
                        s = sum(w)
                        if s <= 0.0:
                            chosen = random.choice(valid_cands)
                        else:
                            r_u = random.random() * s
                            acc = 0.0
                            chosen = valid_cands[-1]
                            for p, wp in zip(valid_cands, w):
                                acc += wp
                                if r_u <= acc:
                                    chosen = p
                                    break

                cap_m[chosen] -= 1
                assigns_py[m][chosen].append(real_card)
                choisis.append(chosen)

            # Mise à jour vectorisée de l'état tensoriel
            ch = torch.tensor(choisis)
            assign_prev.zero_()
            assign_prev[rows, ch] = 1.0
            cum_total[rows, ch] += 1.0
            cum_suit[rows, suit_c, ch] += 1.0
            cap_rest[rows, ch] -= 1.0

        # Construction des M mondes au format attendu : liste de 4 mains restantes
        mondes = []
        main_copy = list(main)
        for m in range(M):
            monde = [None, None, None, None]
            monde[joueur] = list(main_copy)
            for rel in range(3):
                monde[(joueur + 1 + rel) % 4] = assigns_py[m][rel]
            mondes.append(monde)
        return mondes


def imaginer_belief_v4(
    main,
    joueur: int,
    pli,
    historique,
    encheres,
    contrat,
    regles,
    nb_mondes: int = 40,
    facteur_pool: int = 1,
    tolerance: float = 0.15,
    fichier_belief_v4: str | None = None,
):
    """
    Point d'entrée compatible avec imaginer_hybride_v5.
    - Si facteur_pool == 1 : tirage autorégressif pur (très rapide, ~5 ms).
    - Si facteur_pool > 1  : génère un pool puis applique le filtrage d'enchères
      gradué (Importance Sampling) de imaginer_hybride_v5.
    """
    det = DetecteurBeliefV4(fichier_belief_v4)
    if facteur_pool <= 1 or not encheres:
        return det.generer_mondes(
            main, joueur, pli, historique, encheres, contrat, regles, nb_mondes=nb_mondes
        )

    # Mode hybride : pool autorégressif légal, puis filtrage d'enchères identique à V10
    # (mondes exacts, sinon Importance Sampling + distance graduée).
    pool = det.generer_mondes(
        main, joueur, pli, historique, encheres, contrat, regles, nb_mondes=nb_mondes * facteur_pool
    )
    return _filtrer_pool_encheres(
        pool, encheres, _merge_history_and_pli(historique, pli), regles, nb_mondes, tolerance
    )
