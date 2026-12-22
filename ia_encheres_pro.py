"""Canonical competitive-auction features and the Enchères Pro policy."""

from functools import lru_cache
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn

from ia_modele_v2 import FICHIER_V2_DEFAUT, JoueurIA_V2
from ia_pli1_pro import _auction_summary
from moteur import COULEURS, RANGS
from partie import annonce_valide


_BASE_DIR = Path(__file__).resolve().parent
FICHIER_ENCHERES_PRO_DEFAUT = str(_BASE_DIR / "ia_encheres_pro.pt")
DIM_ENCHERES_PRO = 32 + 18 + 12 + 40 + 16

CAT_COMBAT = 0
CAT_DIALOGUE_CAPOT = 1
CAT_HAUT_PALIER = 2
CAT_COINCHE = 3
CAT_SURCOINCHE = 4
CATEGORIES_ENCHERES = {
    CAT_COMBAT: "combat",
    CAT_DIALOGUE_CAPOT: "dialogue_capot",
    CAT_HAUT_PALIER: "haut_palier",
    CAT_COINCHE: "coinche",
    CAT_SURCOINCHE: "surcoinche",
}


def _annonces_camp(encheres, joueur):
    return [
        (int(seat), decision)
        for seat, decision in encheres or []
        if seat % 2 == joueur % 2
        and isinstance(decision, tuple)
        and len(decision) == 2
    ]


def _adversaires_silencieux(encheres, joueur):
    return all(
        decision == "passe"
        for seat, decision in encheres or []
        if seat % 2 != joueur % 2
    )


def _reponse_sondage_capot(encheres, joueur, contrat):
    if contrat is None or not _adversaires_silencieux(encheres, joueur):
        return False
    bids = _annonces_camp(encheres, joueur)
    if len(bids) != 3:
        return False
    first, second, third = bids
    suit = contrat["atout"]
    return (
        first[0] == third[0] == (joueur + 2) % 4
        and second[0] == joueur
        and all(decision[1] == suit for _, decision in bids)
        and second[1][0] == first[1][0] + 10
        and third[1][0] == second[1][0] + 10
        and contrat["valeur"] == third[1][0]
        and contrat["dernier_encherisseur"] == third[0]
    )


def _a_maitresse_supplementaire(main, atout):
    if ("A", atout) in main:
        return True
    if any(
        couleur != atout
        and ("A", couleur) in main
        and ("10", couleur) in main
        for couleur in COULEURS
    ):
        return True
    atouts = [rank for rank, suit in main if suit == atout]
    return len(atouts) >= 3 and any(
        rank in ("V", "9", "A") for rank in atouts
    )


class JoueurDialogueCapotBase(JoueurIA_V2):
    """System v2 bidding with the partner's guarded Capot survey response."""

    nom = "Dialogue Capot Base"

    def __init__(self, fichier_v2=FICHIER_V2_DEFAUT):
        super().__init__(fichier=fichier_v2)

    def annoncer(self, main, joueur, contrat, regles):
        decision_base = super().annoncer(main, joueur, contrat, regles)
        if (
            contrat is not None
            and _reponse_sondage_capot(self.encheres, joueur, contrat)
        ):
            proposition = contrat["valeur"] + regles["palier"]
            if (
                proposition <= regles["annonce_max"]
                and _a_maitresse_supplementaire(main, contrat["atout"])
                and annonce_valide(
                    (proposition, contrat["atout"]), contrat, regles
                )
            ):
                return (proposition, contrat["atout"])
            return "passe"
        return decision_base


def est_situation_chaude(
    main, joueur, contrat, encheres, decision_base
):
    """Return whether the current bidding decision is eligible for the model."""
    del main
    camp_bids = _annonces_camp(encheres, joueur)
    if contrat is not None and (
        contrat["joueur"] % 2 != joueur % 2
        or any(
            seat % 2 != joueur % 2
            and isinstance(decision, tuple)
            and len(decision) == 2
            for seat, decision in encheres or []
        )
    ):
        return True

    if (
        contrat is not None
        and contrat["joueur"] % 2 == joueur % 2
        and contrat["valeur"] >= 100
    ):
        if len(camp_bids) == 1 and contrat["joueur"] != joueur:
            return False
        if _reponse_sondage_capot(encheres, joueur, contrat):
            return False
        return True

    if (
        contrat is None
        and isinstance(decision_base, tuple)
        and len(decision_base) == 2
        and decision_base[0] >= 120
    ):
        return True

    return bool(
        contrat is not None
        and contrat.get("coinche", 0) == 1
        and contrat["joueur"] % 2 == joueur % 2
    )


def categorie_decision_chaude(joueur, contrat, encheres, decision_base):
    if decision_base == "coinche":
        return CAT_COINCHE
    if (
        contrat is not None
        and contrat.get("coinche", 0) == 1
        and contrat["joueur"] % 2 == joueur % 2
    ):
        return CAT_SURCOINCHE
    if contrat is not None and contrat["joueur"] % 2 != joueur % 2:
        return CAT_COMBAT
    if any(
        seat % 2 != joueur % 2 and isinstance(decision, tuple)
        for seat, decision in encheres or []
    ):
        return CAT_COMBAT
    if contrat is not None and contrat["joueur"] % 2 == joueur % 2:
        count = len(_annonces_camp(encheres, joueur))
        if count in (2, 3, 4):
            return CAT_DIALOGUE_CAPOT
    if isinstance(decision_base, tuple) and decision_base[0] >= 120:
        return CAT_HAUT_PALIER
    return CAT_COMBAT


def _atouts(main, atout):
    return [card for card in main if card[1] == atout]


def _decision_legale(action, joueur, contrat, regles):
    if isinstance(action, tuple) and len(action) == 2:
        return annonce_valide(action, contrat, regles)
    if action == "passe":
        return True
    if action == "coinche":
        return (
            contrat is not None
            and contrat["joueur"] % 2 != joueur % 2
            and contrat.get("coinche", 0) == 0
        )
    if action == "surcoinche":
        return (
            contrat is not None
            and contrat["joueur"] % 2 == joueur % 2
            and contrat.get("coinche", 0) == 1
        )
    return False


def candidats_encheres_chaudes(
    main, joueur, contrat, encheres, decision_base, regles
):
    """Build a compact, deduplicated list of legal heated-auction actions."""
    actions = []

    def add(action):
        if action in actions or len(actions) >= 7:
            return
        if _decision_legale(action, joueur, contrat, regles):
            actions.append(action)

    add("passe")
    add(decision_base)

    if (
        contrat is not None
        and contrat["joueur"] % 2 != joueur % 2
        and contrat.get("coinche", 0) == 0
    ):
        add("coinche")

    if (
        contrat is not None
        and contrat.get("coinche", 0) == 1
        and contrat["joueur"] % 2 == joueur % 2
    ):
        add("surcoinche")
        return actions[:7]

    camp_bids = _annonces_camp(encheres, joueur)
    silent = _adversaires_silencieux(encheres, joueur)
    own_trumps = _atouts(main, contrat["atout"]) if contrat else []
    if (
        silent
        and contrat is not None
        and contrat["joueur"] == joueur
        and len(camp_bids) == 2
    ):
        survey = (contrat["valeur"] + regles["palier"], contrat["atout"])
        add(survey)
        has_top_trump = any(rank in ("V", "9") for rank, _ in own_trumps)
        if len(own_trumps) >= 3 and has_top_trump:
            add((regles["valeur_capot"], contrat["atout"]))
        return actions[:7]

    if (
        silent
        and contrat is not None
        and contrat["joueur"] == joueur
        and len(camp_bids) == 4
        and _has_partner_survey_answer(
            encheres, joueur, contrat["atout"]
        )
    ):
        add((regles["valeur_capot"], contrat["atout"]))
        return actions[:7]

    if contrat is None:
        if isinstance(decision_base, tuple) and decision_base[0] >= 120:
            suit = decision_base[1]
            if decision_base[0] >= 130:
                add((120, suit))
            add((min(decision_base[0] + 10, regles["annonce_max"]), suit))
            trumps = _atouts(main, suit)
            if (
                regles.get("capot_autorise", True)
                and len(trumps) >= 3
                and any(rank in ("V", "9") for rank, _ in trumps)
            ):
                add((regles["valeur_capot"], suit))
        return actions[:7]

    enemy_colors = {
        decision[1]
        for seat, decision in encheres or []
        if seat % 2 != joueur % 2
        and isinstance(decision, tuple)
        and len(decision) == 2
    }
    partner = (joueur + 2) % 4
    partner_colors = [
        decision[1]
        for seat, decision in encheres or []
        if seat == partner
        and isinstance(decision, tuple)
        and len(decision) == 2
        and decision[1] not in enemy_colors
    ]
    own_colors = [
        suit for suit in COULEURS if suit not in enemy_colors
    ]
    if not own_colors:
        return actions[:7]
    if (
        isinstance(decision_base, tuple)
        and decision_base[0] >= 130
    ):
        add((120, decision_base[1]))
    own_best = max(
        own_colors,
        key=lambda suit: sum(card[1] == suit for card in main),
    )
    suits = [own_best]
    partner_best = partner_colors[-1] if partner_colors else None
    if partner_best is not None and partner_best not in suits:
        suits.append(partner_best)

    for suit in suits:
        trumps = _atouts(main, suit)
        partner_support = suit in partner_colors
        if len(trumps) < 3 and not partner_support:
            continue
        min_value = max(
            regles["annonce_min"],
            contrat["valeur"] + regles["palier"],
        )
        if min_value <= regles["annonce_max"]:
            add((min_value, suit))
        if suit == own_best and min_value + regles["palier"] <= min(
            160, regles["annonce_max"]
        ):
            add((min_value + regles["palier"], suit))
        if (
            suit == own_best
            and regles.get("capot_autorise", True)
            and len(trumps) >= 3
            and any(rank in ("V", "9") for rank, _ in trumps)
        ):
            add((regles["valeur_capot"], suit))
    return actions[:7]


def _main_color_ref(main):
    return max(
        COULEURS,
        key=lambda suit: (
            sum(card_suit == suit for _, card_suit in main),
            sum(rank in ("A", "V", "9") for rank, card_suit in main if card_suit == suit),
        ),
    )


def _defensive_force(main, atout):
    trumps = [rank for rank, suit in main if suit == atout]
    force = 2 if "V" in trumps else 0
    if "9" in trumps and len(trumps) >= 3:
        force += 1
    if len(trumps) >= 3:
        force += len(trumps) - 2
    if "R" in trumps or "D" in trumps:
        force += 1
    return force


def _partner_supported(auctions, player, suit):
    partner = (player + 2) % 4
    return any(
        seat == partner
        and isinstance(decision, tuple)
        and len(decision) == 2
        and decision[1] == suit
        for seat, decision in auctions or []
    )


def _has_partner_survey_answer(auctions, player, suit):
    bids = _annonces_camp(auctions, player)
    if len(bids) < 4:
        return False
    first, support, survey, answer = bids[-4:]
    return (
        first[0] == survey[0] == player
        and support[0] == answer[0] == (player + 2) % 4
        and all(item[1][1] == suit for item in (first, support, survey, answer))
        and support[1][0] == first[1][0] + 10
        and survey[1][0] == support[1][0] + 10
        and answer[1][0] == survey[1][0] + 10
    )


def _encode_action(
    action, main, joueur, contrat, encheres, decision_base, c_ref, regles
):
    values = np.zeros(16, dtype=np.float32)
    if action == "passe":
        action_type, value = 0, 0
    elif action == "coinche":
        action_type = 3
        value = contrat["valeur"] if contrat else 0
    elif action == "surcoinche":
        action_type = 4
        value = contrat["valeur"] if contrat else 0
    elif isinstance(action, tuple) and len(action) == 2:
        value, suit = action
        is_capot = (
            regles.get("capot_autorise", True)
            and value == regles["valeur_capot"]
        )
        action_type = 2 if is_capot else 1
    else:
        raise ValueError(f"Action d'enchère inconnue: {action!r}")

    values[action_type] = 1.0
    values[5] = float(value) / 160.0
    current_value = contrat["valeur"] if contrat else 0
    values[6] = (float(value) - current_value) / 100.0

    if isinstance(action, tuple):
        suit = action[1]
        partner = (joueur + 2) % 4
        values[7] = float(_partner_supported(encheres, joueur, suit))
        values[8] = float(any(
            seat == joueur
            and isinstance(decision, tuple)
            and len(decision) == 2
            and decision[1] == suit
            for seat, decision in encheres or []
        ))
        values[10] = float(
            isinstance(decision_base, tuple)
            and decision_base[0] >= 130
            and decision_base[1] == suit
            and value == 120
        )
        values[11] = float(
            contrat is not None
            and len(_annonces_camp(encheres, joueur)) == 2
            and contrat["joueur"] == joueur
            and suit == contrat["atout"]
            and value == contrat["valeur"] + regles["palier"]
        )
        values[12] = float(
            contrat is not None
            and len(_annonces_camp(encheres, joueur)) == 4
            and contrat["joueur"] == joueur
            and suit == contrat["atout"]
            and value == regles["valeur_capot"]
        )
    values[9] = float(action == decision_base)
    values[13] = float(value >= 110)
    values[14] = float(value >= 130)
    ref_aces = sum(
        rank == "A" and suit != c_ref for rank, suit in main
    )
    values[15] = float(3 - ref_aces) / 3.0
    return values


def encoder_enchere_pro(
    main,
    joueur,
    contrat,
    encheres,
    candidats,
    regles,
    decision_base=None,
):
    """Encode each (auction state, candidate action) into a canonical row."""
    if not candidats:
        return np.empty((0, DIM_ENCHERES_PRO), dtype=np.float32)

    rows = []
    for action in candidats:
        if isinstance(action, tuple) and len(action) == 2:
            c_ref = action[1]
        elif contrat is not None:
            c_ref = contrat["atout"]
        else:
            c_ref = _main_color_ref(main)
        ref_index = COULEURS.index(c_ref)
        row = np.zeros(DIM_ENCHERES_PRO, dtype=np.float32)
        for rank, suit in main:
            canonical_suit = (COULEURS.index(suit) - ref_index) % 4
            row[canonical_suit * 8 + RANGS.index(rank)] = 1.0

        shape_offset = 32
        lengths = [0, 0, 0, 0]
        for _, suit in main:
            lengths[(COULEURS.index(suit) - ref_index) % 4] += 1
        row[shape_offset:shape_offset + 4] = np.asarray(
            lengths, dtype=np.float32
        ) / 8.0

        ref_trumps = [rank for rank, suit in main if suit == c_ref]
        shape = shape_offset + 4
        row[shape] = float("V" in ref_trumps)
        row[shape + 1] = float("9" in ref_trumps)
        row[shape + 2] = float("A" in ref_trumps)
        row[shape + 3] = float(
            ("R", c_ref) in main and ("D", c_ref) in main
        )
        force_atout = _defensive_force(
            main, contrat["atout"] if contrat is not None else c_ref
        )
        row[shape + 4] = float(force_atout) / 6.0
        outside_suits = [suit for suit in COULEURS if suit != c_ref]
        row[shape + 5] = sum(
            rank == "A" and suit != c_ref for rank, suit in main
        ) / 3.0
        row[shape + 6] = sum(
            not any(card_suit == suit for _, card_suit in main)
            for suit in outside_suits
        ) / 3.0
        row[shape + 7] = sum(
            sum(card_suit == suit for _, card_suit in main) == 1
            for suit in outside_suits
        ) / 3.0
        first_player = encheres[0][0] if encheres else joueur
        row[shape + 8] = float(first_player == joueur)
        row[shape + 9] = min(len(encheres or []), 12) / 12.0
        row[shape + 10] = float(any(
            seat % 2 != joueur % 2
            and decision != "passe"
            for seat, decision in encheres or []
        ))
        row[shape + 11] = float(_partner_supported(encheres, joueur, c_ref))
        row[shape + 12] = float(
            _has_partner_survey_answer(encheres, joueur, c_ref)
        )
        row[shape + 13] = min(
            len(_annonces_camp(encheres, joueur)), 4
        ) / 4.0

        contract_offset = shape_offset + 18
        if contrat is not None:
            row[contract_offset] = 1.0
            row[contract_offset + 1] = float(contrat["valeur"]) / 160.0
            row[contract_offset + 2] = float(bool(contrat.get("capot", False)))
            contract_suit = (
                COULEURS.index(contrat["atout"]) - ref_index
            ) % 4
            row[contract_offset + 3 + contract_suit] = 1.0
            row[
                contract_offset + 7
                + ((contrat["joueur"] - joueur) % 4)
            ] = 1.0
            row[contract_offset + 11] = float(
                contrat["joueur"] % 2 == joueur % 2
            )

        auction_offset = contract_offset + 12
        auction_features, _ = _auction_summary(
            encheres, joueur, ref_index
        )
        row[auction_offset:auction_offset + 40] = auction_features
        action_offset = auction_offset + 40
        row[action_offset:action_offset + 16] = _encode_action(
            action,
            main,
            joueur,
            contrat,
            encheres,
            decision_base,
            c_ref,
            regles,
        )
        rows.append(row)
    return np.stack(rows).astype(np.float32, copy=False)


def _rotate_suit(suit, amount):
    return COULEURS[(COULEURS.index(suit) + amount) % 4]


def _rotate_action(action, amount):
    if isinstance(action, tuple) and len(action) == 2:
        return action[0], _rotate_suit(action[1], amount)
    return action


def _rotate_contract(contract, amount):
    if contract is None:
        return None
    rotated = dict(contract)
    rotated["atout"] = _rotate_suit(contract["atout"], amount)
    return rotated


def _rotate_auctions(auctions, amount):
    return [
        (seat, _rotate_action(action, amount))
        for seat, action in auctions or []
    ]


def _verifier_invariance_rotation_encheres():
    main = [
        ("V", "♥"), ("9", "♥"), ("A", "♥"), ("10", "♥"),
        ("A", "♠"), ("10", "♠"), ("R", "♦"), ("D", "♣"),
    ]
    contract = {
        "valeur": 100,
        "atout": "♥",
        "joueur": 0,
        "dernier_encherisseur": 2,
        "coinche": 0,
        "capot": False,
    }
    auctions = [
        (0, (100, "♥")),
        (1, "passe"),
        (2, (110, "♥")),
        (3, "passe"),
    ]
    candidates = ["passe", (120, "♥"), (250, "♥")]
    decision_base = (120, "♥")
    expected = encoder_enchere_pro(
        main, 2, contract, auctions, candidates,
        {"annonce_min": 80, "annonce_max": 160, "palier": 10,
         "valeur_capot": 250, "capot_autorise": True},
        decision_base=decision_base,
    )
    for amount in (1, 2, 3):
        rotated = encoder_enchere_pro(
            [(_rank, _rotate_suit(_suit, amount)) for _rank, _suit in main],
            2,
            _rotate_contract(contract, amount),
            _rotate_auctions(auctions, amount),
            [_rotate_action(action, amount) for action in candidates],
            {"annonce_min": 80, "annonce_max": 160, "palier": 10,
             "valeur_capot": 250, "capot_autorise": True},
            decision_base=_rotate_action(decision_base, amount),
        )
        if not np.array_equal(expected, rotated):
            raise AssertionError(
                f"L'encodage d'enchère varie après rotation de {amount}."
            )
    return True


class ModeleEncheresPro(nn.Module):
    """Shared auction encoder with separate Standard and FFB value heads."""

    def __init__(self):
        super().__init__()
        self.tronc = nn.Sequential(
            nn.Linear(DIM_ENCHERES_PRO, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.tete_std = nn.Linear(128, 1)
        self.tete_ffb = nn.Linear(128, 1)

    def forward(self, inputs):
        features = self.tronc(inputs)
        return (
            self.tete_std(features).squeeze(-1),
            self.tete_ffb(features).squeeze(-1),
        )


@lru_cache(maxsize=None)
def _charger_modele_encheres_pro(fichier):
    path = Path(fichier).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Modèle Enchères Pro introuvable: {path}")
    model = ModeleEncheresPro().cpu()
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model


class JoueurEncheresPro(JoueurDialogueCapotBase):
    """Keep calm System v2 bids and model only competitive auction decisions."""

    nom = "IA Enchères Pro"

    def __init__(
        self,
        fichier_encheres_pro=FICHIER_ENCHERES_PRO_DEFAUT,
        fichier_v2=FICHIER_V2_DEFAUT,
        marge_derogation_pts=0.0,
        mode_score=None,
    ):
        super().__init__(fichier_v2=fichier_v2)
        if marge_derogation_pts < 0:
            raise ValueError("marge_derogation_pts doit être positive ou nulle.")
        self.fichier_encheres_pro = str(Path(fichier_encheres_pro).resolve())
        self.marge_derogation_pts = float(marge_derogation_pts)
        self.mode_score = mode_score
        self._decision_count = 0
        self._decision_time_ms = 0.0

    def _modele_decision(
        self,
        main,
        joueur,
        contrat,
        encheres,
        candidats,
        regles,
        decision_base,
    ):
        features = encoder_enchere_pro(
            main,
            joueur,
            contrat,
            encheres,
            candidats,
            regles,
            decision_base=decision_base,
        )
        model = _charger_modele_encheres_pro(self.fichier_encheres_pro)
        with torch.no_grad():
            standard, ffb = model(torch.from_numpy(features))
        mode = self.mode_score or regles.get("mode_score", "contrat")
        values = standard if mode == "contrat" else ffb
        return values.cpu().numpy()

    def annoncer(self, main, joueur, contrat, regles):
        started = time.perf_counter()
        try:
            decision_base = super().annoncer(main, joueur, contrat, regles)
            encheres = list(self.encheres or [])
            if not est_situation_chaude(
                main, joueur, contrat, encheres, decision_base
            ):
                return decision_base
            candidats = candidats_encheres_chaudes(
                main,
                joueur,
                contrat,
                encheres,
                decision_base,
                regles,
            )
            if not candidats:
                return decision_base
            scores = self._modele_decision(
                main,
                joueur,
                contrat,
                encheres,
                candidats,
                regles,
                decision_base,
            )
            if len(scores) != len(candidats):
                raise RuntimeError("Sortie Enchères Pro de taille invalide.")
            if decision_base in candidats:
                base_index = candidats.index(decision_base)
                best_index = int(np.argmax(scores))
                if (
                    best_index != base_index
                    and (scores[best_index] - scores[base_index]) * 100.0
                    > self.marge_derogation_pts
                ):
                    return candidats[best_index]
                return decision_base
            return candidats[int(np.argmax(scores))]
        finally:
            self._decision_count += 1
            self._decision_time_ms += (time.perf_counter() - started) * 1000.0

    def surcoincher(self, main, joueur, contrat, regles):
        started = time.perf_counter()
        try:
            decision_base = (
                "surcoinche"
                if super().surcoincher(main, joueur, contrat, regles)
                else "passe"
            )
            encheres = list(self.encheres or [])
            if not est_situation_chaude(
                main, joueur, contrat, encheres, decision_base
            ):
                return decision_base == "surcoinche"
            candidats = ["passe", "surcoinche"]
            scores = self._modele_decision(
                main,
                joueur,
                contrat,
                encheres,
                candidats,
                regles,
                decision_base,
            )
            base_index = candidats.index(decision_base)
            best_index = int(np.argmax(scores))
            if (
                best_index != base_index
                and (scores[best_index] - scores[base_index]) * 100.0
                > self.marge_derogation_pts
            ):
                return candidats[best_index] == "surcoinche"
            return decision_base == "surcoinche"
        finally:
            self._decision_count += 1
            self._decision_time_ms += (time.perf_counter() - started) * 1000.0
