"""ctypes wrapper for the exact C++17 Belote Coinchee solver."""

import ctypes
import os
import platform
import subprocess
import tempfile
import threading
from pathlib import Path

from moteur import COULEURS, RANGS
from regles import REGLES_STANDARD


_ROOT = Path(__file__).resolve().parent
_SOURCE = _ROOT / "solveur_rapide.cpp"
_LIB = None
_LIB_LOCK = threading.Lock()


def carte_vers_index(rang, coul):
    """Convert a Python (rank, suit) card to its 0..31 bitboard index."""
    rank = RANGS.index(rang) if isinstance(rang, str) else int(rang)
    suit = COULEURS.index(coul) if isinstance(coul, str) else int(coul)
    if not 0 <= rank < 8 or not 0 <= suit < 4:
        raise ValueError(f"Carte hors limites: rang={rang!r}, couleur={coul!r}")
    return suit * 8 + rank


def index_vers_carte(index):
    """Convert a 0..31 bitboard index to a Python (rank, suit) card."""
    index = int(index)
    if not 0 <= index < 32:
        raise ValueError(f"Index de carte hors limites: {index}")
    return RANGS[index & 7], COULEURS[index >> 3]


def main_vers_bitboard(main):
    """Convert a sequence of Python cards (or card indices) to uint32."""
    mask = 0
    for card in main:
        index = int(card) if isinstance(card, int) else carte_vers_index(*card)
        if not 0 <= index < 32:
            raise ValueError(f"Index de carte hors limites: {index}")
        bit = 1 << index
        if mask & bit:
            raise ValueError(f"Carte dupliquee dans la main: {card!r}")
        mask |= bit
    return mask


def _atout_index(atout):
    return COULEURS.index(atout) if isinstance(atout, str) else int(atout)


def _compile_library():
    if platform.system() == "Darwin":
        suffix = ".dylib"
    elif platform.system() == "Linux":
        suffix = ".so"
    else:
        raise RuntimeError(f"Plateforme non prise en charge: {platform.system()}")

    prebuilt = _ROOT / f"libsolveur_rapide{suffix}"
    if prebuilt.exists() and prebuilt.stat().st_mtime_ns >= _SOURCE.stat().st_mtime_ns:
        return prebuilt

    cache_dir = Path(tempfile.gettempdir()) / "coinche_solveur_cpp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    library = cache_dir / f"libsolveur_rapide{suffix}"
    if not library.exists() or _SOURCE.stat().st_mtime_ns > library.stat().st_mtime_ns:
        # Fichier temporaire unique par processus : pas de collision entre workers.
        temporary_library = library.with_name(f"{library.name}.tmp.{os.getpid()}")
        command = [
            os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-shared", "-fPIC",
        ]
        if platform.system() == "Darwin":
            sdk_result = subprocess.run(
                ["xcrun", "--show-sdk-path"], check=True, capture_output=True,
                text=True,
            )
            sdk_include = Path(sdk_result.stdout.strip()) / "usr/include/c++/v1"
            command.extend(["-isystem", str(sdk_include)])
        command.extend([str(_SOURCE), "-o", str(temporary_library)])
        try:
            subprocess.run(command, check=True, cwd=_ROOT)
            os.replace(temporary_library, library)
        finally:
            temporary_library.unlink(missing_ok=True)
    return library


def _int_array(values, length=4):
    array_type = ctypes.c_int * length
    padded = list(values)[:length]
    padded.extend([-1] * (length - len(padded)))
    return array_type(*padded)


def _GET_LIB():
    global _LIB
    if _LIB is None:
        with _LIB_LOCK:
            if _LIB is None:
                library = ctypes.CDLL(str(_compile_library()))
                uint32_ptr = ctypes.POINTER(ctypes.c_uint32)
                int_ptr = ctypes.POINTER(ctypes.c_int)
                ll_ptr = ctypes.POINTER(ctypes.c_longlong)

                library.cpp_minimax.argtypes = [
                    uint32_ptr, int_ptr, int_ptr, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ll_ptr,
                ]
                library.cpp_minimax.restype = ctypes.c_int
                library.cpp_minimax_contrat.argtypes = [
                    uint32_ptr, int_ptr, int_ptr, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ll_ptr,
                ]
                library.cpp_minimax_contrat.restype = ctypes.c_int
                library.cpp_capot_exact.argtypes = [
                    uint32_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ll_ptr,
                ]
                library.cpp_capot_exact.restype = ctypes.c_int
                library.cpp_taux_capot_mondes.argtypes = [
                    ctypes.c_int, uint32_ptr, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ]
                library.cpp_taux_capot_mondes.restype = ctypes.c_double
                library.cpp_taux_capot_coups.argtypes = [
                    ctypes.c_int, uint32_ptr, int_ptr, int_ptr, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, int_ptr, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.POINTER(ctypes.c_double),
                ]
                library.cpp_taux_capot_coups.restype = None
                library.cpp_evaluer_coups_mondes.argtypes = [
                    ctypes.c_int, uint32_ptr, int_ptr, int_ptr, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, int_ptr, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, int_ptr, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.POINTER(ctypes.c_double),
                ]
                library.cpp_evaluer_coups_mondes.restype = None
                library.cpp_evaluer_coups_imparfait.argtypes = (
                    library.cpp_evaluer_coups_mondes.argtypes
                )
                library.cpp_evaluer_coups_imparfait.restype = None
                _LIB = library
    return _LIB


class SolveurExactCPP:
    """Exact minimax solver with the same card/trick interface as SolveurExact."""

    def __init__(self, atout, regles=None):
        self.atout = _atout_index(atout)
        if not 0 <= self.atout < 4:
            raise ValueError(f"Atout hors limites: {atout!r}")
        self.regles = dict(REGLES_STANDARD if regles is None else regles)
        self.noeuds_visites = 0
        self._lib = _GET_LIB()

    def _position(self, mains, pli):
        if len(mains) != 4 or len(pli) > 4:
            raise ValueError("Une position doit avoir 4 mains et au plus 4 cartes au pli")
        masks = (ctypes.c_uint32 * 4)(*(main_vers_bitboard(main) for main in mains))
        trick_players = _int_array([player for player, _ in pli])
        trick_cards = _int_array([
            int(card) if isinstance(card, int) else carte_vers_index(*card)
            for _, card in pli
        ])
        return masks, trick_players, trick_cards

    def _rules_args(self):
        return (
            int(self.regles.get("dix_de_der", 10)),
            int(bool(self.regles.get("monter_si_partenaire_maitre", True))),
            int(bool(self.regles.get("couper_si_partenaire_maitre", False))),
        )

    def minimax(self, mains, pli, premier, alpha=-999, beta=999):
        masks, trick_players, trick_cards = self._position(mains, pli)
        nodes = ctypes.c_longlong()
        dix, monter, couper = self._rules_args()
        result = self._lib.cpp_minimax(
            masks, trick_players, trick_cards, len(pli), int(premier),
            self.atout, dix, monter, couper, ctypes.byref(nodes),
        )
        self.noeuds_visites = nodes.value
        return result

    def minimax_contrat(
        self, mains, pli, premier, alpha, beta, val_contrat, camp_att,
        pts_cumules_att, belote_att, plis_cumules_att=0, est_capot=False,
        points_belote=None,
    ):
        masks, trick_players, trick_cards = self._position(mains, pli)
        nodes = ctypes.c_longlong()
        dix, monter, couper = self._rules_args()
        belote_value = self.regles.get("points_belote", 20) if points_belote is None else points_belote
        result = self._lib.cpp_minimax_contrat(
            masks, trick_players, trick_cards, len(pli), int(premier),
            self.atout, int(val_contrat), int(camp_att), int(pts_cumules_att),
            int(plis_cumules_att), int(bool(belote_att)), int(bool(est_capot)),
            int(belote_value), dix, monter, couper, ctypes.byref(nodes),
        )
        self.noeuds_visites = nodes.value
        return result

    def capot_exact(self, mains, premier, camp_att):
        if len(mains) != 4:
            raise ValueError("Une position doit avoir exactement 4 mains")
        masks = (ctypes.c_uint32 * 4)(
            *(main_vers_bitboard(main) for main in mains)
        )
        nodes = ctypes.c_longlong()
        _, monter, couper = self._rules_args()
        result = self._lib.cpp_capot_exact(
            masks, int(premier), self.atout, int(camp_att),
            monter, couper, ctypes.byref(nodes),
        )
        self.noeuds_visites = nodes.value
        return bool(result)

    def taux_capot_mondes(self, mondes_mains, premier, camp_att):
        worlds = list(mondes_mains)
        if not worlds:
            raise ValueError("Il faut au moins un monde pour calculer un taux")
        flat_hands = []
        for world in worlds:
            if len(world) != 4:
                raise ValueError("Chaque monde doit contenir exactement 4 mains")
            flat_hands.extend(main_vers_bitboard(hand) for hand in world)
        world_array = (ctypes.c_uint32 * len(flat_hands))(*flat_hands)
        _, monter, couper = self._rules_args()
        return self._lib.cpp_taux_capot_mondes(
            len(worlds), world_array, int(premier), self.atout,
            int(camp_att), monter, couper,
        )

    def taux_capot_coups(self, mondes_mains, pli, premier, joueur_actif,
                         coups_candidats, camp_att):
        """Taux de Capot de l'equipe camp_att pour chaque coup candidat (milieu de pli).

        Les plis deja termines doivent tous avoir ete gagnes par camp_att."""
        worlds = list(mondes_mains)
        candidates = [
            int(card) if isinstance(card, int) else carte_vers_index(*card)
            for card in coups_candidats
        ]
        if not candidates:
            return []
        if not worlds:
            raise ValueError("Il faut au moins un monde pour calculer un taux")
        flat_hands = []
        for world in worlds:
            if len(world) != 4:
                raise ValueError("Chaque monde doit contenir exactement 4 mains")
            flat_hands.extend(main_vers_bitboard(hand) for hand in world)
        world_array = (ctypes.c_uint32 * len(flat_hands))(*flat_hands)
        trick_players = _int_array([player for player, _ in pli])
        trick_cards = _int_array([
            int(card) if isinstance(card, int) else carte_vers_index(*card)
            for _, card in pli
        ])
        candidate_array = _int_array(candidates, len(candidates))
        rates = (ctypes.c_double * len(candidates))()
        _, monter, couper = self._rules_args()
        self._lib.cpp_taux_capot_coups(
            len(worlds), world_array, trick_players, trick_cards, len(pli),
            int(premier), int(joueur_actif), candidate_array, len(candidates),
            self.atout, int(camp_att), monter, couper, rates,
        )
        return list(rates)

    def evaluer_coups_mondes(
        self, mondes_mains, pli, premier, joueur_actif, coups_candidats,
        val_contrat, camp_att, pts_cumules_att, plis_cumules_att,
        belote_att_par_monde, est_capot=False, points_belote=None,
    ):
        worlds = list(mondes_mains)
        candidates = [
            int(card) if isinstance(card, int) else carte_vers_index(*card)
            for card in coups_candidats
        ]
        if len(belote_att_par_monde) != len(worlds):
            raise ValueError("Il faut une valeur belote_att par monde")
        if not candidates:
            return []
        if not worlds:
            raise ValueError("Il faut au moins un monde pour calculer une moyenne")

        flat_hands = []
        for world in worlds:
            if len(world) != 4:
                raise ValueError("Chaque monde doit contenir exactement 4 mains")
            flat_hands.extend(main_vers_bitboard(hand) for hand in world)
        world_array = (ctypes.c_uint32 * len(flat_hands))(*flat_hands)
        trick_players = _int_array([player for player, _ in pli])
        trick_cards = _int_array([
            int(card) if isinstance(card, int) else carte_vers_index(*card)
            for _, card in pli
        ])
        candidate_array = _int_array(candidates, len(candidates))
        belote_array = _int_array(
            [int(bool(value)) for value in belote_att_par_monde], len(worlds)
        )
        scores = (ctypes.c_double * len(candidates))()
        dix, monter, couper = self._rules_args()
        belote_value = self.regles.get("points_belote", 20) if points_belote is None else points_belote
        self._lib.cpp_evaluer_coups_mondes(
            len(worlds), world_array, trick_players, trick_cards, len(pli),
            int(premier), int(joueur_actif), candidate_array, len(candidates),
            self.atout, int(val_contrat), int(camp_att), int(pts_cumules_att),
            int(plis_cumules_att), belote_array, int(bool(est_capot)),
            int(belote_value), dix, monter, couper, scores,
        )
        return list(scores)

    def evaluer_coups_imparfait(
        self, mondes_mains, pli, premier, joueur_actif, coups_candidats,
        val_contrat, camp_att, pts_cumules_att, plis_cumules_att,
        belote_att_par_monde, est_capot=False, points_belote=None,
    ):
        """Comme evaluer_coups_mondes, avec correction Strategy Fusion (1-pli)
        et partenaire non telepathe en defausse libre (voir solveur_rapide.cpp)."""
        worlds = list(mondes_mains)
        candidates = [
            int(card) if isinstance(card, int) else carte_vers_index(*card)
            for card in coups_candidats
        ]
        if len(belote_att_par_monde) != len(worlds):
            raise ValueError("Il faut une valeur belote_att par monde")
        if not candidates:
            return []
        if not worlds:
            raise ValueError("Il faut au moins un monde pour calculer une moyenne")

        flat_hands = []
        for world in worlds:
            if len(world) != 4:
                raise ValueError("Chaque monde doit contenir exactement 4 mains")
            flat_hands.extend(main_vers_bitboard(hand) for hand in world)
        world_array = (ctypes.c_uint32 * len(flat_hands))(*flat_hands)
        trick_players = _int_array([player for player, _ in pli])
        trick_cards = _int_array([
            int(card) if isinstance(card, int) else carte_vers_index(*card)
            for _, card in pli
        ])
        candidate_array = _int_array(candidates, len(candidates))
        belote_array = _int_array(
            [int(bool(value)) for value in belote_att_par_monde], len(worlds)
        )
        scores = (ctypes.c_double * len(candidates))()
        dix, monter, couper = self._rules_args()
        belote_value = self.regles.get("points_belote", 20) if points_belote is None else points_belote
        self._lib.cpp_evaluer_coups_imparfait(
            len(worlds), world_array, trick_players, trick_cards, len(pli),
            int(premier), int(joueur_actif), candidate_array, len(candidates),
            self.atout, int(val_contrat), int(camp_att), int(pts_cumules_att),
            int(plis_cumules_att), belote_array, int(bool(est_capot)),
            int(belote_value), dix, monter, couper, scores,
        )
        return list(scores)
