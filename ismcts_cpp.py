"""C++ SO-ISMCTS card-play bot with a ctypes wrapper."""

import ctypes
import os
import random
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from detective_hybride import imaginer_hybride_v4
from ia_modele_v2 import JoueurIA_V2
from montecarlo import belote_imaginee, bilan_passe
from moteur import gagnant_pli
from solveur_cpp import carte_vers_index, index_vers_carte, main_vers_bitboard


_ROOT = Path(__file__).resolve().parent
_SOURCE = _ROOT / "ismcts_rapide.cpp"
_LOCK = threading.Lock()
_LIBRARY = None


def _library_path():
    extension = ".dylib" if sys.platform == "darwin" else ".so"
    return Path(tempfile.gettempdir()) / "coinche_ismcts_cpp" / (
        "libismcts_rapide" + extension
    )


def _compile_library():
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"Source C++ ISMCTS introuvable: {_SOURCE}")
    output = _library_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file() and output.stat().st_mtime >= _SOURCE.stat().st_mtime:
        return output

    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler:
        raise RuntimeError("La variable CXX ne désigne aucun compilateur.")
    if sys.platform == "darwin":
        sdk = subprocess.run(
            ["xcrun", "--show-sdk-path"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        command = compiler + [
            "-O3",
            "-std=c++17",
            "-stdlib=libc++",
            "-isysroot",
            sdk,
            "-isystem",
            str(Path(sdk) / "usr" / "include" / "c++" / "v1"),
            "-dynamiclib",
            str(_SOURCE),
            "-o",
            str(output),
        ]
    else:
        command = compiler + [
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(_SOURCE),
            "-o",
            str(output),
        ]

    fd, temporary_name = tempfile.mkstemp(
        prefix="libismcts_rapide_", suffix=output.suffix, dir=output.parent
    )
    os.close(fd)
    try:
        command[command.index(str(output))] = temporary_name
        subprocess.run(command, check=True, capture_output=True, text=True)
        os.replace(temporary_name, output)
    except subprocess.CalledProcessError as exc:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise RuntimeError(
            "Échec de compilation ISMCTS:\n"
            + (exc.stderr or exc.stdout or str(exc))
        ) from exc
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return output


def _get_library():
    global _LIBRARY
    if _LIBRARY is None:
        with _LOCK:
            if _LIBRARY is None:
                library = ctypes.CDLL(str(_compile_library()))
                function = library.cpp_ismcts_choisir_coup
                function.argtypes = [
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_double,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_int),
                ]
                function.restype = ctypes.c_int
                _LIBRARY = library
    return _LIBRARY


def _team_belote(mains, historique, atout, attacking_team):
    return int(belote_imaginee(mains, historique, atout) == attacking_team)


class BotISMCTS(JoueurIA_V2):
    """V2 bidding/play with SO-ISMCTS restricted to the configured early tricks."""

    nom = "ISMCTS"

    def __init__(
        self,
        pli_max_ismcts=2,
        nb_mondes=50,
        facteur_pool=4,
        nb_iterations=4000,
        c_uct=0.7,
        fichier=None,
    ):
        if pli_max_ismcts not in (1, 2):
            raise ValueError("pli_max_ismcts doit valoir 1 ou 2.")
        if nb_mondes < 1 or facteur_pool < 1 or nb_iterations < 1:
            raise ValueError("Les tailles de recherche doivent être positives.")
        if c_uct < 0:
            raise ValueError("c_uct doit être positif ou nul.")
        if fichier is None:
            super().__init__()
        else:
            super().__init__(fichier=fichier)
        self.pli_max_ismcts = pli_max_ismcts
        self.nb_mondes = nb_mondes
        self.facteur_pool = facteur_pool
        self.nb_iterations = nb_iterations
        self.c_uct = c_uct
        self.last_ismcts = None
        self.decision_log = []

    def jouer_carte(self, main, jouables, pli, contrat, joueur, regles):
        self.last_ismcts = None
        if (
            len(self.historique) >= self.pli_max_ismcts * 4
            or len(jouables) <= 1
        ):
            return super().jouer_carte(
                main, jouables, pli, contrat, joueur, regles
            )

        atout = contrat["atout"]
        started = time.perf_counter()
        mondes = imaginer_hybride_v4(
            main,
            joueur,
            self.historique,
            self.encheres,
            contrat,
            regles,
            nb_mondes=self.nb_mondes,
            facteur_pool=self.facteur_pool,
        )
        generation_ms = (time.perf_counter() - started) * 1000.0
        if not mondes:
            raise RuntimeError("imaginer_hybride_v4 n'a fourni aucun monde.")

        points_eq, plis_eq = bilan_passe(self.historique, atout)
        camp_att = contrat["joueur"] % 2
        points_belote = int(regles.get("points_belote", 20))
        masks = [
            main_vers_bitboard(hand)
            for world in mondes
            for hand in world
        ]
        worlds_buffer = (ctypes.c_uint32 * len(masks))(*masks)
        trick_players = [int(player) for player, _ in pli]
        trick_cards = [carte_vers_index(*card) for _, card in pli]
        trick_players += [-1] * (4 - len(trick_players))
        trick_cards += [-1] * (4 - len(trick_cards))
        players_buffer = (ctypes.c_int * 4)(*trick_players)
        cards_buffer = (ctypes.c_int * 4)(*trick_cards)
        belote_buffer = (ctypes.c_int * len(mondes))(
            *[
                _team_belote(world, self.historique, atout, camp_att)
                for world in mondes
            ]
        )
        out_moves = (ctypes.c_int * 32)()
        out_visits = (ctypes.c_int * 32)()
        out_values = (ctypes.c_double * 32)()
        out_count = ctypes.c_int(0)
        leader = (joueur - len(pli)) % 4
        cpp_started = time.perf_counter()
        chosen_index = _get_library().cpp_ismcts_choisir_coup(
            len(mondes),
            worlds_buffer,
            players_buffer,
            cards_buffer,
            len(pli),
            leader,
            joueur,
            ["♠", "♥", "♦", "♣"].index(atout),
            int(contrat["valeur"]),
            camp_att,
            int(points_eq[camp_att]),
            int(plis_eq[camp_att]),
            belote_buffer,
            int(bool(contrat.get("capot", False))),
            points_belote,
            int(regles.get("dix_de_der", 10)),
            int(bool(regles.get("monter_si_partenaire_maitre", True))),
            int(bool(regles.get("couper_si_partenaire_maitre", False))),
            self.nb_iterations,
            self.c_uct,
            random.getrandbits(64),
            out_moves,
            out_visits,
            out_values,
            ctypes.byref(out_count),
        )
        cpp_ms = (time.perf_counter() - cpp_started) * 1000.0

        if chosen_index < 0 or chosen_index >= 32:
            raise RuntimeError(
                f"Le moteur ISMCTS a échoué (code retour {chosen_index})."
            )
        chosen_card = index_vers_carte(chosen_index)
        if chosen_card not in jouables:
            raise RuntimeError(
                f"Le moteur ISMCTS a renvoyé un coup illégal: {chosen_card!r}"
            )

        candidates = []
        for i in range(out_count.value):
            card = index_vers_carte(out_moves[i])
            candidates.append(
                {
                    "carte": card,
                    "visites": out_visits[i],
                    "valeur": out_values[i],
                }
            )
        if {entry["carte"] for entry in candidates} != set(jouables):
            raise RuntimeError(
                "Les coups légaux C++ ne correspondent pas aux coups légaux Python."
            )
        self.last_ismcts = {
            "carte": chosen_card,
            "legaux": list(jouables),
            "candidats": candidates,
            "world_gen_ms": generation_ms,
            "cpp_ms": cpp_ms,
            "pli": len(self.historique) // 4 + 1,
        }
        self.decision_log.append(self.last_ismcts)
        return chosen_card
