"""Headless Ngspice simulation wrapper using KiCad 10's bundled ngspice.dll.

Uses module-level ctypes CFUNCTYPE callbacks to prevent garbage collection,
switches CWD to the workspace root so Ngspice only sees relative ASCII paths
(avoiding Windows CP1252/UTF-8 issues with 'Diseño' in parent directory names),
and parses ASCII rawfiles into NumPy arrays.
"""

from __future__ import annotations

import ctypes
import os
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np

KICAD_BIN_DIR = Path(r"C:\Program Files\KiCad\10.0\bin")
NGSPICE_DLL_PATH = KICAD_BIN_DIR / "ngspice.dll"
KICAD_CODEMODEL_DIR = Path(r"C:\Program Files\KiCad\10.0\lib\ngspice")

# C callback signatures for ngspice shared library
SEND_CHAR = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p)
SEND_STAT = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p)
CONTROL_EXIT = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_bool, ctypes.c_int, ctypes.c_void_p
)

_LOGS: list[str] = []
_DLL: ctypes.CDLL | None = None
_INITIALIZED = False


def _cb_send_char(msg: bytes, _ident: int, _userdata: Any) -> int:
    if msg:
        text = msg.decode("utf-8", errors="replace").rstrip()
        _LOGS.append(text)
    return 0


def _cb_send_stat(_msg: bytes, _ident: int, _userdata: Any) -> int:
    return 0


def _cb_controlled_exit(
    exit_status: int, _immediate: bool, _quit_exit: bool, _ident: int, _userdata: Any
) -> int:
    _LOGS.append(f"[ngspice controlled exit: status={exit_status}]")
    return 0


# Keep permanent module-level references to prevent GC collection
_CB_CHAR_REF = SEND_CHAR(_cb_send_char)
_CB_STAT_REF = SEND_STAT(_cb_send_stat)
_CB_EXIT_REF = CONTROL_EXIT(_cb_controlled_exit)


def _get_ngspice() -> ctypes.CDLL:
    global _DLL, _INITIALIZED
    if _DLL is None:
        if not NGSPICE_DLL_PATH.exists():
            raise FileNotFoundError(f"Ngspice DLL not found at {NGSPICE_DLL_PATH}")
        os.add_dll_directory(str(KICAD_BIN_DIR))
        dll = ctypes.CDLL(str(NGSPICE_DLL_PATH))
        dll.ngSpice_Init.argtypes = [
            SEND_CHAR,
            SEND_STAT,
            CONTROL_EXIT,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        dll.ngSpice_Init.restype = ctypes.c_int
        dll.ngSpice_Command.argtypes = [ctypes.c_char_p]
        dll.ngSpice_Command.restype = ctypes.c_int
        _DLL = dll

    if not _INITIALIZED:
        rc = _DLL.ngSpice_Init(_CB_CHAR_REF, _CB_STAT_REF, _CB_EXIT_REF, None, None, None, None)
        if rc != 0:
            raise RuntimeError(f"ngSpice_Init failed with code {rc}")
        _INITIALIZED = True
    return _DLL


def _cmd(dll: ctypes.CDLL, command: str) -> int:
    return dll.ngSpice_Command(command.encode("ascii"))


def parse_ascii_rawfile(raw_path: Path) -> dict[str, Any]:
    """Parse an Ngspice ASCII .raw file into metadata and NumPy arrays."""
    lines = raw_path.read_text(encoding="utf-8", errors="replace").splitlines()
    meta: dict[str, str] = {}
    variables: list[tuple[int, str, str]] = []
    idx = 0
    n_vars = 0
    n_pts = 0
    is_complex = False

    while idx < len(lines):
        line = lines[idx].strip()
        if line == "Variables:":
            idx += 1
            for _ in range(n_vars):
                parts = lines[idx].strip().split()
                variables.append((int(parts[0]), parts[1], parts[2]))
                idx += 1
            continue
        if line == "Values:":
            idx += 1
            break
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip()
            val = v.strip()
            meta[key] = val
            if key == "No. Variables":
                n_vars = int(val)
            elif key == "No. Points":
                n_pts = int(val)
            elif key == "Flags" and "complex" in val.lower():
                is_complex = True
        idx += 1

    if n_vars == 0 or n_pts == 0:
        raise ValueError(f"Rawfile {raw_path} contains no simulation data (vars={n_vars}, pts={n_pts}).")

    tokens: list[str] = []
    for raw_line in lines[idx:]:
        stripped = raw_line.strip()
        if stripped:
            tokens.extend(stripped.split())

    data: dict[str, np.ndarray] = {}
    if is_complex:
        arr = np.zeros((n_pts, n_vars), dtype=np.complex128)
        cursor = 0
        for p in range(n_pts):
            cursor += 1  # point index
            for v in range(n_vars):
                re_s, im_s = tokens[cursor].split(",")
                arr[p, v] = complex(float(re_s), float(im_s))
                cursor += 1
    else:
        arr = np.zeros((n_pts, n_vars), dtype=np.float64)
        cursor = 0
        for p in range(n_pts):
            cursor += 1  # point index
            for v in range(n_vars):
                arr[p, v] = float(tokens[cursor])
                cursor += 1

    for col_idx, name, _unit in variables:
        data[name] = arr[:, col_idx]

    return {"meta": meta, "variables": variables, "data": data}


def run_netlist(
    cir_path: str | Path,
    analysis_cmd: str = "run",
    load_codemodels: bool = False,
) -> dict[str, Any]:
    """Execute a .cir netlist via ngspice.dll and return parsed vectors + logs.

    Args:
        cir_path: Path to the SPICE netlist (absolute or relative to workspace root).
        analysis_cmd: Ngspice command to run after sourcing (e.g., 'run' or 'dc VFIELD 0 30 0.25').
        load_codemodels: If True, loads KiCad XSPICE codemodels (.cm) using forward slashes.
    """
    _LOGS.clear()
    dll = _get_ngspice()
    workspace_root = Path(__file__).resolve().parents[2]
    cir_abs = Path(cir_path).resolve()
    if not cir_abs.exists():
        raise FileNotFoundError(f"Netlist not found: {cir_abs}")

    rel_cir = cir_abs.relative_to(workspace_root).as_posix()
    temp_raw_rel = f"01_circuits/spice_models/_tmp_{uuid.uuid4().hex[:10]}.raw"
    temp_raw_abs = workspace_root / temp_raw_rel

    prev_cwd = Path.cwd()
    try:
        os.chdir(workspace_root)
        _cmd(dll, "destroy all")
        _cmd(dll, "remcirc")
        if load_codemodels and KICAD_CODEMODEL_DIR.exists():
            for cm in sorted(KICAD_CODEMODEL_DIR.glob("*.cm")):
                _cmd(dll, f"codemodel {cm.as_posix()}")

        _cmd(dll, f"source {rel_cir}")
        _cmd(dll, analysis_cmd)
        _cmd(dll, "set filetype=ascii")
        _cmd(dll, f"write {temp_raw_rel}")

        if not temp_raw_abs.exists():
            raise RuntimeError(
                "Ngspice failed to write rawfile. Logs:\n" + "\n".join(_LOGS)
            )

        parsed = parse_ascii_rawfile(temp_raw_abs)
        parsed["logs"] = list(_LOGS)
        return parsed
    finally:
        if temp_raw_abs.exists():
            temp_raw_abs.unlink(missing_ok=True)
        os.chdir(prev_cwd)


def parse_netlist_components(cir_path: str | Path) -> dict[str, str]:
    """Extract passive/component values (e.g., R101 -> '2.7k') from a SPICE netlist."""
    text = Path(cir_path).read_text(encoding="utf-8", errors="replace")
    components: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("*", ".", "+", ";")):
            continue
        # Remove inline comment
        line = re.split(r"[;$]", line, maxsplit=1)[0].strip()
        tokens = line.split()
        if len(tokens) >= 4 and tokens[0][0].upper() in {"R", "C", "L"}:
            ref = tokens[0].upper()
            # Find the value token (usually token[3], unless model/params follow)
            components[ref] = tokens[3]
    return components
