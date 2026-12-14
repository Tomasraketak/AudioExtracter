"""
Loader for Daidalos / Ariadna V2 ACTID plan helpers (build_plan, seg_u, seg_led, parse_k).

Tries to import Ariadna_V2/Diagnostics/diag_actid.py directly from a local
Daidalos_Landing_Rocket_Code checkout (via explicit path, DAIDALOS_REPO env var,
or standard sibling directories). When AudioExtracter runs standalone without
that repository present, falls back to an exact verified mirror of the pure-Python
section of Ariadna_V2/Diagnostics/diag_actid.py.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
from types import ModuleType
from typing import Any

# ============================================================================
#  Exact mirror of Ariadna_V2/Diagnostics/diag_actid.py (pure-Python core)
#  Kept strictly identical to common/ariadna_actid.h.
# ============================================================================
_FALLBACK_LED_NAMES = ["off", "white", "blue", "green", "red", "yellow", "cyan", "magenta"]
_FALLBACK_LED_RGB = {
    "off": "#202020", "white": "#ffffff", "blue": "#0000ff", "green": "#00ff00",
    "red": "#ff0000", "yellow": "#ffff00", "cyan": "#00ffff", "magenta": "#ff00ff",
}
_FALLBACK_GROUP_NAMES = {
    0: "synchronizace / pauza",
    1: "skoky",
    2: "rampy",
    3: "sinus malý",
    4: "sinus velký",
    5: "náhodný telegraf (PRBS)",
}
_FALLBACK_MASK_ALL = 0x1F
_FALLBACK_STEP_A = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
_FALLBACK_REV_A = [0.2, 0.4, 0.6, 0.8, 1.0]
_FALLBACK_RATES = [1.0, 2.0, 4.0, 10.0, 20.0, 40.0, 100.0]
_FALLBACK_SINE_F = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 14.0, 20.0]
_FALLBACK_SINE_A_S, _FALLBACK_SINE_A_L = 0.2, 0.8
_FALLBACK_PRBS_A, _FALLBACK_PRBS_MS = 0.5, 20000
_FALLBACK_PRBS_HOLD = [20, 40, 80, 160, 320]
_FALLBACK_PRBS_SEED = 0x2545F491


def _fb_seg(typ: str, led: str, group: int, u0: float, u1: float, f: float, ms: int) -> dict:
    return {"type": typ, "led": led, "group": group, "u0": u0, "u1": u1, "f_hz": f, "dur_ms": int(ms)}


def _fb_build_plan(mask: int = _FALLBACK_MASK_ALL, hold_ms: int = 1000) -> list[dict]:
    mask &= _FALLBACK_MASK_ALL
    if not mask or hold_ms < 200 or hold_ms > 5000:
        return []
    p: list[dict] = []

    def hold(g: int, u: float, led: str, ms: int) -> None:
        p.append(_fb_seg("hold", led, g, u, u, 0.0, ms))

    def sync() -> None:
        hold(0, 0.0, "off", 1000)
        for _ in range(5):
            hold(0, 0.0, "white", 100)
            hold(0, 0.0, "off", 100)
        hold(0, 0.0, "off", 900)

    def header(g: int) -> None:
        hold(0, 0.0, "off", 300)
        for _ in range(g):
            hold(0, 0.0, "magenta", 150)
            hold(0, 0.0, "off", 150)
        hold(0, 0.0, "blue", 700)

    sync()
    if mask & 1:
        header(1)
        for a in _FALLBACK_STEP_A:
            hold(1, a, "green", hold_ms)
            hold(1, 0.0, "blue", hold_ms)
            hold(1, -a, "red", hold_ms)
            hold(1, 0.0, "blue", hold_ms)
        for a in _FALLBACK_REV_A:
            hold(1, -a, "red", hold_ms)
            hold(1, a, "green", hold_ms)
            hold(1, -a, "red", hold_ms)
            hold(1, 0.0, "blue", hold_ms)
    if mask & 2:
        header(2)
        for r in _FALLBACK_RATES:
            t1 = int(1000.0 / r + 0.5)
            p.append(_fb_seg("ramp", "cyan", 2, 0.0, -1.0, 0.0, t1))
            hold(2, -1.0, "red", 500)
            p.append(_fb_seg("ramp", "yellow", 2, -1.0, 1.0, 0.0, 2 * t1))
            hold(2, 1.0, "green", 500)
            p.append(_fb_seg("ramp", "cyan", 2, 1.0, 0.0, 0.0, t1))
            hold(2, 0.0, "blue", 500)
    for g in (3, 4):
        if not mask & (1 << (g - 1)):
            continue
        header(g)
        a = _FALLBACK_SINE_A_S if g == 3 else _FALLBACK_SINE_A_L
        for f in _FALLBACK_SINE_F:
            cyc = max(3, math.ceil(3.0 * f - 1e-3))
            p.append(_fb_seg("sine", "green", g, 0.0, a, f, int(cyc * 1000.0 / f + 0.5)))
            hold(g, 0.0, "blue", 700)
    if mask & 16:
        header(5)
        s, t, sign = _FALLBACK_PRBS_SEED, 0, 1.0
        while t < _FALLBACK_PRBS_MS:
            s ^= (s << 13) & 0xFFFFFFFF
            s ^= s >> 17
            s ^= (s << 5) & 0xFFFFFFFF
            ms = _FALLBACK_PRBS_HOLD[s % 5]
            hold(5, sign * _FALLBACK_PRBS_A, "green" if sign > 0 else "red", ms)
            sign = -sign
            t += ms
        hold(5, 0.0, "blue", 1000)
    sync()
    return p


def _fb_seg_u(s: dict, t: float) -> float:
    d = s["dur_ms"] * 1e-3
    t = min(max(t, 0.0), d)
    if s["type"] == "ramp":
        return s["u0"] + (s["u1"] - s["u0"]) * (t / d if d > 0 else 1.0)
    if s["type"] == "sine":
        return s["u0"] + s["u1"] * math.sin(2.0 * math.pi * s["f_hz"] * t)
    return s["u1"]


def _fb_seg_led(s: dict, t: float) -> str:
    if s["type"] != "sine":
        return s["led"]
    return "red" if int(2.0 * s["f_hz"] * max(t, 0.0)) & 1 else "green"


def _fb_plan_duration_ms(plan: list[dict]) -> int:
    return sum(s["dur_ms"] for s in plan)


def _fb_parse_k(line: str) -> dict | None:
    try:
        if line.startswith("KH "):
            d = json.loads(line[3:])
            d["kind"] = "KH"
            return d
        p = line.split()
        if p[0] == "KS" and len(p) >= 11:
            return {
                "kind": "KS", "seq": int(p[1]), "t_nom_us": int(p[2]), "t_us": int(p[3]),
                "idx": int(p[4]), "group": int(p[5]), "type": p[6], "u0": float(p[7]),
                "u1": float(p[8]), "f_hz": float(p[9]), "dur_ms": int(p[10]),
            }
        if p[0] == "KE" and len(p) >= 8:
            return {
                "kind": "KE", "seq": int(p[1]), "t_led_us": int(p[2]), "t_cmd_us": int(p[3]),
                "led": p[4], "u": float(p[5]), "us": float(p[6]), "phys": float(p[7]),
            }
        if p[0] == "KD" and len(p) >= 4:
            return {"kind": "KD", "seq": int(p[1]), "t_us": int(p[2]), "reason": p[3]}
    except (ValueError, IndexError, json.JSONDecodeError):
        return None
    return None


def _candidate_diag_actid_paths(explicit_path: str | Path | None = None) -> list[Path]:
    candidates: list[Path] = []
    if explicit_path:
        p = Path(explicit_path)
        if p.is_dir():
            candidates.append(p / "Ariadna_V2" / "Diagnostics" / "diag_actid.py")
            candidates.append(p / "diag_actid.py")
        else:
            candidates.append(p)
    env_repo = os.environ.get("DAIDALOS_REPO")
    if env_repo:
        p = Path(env_repo)
        candidates.append(p / "Ariadna_V2" / "Diagnostics" / "diag_actid.py")
        candidates.append(p / "diag_actid.py")
    here = Path(__file__).resolve()
    # Inside Daidalos repo itself (if copied there) or sibling repo next to AudioExtracter
    for parent in [here.parents[2], here.parents[3]]:
        candidates.append(parent / "Ariadna_V2" / "Diagnostics" / "diag_actid.py")
        candidates.append(parent / "Daidalos_Landing_Rocket_Code" / "Ariadna_V2" / "Diagnostics" / "diag_actid.py")
    return candidates


def load_diag_actid(explicit_path: str | Path | None = None) -> tuple[ModuleType | None, str]:
    """Load diag_actid.py if present on disk; returns (module_or_None, source_label)."""
    for cand in _candidate_diag_actid_paths(explicit_path):
        if cand.is_file():
            try:
                spec = importlib.util.spec_from_file_location("daidalos_diag_actid", str(cand))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    if all(hasattr(mod, fn) for fn in ("build_plan", "seg_u", "seg_led", "parse_k")):
                        return mod, str(cand)
            except Exception:
                continue
    return None, "bundled_mirror"


_EXT_MOD, DIAG_ACTID_SOURCE = load_diag_actid()


def _pick(name: str, fallback: Any) -> Any:
    return getattr(_EXT_MOD, name) if _EXT_MOD is not None and hasattr(_EXT_MOD, name) else fallback


LED_NAMES: list[str] = _pick("LED_NAMES", _FALLBACK_LED_NAMES)
LED_RGB: dict[str, str] = _pick("LED_RGB", _FALLBACK_LED_RGB)
GROUP_NAMES: dict[int, str] = _pick("GROUP_NAMES", _FALLBACK_GROUP_NAMES)
MASK_ALL: int = _pick("MASK_ALL", _FALLBACK_MASK_ALL)
STEP_A: list[float] = _pick("STEP_A", _FALLBACK_STEP_A)
REV_A: list[float] = _pick("REV_A", _FALLBACK_REV_A)
RATES: list[float] = _pick("RATES", _FALLBACK_RATES)
SINE_F: list[float] = _pick("SINE_F", _FALLBACK_SINE_F)
SINE_A_S: float = _pick("SINE_A_S", _FALLBACK_SINE_A_S)
SINE_A_L: float = _pick("SINE_A_L", _FALLBACK_SINE_A_L)
PRBS_A: float = _pick("PRBS_A", _FALLBACK_PRBS_A)
PRBS_MS: int = _pick("PRBS_MS", _FALLBACK_PRBS_MS)
PRBS_HOLD: list[int] = _pick("PRBS_HOLD", _FALLBACK_PRBS_HOLD)
PRBS_SEED: int = _pick("PRBS_SEED", _FALLBACK_PRBS_SEED)

build_plan = _pick("build_plan", _fb_build_plan)
seg_u = _pick("seg_u", _fb_seg_u)
seg_led = _pick("seg_led", _fb_seg_led)
plan_duration_ms = _pick("plan_duration_ms", _fb_plan_duration_ms)
parse_k = _pick("parse_k", _fb_parse_k)
