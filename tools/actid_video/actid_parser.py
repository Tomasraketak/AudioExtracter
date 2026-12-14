"""
Parser for Daidalos / Ariadna V2 `.actid` log files and continuous Master command builder.

Handles:
- Log header metadata (# daidalos ACTID log, # host_start, # gui_params)
- KH, KS, KE, KD, OK ACTID, ERR ACTID lines (with or without leading host_monotonic_s)
- 32-bit unsigned micros() wraparound (every ~71.58 minutes)
- Sequence gap detection for dropped USB lines and automatic reconstruction from
  Ariadna_V2/Diagnostics/diag_actid.py build_plan()
- Interrupted runs (KD with reason user/gui/rbf/state/mode/servocheck)
- Zero-order hold 5 ms Master tick command evaluation u(t), phys(t), us(t)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .plan_loader import (
    DIAG_ACTID_SOURCE,
    LED_NAMES,
    MASK_ALL,
    build_plan,
    parse_k,
    plan_duration_ms,
    seg_led,
    seg_u,
)

UINT32_MOD = 1 << 32
UINT32_HALF = 1 << 31


class MicrosUnwrapper:
    """Unwrap 32-bit unsigned microsecond timestamps relative to a monotonic anchor."""

    def __init__(self, initial_u32: int):
        self.t0_u64: int = int(initial_u32) & 0xFFFFFFFF
        self.ref_u64: int = self.t0_u64

    def unwrap_u64(self, raw_u32: int, advance: bool = True) -> int:
        raw = int(raw_u32) & 0xFFFFFFFF
        diff = (raw - (self.ref_u64 & 0xFFFFFFFF)) & 0xFFFFFFFF
        if diff >= UINT32_HALF:
            diff -= UINT32_MOD
        val = self.ref_u64 + diff
        if advance and val > self.ref_u64:
            self.ref_u64 = val
        return val

    def unwrap_s(self, raw_u32: int, advance: bool = True) -> float:
        """Return time in seconds relative to t0_u64."""
        return (self.unwrap_u64(raw_u32, advance=advance) - self.t0_u64) * 1e-6


@dataclass
class SegmentInstance:
    """One executed segment from the ACTID plan."""

    idx: int
    group: int
    type: str
    led: str
    u0: float
    u1: float
    f_hz: float
    dur_ms: int
    t_nom_s: float
    t_cmd_s: float
    t_end_s: float
    observed_ks: bool = False


@dataclass
class LedEdge:
    """Single LED color transition in Master time."""

    t_led_s: float
    t_cmd_s: float
    led: str
    u: float
    us: float
    phys: float
    seg_idx: int
    group: int
    inferred: bool = False
    seq: int | None = None


@dataclass
class ActidRun:
    """Parsed and reconstructed ACTID run in Master clock coordinates (seconds from t0_us)."""

    path: str
    log_version: int
    host_start: str
    gui_params: dict[str, Any]
    kh: dict[str, Any]
    plan: list[dict[str, Any]]
    segments: list[SegmentInstance]
    edges: list[LedEdge]
    kd: dict[str, Any] | None
    t_end_s: float
    end_reason: str
    completed: bool
    rejected: bool
    errors: list[str]
    ok_lines: list[str]
    lost_lines: int
    seq_gaps: list[tuple[int, int]]
    tick_s: float
    tick_phase_s: float
    n_ks_received: int
    n_ke_received: int
    diag_actid_source: str = DIAG_ACTID_SOURCE
    raw_ks: list[dict[str, Any]] = field(default_factory=list)
    raw_ke: list[dict[str, Any]] = field(default_factory=list)

    @property
    def axis(self) -> str:
        return str(self.kh.get("axis", "X"))

    @property
    def unit(self) -> str:
        return str(self.kh.get("unit", "deg_nozzle"))

    @property
    def phys0(self) -> float:
        return float(self.kh.get("phys0", 0.0))

    @property
    def phys_per_u(self) -> float:
        return float(self.kh.get("phys_per_u", 5.0))

    @property
    def us0(self) -> float:
        return float(self.kh.get("us0", 1500.0))

    @property
    def us_per_u(self) -> float:
        return float(self.kh.get("us_per_u", 100.0))

    @property
    def us_lo(self) -> float:
        return float(self.kh.get("us_lo", 900.0))

    @property
    def us_hi(self) -> float:
        return float(self.kh.get("us_hi", 2100.0))

    @property
    def tvc_ratio(self) -> float:
        return float(self.kh.get("tvc_ratio", 2.0))

    @property
    def us_per_deg(self) -> float:
        return float(self.kh.get("us_per_deg", 10.0))

    @property
    def pwm_hz(self) -> float:
        return float(self.kh.get("pwm_hz", 339.0))

    def u_to_us(self, u: np.ndarray | float, quantize: bool = True) -> np.ndarray | float:
        """Convert normalized u to actual servo pulse in us (with limits & PCA9685 quantization)."""
        us_raw = self.us0 + np.asarray(u, dtype=np.float64) * self.us_per_u
        if self.us_lo < self.us_hi:
            us_lim = np.clip(us_raw, self.us_lo, self.us_hi)
        else:
            us_lim = us_raw
        if quantize and self.pwm_hz > 0.0:
            scale = 4096.0 * self.pwm_hz * 1e-6
            counts = np.round(us_lim * scale)
            out = counts / scale
        else:
            out = us_lim
        return float(out) if np.ndim(u) == 0 else out

    def u_to_phys(self, u: np.ndarray | float) -> np.ndarray | float:
        """Convert normalized u to physical units (nozzle deg for TVC, k for clamp)."""
        out = self.phys0 + np.asarray(u, dtype=np.float64) * self.phys_per_u
        return float(out) if np.ndim(u) == 0 else out

    def command_at(
        self,
        t_master_s: np.ndarray | float,
        zoh: bool = True,
    ) -> dict[str, np.ndarray]:
        """
        Evaluate Master command at arbitrary Master timestamps t_master_s.

        When zoh=True (default), models the firmware's 5 ms tick zero-order hold:
        the command active at time t is the value evaluated at the most recent Master
        tick t_tick <= t. Outside [0, t_end_s], returns u=0 (parked neutral).

        Returns dict with numpy arrays:
            u, u_eff, phys, us, seg_idx, group, led_idx
        """
        t_arr = np.atleast_1d(np.asarray(t_master_s, dtype=np.float64))
        n = t_arr.size

        u = np.zeros(n, dtype=np.float64)
        seg_idx = np.full(n, -1, dtype=np.int32)
        group = np.zeros(n, dtype=np.int32)
        led_idx = np.zeros(n, dtype=np.int32)  # 0 = off

        if not self.segments or self.t_end_s <= 0.0:
            us = np.asarray(self.u_to_us(u), dtype=np.float64)
            phys = np.asarray(self.u_to_phys(u), dtype=np.float64)
            return {
                "u": u,
                "u_eff": u.copy(),
                "phys": phys,
                "us": us,
                "seg_idx": seg_idx,
                "group": group,
                "led_idx": led_idx,
            }

        if zoh and self.tick_s > 0.0:
            # Quantize to most recent Master tick <= t (with 1 ns guard against IEEE-754 rounding)
            t_eval = np.floor((t_arr - self.tick_phase_s + 1e-9) / self.tick_s) * self.tick_s + self.tick_phase_s
        else:
            t_eval = t_arr.copy()

        seg_starts = np.array([s.t_nom_s for s in self.segments], dtype=np.float64)
        seg_ends = np.array([s.t_end_s for s in self.segments], dtype=np.float64)
        led_to_i = {name: i for i, name in enumerate(LED_NAMES)}

        active = (t_eval >= seg_starts[0]) & (t_arr <= self.t_end_s)
        if np.any(active):
            t_act = t_eval[active]
            pos = np.searchsorted(seg_starts, t_act, side="right") - 1
            pos = np.clip(pos, 0, len(self.segments) - 1)
            # Only keep points within the segment's end
            in_seg = t_act < seg_ends[pos] + 1e-9
            act_indices = np.flatnonzero(active)
            for k_local, s_pos in enumerate(pos):
                if not in_seg[k_local]:
                    continue
                k = act_indices[k_local]
                seg = self.segments[int(s_pos)]
                dt = float(t_act[k_local] - seg.t_nom_s)
                seg_dict = {
                    "type": seg.type,
                    "led": seg.led,
                    "group": seg.group,
                    "u0": seg.u0,
                    "u1": seg.u1,
                    "f_hz": seg.f_hz,
                    "dur_ms": seg.dur_ms,
                }
                u[k] = seg_u(seg_dict, dt)
                seg_idx[k] = seg.idx
                group[k] = seg.group
                led_idx[k] = led_to_i.get(seg_led(seg_dict, dt), 0)

        us = np.asarray(self.u_to_us(u, quantize=True), dtype=np.float64)
        if abs(self.us_per_u) > 1e-9:
            u_eff = (us - self.us0) / self.us_per_u
        else:
            u_eff = u.copy()
        phys = np.asarray(self.u_to_phys(u_eff), dtype=np.float64)
        return {
            "u": u,
            "u_eff": u_eff,
            "phys": phys,
            "us": us,
            "seg_idx": seg_idx,
            "group": group,
            "led_idx": led_idx,
        }


def _strip_host_prefix(raw_line: str) -> tuple[float | None, str]:
    """Split optional leading '<host_monotonic_s> <Master line>'."""
    s = raw_line.strip()
    if not s:
        return None, ""
    if s.startswith(("KH ", "KS ", "KE ", "KD ", "OK ", "ERR ")):
        return None, s
    parts = s.split(None, 1)
    if len(parts) == 2:
        try:
            host_t = float(parts[0])
            return host_t, parts[1].strip()
        except ValueError:
            return None, s
    return None, s


def _expected_plan_edges(
    plan: list[dict[str, Any]],
    kh: dict[str, Any],
    tick_s: float,
    tick_phase_s: float,
    t_end_s: float,
    u_to_us_fn,
    u_to_phys_fn,
) -> list[LedEdge]:
    """
    Simulate the firmware's aid_run_tick() at Master 5 ms ticks to produce the
    exact nominal list of LED transitions for filling lost USB KE lines.
    """
    edges: list[LedEdge] = []
    if not plan:
        return edges

    seg_starts: list[float] = []
    acc = 0.0
    for seg in plan:
        seg_starts.append(acc)
        acc += seg["dur_ms"] * 1e-3
    total_s = min(acc, t_end_s)

    led_prev: str | None = None
    # Step through ticks using exact integer index to avoid drift
    n_ticks = int(math.ceil((total_s - tick_phase_s) / tick_s)) + 1
    seg_i = 0
    for k in range(max(0, n_ticks)):
        t_tick = tick_phase_s + k * tick_s
        if t_tick < 0.0:
            continue
        if t_tick >= total_s:
            break
        while seg_i + 1 < len(plan) and t_tick >= seg_starts[seg_i + 1] - 1e-9:
            seg_i += 1
        s = plan[seg_i]
        dt = t_tick - seg_starts[seg_i]
        if dt >= s["dur_ms"] * 1e-3 - 1e-9 and seg_i + 1 >= len(plan):
            break
        led = seg_led(s, dt)
        if led != led_prev:
            led_prev = led
            u_val = seg_u(s, dt)
            # In firmware t_led is ~0.1 ms after t_cmd
            edges.append(
                LedEdge(
                    t_led_s=t_tick + 1e-4,
                    t_cmd_s=t_tick,
                    led=led,
                    u=u_val,
                    us=float(u_to_us_fn(u_val)),
                    phys=float(u_to_phys_fn(u_val)),
                    seg_idx=seg_i,
                    group=int(s["group"]),
                    inferred=True,
                    seq=None,
                )
            )
    return edges


def parse_actid_file(path: str | Path) -> ActidRun:
    """Parse an `.actid` log file and reconstruct continuous commands and LED edges."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    return parse_actid_text(text, source_path=str(p))


def parse_actid_text(text: str, source_path: str = "<memory>") -> ActidRun:
    """Parse `.actid` log content from a string."""
    log_version = 1
    host_start = ""
    gui_params: dict[str, Any] = {}
    kh: dict[str, Any] | None = None
    kd: dict[str, Any] | None = None
    errors: list[str] = []
    ok_lines: list[str] = []

    raw_ks_entries: list[tuple[float | None, dict[str, Any]]] = []
    raw_ke_entries: list[tuple[float | None, dict[str, Any]]] = []
    kd_host_t: float | None = None

    last_seq: int | None = None
    lost_lines = 0
    seq_gaps: list[tuple[int, int]] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if line.startswith("# daidalos ACTID log"):
                parts = line.split()
                if parts:
                    try:
                        log_version = int(parts[-1])
                    except ValueError:
                        pass
            elif line.startswith("# host_start "):
                host_start = line[len("# host_start "):].strip()
            elif line.startswith("# gui_params "):
                try:
                    gui_params = json.loads(line[len("# gui_params "):].strip())
                except json.JSONDecodeError:
                    gui_params = {}
            continue

        host_t, mline = _strip_host_prefix(line)
        if not mline:
            continue
        if mline.startswith("ERR ACTID"):
            errors.append(mline)
            continue
        if mline.startswith("OK ACTID"):
            ok_lines.append(mline)
            continue

        parsed = parse_k(mline)
        if parsed is None:
            continue

        seq = parsed.get("seq")
        if seq is not None:
            if last_seq is not None and seq > last_seq + 1:
                lost_lines += seq - last_seq - 1
                seq_gaps.append((last_seq + 1, seq - 1))
            if last_seq is None and seq > 0:
                lost_lines += seq
                seq_gaps.append((0, seq - 1))
            last_seq = seq

        kind = parsed["kind"]
        if kind == "KH":
            kh = parsed
        elif kind == "KS":
            raw_ks_entries.append((host_t, parsed))
        elif kind == "KE":
            raw_ke_entries.append((host_t, parsed))
        elif kind == "KD":
            kd = parsed
            kd_host_t = host_t

    if kh is None:
        if errors:
            return ActidRun(
                path=source_path,
                log_version=log_version,
                host_start=host_start,
                gui_params=gui_params,
                kh={},
                plan=[],
                segments=[],
                edges=[],
                kd=kd,
                t_end_s=0.0,
                end_reason="error",
                completed=False,
                rejected=True,
                errors=errors,
                ok_lines=ok_lines,
                lost_lines=lost_lines,
                seq_gaps=seq_gaps,
                tick_s=0.005,
                tick_phase_s=0.0,
                n_ks_received=0,
                n_ke_received=0,
            )
        raise ValueError(f"No KH header found in ACTID log: {source_path}")

    mask = int(kh.get("mask", MASK_ALL))
    hold_ms = int(kh.get("hold_ms", 1000))
    tick_us = int(kh.get("tick_us", 5000))
    tick_s = max(1e-4, tick_us * 1e-6)
    plan = build_plan(mask, hold_ms)
    if not plan:
        raise ValueError(f"Invalid ACTID plan parameters in KH: mask={mask}, hold_ms={hold_ms}")

    # Determine uint32 micros() anchor
    if "t0_us" in kh:
        t0_u32 = int(kh["t0_us"]) & 0xFFFFFFFF
    elif raw_ks_entries:
        t0_u32 = int(raw_ks_entries[0][1]["t_nom_us"]) & 0xFFFFFFFF
    elif raw_ke_entries:
        t0_u32 = int(raw_ke_entries[0][1]["t_cmd_us"]) & 0xFFFFFFFF
    else:
        t0_u32 = 0

    # Merge KS, KE, KD in seq order so the micros() unwrapper advances monotonically!
    events: list[tuple[int, str, dict[str, Any]]] = []
    for _, ks in raw_ks_entries:
        events.append((int(ks["seq"]), "KS", ks))
    for _, ke in raw_ke_entries:
        events.append((int(ke["seq"]), "KE", ke))
    if kd is not None:
        events.append((int(kd["seq"]), "KD", kd))
    events.sort(key=lambda item: item[0])

    unwrapper = MicrosUnwrapper(t0_u32)
    ks_by_idx: dict[int, dict[str, Any]] = {}
    unwrapped_ks: list[dict[str, Any]] = []
    unwrapped_ke: list[dict[str, Any]] = []
    kd_unwrapped: dict[str, Any] | None = None

    for _, kind, rec in events:
        if kind == "KS":
            t_nom_s = unwrapper.unwrap_s(rec["t_nom_us"], advance=False)
            t_cmd_s = unwrapper.unwrap_s(rec["t_us"], advance=True)
            item = dict(rec)
            item["t_nom_s"] = t_nom_s
            item["t_cmd_s"] = t_cmd_s
            ks_by_idx[int(rec["idx"])] = item
            unwrapped_ks.append(item)
        elif kind == "KE":
            t_cmd_s = unwrapper.unwrap_s(rec["t_cmd_us"], advance=True)
            t_led_s = unwrapper.unwrap_s(rec["t_led_us"], advance=True)
            item = dict(rec)
            item["t_cmd_s"] = t_cmd_s
            item["t_led_s"] = t_led_s
            unwrapped_ke.append(item)
        elif kind == "KD":
            t_end_kd = unwrapper.unwrap_s(rec["t_us"], advance=True)
            kd_unwrapped = dict(rec)
            kd_unwrapped["t_s"] = t_end_kd
            if kd_host_t is not None:
                kd_unwrapped["host_t"] = kd_host_t

    # Estimate Master tick phase modulo tick_s from observed KS/KE t_cmd_s
    # Note: in firmware, KS/KE t_cmd_s occurs on ticks ~ t_phase + k * tick_s
    cmd_times = [k["t_cmd_s"] for k in unwrapped_ke] + [k["t_cmd_s"] for k in unwrapped_ks]
    if cmd_times:
        # Circular mean of phase modulo tick_s
        angles = 2.0 * math.pi * (np.asarray(cmd_times, dtype=np.float64) % tick_s) / tick_s
        mean_angle = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
        if mean_angle < 0.0:
            mean_angle += 2.0 * math.pi
        tick_phase_s = (mean_angle / (2.0 * math.pi)) * tick_s
        if tick_phase_s >= tick_s - 1e-6 or tick_phase_s < 1e-6:
            tick_phase_s = 0.0
    else:
        tick_phase_s = 0.0

    # Determine end time and completion status
    nominal_total_s = plan_duration_ms(plan) * 1e-3
    if kd_unwrapped is not None:
        t_end_s = float(kd_unwrapped["t_s"])
        end_reason = str(kd_unwrapped.get("reason", "unknown"))
        completed = end_reason == "done"
    else:
        # No KD line (truncated log or lost KD): infer from last event or full plan
        last_ev_s = max([0.0] + [k["t_led_s"] for k in unwrapped_ke] + [k["t_cmd_s"] for k in unwrapped_ks])
        if last_ev_s > nominal_total_s - 2.0:
            t_end_s = nominal_total_s
            end_reason = "truncated_near_end"
            completed = False
        else:
            t_end_s = max(last_ev_s, nominal_total_s if not unwrapped_ke and not unwrapped_ks else last_ev_s)
            end_reason = "truncated"
            completed = False

    # Build SegmentInstance list clipped to t_end_s
    segments: list[SegmentInstance] = []
    t_acc = 0.0
    for idx, s in enumerate(plan):
        dur_s = s["dur_ms"] * 1e-3
        if t_acc >= t_end_s - 1e-6 and idx > 0:
            break
        ks_obs = ks_by_idx.get(idx)
        t_nom_s = ks_obs["t_nom_s"] if ks_obs is not None else t_acc
        # Guard against small floating drift while keeping nominal plan aligned
        if ks_obs is not None and abs(t_nom_s - t_acc) < 0.05:
            t_nom_use = t_nom_s
        else:
            t_nom_use = t_acc
        t_cmd_use = ks_obs["t_cmd_s"] if ks_obs is not None else (
            math.ceil((t_nom_use - tick_phase_s) / tick_s) * tick_s + tick_phase_s
        )
        t_seg_end = min(t_nom_use + dur_s, t_end_s)
        segments.append(
            SegmentInstance(
                idx=idx,
                group=int(s["group"]),
                type=str(s["type"]),
                led=str(s["led"]),
                u0=float(s["u0"]),
                u1=float(s["u1"]),
                f_hz=float(s["f_hz"]),
                dur_ms=int(s["dur_ms"]),
                t_nom_s=float(t_nom_use),
                t_cmd_s=float(t_cmd_use),
                t_end_s=float(t_seg_end),
                observed_ks=ks_obs is not None,
            )
        )
        t_acc += dur_s

    # Helper functions for us / phys
    us0 = float(kh.get("us0", 1500.0))
    us_per_u = float(kh.get("us_per_u", 100.0))
    us_lo = float(kh.get("us_lo", 900.0))
    us_hi = float(kh.get("us_hi", 2100.0))
    pwm_hz = float(kh.get("pwm_hz", 339.0))
    phys0 = float(kh.get("phys0", 0.0))
    phys_per_u = float(kh.get("phys_per_u", 5.0))

    def _u_to_us(u_val: float) -> float:
        raw = us0 + u_val * us_per_u
        if us_lo < us_hi:
            raw = min(max(raw, us_lo), us_hi)
        if pwm_hz > 0.0:
            sc = 4096.0 * pwm_hz * 1e-6
            return round(raw * sc) / sc
        return raw

    def _u_to_phys(u_val: float) -> float:
        return phys0 + u_val * phys_per_u

    # Reconstruct full LED edge list:
    # Start from expected nominal edges, then replace every matched edge with the exact observed KE!
    expected_edges = _expected_plan_edges(
        plan, kh, tick_s, tick_phase_s, t_end_s, _u_to_us, _u_to_phys
    )

    seg_starts_arr = np.array([s.t_nom_s for s in segments], dtype=np.float64) if segments else np.array([])

    def _find_seg_for_time(t_s: float) -> tuple[int, int]:
        if seg_starts_arr.size == 0:
            return -1, 0
        pos = int(np.searchsorted(seg_starts_arr, t_s + 1e-6, side="right") - 1)
        pos = max(0, min(pos, len(segments) - 1))
        return segments[pos].idx, segments[pos].group

    # Match observed KE lines to expected edges (tolerance 15 ms & same LED color)
    used_exp = [False] * len(expected_edges)
    merged_edges: list[LedEdge] = []

    exp_cursor = 0
    for ke in unwrapped_ke:
        t_led = float(ke["t_led_s"])
        t_cmd = float(ke["t_cmd_s"])
        led = str(ke["led"])
        # Look for closest unused expected edge with matching color near t_led
        best_j = -1
        best_dt = 0.025  # 25 ms window handles slight tick jitter
        for j in range(max(0, exp_cursor - 3), min(len(expected_edges), exp_cursor + 25)):
            if used_exp[j]:
                continue
            if expected_edges[j].led != led:
                continue
            dt = abs(expected_edges[j].t_led_s - t_led)
            if dt < best_dt:
                best_dt = dt
                best_j = j
        if best_j >= 0:
            used_exp[best_j] = True
            exp_cursor = best_j + 1
            s_idx = expected_edges[best_j].seg_idx
            grp = expected_edges[best_j].group
        else:
            s_idx, grp = _find_seg_for_time(t_cmd)

        merged_edges.append(
            LedEdge(
                t_led_s=t_led,
                t_cmd_s=t_cmd,
                led=led,
                u=float(ke["u"]),
                us=float(ke["us"]),
                phys=float(ke["phys"]),
                seg_idx=s_idx,
                group=grp,
                inferred=False,
                seq=int(ke["seq"]),
            )
        )

    # Insert any missing (lost USB) edges from expected_edges that weren't matched
    for j, exp_e in enumerate(expected_edges):
        if not used_exp[j]:
            # Check there isn't already an observed edge within 8 ms of same color
            dup = any(
                abs(obs.t_led_s - exp_e.t_led_s) < 0.008 and obs.led == exp_e.led
                for obs in merged_edges
            )
            if not dup:
                merged_edges.append(exp_e)

    merged_edges.sort(key=lambda e: e.t_led_s)

    # Remove consecutive duplicate colors (can only happen if a very fast pair lost one edge)
    cleaned_edges: list[LedEdge] = []
    for e in merged_edges:
        if cleaned_edges and cleaned_edges[-1].led == e.led:
            # Prefer observed over inferred
            if cleaned_edges[-1].inferred and not e.inferred:
                cleaned_edges[-1] = e
            continue
        cleaned_edges.append(e)

    return ActidRun(
        path=source_path,
        log_version=log_version,
        host_start=host_start,
        gui_params=gui_params,
        kh=kh,
        plan=plan,
        segments=segments,
        edges=cleaned_edges,
        kd=kd_unwrapped,
        t_end_s=float(t_end_s),
        end_reason=end_reason,
        completed=completed,
        rejected=bool(errors) and not unwrapped_ke and not unwrapped_ks,
        errors=errors,
        ok_lines=ok_lines,
        lost_lines=lost_lines,
        seq_gaps=seq_gaps,
        tick_s=tick_s,
        tick_phase_s=tick_phase_s,
        n_ks_received=len(unwrapped_ks),
        n_ke_received=len(unwrapped_ke),
        diag_actid_source=DIAG_ACTID_SOURCE,
        raw_ks=unwrapped_ks,
        raw_ke=unwrapped_ke,
    )
