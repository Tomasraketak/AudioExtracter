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
    cmd_src: str = "grid"      # where t_cmd_s came from: "ks" | "ke" | "grid"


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
    # Master tick write times that are KNOWN from the log (KS / KE t_cmd_us), seconds.
    # The firmware's 5 ms tick grid is not aligned with t0_us and is re-phased after a
    # loop overrun (Master_MCU.ino loop(): next_us = micros() + period), so the
    # zero-order hold of a ramp / sine is re-anchored at every known tick.
    tick_anchors_s: list[float] = field(default_factory=list)
    # Command outside the program (before the first tick, after KD): servos_park()
    # parks the TVC at its trim (u = 0) and the clamp OPEN (u = +1).
    park_u: float = 0.0
    led_latency_s: float = 1e-4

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
        Evaluate the Master command at arbitrary Master timestamps t_master_s.

        Mirrors actid_service() / aid_run_tick() of Master_MCU.ino: segment i is applied
        from the first tick that used it (KS t_us, or the KE written in the same tick, or
        the tick grid when both lines were lost) until the next segment's first tick; with
        zoh=True the value is the segment's value at the most recent tick (5 ms zero-order
        hold, the grid re-anchored at every known tick). Before the first tick and after
        KD the axis is parked (servos_park(): TVC trim u = 0, clamp open u = +1).

        Returns dict with numpy arrays:
            u, u_eff, phys, us, seg_idx, group, led_idx
        """
        t_arr = np.atleast_1d(np.asarray(t_master_s, dtype=np.float64))
        n = t_arr.size

        u = np.full(n, float(self.park_u), dtype=np.float64)
        seg_idx = np.full(n, -1, dtype=np.int32)
        group = np.zeros(n, dtype=np.int32)
        led_idx = np.zeros(n, dtype=np.int32)  # 0 = off

        if self.segments and self.t_end_s > 0.0:
            starts = np.array([s.t_cmd_s for s in self.segments], dtype=np.float64)
            active = (t_arr >= starts[0]) & (t_arr < self.t_end_s)
            if np.any(active):
                t_act = t_arr[active]
                pos = np.clip(np.searchsorted(starts, t_act, side="right") - 1, 0, len(self.segments) - 1)
                if zoh and self.tick_s > 0.0:
                    anchors = np.asarray(self.tick_anchors_s, dtype=np.float64)
                    if anchors.size == 0:
                        anchors = starts
                    a_pos = np.searchsorted(anchors, t_act + 1e-9, side="right") - 1
                    a = np.where(a_pos >= 0, anchors[np.clip(a_pos, 0, anchors.size - 1)], starts[pos])
                    a = np.maximum(a, starts[pos])          # never anchor in the previous segment
                    t_tick = a + np.floor((t_act - a) / self.tick_s + 1e-9) * self.tick_s
                else:
                    t_tick = t_act

                typ = np.array([{"ramp": 1, "sine": 2}.get(s.type, 0) for s in self.segments], dtype=np.int8)[pos]
                u0 = np.array([s.u0 for s in self.segments], dtype=np.float64)[pos]
                u1 = np.array([s.u1 for s in self.segments], dtype=np.float64)[pos]
                f_hz = np.array([s.f_hz for s in self.segments], dtype=np.float64)[pos]
                dur = np.array([s.dur_ms * 1e-3 for s in self.segments], dtype=np.float64)[pos]
                t_nom = np.array([s.t_nom_s for s in self.segments], dtype=np.float64)[pos]
                dt = np.clip(t_tick - t_nom, 0.0, dur)

                u_a = np.where(typ == 0, u1, 0.0)
                is_r = typ == 1
                u_a = np.where(is_r, u0 + (u1 - u0) * np.where(dur > 0.0, dt / np.maximum(dur, 1e-12), 1.0), u_a)
                is_s = typ == 2
                u_a = np.where(is_s, u0 + u1 * np.sin(2.0 * math.pi * f_hz * dt), u_a)

                led_to_i = {name: i for i, name in enumerate(LED_NAMES)}
                led_seg = np.array([led_to_i.get(s.led, 0) for s in self.segments], dtype=np.int32)[pos]
                half = np.floor(2.0 * f_hz * dt).astype(np.int64) & 1
                led_sine = np.where(half == 1, led_to_i["red"], led_to_i["green"])
                led_a = np.where(is_s, led_sine, led_seg)

                u[active] = u_a
                seg_idx[active] = np.array([s.idx for s in self.segments], dtype=np.int32)[pos]
                group[active] = np.array([s.group for s in self.segments], dtype=np.int32)[pos]
                led_idx[active] = led_a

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


def _tick_times_for_segment(
    start_s: float,
    stop_s: float,
    anchors: np.ndarray,
    tick_s: float,
) -> np.ndarray:
    """Master tick (write) times in [start_s, stop_s), re-anchored at every known tick."""
    if stop_s <= start_s or tick_s <= 0.0:
        return np.zeros(0, dtype=np.float64)
    inner = anchors[(anchors > start_s + 1e-6) & (anchors < stop_s - 1e-6)] if anchors.size else anchors
    bounds = [start_s] + [float(x) for x in inner] + [stop_s]
    out: list[np.ndarray] = []
    for j in range(len(bounds) - 1):
        a0, a1 = bounds[j], bounds[j + 1]
        m = int(math.ceil((a1 - a0) / tick_s - 1e-6))
        if m > 0:
            out.append(a0 + np.arange(m, dtype=np.float64) * tick_s)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float64)


def _expected_plan_edges(
    segments: list[SegmentInstance],
    anchors: np.ndarray,
    tick_s: float,
    t_end_s: float,
    led_latency_s: float,
    u_to_us_fn,
    u_to_phys_fn,
) -> list[LedEdge]:
    """
    Replay the firmware's aid_run_tick() over the Master ticks to get the nominal list
    of LED transitions (used to fill KE lines lost on USB). Segment i is applied from its
    first tick (segments[i].t_cmd_s) until the next segment's first tick; the LED of a
    tick is seg_led() at that tick, and the first tick always emits an LED event
    (aid_run_start() sets led = 0xFF).
    """
    edges: list[LedEdge] = []
    if not segments:
        return edges
    led_prev: str | None = None
    for i, seg in enumerate(segments):
        start = seg.t_cmd_s
        stop = segments[i + 1].t_cmd_s if i + 1 < len(segments) else t_end_s
        stop = min(stop, t_end_s)
        ticks = _tick_times_for_segment(start, stop, anchors, tick_s)
        if ticks.size == 0:
            continue
        sd = {"type": seg.type, "led": seg.led, "group": seg.group, "u0": seg.u0, "u1": seg.u1,
              "f_hz": seg.f_hz, "dur_ms": seg.dur_ms}
        if seg.type != "sine":
            check = ticks[:1]               # a hold / ramp shows one colour
        else:
            check = ticks
        for t_tick in check:
            dt = float(t_tick - seg.t_nom_s)
            led = seg_led(sd, dt)
            if led != led_prev:
                led_prev = led
                u_val = seg_u(sd, dt)
                edges.append(
                    LedEdge(
                        t_led_s=float(t_tick) + led_latency_s,
                        t_cmd_s=float(t_tick),
                        led=led,
                        u=u_val,
                        us=float(u_to_us_fn(u_val)),
                        phys=float(u_to_phys_fn(u_val)),
                        seg_idx=seg.idx,
                        group=int(seg.group),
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
                t_cmd_s=float(ks_obs["t_cmd_s"]) if ks_obs is not None else float("nan"),
                t_end_s=float(t_seg_end),
                observed_ks=ks_obs is not None,
                cmd_src="ks" if ks_obs is not None else "grid",
            )
        )
        t_acc += dur_s

    # First tick of every segment whose KS line was lost: the KE line printed in the
    # same tick (a segment start nearly always changes the LED colour), else the tick
    # grid continued from the nearest known tick. A segment starts on the first tick
    # at or after its nominal start (t_nom <= tick < t_nom + tick).
    ke_cmd = np.array(sorted(float(k["t_cmd_s"]) for k in unwrapped_ke), dtype=np.float64)
    ke_led_by_t = {round(float(k["t_cmd_s"]), 7): str(k["led"]) for k in unwrapped_ke}
    known = np.array(sorted({float(k["t_cmd_s"]) for k in unwrapped_ke}
                            | {float(k["t_cmd_s"]) for k in unwrapped_ks}), dtype=np.float64)
    tol_s = 1.5e-3                           # write latency and micros() jitter
    for seg in segments:
        if seg.observed_ks:
            continue
        sd = {"type": seg.type, "led": seg.led, "group": seg.group, "u0": seg.u0, "u1": seg.u1,
              "f_hz": seg.f_hz, "dur_ms": seg.dur_ms}
        first_led = seg_led(sd, 0.0)
        lo = np.searchsorted(ke_cmd, seg.t_nom_s - 0.2e-3, side="left")
        hi = np.searchsorted(ke_cmd, seg.t_nom_s + tick_s + tol_s, side="right")
        found = None
        for t_ke in ke_cmd[lo:hi]:
            if ke_led_by_t.get(round(float(t_ke), 7)) == first_led:
                found = float(t_ke)
                break
        if found is not None:
            seg.t_cmd_s = found
            seg.cmd_src = "ke"
            continue
        if known.size:
            j = int(np.searchsorted(known, seg.t_nom_s, side="right") - 1)
            a_ref = float(known[j]) if j >= 0 else float(known[0])
        else:
            a_ref = tick_phase_s
        k_ticks = math.ceil((seg.t_nom_s - a_ref) / tick_s - 1e-6)
        seg.t_cmd_s = a_ref + k_ticks * tick_s
    # keep the applied starts strictly increasing (defensive: a corrupt line must not
    # reorder the program)
    for i in range(1, len(segments)):
        if segments[i].t_cmd_s <= segments[i - 1].t_cmd_s:
            segments[i].t_cmd_s = segments[i - 1].t_cmd_s + 1e-6

    # Every tick whose write time is known (KS / KE t_cmd) anchors the 5 ms grid.
    anchor_set = set(float(x) for x in known) | {float(sg.t_cmd_s) for sg in segments}
    tick_anchors = np.array(sorted(anchor_set), dtype=np.float64)

    # LED latency: KE t_led_us - t_cmd_us (rgb service after the PCA write)
    if unwrapped_ke:
        lat = np.array([float(k["t_led_s"]) - float(k["t_cmd_s"]) for k in unwrapped_ke], dtype=np.float64)
        led_latency_s = float(np.clip(np.median(lat), 0.0, 2e-3))
    else:
        led_latency_s = 1e-4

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
        segments, tick_anchors, tick_s, t_end_s, led_latency_s, _u_to_us, _u_to_phys
    )

    seg_starts_arr = np.array([s.t_cmd_s for s in segments], dtype=np.float64) if segments else np.array([])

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
        tick_anchors_s=[float(x) for x in tick_anchors],
        park_u=1.0 if str(kh.get("axis", "X")) == "C" else 0.0,
        led_latency_s=led_latency_s,
    )
