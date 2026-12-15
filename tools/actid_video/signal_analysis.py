"""
Signal conditioning and per-group dynamic characterization for ACTID runs:
- Smoothed angle, velocity, and acceleration (Savitzky-Golay on contiguous valid spans)
- Group 1 (Steps): dead time, 10-90% rise time, peak speed/accel/decel, overshoot,
  2% & 5% settling times, static gain & offset, backlash/hysteresis, deadband, +/- asymmetry
- Group 2 (Ramps): constant-velocity tracking lag, max tracked rate, velocity saturation
- Groups 3 & 4 (Small & Large Sines): LS harmonic gain & phase, Bode curve, bandwidth, distortion
- Group 5 (PRBS): time-domain impulse response & cross-correlation lag
- Clamp static k <-> angle conversion and comparison with DG_CLAMP_RATE = 12.84 k/s
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from scipy.signal import savgol_filter

from .actid_parser import ActidRun

DG_CLAMP_RATE_DEFAULT = 12.84  # k/s from Ariadna_V2/common/guidance.h


@dataclass
class ConditionedSignal:
    """Measured signal in Master time with Savitzky-Golay derivatives."""

    t_s: np.ndarray            # Master time at target row y (rolling shutter corrected)
    y_raw: np.ndarray          # Raw measured physical value (nozzle deg, or k for clamp)
    y_deg: np.ndarray          # Raw measured mechanical angle (nozzle deg, or clamp deg)
    y_smooth: np.ndarray       # Smoothed value in primary unit (nozzle deg or k)
    vel: np.ndarray            # Smoothed velocity (unit/s)
    acc: np.ndarray            # Smoothed acceleration (unit/s^2)
    valid: np.ndarray
    noise_sigma: float
    unit: str                  # "deg_nozzle" or "k"
    fps_true: float
    clamp_angle_to_k: dict[str, Any] | None = None


@dataclass
class StepMetric:
    """Metrics for a single step transition in Group 1."""

    seg_idx: int
    t_cmd_s: float
    u_prev: float
    u_cmd: float
    du: float
    amp_u: float
    phys_prev: float
    phys_cmd: float
    dphys_cmd: float
    direction: str             # "+" or "-"
    kind: str                  # "from_zero" | "to_zero" | "reversal"
    y0: float
    y_ss: float
    dy_meas: float
    static_gain: float
    dead_time_ms: float
    rise_time_ms: float
    v_max: float
    a_max: float
    a_decel: float
    overshoot_pct: float
    settle_2pct_ms: float
    settle_5pct_ms: float
    valid: bool = True


@dataclass
class RampMetric:
    """Metrics for a single constant-rate ramp in Group 2."""

    seg_idx: int
    t_start_s: float
    t_end_s: float
    u0: float
    u1: float
    rate_u_s: float
    rate_phys_cmd: float
    rate_phys_meas: float
    ratio: float
    tracking_lag_ms: float
    saturated: bool
    direction: str
    valid: bool = True


@dataclass
class SinePoint:
    """Frequency-response measurement at one sine dwell (Group 3 or 4)."""

    seg_idx: int
    group: int                 # 3 (small) or 4 (large)
    amp_u: float
    amp_phys_cmd: float
    f_hz: float
    amp_meas: float
    gain: float
    gain_db: float
    phase_deg: float
    offset: float
    r2: float
    thd_proxy: float
    aliased: bool = False
    valid: bool = True


@dataclass
class GroupAnalysisResult:
    """Complete per-group evaluation results."""

    steps: list[StepMetric] = field(default_factory=list)
    steps_by_amp: list[dict[str, Any]] = field(default_factory=list)
    step_summary: dict[str, Any] = field(default_factory=dict)
    ramps: list[RampMetric] = field(default_factory=list)
    ramp_summary: dict[str, Any] = field(default_factory=dict)
    sines_small: list[SinePoint] = field(default_factory=list)
    sines_large: list[SinePoint] = field(default_factory=list)
    sine_summary: dict[str, Any] = field(default_factory=dict)
    prbs_summary: dict[str, Any] = field(default_factory=dict)


def _contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [idx.size]))
    return [(int(idx[s]), int(idx[e - 1]) + 1) for s, e in zip(starts, ends)]


def estimate_noise_sigma(y: np.ndarray, valid: np.ndarray, u_cmd: np.ndarray) -> float:
    """Estimate measurement noise standard deviation from quiet neutral intervals."""
    ok = valid & np.isfinite(y)
    quiet = ok & (np.abs(u_cmd) < 0.02)
    # Use high-pass second difference on contiguous quiet spans (immune to slow drift/backlash)
    diffs: list[np.ndarray] = []
    for s, e in _contiguous_true_runs(quiet):
        if e - s >= 12:
            # Skip first/last 5 frames of each quiet span (settling tail)
            seg = y[s + 4 : e - 2] if (e - s) >= 18 else y[s:e]
            if seg.size >= 5:
                d2 = np.diff(seg, n=2)
                diffs.append(d2)
    if not diffs:
        # Fallback to all contiguous valid spans
        for s, e in _contiguous_true_runs(ok):
            if e - s >= 8:
                diffs.append(np.diff(y[s:e], n=2))
    if not diffs:
        return 0.05
    all_d2 = np.concatenate(diffs)
    # For white Gaussian noise, std(diff2) = sqrt(6) * sigma; MAD / 0.6745 is outlier-robust
    mad = float(np.median(np.abs(all_d2 - np.median(all_d2))))
    sigma = (mad / 0.6745) / math.sqrt(6.0)
    return float(max(1e-4, sigma))


def _fit_clamp_static_curve(
    t_s: np.ndarray,
    angle_deg: np.ndarray,
    valid: np.ndarray,
    run: ActidRun,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    For clamp axis ('C'), fit static mapping angle_deg <-> k using steady-state holds
    (and ramps as fallback), then convert angle_deg(t) into k_meas(t).
    """
    k_pts: list[float] = []
    deg_pts: list[float] = []
    us_pts: list[float] = []

    for seg in run.segments:
        if seg.type != "hold" or seg.dur_ms < 250 or seg.group not in (0, 1, 2):
            continue
        t0 = seg.t_nom_s + 0.65 * (seg.t_end_s - seg.t_nom_s)
        t1 = seg.t_end_s - 0.015
        if t1 <= t0:
            continue
        m = valid & np.isfinite(angle_deg) & (t_s >= t0) & (t_s <= t1)
        if int(np.count_nonzero(m)) >= 4:
            k_val = float(run.u_to_phys(seg.u1))
            us_val = float(run.u_to_us(seg.u1))
            k_pts.append(k_val)
            deg_pts.append(float(np.median(angle_deg[m])))
            us_pts.append(us_val)

    if len(k_pts) >= 2 and float(np.ptp(k_pts)) > 0.05 and float(np.ptp(deg_pts)) > 0.5:
        k_arr = np.asarray(k_pts, dtype=np.float64)
        d_arr = np.asarray(deg_pts, dtype=np.float64)
        # Linear fit: deg = slope_deg_per_k * (k - k_mid) + deg_mid -> k = k0 + slope_k_per_deg * deg
        A = np.column_stack([d_arr, np.ones_like(d_arr)])
        sol, _, _, _ = np.linalg.lstsq(A, k_arr, rcond=None)
        slope_k_per_deg = float(sol[0])
        intercept_k = float(sol[1])
        k_pred = slope_k_per_deg * d_arr + intercept_k
        rms_k = float(np.sqrt(np.mean(np.square(k_pred - k_arr))))

        # Tabulated sorted static transfer curve (binned by unique commanded k)
        curve_pts: list[dict[str, float]] = []
        for kv in sorted(set(round(x, 4) for x in k_pts)):
            sel = np.abs(k_arr - kv) < 1e-3
            curve_pts.append({
                "k_cmd": float(kv),
                "angle_deg": float(np.median(d_arr[sel])),
                "us_cmd": float(np.median(np.asarray(us_pts)[sel])),
            })
        deg_at_closed = (0.10 - intercept_k) / slope_k_per_deg if abs(slope_k_per_deg) > 1e-9 else 0.0
        deg_at_open = (1.00 - intercept_k) / slope_k_per_deg if abs(slope_k_per_deg) > 1e-9 else 0.0
        k_meas = slope_k_per_deg * angle_deg + intercept_k
        info = {
            "slope_k_per_deg": slope_k_per_deg,
            "slope_deg_per_k": (1.0 / slope_k_per_deg) if abs(slope_k_per_deg) > 1e-9 else float("nan"),
            "intercept_k": intercept_k,
            "deg_at_k_0_10": deg_at_closed,
            "deg_at_k_1_00": deg_at_open,
            "total_stroke_deg": abs(deg_at_open - deg_at_closed),
            "linear_fit_rms_k": rms_k,
            "static_curve": curve_pts,
        }
        return k_meas, info

    # Fallback if no steps present: linear scaling from command correlation
    cmd = run.command_at(t_s)["phys"]
    ok = valid & np.isfinite(angle_deg)
    if int(np.count_nonzero(ok)) >= 10 and float(np.ptp(angle_deg[ok])) > 0.5:
        A = np.column_stack([angle_deg[ok], np.ones(int(np.count_nonzero(ok)))])
        sol, _, _, _ = np.linalg.lstsq(A, cmd[ok], rcond=None)
        slope_k_per_deg, intercept_k = float(sol[0]), float(sol[1])
        k_meas = slope_k_per_deg * angle_deg + intercept_k
    else:
        slope_k_per_deg, intercept_k = 0.0, run.phys0
        k_meas = np.full_like(angle_deg, run.phys0)
    return k_meas, {
        "slope_k_per_deg": slope_k_per_deg,
        "slope_deg_per_k": (1.0 / slope_k_per_deg) if abs(slope_k_per_deg) > 1e-9 else float("nan"),
        "intercept_k": intercept_k,
        "static_curve": [],
    }


def condition_signal(
    t_s: np.ndarray,
    angle_deg: np.ndarray,
    valid: np.ndarray,
    run: ActidRun,
    fps_true: float,
) -> ConditionedSignal:
    """
    Build primary physical signal y(t) (deg_nozzle for TVC, k for clamp), estimate noise,
    and compute Savitzky-Golay smoothed position, velocity, and acceleration.
    """
    n = t_s.size
    ok = valid & np.isfinite(angle_deg) & np.isfinite(t_s)
    clamp_info: dict[str, Any] | None = None

    if run.axis == "C":
        y_raw, clamp_info = _fit_clamp_static_curve(t_s, angle_deg, ok, run)
        unit = "k"
    else:
        y_raw = angle_deg.copy()
        unit = run.unit

    cmd = run.command_at(t_s)
    noise_sigma = estimate_noise_sigma(y_raw, ok, cmd["u"])

    # Savitzky-Golay window: ~50 ms (odd >= 5) for clean derivatives without wiping fast ramps
    dt = 1.0 / max(10.0, float(fps_true))
    win = int(round(0.055 / dt))
    if win % 2 == 0:
        win += 1
    win = max(5, min(15, win))
    poly = 3 if win >= 5 else 2

    y_smooth = np.full(n, np.nan, dtype=np.float64)
    vel = np.full(n, np.nan, dtype=np.float64)
    acc = np.full(n, np.nan, dtype=np.float64)

    for s, e in _contiguous_true_runs(ok):
        seg_len = e - s
        ys = y_raw[s:e]
        ts = t_s[s:e]
        dt_loc = float(np.median(np.diff(ts))) if seg_len > 1 else dt
        if seg_len >= win:
            y_smooth[s:e] = savgol_filter(ys, window_length=win, polyorder=poly, deriv=0)
            vel[s:e] = savgol_filter(ys, window_length=win, polyorder=poly, deriv=1, delta=dt_loc)
            acc[s:e] = savgol_filter(ys, window_length=win, polyorder=poly, deriv=2, delta=dt_loc)
        elif seg_len >= 5:
            w_loc = seg_len if seg_len % 2 == 1 else seg_len - 1
            p_loc = min(2, w_loc - 1)
            y_smooth[s:e] = savgol_filter(ys, window_length=w_loc, polyorder=p_loc, deriv=0)
            vel[s:e] = savgol_filter(ys, window_length=w_loc, polyorder=p_loc, deriv=1, delta=dt_loc)
            acc[s:e] = savgol_filter(ys, window_length=w_loc, polyorder=p_loc, deriv=2, delta=dt_loc)
        elif seg_len >= 2:
            y_smooth[s:e] = ys
            vel[s:e] = np.gradient(ys, ts)
            acc[s:e] = np.gradient(vel[s:e], ts) if seg_len >= 3 else 0.0
        else:
            y_smooth[s:e] = ys

    return ConditionedSignal(
        t_s=t_s,
        y_raw=y_raw,
        y_deg=angle_deg,
        y_smooth=y_smooth,
        vel=vel,
        acc=acc,
        valid=ok,
        noise_sigma=noise_sigma,
        unit=unit,
        fps_true=fps_true,
        clamp_angle_to_k=clamp_info,
    )


def _first_crossing_time(t: np.ndarray, y: np.ndarray, level: float) -> float:
    """Linearly interpolated first time t where y crosses >= level."""
    above = np.flatnonzero(y >= level)
    if above.size == 0:
        return float("nan")
    i = int(above[0])
    if i == 0:
        return float(t[0])
    y0, y1 = float(y[i - 1]), float(y[i])
    t0, t1 = float(t[i - 1]), float(t[i])
    if abs(y1 - y0) < 1e-12:
        return t1
    frac = (level - y0) / (y1 - y0)
    return t0 + float(np.clip(frac, 0.0, 1.0)) * (t1 - t0)


def analyze_steps(sig: ConditionedSignal, run: ActidRun) -> tuple[list[StepMetric], list[dict[str, Any]], dict[str, Any]]:
    """Evaluate Group 1 step responses, backlash, deadband, +/- asymmetry, and static calibration."""
    steps: list[StepMetric] = []
    segs = run.segments
    t = sig.t_s
    y = sig.y_raw
    v = sig.vel
    a = sig.acc
    ok = sig.valid

    # Collect steady-state pairs for static gain & offset regression
    ss_phys_cmd: list[float] = []
    ss_y_meas: list[float] = []
    ss_u_cmd: list[float] = []
    zero_from_pos: list[float] = []
    zero_from_neg: list[float] = []
    neg_from_zero: dict[float, list[float]] = {}
    neg_from_pos: dict[float, list[float]] = {}

    for i, seg in enumerate(segs):
        if seg.group != 1 or seg.type != "hold":
            continue
        u_prev = segs[i - 1].u1 if i > 0 else 0.0
        du = seg.u1 - u_prev
        if abs(du) < 1e-4:
            continue

        phys_prev = float(run.u_to_phys(u_prev))
        phys_cmd = float(run.u_to_phys(seg.u1))
        dphys_cmd = phys_cmd - phys_prev
        t_cmd = seg.t_cmd_s
        dur = seg.t_end_s - seg.t_nom_s
        if dur < 0.15:
            continue

        direction = "+" if du > 0 else "-"
        if abs(u_prev) < 1e-4:
            kind = "from_zero"
        elif abs(seg.u1) < 1e-4:
            kind = "to_zero"
        else:
            kind = "reversal"

        pre_m = ok & (t >= t_cmd - 0.16) & (t <= t_cmd - 0.002)
        ss_m = ok & (t >= seg.t_end_s - 0.30 * dur) & (t <= seg.t_end_s - 0.01)
        win_m = ok & (t >= t_cmd - 0.005) & (t <= seg.t_end_s - 0.005)

        if int(np.count_nonzero(pre_m)) < 3 or int(np.count_nonzero(ss_m)) < 4 or int(np.count_nonzero(win_m)) < 6:
            steps.append(
                StepMetric(
                    seg_idx=seg.idx, t_cmd_s=t_cmd, u_prev=u_prev, u_cmd=seg.u1, du=du,
                    amp_u=abs(du), phys_prev=phys_prev, phys_cmd=phys_cmd, dphys_cmd=dphys_cmd,
                    direction=direction, kind=kind, y0=float("nan"), y_ss=float("nan"),
                    dy_meas=float("nan"), static_gain=float("nan"), dead_time_ms=float("nan"),
                    rise_time_ms=float("nan"), v_max=float("nan"), a_max=float("nan"),
                    a_decel=float("nan"), overshoot_pct=float("nan"), settle_2pct_ms=float("nan"),
                    settle_5pct_ms=float("nan"), valid=False,
                )
            )
            continue

        y0 = float(np.median(y[pre_m]))
        y_ss = float(np.median(y[ss_m]))
        dy = y_ss - y0
        sgn = 1.0 if dphys_cmd > 0 else -1.0

        ss_phys_cmd.append(phys_cmd)
        ss_y_meas.append(y_ss)
        ss_u_cmd.append(seg.u1)

        if kind == "to_zero":
            if u_prev > 0.05:
                zero_from_pos.append(y_ss)
            elif u_prev < -0.05:
                zero_from_neg.append(y_ss)
        elif seg.u1 < -0.15:
            akey = round(abs(seg.u1), 2)
            if abs(u_prev) < 0.05:
                neg_from_zero.setdefault(akey, []).append(y_ss)
            elif u_prev > 0.15:
                neg_from_pos.setdefault(akey, []).append(y_ss)

        t_w = t[win_m]
        y_w = y[win_m]
        y_prog = sgn * (y_w - y0)
        dy_abs = abs(dy)
        stat_gain = dy / dphys_cmd if abs(dphys_cmd) > 1e-9 else float("nan")

        if dy_abs > max(4.0 * sig.noise_sigma, 1e-4):
            thr_dead = max(3.0 * sig.noise_sigma, 0.03 * dy_abs)
            t_dead = _first_crossing_time(t_w, y_prog, thr_dead) - t_cmd
            t_10 = _first_crossing_time(t_w, y_prog, 0.10 * dy_abs)
            t_90 = _first_crossing_time(t_w, y_prog, 0.90 * dy_abs)
            t_rise = (t_90 - t_10) if (math.isfinite(t_10) and math.isfinite(t_90)) else float("nan")

            peak = float(np.max(y_prog))
            overshoot = max(0.0, (peak - dy_abs) / dy_abs * 100.0)

            err_rel = np.abs(y_w - y_ss) / dy_abs
            out2 = np.flatnonzero(err_rel > 0.02)
            out5 = np.flatnonzero(err_rel > 0.05)
            t_set2 = (float(t_w[out2[-1]]) - t_cmd) if out2.size > 0 else 0.0
            t_set5 = (float(t_w[out5[-1]]) - t_cmd) if out5.size > 0 else 0.0
        else:
            t_dead = t_rise = overshoot = t_set2 = t_set5 = float("nan")

        v_w = sgn * v[win_m]
        a_w = sgn * a[win_m]
        v_fin = v_w[np.isfinite(v_w)]
        a_fin = a_w[np.isfinite(a_w)]
        v_max = float(np.max(v_fin)) if v_fin.size else float("nan")
        a_max = float(np.max(a_fin)) if a_fin.size else float("nan")
        a_decel = float(-np.min(a_fin)) if a_fin.size else float("nan")

        steps.append(
            StepMetric(
                seg_idx=seg.idx,
                t_cmd_s=float(t_cmd),
                u_prev=float(u_prev),
                u_cmd=float(seg.u1),
                du=float(du),
                amp_u=float(abs(du)),
                phys_prev=float(phys_prev),
                phys_cmd=float(phys_cmd),
                dphys_cmd=float(dphys_cmd),
                direction=direction,
                kind=kind,
                y0=y0,
                y_ss=y_ss,
                dy_meas=dy,
                static_gain=float(stat_gain),
                dead_time_ms=float(t_dead * 1e3) if math.isfinite(t_dead) else float("nan"),
                rise_time_ms=float(t_rise * 1e3) if math.isfinite(t_rise) else float("nan"),
                v_max=v_max,
                a_max=a_max,
                a_decel=a_decel,
                overshoot_pct=float(overshoot) if math.isfinite(overshoot) else float("nan"),
                settle_2pct_ms=float(t_set2 * 1e3) if math.isfinite(t_set2) else float("nan"),
                settle_5pct_ms=float(t_set5 * 1e3) if math.isfinite(t_set5) else float("nan"),
                valid=True,
            )
        )

    # Group step metrics by amplitude |du|
    by_amp: dict[float, list[StepMetric]] = {}
    for st in steps:
        if not st.valid:
            continue
        k_amp = round(st.amp_u, 2)
        by_amp.setdefault(k_amp, []).append(st)

    def _med(vals: list[float]) -> float | None:
        arr = [x for x in vals if math.isfinite(x)]
        return float(np.median(arr)) if arr else None

    steps_by_amp: list[dict[str, Any]] = []
    for k_amp in sorted(by_amp.keys()):
        lst = by_amp[k_amp]
        steps_by_amp.append({
            "amp_u": k_amp,
            "amp_phys": round(k_amp * abs(run.phys_per_u), 4),
            "count": len(lst),
            "dead_time_ms": _med([s.dead_time_ms for s in lst]),
            "rise_time_ms": _med([s.rise_time_ms for s in lst]),
            "v_max": _med([s.v_max for s in lst]),
            "a_max": _med([s.a_max for s in lst]),
            "a_decel": _med([s.a_decel for s in lst]),
            "overshoot_pct": _med([s.overshoot_pct for s in lst]),
            "settle_2pct_ms": _med([s.settle_2pct_ms for s in lst]),
            "settle_5pct_ms": _med([s.settle_5pct_ms for s in lst]),
            "static_gain": _med([s.static_gain for s in lst]),
        })

    # Static gain & offset linear fit: y_ss = gain * (phys_cmd - phys0) + phys0 + offset
    static_gain = 1.0
    static_offset = 0.0
    if len(ss_phys_cmd) >= 3:
        x_ss = np.asarray(ss_phys_cmd, dtype=np.float64) - run.phys0
        y_ss_arr = np.asarray(ss_y_meas, dtype=np.float64) - run.phys0
        A = np.column_stack([x_ss, np.ones_like(x_ss)])
        sol, _, _, _ = np.linalg.lstsq(A, y_ss_arr, rcond=None)
        static_gain = float(sol[0])
        static_offset = float(sol[1])

    # Backlash / hysteresis estimate from arriving at u=0 from + vs -
    backlash_est = None
    if zero_from_pos and zero_from_neg:
        backlash_est = float(max(0.0, float(np.median(zero_from_pos)) - float(np.median(zero_from_neg))))

    # Deadband estimate from smallest steps (A <= 0.1)
    deadband_est = 0.0
    small_steps = [s for s in steps if s.valid and s.amp_u <= 0.11 and math.isfinite(s.dy_meas)]
    if small_steps:
        shortfalls = [max(0.0, abs(static_gain * s.dphys_cmd) - abs(s.dy_meas)) for s in small_steps]
        deadband_est = float(np.median(shortfalls))

    # +/- Asymmetry
    pos_s = [s for s in steps if s.valid and s.direction == "+" and s.amp_u >= 0.2]
    neg_s = [s for s in steps if s.valid and s.direction == "-" and s.amp_u >= 0.2]
    asymmetry = {
        "gain_pos": _med([s.static_gain for s in pos_s]),
        "gain_neg": _med([s.static_gain for s in neg_s]),
        "vmax_pos": _med([s.v_max for s in pos_s]),
        "vmax_neg": _med([s.v_max for s in neg_s]),
        "rise_pos_ms": _med([s.rise_time_ms for s in pos_s]),
        "rise_neg_ms": _med([s.rise_time_ms for s in neg_s]),
        "overshoot_pos_pct": _med([s.overshoot_pct for s in pos_s]),
        "overshoot_neg_pct": _med([s.overshoot_pct for s in neg_s]),
    }

    summary = {
        "n_steps": len([s for s in steps if s.valid]),
        "static_gain": static_gain,
        "static_offset": static_offset,
        "backlash_hysteresis": backlash_est,
        "deadband_est": deadband_est,
        "median_dead_time_ms": _med([s.dead_time_ms for s in steps if s.valid and s.amp_u >= 0.2]),
        "peak_v_max": max([s.v_max for s in steps if s.valid and math.isfinite(s.v_max)], default=None),
        "peak_a_max": max([s.a_max for s in steps if s.valid and math.isfinite(s.a_max)], default=None),
        "asymmetry_pos_neg": asymmetry,
    }
    return steps, steps_by_amp, summary


def analyze_ramps(
    sig: ConditionedSignal,
    run: ActidRun,
    step_summary: dict[str, Any] | None = None,
) -> tuple[list[RampMetric], dict[str, Any]]:
    """
    Evaluate Group 2 constant-speed ramps: tracking lag, max tracked rate, velocity saturation.

    The tracking lag is measured against the command scaled by the static gain and offset
    from the steps (y_expected = phys0 + offset + K * (cmd - phys0)): against the raw command
    a gain error K != 1 would show up as a lag growing along the ramp ((1 - K) * t).
    """
    ramps: list[RampMetric] = []
    t = sig.t_s
    y = sig.y_raw
    ok = sig.valid
    k_g = 1.0
    k_off = 0.0
    if step_summary:
        g = step_summary.get("static_gain")
        if g is not None and math.isfinite(float(g)) and 0.3 < abs(float(g)) < 3.0 and int(step_summary.get("n_steps") or 0) >= 3:
            k_g = float(g)
            k_off = float(step_summary.get("static_offset") or 0.0)

    for seg in run.segments:
        if seg.group != 2 or seg.type != "ramp":
            continue
        dur = seg.dur_ms * 1e-3
        if dur <= 0.005:
            continue
        du = seg.u1 - seg.u0
        rate_u = du / dur
        phys0 = float(run.u_to_phys(seg.u0))
        phys1 = float(run.u_to_phys(seg.u1))
        rate_phys_cmd = (phys1 - phys0) / dur
        direction = "+" if du > 0 else "-"

        # Middle 60% of the ramp (or expanded slightly for very fast ramps)
        # Note: when rate is very high, actuator lags beyond seg.t_end_s!
        t_eval_0 = seg.t_nom_s + 0.18 * dur
        t_eval_1 = min(seg.t_end_s, seg.t_nom_s + 0.85 * dur)
        m = ok & (t >= t_eval_0) & (t <= t_eval_1)

        if int(np.count_nonzero(m)) < 3:
            # Very fast ramp (e.g. 40 or 100 u/s lasts 10-25 ms = 1-2 frames):
            # measure peak slew rate from the transition including the following hold!
            m_ext = ok & (t >= seg.t_nom_s) & (t <= seg.t_end_s + 0.15)
            v_ext = (1.0 if du > 0 else -1.0) * sig.vel[m_ext]
            v_ext = v_ext[np.isfinite(v_ext)]
            if v_ext.size >= 2:
                v_meas = float(np.percentile(v_ext, 95)) * (1.0 if du > 0 else -1.0)
                ratio = v_meas / rate_phys_cmd if abs(rate_phys_cmd) > 1e-9 else 0.0
                ramps.append(
                    RampMetric(
                        seg_idx=seg.idx, t_start_s=seg.t_nom_s, t_end_s=seg.t_end_s,
                        u0=seg.u0, u1=seg.u1, rate_u_s=rate_u,
                        rate_phys_cmd=rate_phys_cmd, rate_phys_meas=v_meas,
                        ratio=float(ratio), tracking_lag_ms=float("nan"),
                        saturated=abs(ratio) < 0.85 * abs(k_g), direction=direction, valid=True,
                    )
                )
            continue

        tm = t[m]
        ym = y[m]
        # Linear slope fit
        A = np.column_stack([tm - tm[0], np.ones_like(tm)])
        sol, _, _, _ = np.linalg.lstsq(A, ym, rcond=None)
        v_meas = float(sol[0])
        ratio = v_meas / rate_phys_cmd if abs(rate_phys_cmd) > 1e-9 else 0.0
        saturated = abs(ratio) < 0.85 * abs(k_g)

        # Constant-velocity tracking lag against the gain/offset-corrected command:
        # y_exp(t) = phys0 + offset + K * (phys_cmd(t) - phys0), phys_cmd(t) = phys(u0) + rate * (t - t_nom)
        # (aid_seg_u() evaluates a ramp against its NOMINAL start; the 5 ms tick hold adds ~2.5 ms).
        y_cmd_m = phys0 + rate_phys_cmd * (tm - seg.t_nom_s)
        y_exp_m = run.phys0 + k_off + k_g * (y_cmd_m - run.phys0)
        rate_eff = k_g * rate_phys_cmd
        lag_s = float(np.median((y_exp_m - ym) / rate_eff)) if not saturated and abs(rate_eff) > 1e-9 else float("nan")

        ramps.append(
            RampMetric(
                seg_idx=seg.idx,
                t_start_s=seg.t_nom_s,
                t_end_s=seg.t_end_s,
                u0=seg.u0,
                u1=seg.u1,
                rate_u_s=float(rate_u),
                rate_phys_cmd=float(rate_phys_cmd),
                rate_phys_meas=float(v_meas),
                ratio=float(ratio),
                tracking_lag_ms=float(lag_s * 1e3) if math.isfinite(lag_s) else float("nan"),
                saturated=bool(saturated),
                direction=direction,
                valid=True,
            )
        )

    valid_r = [r for r in ramps if r.valid]
    tracked = [r for r in valid_r if not r.saturated]
    sat_r = [r for r in valid_r if r.saturated]
    lags = [r.tracking_lag_ms for r in tracked if math.isfinite(r.tracking_lag_ms)]

    pos_speeds = [abs(r.rate_phys_meas) for r in valid_r if r.direction == "+" and math.isfinite(r.rate_phys_meas)]
    neg_speeds = [abs(r.rate_phys_meas) for r in valid_r if r.direction == "-" and math.isfinite(r.rate_phys_meas)]
    sat_speeds = [abs(r.rate_phys_meas) for r in sat_r if math.isfinite(r.rate_phys_meas)]

    summary = {
        "n_ramps": len(valid_r),
        "median_tracking_lag_ms": float(np.median(lags)) if lags else None,
        "max_tracked_speed": max([abs(r.rate_phys_cmd) for r in tracked], default=None),
        # short saturated ramps (0 -> -1 in 10..100 ms) never reach top speed inside their
        # window, so the saturation speed is taken from the fastest saturated ramps
        "velocity_saturation": float(np.median(sorted(sat_speeds)[-3:])) if sat_speeds else (
            max(pos_speeds + neg_speeds, default=None)
        ),
        "max_speed_pos": max(pos_speeds, default=None),
        "max_speed_neg": max(neg_speeds, default=None),
    }
    return ramps, summary


def analyze_sines(sig: ConditionedSignal, run: ActidRun) -> tuple[list[SinePoint], list[SinePoint], dict[str, Any]]:
    """Evaluate Group 3 (small A=0.2) and Group 4 (large A=0.8) sine dwells (Bode response)."""
    s_small: list[SinePoint] = []
    s_large: list[SinePoint] = []
    t = sig.t_s
    y = sig.y_raw
    ok = sig.valid
    f_nyq = 0.5 * sig.fps_true

    for seg in run.segments:
        if seg.group not in (3, 4) or seg.type != "sine":
            continue
        f_hz = seg.f_hz
        amp_phys = abs(seg.u1 * run.phys_per_u)
        if f_hz <= 0.0 or amp_phys <= 1e-9:
            continue

        aliased = f_hz >= 0.45 * sig.fps_true
        period = 1.0 / f_hz
        dur = seg.t_end_s - seg.t_nom_s
        # Drop initial transient (at least 1 period and 0.25 s, leaving >= 1.5 cycles)
        t_skip = min(max(period, 0.25), 0.45 * dur)
        t0 = seg.t_nom_s + t_skip
        t1 = seg.t_end_s - 0.01
        m = ok & (t >= t0) & (t <= t1)

        if int(np.count_nonzero(m)) < 8 or aliased:
            pt = SinePoint(
                seg_idx=seg.idx, group=seg.group, amp_u=abs(seg.u1), amp_phys_cmd=amp_phys,
                f_hz=f_hz, amp_meas=float("nan"), gain=float("nan"), gain_db=float("nan"),
                phase_deg=float("nan"), offset=float("nan"), r2=0.0, thd_proxy=float("nan"),
                aliased=aliased, valid=False,
            )
            (s_small if seg.group == 3 else s_large).append(pt)
            continue

        dt_seg = t[m] - seg.t_nom_s
        ym = y[m]
        w = 2.0 * math.pi * f_hz
        # Least-squares harmonic fit: y = c0 + c1*sin(w*t) + c2*cos(w*t)
        A = np.column_stack([np.sin(w * dt_seg), np.cos(w * dt_seg), np.ones_like(dt_seg)])
        sol, _, _, _ = np.linalg.lstsq(A, ym, rcond=None)
        c1, c2, c0 = float(sol[0]), float(sol[1]), float(sol[2])

        # Correct for sign of phys_per_u / u1
        sgn = 1.0 if (seg.u1 * run.phys_per_u) >= 0 else -1.0
        c1 *= sgn
        c2 *= sgn

        amp_meas = math.hypot(c1, c2)
        gain = amp_meas / amp_phys
        gain_db = 20.0 * math.log10(max(gain, 1e-6))
        phase_deg = math.degrees(math.atan2(c2, c1))
        if phase_deg > 30.0:
            phase_deg -= 360.0

        y_fit = A @ sol
        ss_res = float(np.sum(np.square(ym - y_fit)))
        ss_tot = float(np.sum(np.square(ym - np.mean(ym))))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        rms_res = math.sqrt(ss_res / max(1, ym.size))
        thd_proxy = rms_res / max(amp_meas / math.sqrt(2.0), 1e-6)

        pt = SinePoint(
            seg_idx=seg.idx,
            group=seg.group,
            amp_u=abs(seg.u1),
            amp_phys_cmd=amp_phys,
            f_hz=f_hz,
            amp_meas=amp_meas,
            gain=gain,
            gain_db=gain_db,
            phase_deg=phase_deg,
            offset=c0,
            r2=r2,
            thd_proxy=thd_proxy,
            aliased=False,
            valid=True,
        )
        (s_small if seg.group == 3 else s_large).append(pt)

    # Unwrap phase monotonically decreasing across frequencies within each series
    def _unwrap_bode(pts: list[SinePoint]) -> dict[str, Any]:
        vpts = sorted([p for p in pts if p.valid], key=lambda p: p.f_hz)
        if not vpts:
            return {"n_freqs": 0, "bw_3db_hz": None, "phase_45_hz": None, "phase_90_hz": None}
        ph = np.array([math.radians(p.phase_deg) for p in vpts], dtype=np.float64)
        ph_u = np.unwrap(ph)
        # Shift so lowest frequency phase is in (-180, +30] deg
        while math.degrees(ph_u[0]) > 30.0:
            ph_u -= 2.0 * math.pi
        for p, pu in zip(vpts, ph_u):
            p.phase_deg = float(math.degrees(pu))

        freqs = np.array([p.f_hz for p in vpts], dtype=np.float64)
        gdbs = np.array([p.gain_db for p in vpts], dtype=np.float64)
        phs = np.array([p.phase_deg for p in vpts], dtype=np.float64)
        dc_db = float(gdbs[0])

        def _cross_down(y_arr: np.ndarray, target: float) -> float | None:
            for k in range(len(freqs) - 1):
                if y_arr[k] >= target >= y_arr[k + 1]:
                    frac = (y_arr[k] - target) / max(y_arr[k] - y_arr[k + 1], 1e-9)
                    # Log-frequency interpolation
                    lf = math.log10(freqs[k]) + frac * (math.log10(freqs[k + 1]) - math.log10(freqs[k]))
                    return float(10.0 ** lf)
            return None

        return {
            "n_freqs": len(vpts),
            "dc_gain_db": dc_db,
            "bw_3db_hz": _cross_down(gdbs, dc_db - 3.0),
            "phase_45_hz": _cross_down(phs, -45.0),
            "phase_90_hz": _cross_down(phs, -90.0),
            "max_gain_db": float(np.max(gdbs)),
            "resonant_peak_db": float(np.max(gdbs) - dc_db),
        }

    summary = {
        "small": _unwrap_bode(s_small),
        "large": _unwrap_bode(s_large),
        "nyquist_hz": f_nyq,
    }
    return s_small, s_large, summary


def analyze_prbs(sig: ConditionedSignal, run: ActidRun) -> dict[str, Any]:
    """Time-domain analysis on Group 5 PRBS: regularized FIR impulse response & effective lag."""
    prbs_segs = [s for s in run.segments if s.group == 5]
    if not prbs_segs:
        return {"present": False}

    t0 = prbs_segs[0].t_nom_s
    t1 = prbs_segs[-1].t_end_s
    m = sig.valid & (sig.t_s >= t0) & (sig.t_s <= t1)
    if int(np.count_nonzero(m)) < 30:
        return {"present": True, "valid": False, "n_samples": int(np.count_nonzero(m))}

    dt = 0.005  # 200 Hz uniform analysis grid
    t_grid = np.arange(t0, t1, dt, dtype=np.float64)
    u_grid = run.command_at(t_grid)["phys"] - run.phys0
    y_grid = np.interp(t_grid, sig.t_s[m], sig.y_raw[m] - run.phys0)

    # Regularized FIR impulse response h[0..L-1] (0..250 ms)
    L = min(50, max(10, t_grid.size // 10))
    n_rows = t_grid.size - L
    if n_rows < L + 5:
        return {"present": True, "valid": False}

    # Build Toeplitz regression matrix
    X = np.empty((n_rows, L), dtype=np.float64)
    for k in range(L):
        X[:, k] = u_grid[L - k : L - k + n_rows]
    y_vec = y_grid[L : L + n_rows]

    lam = 1e-2 * float(np.mean(np.square(u_grid))) * n_rows
    H_mat = X.T @ X + lam * np.eye(L)
    h = np.linalg.solve(H_mat, X.T @ y_vec)

    y_pred = X @ h
    ss_res = float(np.sum(np.square(y_vec - y_pred)))
    ss_tot = float(np.sum(np.square(y_vec - np.mean(y_vec))))
    r2_fir = 1.0 - ss_res / max(ss_tot, 1e-12)

    h_pos = np.maximum(0.0, h)
    h_sum = float(np.sum(h_pos))
    t_lags_ms = np.arange(L, dtype=np.float64) * (dt * 1e3)
    centroid_ms = float(np.sum(t_lags_ms * h_pos) / h_sum) if h_sum > 1e-9 else float("nan")
    peak_idx = int(np.argmax(h))
    peak_ms = float(t_lags_ms[peak_idx])
    # First significant tap (> 10% of peak) estimates dead time
    sig_taps = np.flatnonzero(h >= 0.12 * float(h[peak_idx]))
    onset_ms = float(t_lags_ms[int(sig_taps[0])]) if sig_taps.size else float("nan")

    return {
        "present": True,
        "valid": True,
        "n_samples": int(np.count_nonzero(m)),
        "fir_r2": float(r2_fir),
        "dc_gain_fir": float(np.sum(h)),
        "impulse_onset_ms": onset_ms,
        "impulse_peak_ms": peak_ms,
        "impulse_centroid_ms": centroid_ms,
        "impulse_t_ms": [round(float(x), 2) for x in t_lags_ms],
        "impulse_h": [round(float(x), 5) for x in h],
    }


def run_group_analyses(sig: ConditionedSignal, run: ActidRun) -> GroupAnalysisResult:
    """Run all per-group analyses (steps, ramps, sines, PRBS)."""
    steps, steps_by_amp, step_sum = analyze_steps(sig, run)
    ramps, ramp_sum = analyze_ramps(sig, run, step_sum)
    s_small, s_large, sine_sum = analyze_sines(sig, run)
    prbs_sum = analyze_prbs(sig, run)
    return GroupAnalysisResult(
        steps=steps,
        steps_by_amp=steps_by_amp,
        step_summary=step_sum,
        ramps=ramps,
        ramp_summary=ramp_sum,
        sines_small=s_small,
        sines_large=s_large,
        sine_summary=sine_sum,
        prbs_summary=prbs_sum,
    )
