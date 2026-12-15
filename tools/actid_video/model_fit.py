"""
Joint multi-segment nonlinear actuator model identification, model selection
(1st-order + delay vs 2nd-order + delay vs full nonlinear 2nd-order + Vmax + Amax +
backlash + deadband), out-of-sample segment validation, segment block bootstrap
uncertainties, and Ariadna V2 / LandSim_Light parameter recommendations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter

from .actid_parser import ActidRun
from .signal_analysis import ConditionedSignal, DG_CLAMP_RATE_DEFAULT, GroupAnalysisResult

# Daidalos_Landing_Rocket_Code, Ariadna_V2/common/guidance.h (fw 3.38)
DG_TWD_ZETA_M = 0.7        # damping of the servo model the Navigation MCU runs (gim.comp)
DG_SERVO_QUANT = 0.15      # servo deg: guidance rounds every TVC command to this
DG_SERVO_MAX_DEG = 10.0    # servo deg: TVC command limit
DG_CTRL_DT = 0.005         # 200 Hz control tick
DG_CLAMP_MIN, DG_CLAMP_MAX = 0.10, 1.00
# ariadna_params.h limits of the two gim.* parameters
GIM_SERVO_WN_RANGE = (10.0, 300.0)
GIM_LAG_RANGE = (0.0, 0.035)
# LandSim_Light tvc_sim.py: plant step and control tick
LANDSIM_DT_PHYS = 0.001


@dataclass
class ActuatorParams:
    """Unified actuator model parameters in primary axis units (deg_nozzle for TVC, k for clamp)."""

    tau_s: float = 0.010
    wn_rads: float = 60.0
    zeta: float = 0.70
    vmax: float = 250.0        # unit/s (inf for linear models)
    amax: float = 4000.0       # unit/s^2 (inf for linear models)
    backlash: float = 0.0      # full play width [unit]
    deadband: float = 0.0      # input deadzone width [unit]
    gain: float = 1.0          # static gain [unit_out / unit_cmd]
    offset: float = 0.0        # static zero offset [unit]
    t1_s: float | None = None  # 1st-order time constant [s] (only for Model A)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, float) and not math.isfinite(v):
                d[k] = None
        return d


@dataclass
class ModelCandidateResult:
    """Fit & validation summary for one candidate model family."""

    name: str                  # "first_order_delay" | "second_order_delay" | "full_nonlinear"
    n_params: int
    params: ActuatorParams
    train_rmse: float
    val_rmse: float
    full_rmse: float
    full_r2: float
    bic: float
    y_pred_frames: np.ndarray


@dataclass
class ModelIdentificationResult:
    """Complete model comparison, selected best model, bootstrap uncertainties, and recommendations."""

    selected_name: str
    selection_reason: str
    models: dict[str, ModelCandidateResult]
    best_params: ActuatorParams
    uncertainties: dict[str, dict[str, float]]  # param -> {std, ci95_lo, ci95_hi}
    y_pred_frames: np.ndarray
    train_mask: np.ndarray
    val_mask: np.ndarray
    n_bootstrap: int
    ariadna_recommendations: dict[str, Any] = field(default_factory=dict)
    landsim_recommendations: dict[str, Any] = field(default_factory=dict)
    # The same data fitted with the actuator models the FIRMWARE and LandSim_Light really
    # run, so their parameters can be copied over 1:1 (see _fit_equivalent_models()).
    equivalent_models: dict[str, Any] = field(default_factory=dict)


def _shift_output_delay(t_grid: np.ndarray, y_zero_delay: np.ndarray, tau_s: float) -> np.ndarray:
    """
    Apply pure transport delay tau_s to a smooth time-invariant system output:
        y(t) = y_0(t - tau_s)
    Because every block (gain, deadband, 2nd-order + Vmax/Amax, backlash, offset)
    is time-invariant, delaying the smooth output is mathematically identical to
    delaying the discontinuous ZOH input, while keeping the residual C2-smooth in tau_s!
    """
    if tau_s <= 0.0 or t_grid.size < 2:
        return y_zero_delay
    return np.interp(t_grid - tau_s, t_grid, y_zero_delay, left=y_zero_delay[0], right=y_zero_delay[-1])


def simulate_first_order_delay(
    t_grid: np.ndarray,
    cmd_rel: np.ndarray,
    tau_s: float,
    t1_s: float,
    gain: float,
    offset: float,
    phys0: float = 0.0,
) -> np.ndarray:
    """Fast vectorized exact ZOH 1st-order + pure delay response."""
    dt = float(t_grid[1] - t_grid[0])
    u_g = gain * cmd_rel
    t1 = max(1e-4, float(t1_s))
    a = math.exp(-dt / t1)
    b = 1.0 - a
    y0 = phys0 + lfilter([b], [1.0, -a], u_g) + offset
    return _shift_output_delay(t_grid, y0, max(0.0, tau_s))


def simulate_second_order_delay(
    t_grid: np.ndarray,
    cmd_rel: np.ndarray,
    tau_s: float,
    wn_rads: float,
    zeta: float,
    gain: float,
    offset: float,
    phys0: float = 0.0,
) -> np.ndarray:
    """Fast vectorized bilinear-transform 2nd-order + pure delay response."""
    dt = float(t_grid[1] - t_grid[0])
    u_g = gain * cmd_rel
    wn = max(1.0, float(wn_rads))
    z = max(0.05, float(zeta))
    # Tustin (bilinear) discretization of wn^2 / (s^2 + 2*z*wn*s + wn^2)
    k = 2.0 / dt
    w2 = wn * wn
    a0 = k * k + 2.0 * z * wn * k + w2
    a1 = 2.0 * (w2 - k * k)
    a2 = k * k - 2.0 * z * wn * k + w2
    b0 = w2 / a0
    b1 = 2.0 * w2 / a0
    b2 = w2 / a0
    y0 = phys0 + lfilter([b0, b1, b2], [1.0, a1 / a0, a2 / a0], u_g) + offset
    return _shift_output_delay(t_grid, y0, max(0.0, tau_s))


def simulate_nonlinear_actuator(
    t_grid: np.ndarray,
    cmd_rel: np.ndarray,
    params: ActuatorParams,
    phys0: float = 0.0,
) -> np.ndarray:
    """
    Simulate the full nonlinear actuator on uniform grid t_grid:
      delay (tau) -> static gain K -> input deadband ->
      2nd-order (wn, zeta) with acceleration limit Amax & velocity limit Vmax ->
      output mechanical backlash (play operator) -> offset + phys0.

    Simulates the time-invariant zero-delay nonlinear dynamics via 2nd-order Heun (RK2)
    and applies pure transport delay tau_s smoothly to the output (mathematically exact
    and C2-smooth in tau_s with zero grid-quantization local minima).
    """
    n = t_grid.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.array([phys0 + params.gain * cmd_rel[0] + params.offset], dtype=np.float64)
    dt_full = float(t_grid[1] - t_grid[0])

    u_scaled = params.gain * cmd_rel
    wn = max(1.0, float(params.wn_rads))
    wn2 = wn * wn
    two_z_wn = 2.0 * max(0.05, float(params.zeta)) * wn
    vmax = float(params.vmax) if math.isfinite(params.vmax) and params.vmax > 0 else 1e12
    amax = float(params.amax) if math.isfinite(params.amax) and params.amax > 0 else 1e12
    half_db = 0.5 * max(0.0, float(params.deadband))
    half_bl = 0.5 * max(0.0, float(params.backlash))

    n_sub = max(1, int(math.ceil(wn * dt_full / 0.18)))
    dt = dt_full / n_sub
    half_dt = 0.5 * dt

    out = np.empty(n, dtype=np.float64)
    x = float(u_scaled[0])
    v = 0.0
    y_play = x
    base = phys0 + params.offset
    out[0] = base + y_play
    u_list = u_scaled.tolist()

    if n_sub == 1 and half_db == 0.0 and half_bl == 0.0:
        for i in range(1, n):
            c = u_list[i - 1]
            a1 = wn2 * (c - x) - two_z_wn * v
            if a1 > amax:
                a1 = amax
            elif a1 < -amax:
                a1 = -amax
            v1 = v + a1 * dt
            if v1 > vmax:
                v1 = vmax
            elif v1 < -vmax:
                v1 = -vmax
            x1 = x + v * dt
            a2 = wn2 * (c - x1) - two_z_wn * v1
            if a2 > amax:
                a2 = amax
            elif a2 < -amax:
                a2 = -amax
            v_new = v + (a1 + a2) * half_dt
            if v_new > vmax:
                v_new = vmax
            elif v_new < -vmax:
                v_new = -vmax
            x = x + (v + v_new) * half_dt
            v = v_new
            out[i] = base + x
        return _shift_output_delay(t_grid, out, max(0.0, params.tau_s))

    for i in range(1, n):
        c = u_list[i - 1]
        for _ in range(n_sub):
            e1 = c - x
            if half_db > 0.0:
                if e1 > half_db:
                    e1 -= half_db
                elif e1 < -half_db:
                    e1 += half_db
                else:
                    e1 = 0.0
            a1 = wn2 * e1 - two_z_wn * v
            if a1 > amax:
                a1 = amax
            elif a1 < -amax:
                a1 = -amax
            v1 = v + a1 * dt
            if v1 > vmax:
                v1 = vmax
            elif v1 < -vmax:
                v1 = -vmax
            x1 = x + v * dt

            e2 = c - x1
            if half_db > 0.0:
                if e2 > half_db:
                    e2 -= half_db
                elif e2 < -half_db:
                    e2 += half_db
                else:
                    e2 = 0.0
            a2 = wn2 * e2 - two_z_wn * v1
            if a2 > amax:
                a2 = amax
            elif a2 < -amax:
                a2 = -amax
            v_new = v + (a1 + a2) * half_dt
            if v_new > vmax:
                v_new = vmax
            elif v_new < -vmax:
                v_new = -vmax
            x = x + (v + v_new) * half_dt
            v = v_new

            if half_bl > 0.0:
                if x > y_play + half_bl:
                    y_play = x - half_bl
                elif x < y_play - half_bl:
                    y_play = x + half_bl
            else:
                y_play = x
        out[i] = base + y_play
    return _shift_output_delay(t_grid, out, max(0.0, params.tau_s))


def simulate_firmware_servo_model(
    t_grid: np.ndarray,
    cmd_rel: np.ndarray,
    tau_s: float,
    wn_rads: float,
    gain: float,
    offset: float,
    phys0: float = 0.0,
) -> np.ndarray:
    """
    The nozzle model of the Navigation MCU (guidance.cpp, gim.comp): a second order with
    wn = gim.servo_wn_rads (capped at 300 rad/s) and zeta = DG_TWD_ZETA_M, integrated with
    two semi-implicit Euler half steps per 200 Hz control tick and fed the command of that
    tick. A pure delay tau_s (the measured dead time) is applied to its output, which is
    what gim.lag_s lines up.
    """
    n = t_grid.size
    if n < 2:
        return np.full(n, phys0 + offset + gain * (cmd_rel[0] if n else 0.0))
    wm = min(max(1.0, float(wn_rads)), 300.0)
    h = 0.5 * DG_CTRL_DT
    # Control ticks in phase with the command's own 200 Hz changes (the Master ticks), so
    # that every tick sees the command of that tick and no artificial delay is added.
    u_in = gain * cmd_rel
    chg = np.flatnonzero(np.abs(np.diff(u_in)) > 1e-12) + 1
    if chg.size:
        ph = np.angle(np.mean(np.exp(2j * math.pi * (t_grid[chg] - t_grid[0]) / DG_CTRL_DT)))
        t_first = t_grid[0] + ((ph / (2.0 * math.pi)) % 1.0) * DG_CTRL_DT
    else:
        t_first = t_grid[0]
    t_ctrl = np.arange(t_first, t_grid[-1] + DG_CTRL_DT, DG_CTRL_DT)
    k_in = np.clip(np.searchsorted(t_grid, t_ctrl + 1e-7, side="right") - 1, 0, t_grid.size - 1)
    q = u_in[k_in]
    sm = float(u_in[0])
    smd = 0.0
    out_c = np.empty(t_ctrl.size)
    two_z = 2.0 * DG_TWD_ZETA_M * wm
    w2 = wm * wm
    for i, qi in enumerate(q.tolist()):
        for _ in range(2):
            smd += h * (w2 * (qi - sm) - two_z * smd)
            sm += h * smd
        out_c[i] = sm
    # The state integrated over tick i with the command of tick i is the nozzle position the
    # model expects at the NEXT tick (that is what guidance.cpp stores in its history and reads
    # back with lag 0), so it is placed at t_i + DT and interpolated between ticks.
    y0 = phys0 + offset + np.interp(t_grid, np.concatenate(([t_ctrl[0]], t_ctrl + DG_CTRL_DT)),
                                    np.concatenate(([float(u_in[0])], out_c)))
    return _shift_output_delay(t_grid, y0, max(0.0, tau_s))


def simulate_landsim_servo(
    t_grid: np.ndarray,
    cmd_rel: np.ndarray,
    tau_s: float,
    speed: float,
    accel: float,
    gain: float,
    offset: float,
    phys0: float = 0.0,
) -> np.ndarray:
    """
    LandSim_Light tvc_sim.py gimbal servo: deceleration-aware rate limit
    v_target = sign(e) * min(speed, sqrt(2 * accel * |e|)), rate changes limited by accel,
    1 ms plant step; tau_s = transport delay (LandSim's ctrl_lag). Units follow cmd_rel
    (nozzle degrees here; the servo-shaft values are these times servo_ratio).
    """
    n = t_grid.size
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    dt = float(t_grid[1] - t_grid[0]) if n > 1 else LANDSIM_DT_PHYS
    u = (gain * cmd_rel).tolist()
    x = u[0]
    v = 0.0
    spd = max(1e-9, float(speed))
    two_a = 2.0 * max(1e-9, float(accel))
    dv = max(1e-9, float(accel)) * dt
    base = phys0 + offset
    out[0] = base + x
    for i in range(1, n):
        e = u[i - 1] - x
        if e > 0.0:
            vt = math.sqrt(two_a * e)
            if vt > spd:
                vt = spd
        elif e < 0.0:
            vt = -math.sqrt(-two_a * e)
            if vt < -spd:
                vt = -spd
        else:
            vt = 0.0
        d = vt - v
        if d > dv:
            d = dv
        elif d < -dv:
            d = -dv
        v += d
        x += v * dt
        out[i] = base + x
    return _shift_output_delay(t_grid, out, max(0.0, tau_s))


def simulate_landsim_throttle(
    t_grid: np.ndarray,
    cmd_rel: np.ndarray,
    tau_s: float,
    speed: float,
    accel: float,
    gain: float,
    offset: float,
    phys0: float = 0.0,
) -> np.ndarray:
    """
    LandSim_Light tvc_sim.py throttle (clamp) actuator, 1 ms plant step:
        kd_des = clamp((k_cmd - k_act) / dt, +-throttle_speed)
        k_rate += clamp(kd_des - k_rate, +-throttle_accel * dt)
        k_act   = clamp(k_act + k_rate * dt, k_min, k_max)
    LandSim applies no transport delay to the clamp; tau_s is fitted only so that the
    clamp's dead time does not distort the speed / acceleration.
    """
    n = t_grid.size
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    dt = float(t_grid[1] - t_grid[0]) if n > 1 else LANDSIM_DT_PHYS
    k_cmd = (phys0 + offset + gain * cmd_rel).tolist()
    k = min(max(k_cmd[0], DG_CLAMP_MIN), DG_CLAMP_MAX)
    r = 0.0
    spd = max(1e-9, float(speed))
    da = max(1e-9, float(accel)) * dt
    out[0] = k
    for i in range(1, n):
        kd = (k_cmd[i - 1] - k) / dt
        if kd > spd:
            kd = spd
        elif kd < -spd:
            kd = -spd
        d = kd - r
        if d > da:
            d = da
        elif d < -da:
            d = -da
        r += d
        k += r * dt
        if k < DG_CLAMP_MIN:
            k = DG_CLAMP_MIN
        elif k > DG_CLAMP_MAX:
            k = DG_CLAMP_MAX
        out[i] = k
    return _shift_output_delay(t_grid, out, max(0.0, tau_s))


@dataclass
class _SimBlock:
    """One contiguous active simulation block (typically one ACTID group, starting from rest)."""

    block_id: int
    group: int
    t_grid: np.ndarray
    cmd_rel: np.ndarray
    frame_indices: np.ndarray
    t_frames: np.ndarray
    y_frames: np.ndarray
    seg_ids: np.ndarray
    is_val: np.ndarray


def _build_simulation_blocks(
    sig: ConditionedSignal,
    run: ActidRun,
    dt_sim: float = 0.001,
) -> tuple[list[_SimBlock], np.ndarray, np.ndarray]:
    """
    Partition the ACTID run into contiguous active group blocks (skipping long sync/header
    pauses where u=0) and assign ~22% of segments across groups to out-of-sample validation.
    """
    n_frames = sig.t_s.size
    train_mask = np.zeros(n_frames, dtype=bool)
    val_mask = np.zeros(n_frames, dtype=bool)

    active_segs = [s for s in run.segments if s.group in (1, 2, 3, 4, 5)]
    if not active_segs:
        return [], train_mask, val_mask

    # Choose held-out validation segments across groups (deterministic stratified split)
    val_seg_ids: set[int] = set()
    by_grp: dict[int, list[int]] = {}
    for s in active_segs:
        by_grp.setdefault(s.group, []).append(s.idx)

    for g, sids in by_grp.items():
        if g == 5:
            # Hold out last 30% of PRBS segments
            cut = max(1, int(0.70 * len(sids)))
            val_seg_ids.update(sids[cut:])
        elif len(sids) >= 4:
            # Hold out every 4th segment (starting at index 2 so smallest & largest stay in train)
            for k in range(2, len(sids) - 1, 4):
                val_seg_ids.add(sids[k])

    # Group contiguous active segments into blocks (new block whenever group changes or gap > 0.3 s)
    grouped_segs: list[list] = []
    cur_blk: list = []
    for s in active_segs:
        if cur_blk and (s.group != cur_blk[-1].group or (s.t_nom_s - cur_blk[-1].t_end_s) > 0.3):
            grouped_segs.append(cur_blk)
            cur_blk = [s]
        else:
            cur_blk.append(s)
    if cur_blk:
        grouped_segs.append(cur_blk)

    cmd_frames = run.command_at(sig.t_s)
    seg_at_frame = cmd_frames["seg_idx"]

    blocks: list[_SimBlock] = []
    for b_id, seg_list in enumerate(grouped_segs):
        t0 = max(0.0, seg_list[0].t_nom_s - 0.15)
        t1 = min(run.t_end_s + 0.10, seg_list[-1].t_end_s + 0.10)
        f_mask = sig.valid & (sig.t_s >= t0) & (sig.t_s <= t1)
        f_idx = np.flatnonzero(f_mask)
        if f_idx.size < 8:
            continue

        t_grid = np.arange(t0, t1 + dt_sim, dt_sim, dtype=np.float64)
        cmd_grid = run.command_at(t_grid)["phys"] - run.phys0

        f_segs = seg_at_frame[f_idx]
        f_is_val = np.array([int(si) in val_seg_ids for si in f_segs], dtype=bool)
        # Ensure at least some train samples exist in every block
        if np.all(f_is_val):
            f_is_val[:] = False

        train_mask[f_idx[~f_is_val]] = True
        val_mask[f_idx[f_is_val]] = True

        blocks.append(
            _SimBlock(
                block_id=b_id,
                group=int(seg_list[0].group),
                t_grid=t_grid,
                cmd_rel=cmd_grid,
                frame_indices=f_idx,
                t_frames=sig.t_s[f_idx],
                y_frames=sig.y_raw[f_idx],
                seg_ids=f_segs,
                is_val=f_is_val,
            )
        )

    return blocks, train_mask, val_mask


def _eval_blocks_predictions(
    blocks: list[_SimBlock],
    sim_fn,
    n_frames: int,
    phys0: float,
    subset: str = "all",
    seg_weights: dict[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run sim_fn(t_grid, cmd_rel) across blocks and return (residual_vec, full_pred_frames).
    subset: "train" | "val" | "all".
    """
    pred_full = np.full(n_frames, np.nan, dtype=np.float64)
    res_parts: list[np.ndarray] = []

    for blk in blocks:
        y_grid = sim_fn(blk.t_grid, blk.cmd_rel)
        y_f = np.interp(blk.t_frames, blk.t_grid, y_grid)
        pred_full[blk.frame_indices] = y_f

        if subset == "train":
            sel = ~blk.is_val
        elif subset == "val":
            sel = blk.is_val
        else:
            sel = np.ones(blk.frame_indices.size, dtype=bool)

        if np.any(sel):
            r = y_f[sel] - blk.y_frames[sel]
            if seg_weights is not None:
                w = np.array([seg_weights.get(int(si), 1.0) for si in blk.seg_ids[sel]], dtype=np.float64)
                r = r * np.sqrt(w)
            res_parts.append(r)

    res = np.concatenate(res_parts) if res_parts else np.zeros(0, dtype=np.float64)
    return res, pred_full


def _rms(arr: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(arr)))) if arr.size > 0 else float("nan")


def _compute_bic(res: np.ndarray, n_params: int) -> float:
    n = max(1, res.size)
    rss = max(1e-18, float(np.sum(np.square(res))))
    return float(n * math.log(rss / n) + n_params * math.log(n))


def _fit_equivalent_models(
    blocks: list[_SimBlock],
    run: ActidRun,
    groups: GroupAnalysisResult,
    pb: ActuatorParams,
    pc: ActuatorParams,
    sel: ActuatorParams,
    n_frames: int,
    phys0: float,
    span_phys: float,
) -> dict[str, Any]:
    """
    Fit the measured motion with the actuator models that the Daidalos firmware and
    LandSim_Light actually run, so that their parameters can be copied over directly:

    - "firmware_servo" (TVC only): Navigation MCU nozzle model for gim.comp -
      2nd order, zeta fixed at DG_TWD_ZETA_M = 0.7, 200 Hz semi-implicit Euler, plus a
      pure delay -> gim.servo_wn_rads and the actuator part of gim.lag_s. Matched to the
      linear (small-signal) part of the selected measured model.
    - "landsim": tvc_sim.py gimbal servo (deceleration-aware speed + acceleration limit,
      transport delay ctrl_lag) or throttle actuator (speed + acceleration limit).
    Gain and offset are fitted as nuisance parameters (they are calibration, not dynamics).
    """
    out: dict[str, Any] = {}

    def _summ(sim_fn) -> dict[str, float]:
        r_tr, _ = _eval_blocks_predictions(blocks, sim_fn, n_frames, phys0, subset="train")
        r_va, _ = _eval_blocks_predictions(blocks, sim_fn, n_frames, phys0, subset="val")
        return {"train_rmse": _rms(r_tr), "val_rmse": _rms(r_va) if r_va.size else _rms(r_tr)}

    tau0 = float(np.clip(pb.tau_s, 0.0, 0.10))
    g0 = float(np.clip(pb.gain, 0.2, 4.0))
    off0 = float(np.clip(pb.offset, -0.4 * span_phys, 0.4 * span_phys))

    if run.axis in ("X", "Y"):
        # Small-signal equivalence: the firmware model is linear and runs on flight-size
        # commands, so it is matched to the LINEAR part of the measured model (tau, wn, zeta
        # or tau, T1) driven by this run's own command - not to the raw data, where the
        # velocity limit of the big steps would drag a linear model's wn down.
        if sel.t1_s is not None and sel.t1_s > 0:
            def _lin(tg: np.ndarray, cr: np.ndarray) -> np.ndarray:
                return simulate_first_order_delay(tg, cr, sel.tau_s, float(sel.t1_s), 1.0, 0.0, 0.0)
        else:
            def _lin(tg: np.ndarray, cr: np.ndarray) -> np.ndarray:
                return simulate_second_order_delay(tg, cr, sel.tau_s, sel.wn_rads, sel.zeta, 1.0, 0.0, 0.0)
        refs = []
        for blk in blocks:
            step = max(1, int(round(0.002 / max(1e-6, float(blk.t_grid[1] - blk.t_grid[0]))))) if blk.t_grid.size > 1 else 1
            refs.append((blk.t_grid, blk.cmd_rel, _lin(blk.t_grid, blk.cmd_rel), step))

        def _res_fw(th: np.ndarray) -> np.ndarray:
            tau_s, wn = float(th[0]), math.exp(float(th[1]))
            parts = [(simulate_firmware_servo_model(tg, cr, tau_s, wn, 1.0, 0.0, 0.0) - yr)[::st]
                     for tg, cr, yr, st in refs]
            return np.concatenate(parts) if parts else np.zeros(0)

        lo = [0.0, math.log(5.0)]
        hi = [0.15, math.log(300.0)]
        wn_start = (1.0 / float(sel.t1_s)) if (sel.t1_s is not None and sel.t1_s > 0) else float(sel.wn_rads)
        x0 = np.clip([float(sel.tau_s), math.log(float(np.clip(wn_start, 6.0, 290.0)))],
                     np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        opt = least_squares(_res_fw, x0=x0, bounds=(lo, hi), method="trf", x_scale=[0.003, 0.2], max_nfev=60)
        tau_f, wn_f = float(opt.x[0]), math.exp(float(opt.x[1]))
        g_f, o_f = float(sel.gain), float(sel.offset)
        fw = {"model": "2. řád, ζ = 0,7 (DG_TWD_ZETA_M), 200 Hz, + čisté zpoždění; ekvivalent lineární "
                       "části změřeného modelu (malé signály, bez omezení rychlosti a vůle)",
              "tau_s": tau_f, "wn_rads": wn_f, "zeta": DG_TWD_ZETA_M, "gain": g_f, "offset": o_f,
              "wn_at_firmware_cap": bool(wn_f >= 0.99 * 300.0),
              "fit_rms_vs_linear_model": _rms(_res_fw(opt.x))}
        fw.update(_summ(lambda tg, cr: simulate_firmware_servo_model(tg, cr, tau_f, wn_f, g_f, o_f, phys0)))
        out["firmware_servo"] = fw

    sim_ls = simulate_landsim_throttle if run.axis == "C" else simulate_landsim_servo
    v_guess = pc.vmax if math.isfinite(pc.vmax) else (
        groups.ramp_summary.get("velocity_saturation") or groups.step_summary.get("peak_v_max") or 40.0 * span_phys)
    a_guess = pc.amax if math.isfinite(pc.amax) else (
        groups.step_summary.get("peak_a_max") or float(v_guess) * max(20.0, pb.wn_rads))
    v_guess = float(np.clip(v_guess, 0.3 * span_phys, 900.0 * span_phys))
    a_guess = float(np.clip(a_guess, 3.0 * span_phys, 1.5e5 * span_phys))

    def _res_ls(th: np.ndarray) -> np.ndarray:
        tau_s, spd, acc = float(th[0]), math.exp(float(th[1])), math.exp(float(th[2]))
        gain, off = float(th[3]), float(th[4])
        r, _ = _eval_blocks_predictions(
            blocks, lambda tg, cr: sim_ls(tg, cr, tau_s, spd, acc, gain, off, phys0),
            n_frames, phys0, subset="train")
        return r

    lo = [0.0, math.log(0.2 * span_phys), math.log(2.0 * span_phys), 0.1, -0.5 * span_phys]
    hi = [0.12, math.log(1000.0 * span_phys), math.log(2.0e5 * span_phys), 5.0, 0.5 * span_phys]
    best = None
    for tau_start in (tau0, min(0.11, tau0 + 0.6 / max(10.0, pb.wn_rads))):
        x0 = np.clip([tau_start, math.log(v_guess), math.log(a_guess), g0, off0],
                     np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        cand = least_squares(_res_ls, x0=x0, bounds=(lo, hi), method="trf",
                             x_scale=[0.005, 0.3, 0.4, 0.1, 0.05 * span_phys],
                             diff_step=[1e-3, 1e-3, 1e-3, 2e-4, 2e-4], max_nfev=60)
        if best is None or cand.cost < best.cost:
            best = cand
    assert best is not None
    tau_l, spd_l, acc_l = float(best.x[0]), math.exp(float(best.x[1])), math.exp(float(best.x[2]))
    g_l, o_l = float(best.x[3]), float(best.x[4])
    ls = {"model": "LandSim_Light tvc_sim.py: " + (
              "klapka (throttle_speed, throttle_accel)" if run.axis == "C"
              else "servo s brzděním v = min(speed, √(2·accel·|e|)) + ctrl_lag"),
          "tau_s": tau_l, "speed": spd_l, "accel": acc_l, "gain": g_l, "offset": o_l,
          "unit": "k" if run.axis == "C" else "deg_nozzle"}
    ls.update(_summ(lambda tg, cr: sim_ls(tg, cr, tau_l, spd_l, acc_l, g_l, o_l, phys0)))
    out["landsim"] = ls
    return out


def _build_recommendations(
    run: ActidRun,
    sig: ConditionedSignal,
    groups: GroupAnalysisResult,
    best_params: ActuatorParams,
    equivalents: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Build the firmware (Ariadna V2) and simulator (LandSim_Light) parameter blocks.

    Every value is expressed in the model the consumer runs: gim.servo_wn_rads and
    gim.lag_s come from the zeta = 0.7 servo model of guidance.cpp, the LandSim fields from
    tvc_sim.py's own actuator model (equivalents), not from the physical model's wn.
    """
    eq = equivalents or {}
    k_stat = best_params.gain if abs(best_params.gain) > 1e-4 else groups.step_summary.get("static_gain", 1.0)

    ariadna: dict[str, Any] = {"axis": run.axis, "unit": sig.unit}
    landsim: dict[str, Any] = {
        "repo": "Tomasraketak/LandSim_Light",
        "target_file": "tvc_sim.py",
        "axis": run.axis,
    }
    ls_eq = eq.get("landsim")

    if run.axis in ("X", "Y"):
        fw = eq.get("firmware_servo")
        if fw is not None:
            wn_fw, tau_fw = float(fw["wn_rads"]), float(fw["tau_s"])
            wn_src = "fit modelu firmwaru (2. řád, ζ = 0,7, 200 Hz)"
        elif best_params.t1_s is not None and best_params.t1_s > 0:
            wn_fw, tau_fw = 1.0 / best_params.t1_s, best_params.tau_s
            wn_src = "1/T1 modelu 1. řádu (náhrada)"
        else:
            wn_fw, tau_fw = best_params.wn_rads, best_params.tau_s
            wn_src = "ωn vybraného modelu (náhrada)"
        ariadna["gim.servo_wn_rads"] = {
            "recommended": round(float(np.clip(wn_fw, *GIM_SERVO_WN_RANGE)), 2),
            "measured_raw": round(float(wn_fw), 2),
            "current": run.gui_params.get("gim.servo_wn_rads", 60.0),
            "unit": "rad/s",
            "firmware_range": list(GIM_SERVO_WN_RANGE),
            "source": wn_src,
            "physical_model_wn_rads": round(float(best_params.wn_rads), 2),
            "physical_model_zeta": round(float(best_params.zeta), 3),
            "note": "Model serva pro gim.comp (guidance.cpp): ζ je ve firmwaru pevně 0,7, proto se ωn "
                    "fituje se ζ = 0,7, ne z volného fitu. Firmware ωn omezuje na 300 rad/s.",
        }
        ariadna["gim.lag_s"] = {
            "recommended": round(float(np.clip(tau_fw, *GIM_LAG_RANGE)), 4),
            "measured_raw": round(float(tau_fw), 5),
            "current": run.gui_params.get("gim.lag_s", 0.010),
            "unit": "s",
            "firmware_range": list(GIM_LAG_RANGE),
            "firmware_ticks": int(round(float(np.clip(tau_fw, *GIM_LAG_RANGE)) / DG_CTRL_DT)),
            "note": "Jen část od zápisu Masteru do PCA9685 po pohyb trysky (vč. PCA 0–2,95 ms). gim.lag_s "
                    "srovnává model trysky se ZPOŽDĚNÝM měřením: přičtěte zpoždění IMU/odhadu a linky "
                    "Navigation→Master. Firmware ho zaokrouhlí na celé 5 ms takty. Použije se jen s gim.comp = 1.",
        }

        ratio = run.tvc_ratio
        us_per_deg_cur = float(run.gui_params.get("srv.tvc_us_per_deg", run.us_per_deg))
        us_per_deg_new = us_per_deg_cur / max(0.1, abs(k_stat))
        trim_key = "srv.tvc_x_trim_us" if run.axis == "X" else "srv.tvc_y_trim_us"
        trim_cur = float(run.gui_params.get(trim_key, run.us0))
        ariadna["srv.tvc_us_per_deg"] = {
            "recommended": round(float(np.clip(us_per_deg_new, 2.0, 30.0)), 3),
            "current": round(us_per_deg_cur, 3),
            "static_gain_measured": round(float(k_stat), 4),
            "unit": "us/deg",
            "note": "Jeden parametr pro obě osy TVC: porovnejte s výsledkem druhé osy.",
        }
        ariadna[trim_key] = {
            "recommended": round(trim_cur, 1),
            "current": round(trim_cur, 1),
            "measurable_from_video": False,
            "offset_measured_deg_nozzle": round(float(best_params.offset), 4),
            "unit": "us",
            "note": "Střed (trim) z videa změřit nejde: nula úhlu je poloha při povelu u = 0 (bez vztažné "
                    "osy rakety). Nastavte ho podle CALIBRATION_MANUAL kap. 6; offset je jen zbytek fitu.",
        }

        # LandSim_Light tvc_sim.py Config fields (servo shaft degrees!)
        if ls_eq is not None:
            spd_servo = float(ls_eq["speed"]) * ratio
            acc_servo = float(ls_eq["accel"]) * ratio
            lag_ls = float(ls_eq["tau_s"])
        else:
            spd_servo = float(best_params.vmax * ratio) if math.isfinite(best_params.vmax) else None
            acc_servo = float(best_params.amax * ratio) if math.isfinite(best_params.amax) else None
            lag_ls = float(best_params.tau_s)
        landsim["config_fields"] = {
            "servo_max": DG_SERVO_MAX_DEG,
            "servo_ratio": round(float(ratio), 3),
            "servo_speed": round(spd_servo, 1) if spd_servo is not None else None,
            "servo_accel": round(acc_servo, 1) if acc_servo is not None else None,
            "servo_quant": DG_SERVO_QUANT,
            "ctrl_lag": round(lag_ls, 5),
            "twd_servo_wn": ariadna["gim.servo_wn_rads"]["recommended"],
            "twd_lag": ariadna["gim.lag_s"]["recommended"],
        }
        landsim["notes"] = [
            "servo_speed / servo_accel / ctrl_lag jsou fit přímo modelu serva z tvc_sim.py "
            "(omezení rychlosti s brzděním √(2·accel·|e|)), ve stupních HŘÍDELE serva.",
            "ctrl_lag je zde jen část aktuátoru (Master → pohyb trysky); LandSim jím modeluje celé "
            "zpoždění senzor → aktuátor, přičtěte tedy zpoždění IMU/odhadu a výpočtu. LandSim ho "
            "zaokrouhlí na celé 5 ms takty.",
            "servo_max = DG_SERVO_MAX_DEG a servo_quant = DG_SERVO_QUANT (zaokrouhlení povelu v "
            "guidance.cpp) jsou konstanty firmwaru, video je nemění.",
            "twd_servo_wn / twd_lag = gim.servo_wn_rads / gim.lag_s (diag_landsim.py PARAM_TO_FIELD).",
        ]
        landsim["extended_actuator_model"] = {
            "servo_wn_rads": round(float(best_params.wn_rads), 2),
            "servo_zeta": round(float(best_params.zeta), 3),
            "servo_backlash_deg_nozzle": round(float(best_params.backlash), 4),
            "servo_backlash_deg_servo": round(float(best_params.backlash * ratio), 4),
            "servo_deadband_deg_nozzle": round(float(best_params.deadband), 4),
            "nozzle_max_speed_deg_s": round(float(best_params.vmax), 2) if math.isfinite(best_params.vmax) else None,
            "nozzle_max_accel_deg_s2": round(float(best_params.amax), 1) if math.isfinite(best_params.amax) else None,
            "dead_time_s": round(float(best_params.tau_s), 5),
        }
    else:
        # Clamp axis ('C')
        closed_cur = float(run.gui_params.get("srv.clamp_closed_us", run.us0 - run.us_per_u))
        open_cur = float(run.gui_params.get("srv.clamp_open_us", run.us0 + run.us_per_u))
        vmax_k = float(best_params.vmax) if math.isfinite(best_params.vmax) else (
            groups.ramp_summary.get("velocity_saturation") or groups.step_summary.get("peak_v_max")
        )
        amax_k = float(best_params.amax) if math.isfinite(best_params.amax) else None

        note_k = ("k (podíl tahu) se z videa změřit nedá – úhel klapky se na k převádí lineárně přes "
                  "povelené polohy. Krajní polohy ověřte statickým zážehem (CALIBRATION_MANUAL kap. 6, "
                  "USER_MANUAL kap. 9.4); křivka úhel ↔ k je v clamp_static_curve.")
        ariadna["srv.clamp_closed_us"] = {
            "recommended": round(closed_cur, 1), "current": round(closed_cur, 1), "unit": "us",
            "measurable_from_video": False, "note": note_k,
        }
        ariadna["srv.clamp_open_us"] = {
            "recommended": round(open_cur, 1), "current": round(open_cur, 1), "unit": "us",
            "measurable_from_video": False, "note": note_k,
        }
        ariadna["DG_CLAMP_RATE"] = {
            "recommended": round(float(vmax_k), 2) if vmax_k is not None else None,
            "firmware_default": DG_CLAMP_RATE_DEFAULT,
            "ratio_vs_default": round(float(vmax_k / DG_CLAMP_RATE_DEFAULT), 3) if vmax_k is not None else None,
            "unit": "k/s",
            "header": "Ariadna_V2/common/guidance.h",
            "dead_time_s": round(float(best_params.tau_s), 5),
            "note": "Firmware (plánovač i model klapky v guidance.cpp) bere klapku jako čisté omezení "
                    "rychlosti bez zpoždění a zrychlení; mrtvý čas klapky je uveden zvlášť.",
        }
        if sig.clamp_angle_to_k:
            ariadna["clamp_static_curve"] = sig.clamp_angle_to_k

        if ls_eq is not None:
            thr_speed, thr_accel = float(ls_eq["speed"]), float(ls_eq["accel"])
        else:
            thr_speed, thr_accel = vmax_k, amax_k
        landsim["config_fields"] = {
            "throttle_speed": round(float(thr_speed), 2) if thr_speed is not None else None,
            "throttle_accel": round(float(thr_accel), 1) if thr_accel is not None else None,
            "k_min": DG_CLAMP_MIN,
            "k_max": DG_CLAMP_MAX,
        }
        landsim["notes"] = [
            "throttle_speed / throttle_accel jsou fit přímo modelu klapky z tvc_sim.py.",
            "LandSim klapku nezpožďuje (ctrl_lag platí jen pro TVC a křidélka); změřený mrtvý čas "
            "klapky je v extended_actuator_model.clamp_dead_time_s.",
        ]
        landsim["extended_actuator_model"] = {
            "clamp_dead_time_s": round(float(ls_eq["tau_s"] if ls_eq is not None else best_params.tau_s), 5),
            "clamp_wn_rads": round(float(best_params.wn_rads), 2),
            "clamp_zeta": round(float(best_params.zeta), 3),
            "clamp_backlash_k": round(float(best_params.backlash), 4),
            "clamp_deadband_k": round(float(best_params.deadband), 4),
            "clamp_max_speed_k_s": round(float(vmax_k), 3) if vmax_k is not None else None,
            "clamp_max_speed_deg_s": (
                round(float(vmax_k * abs(sig.clamp_angle_to_k["slope_deg_per_k"])), 1)
                if (vmax_k is not None and sig.clamp_angle_to_k and math.isfinite(sig.clamp_angle_to_k.get("slope_deg_per_k", float("nan"))))
                else None
            ),
        }

    return ariadna, landsim


def identify_actuator_models(
    sig: ConditionedSignal,
    run: ActidRun,
    groups: GroupAnalysisResult,
    n_bootstrap: int = 16,
    dt_sim: float = 0.001,
    seed: int = 12345,
) -> ModelIdentificationResult:
    """
    Fit Models A (1st-order + delay), B (2nd-order + delay), and C (full nonlinear)
    simultaneously across all training segments, validate on held-out segments, select
    the best model by validation RMSE & BIC, and compute segment-bootstrap uncertainties.
    """
    n_frames = sig.t_s.size
    blocks, train_mask, val_mask = _build_simulation_blocks(sig, run, dt_sim=dt_sim)
    if not blocks:
        raise RuntimeError("No valid active segments available for actuator model fitting.")

    phys0 = run.phys0
    span_phys = max(0.2, abs(run.phys_per_u))
    y_all_valid = np.concatenate([b.y_frames for b in blocks])
    y_var_total = max(1e-12, float(np.sum(np.square(y_all_valid - np.mean(y_all_valid)))))

    # Initial guesses from group analyses
    k_init = float(groups.step_summary.get("static_gain") or 1.0)
    k_init = float(np.clip(k_init, 0.2, 5.0))
    off_init = float(groups.step_summary.get("static_offset") or 0.0)
    tau_init = float(groups.step_summary.get("median_dead_time_ms") or 12.0) * 1e-3
    tau_init = float(np.clip(tau_init, 0.001, 0.080))

    # --- Model A: 1st-order + pure delay [tau_s, log_t1, gain, offset] ---
    def _res_a(theta: np.ndarray, subset: str = "train", sw: dict[int, float] | None = None) -> np.ndarray:
        tau_s = float(theta[0])
        t1_s = math.exp(float(theta[1]))
        gain = float(theta[2])
        off = float(theta[3])
        r, _ = _eval_blocks_predictions(
            blocks,
            lambda tg, cr: simulate_first_order_delay(tg, cr, tau_s, t1_s, gain, off, phys0),
            n_frames, phys0, subset=subset, seg_weights=sw,
        )
        return r

    opt_a = least_squares(
        _res_a,
        x0=np.array([tau_init, math.log(0.025), k_init, off_init]),
        bounds=([0.0, math.log(0.001), 0.1, -0.5 * span_phys], [0.15, math.log(1.0), 5.0, 0.5 * span_phys]),
        method="trf",
        x_scale=[0.01, 0.3, 0.1, 0.05 * span_phys],
        max_nfev=120,
    )
    pa = ActuatorParams(
        tau_s=float(opt_a.x[0]),
        wn_rads=1.0 / math.exp(float(opt_a.x[1])),
        zeta=1.0,
        vmax=float("inf"),
        amax=float("inf"),
        backlash=0.0,
        deadband=0.0,
        gain=float(opt_a.x[2]),
        offset=float(opt_a.x[3]),
        t1_s=math.exp(float(opt_a.x[1])),
    )
    res_a_tr, _ = _eval_blocks_predictions(
        blocks, lambda tg, cr: simulate_first_order_delay(tg, cr, pa.tau_s, pa.t1_s or 0.02, pa.gain, pa.offset, phys0),
        n_frames, phys0, subset="train",
    )
    res_a_va, _ = _eval_blocks_predictions(
        blocks, lambda tg, cr: simulate_first_order_delay(tg, cr, pa.tau_s, pa.t1_s or 0.02, pa.gain, pa.offset, phys0),
        n_frames, phys0, subset="val",
    )
    res_a_all, pred_a = _eval_blocks_predictions(
        blocks, lambda tg, cr: simulate_first_order_delay(tg, cr, pa.tau_s, pa.t1_s or 0.02, pa.gain, pa.offset, phys0),
        n_frames, phys0, subset="all",
    )
    mod_a = ModelCandidateResult(
        name="first_order_delay",
        n_params=4,
        params=pa,
        train_rmse=_rms(res_a_tr),
        val_rmse=_rms(res_a_va) if res_a_va.size else _rms(res_a_tr),
        full_rmse=_rms(res_a_all),
        full_r2=1.0 - float(np.sum(np.square(res_a_all))) / y_var_total,
        bic=_compute_bic(res_a_all, 4),
        y_pred_frames=pred_a,
    )

    # --- Model B: 2nd-order + pure delay [tau_s, log_wn, zeta, gain, offset] ---
    def _res_b(theta: np.ndarray, subset: str = "train", sw: dict[int, float] | None = None) -> np.ndarray:
        tau_s = float(theta[0])
        wn = math.exp(float(theta[1]))
        zeta = float(theta[2])
        gain = float(theta[3])
        off = float(theta[4])
        r, _ = _eval_blocks_predictions(
            blocks,
            lambda tg, cr: simulate_second_order_delay(tg, cr, tau_s, wn, zeta, gain, off, phys0),
            n_frames, phys0, subset=subset, seg_weights=sw,
        )
        return r

    best_opt_b = None
    wn_guesses = [float(np.clip(1.4 / max(pa.t1_s or 0.02, 0.005), 15.0, 150.0)), 50.0, 90.0]
    for wn_g in wn_guesses:
        cand = least_squares(
            _res_b,
            x0=np.array([pa.tau_s, math.log(wn_g), 0.70, pa.gain, pa.offset]),
            bounds=(
                [0.0, math.log(5.0), 0.10, 0.1, -0.5 * span_phys],
                [0.15, math.log(400.0), 3.00, 5.0, 0.5 * span_phys],
            ),
            method="trf",
            x_scale=[0.005, 0.3, 0.2, 0.1, 0.05 * span_phys],
            max_nfev=120,
        )
        if best_opt_b is None or cand.cost < best_opt_b.cost:
            best_opt_b = cand

    assert best_opt_b is not None
    pb = ActuatorParams(
        tau_s=float(best_opt_b.x[0]),
        wn_rads=math.exp(float(best_opt_b.x[1])),
        zeta=float(best_opt_b.x[2]),
        vmax=float("inf"),
        amax=float("inf"),
        backlash=0.0,
        deadband=0.0,
        gain=float(best_opt_b.x[3]),
        offset=float(best_opt_b.x[4]),
        t1_s=None,
    )
    res_b_tr, _ = _eval_blocks_predictions(
        blocks, lambda tg, cr: simulate_second_order_delay(tg, cr, pb.tau_s, pb.wn_rads, pb.zeta, pb.gain, pb.offset, phys0),
        n_frames, phys0, subset="train",
    )
    res_b_va, _ = _eval_blocks_predictions(
        blocks, lambda tg, cr: simulate_second_order_delay(tg, cr, pb.tau_s, pb.wn_rads, pb.zeta, pb.gain, pb.offset, phys0),
        n_frames, phys0, subset="val",
    )
    res_b_all, pred_b = _eval_blocks_predictions(
        blocks, lambda tg, cr: simulate_second_order_delay(tg, cr, pb.tau_s, pb.wn_rads, pb.zeta, pb.gain, pb.offset, phys0),
        n_frames, phys0, subset="all",
    )
    mod_b = ModelCandidateResult(
        name="second_order_delay",
        n_params=5,
        params=pb,
        train_rmse=_rms(res_b_tr),
        val_rmse=_rms(res_b_va) if res_b_va.size else _rms(res_b_tr),
        full_rmse=_rms(res_b_all),
        full_r2=1.0 - float(np.sum(np.square(res_b_all))) / y_var_total,
        bic=_compute_bic(res_b_all, 5),
        y_pred_frames=pred_b,
    )

    # --- Model C: Full nonlinear (tau, wn, zeta, Vmax, Amax, backlash, deadband, gain, offset) ---
    # Use a 2 ms optimization grid first for speed if total simulated duration > 35 s, then polish at dt_sim (1 ms)
    total_sim_s = sum(float(b.t_grid[-1] - b.t_grid[0]) for b in blocks)
    if total_sim_s > 35.0 and dt_sim < 0.002:
        opt_blocks, _, _ = _build_simulation_blocks(sig, run, dt_sim=0.002)
    else:
        opt_blocks = blocks

    # Estimate sensible Vmax & Amax starting guesses from ramps/steps
    vmax_est = (
        groups.ramp_summary.get("velocity_saturation")
        or groups.step_summary.get("peak_v_max")
        or (40.0 * span_phys)
    )
    vmax_est = float(np.clip(vmax_est * 1.15, 0.5 * span_phys, 500.0 * span_phys))
    amax_est = groups.step_summary.get("peak_a_max") or (vmax_est * pb.wn_rads * 1.2)
    amax_est = float(np.clip(amax_est * 1.4, 5.0 * span_phys, 50000.0 * span_phys))
    bl_est = float(np.clip(groups.step_summary.get("backlash_hysteresis") or 0.0, 0.0, 0.15 * span_phys))

    # Parameter vector for Model C:
    # [tau_s, log_wn, zeta, log_vmax, log_amax, backlash, deadband, gain, offset]
    lo_c = np.array([
        0.0, math.log(8.0), 0.15,
        math.log(0.2 * span_phys), math.log(2.0 * span_phys),
        0.0, 0.0, 0.1, -0.5 * span_phys,
    ])
    hi_c = np.array([
        0.12, math.log(350.0), 2.50,
        math.log(1000.0 * span_phys), math.log(200000.0 * span_phys),
        0.25 * span_phys, 0.20 * span_phys, 5.0, 0.5 * span_phys,
    ])
    scale_c = np.array([
        0.005, 0.30, 0.20, 0.35, 0.50,
        0.02 * span_phys, 0.01 * span_phys, 0.05, 0.02 * span_phys,
    ])
    diff_c = np.array([
        1.5e-4, 1e-3, 1e-3, 1e-3, 1e-3,
        1e-3, 1e-3, 2e-4, 2e-4,
    ])

    def _vec_to_params_c(th: np.ndarray) -> ActuatorParams:
        return ActuatorParams(
            tau_s=float(th[0]),
            wn_rads=math.exp(float(th[1])),
            zeta=float(th[2]),
            vmax=math.exp(float(th[3])),
            amax=math.exp(float(th[4])),
            backlash=float(th[5]),
            deadband=float(th[6]),
            gain=float(th[7]),
            offset=float(th[8]),
            t1_s=None,
        )

    def _make_res_c(use_blocks: list[_SimBlock], subset: str = "train", sw: dict[int, float] | None = None):
        def _fn(th: np.ndarray) -> np.ndarray:
            p = _vec_to_params_c(th)
            r, _ = _eval_blocks_predictions(
                use_blocks,
                lambda tg, cr: simulate_nonlinear_actuator(tg, cr, p, phys0),
                n_frames, phys0, subset=subset, seg_weights=sw,
            )
            return r
        return _fn

    # Stage 1: fit 8 parameters with deadband=0 (avoids false deadband/backlash/tau trade-off)
    # Two diverse starts: one conservative from Model B, one faster-wn / shorter-tau start.
    idx8 = [0, 1, 2, 3, 4, 5, 7, 8]
    lo_8, hi_8, sc_8, diff_8 = lo_c[idx8], hi_c[idx8], scale_c[idx8], diff_c[idx8]

    def _expand8(th8: np.ndarray, db_val: float = 0.0) -> np.ndarray:
        return np.array([th8[0], th8[1], th8[2], th8[3], th8[4], th8[5], db_val, th8[6], th8[7]], dtype=np.float64)

    res_fn_coarse = _make_res_c(opt_blocks, subset="train")
    bl_start = max(bl_est, 0.01 * span_phys)
    vmax_peak = float(np.clip(
        max(
            groups.ramp_summary.get("max_speed_pos") or 0.0,
            groups.ramp_summary.get("max_speed_neg") or 0.0,
            groups.step_summary.get("peak_v_max") or 0.0,
            vmax_est,
        ),
        0.5 * span_phys, 500.0 * span_phys,
    ))

    x0_list_8 = [
        np.clip(
            np.array([
                max(0.004, min(pb.tau_s, tau_init) * 0.70),
                math.log(max(15.0, min(180.0, pb.wn_rads * 1.4))),
                0.70,
                math.log(vmax_peak),
                math.log(max(10.0 * span_phys, amax_est)),
                bl_start,
                k_init,
                off_init,
            ]),
            lo_8 + 1e-6, hi_8 - 1e-6,
        ),
        np.clip(
            np.array([
                pb.tau_s,
                math.log(max(10.0, pb.wn_rads * 1.1)),
                min(1.5, max(0.3, pb.zeta)),
                math.log(vmax_est),
                math.log(max(10.0 * span_phys, amax_est * 0.8)),
                bl_start,
                pb.gain,
                pb.offset,
            ]),
            lo_8 + 1e-6, hi_8 - 1e-6,
        ),
    ]

    best_opt_8 = None
    for x0_8 in x0_list_8:
        cand = least_squares(
            lambda th8: res_fn_coarse(_expand8(th8, 0.0)),
            x0=x0_8,
            bounds=(lo_8, hi_8),
            method="trf",
            x_scale=sc_8,
            diff_step=diff_8,
            ftol=1e-7,
            xtol=1e-7,
            max_nfev=80,
        )
        if best_opt_8 is None or cand.cost < best_opt_8.cost:
            best_opt_8 = cand

    assert best_opt_8 is not None
    # Stage 2: release deadband and polish on fine 1 ms grid
    x0_9 = np.clip(_expand8(best_opt_8.x, 0.0), lo_c + 1e-7, hi_c - 1e-7)
    best_opt_c = least_squares(
        _make_res_c(blocks, subset="train"),
        x0=x0_9,
        bounds=(lo_c, hi_c),
        method="trf",
        x_scale=scale_c,
        diff_step=diff_c,
        ftol=1e-7,
        xtol=1e-7,
        max_nfev=60,
    )

    pc = _vec_to_params_c(best_opt_c.x)
    res_c_tr, _ = _eval_blocks_predictions(
        blocks, lambda tg, cr: simulate_nonlinear_actuator(tg, cr, pc, phys0),
        n_frames, phys0, subset="train",
    )
    res_c_va, _ = _eval_blocks_predictions(
        blocks, lambda tg, cr: simulate_nonlinear_actuator(tg, cr, pc, phys0),
        n_frames, phys0, subset="val",
    )
    res_c_all, pred_c = _eval_blocks_predictions(
        blocks, lambda tg, cr: simulate_nonlinear_actuator(tg, cr, pc, phys0),
        n_frames, phys0, subset="all",
    )
    mod_c = ModelCandidateResult(
        name="full_nonlinear",
        n_params=9,
        params=pc,
        train_rmse=_rms(res_c_tr),
        val_rmse=_rms(res_c_va) if res_c_va.size else _rms(res_c_tr),
        full_rmse=_rms(res_c_all),
        full_r2=1.0 - float(np.sum(np.square(res_c_all))) / y_var_total,
        bic=_compute_bic(res_c_all, 9),
        y_pred_frames=pred_c,
    )

    models = {
        "first_order_delay": mod_a,
        "second_order_delay": mod_b,
        "full_nonlinear": mod_c,
    }

    # --- Model selection by held-out validation RMSE + parsimony (BIC) ---
    # Prefer simpler model unless more complex model genuinely improves validation RMSE (> 3%)
    # and BIC improves.
    if mod_c.val_rmse < 0.97 * min(mod_a.val_rmse, mod_b.val_rmse) and mod_c.bic < mod_b.bic:
        selected = mod_c
        reason = (
            f"Vybrán plný nelineární model (val RMSE {mod_c.val_rmse:.4f} vs 2. řád {mod_b.val_rmse:.4f} "
            f"a 1. řád {mod_a.val_rmse:.4f}, nejnižší BIC)."
        )
    elif mod_b.val_rmse < 0.97 * mod_a.val_rmse and mod_b.bic < mod_a.bic:
        selected = mod_b
        reason = (
            f"Vybrán lineární model 2. řádu + zpoždění (val RMSE {mod_b.val_rmse:.4f} vs 1. řád {mod_a.val_rmse:.4f}; "
            f"plný nelineární model {mod_c.val_rmse:.4f} nepřinesl významné zlepšení)."
        )
    else:
        selected = mod_a
        reason = (
            f"Vybrán model 1. řádu + zpoždění (val RMSE {mod_a.val_rmse:.4f} — jednodušší model stačí bez ztráty přesnosti)."
        )

    # --- Parameter uncertainties via segment-level block bootstrap ---
    rng = np.random.default_rng(seed)
    all_seg_ids = sorted({int(si) for b in blocks for si in b.seg_ids if si >= 0})
    uncertainties: dict[str, dict[str, float]] = {}

    n_boot_eff = max(0, int(n_bootstrap))
    if n_boot_eff >= 4 and len(all_seg_ids) >= 4:
        samples: list[ActuatorParams] = []
        boot_blocks = opt_blocks
        for _ in range(n_boot_eff):
            drawn = rng.choice(all_seg_ids, size=len(all_seg_ids), replace=True)
            sw: dict[int, float] = {}
            for si in drawn:
                sw[int(si)] = sw.get(int(si), 0.0) + 1.0

            if selected.name == "full_nonlinear":
                opt_b = least_squares(
                    _make_res_c(boot_blocks, subset="all", sw=sw),
                    x0=np.clip(best_opt_c.x, lo_c + 1e-7, hi_c - 1e-7),
                    bounds=(lo_c, hi_c),
                    method="trf",
                    x_scale=scale_c,
                    diff_step=diff_c,
                    ftol=1e-5,
                    xtol=1e-5,
                    max_nfev=35,
                )
                samples.append(_vec_to_params_c(opt_b.x))
            elif selected.name == "second_order_delay":
                opt_b = least_squares(
                    lambda th: _res_b(th, subset="all", sw=sw),
                    x0=best_opt_b.x,
                    bounds=(
                        [0.0, math.log(5.0), 0.10, 0.1, -0.5 * span_phys],
                        [0.15, math.log(400.0), 3.00, 5.0, 0.5 * span_phys],
                    ),
                    method="trf",
                    x_scale=[0.005, 0.3, 0.2, 0.1, 0.05 * span_phys],
                    max_nfev=40,
                )
                samples.append(
                    ActuatorParams(
                        tau_s=float(opt_b.x[0]),
                        wn_rads=math.exp(float(opt_b.x[1])),
                        zeta=float(opt_b.x[2]),
                        vmax=float("inf"),
                        amax=float("inf"),
                        backlash=0.0,
                        deadband=0.0,
                        gain=float(opt_b.x[3]),
                        offset=float(opt_b.x[4]),
                    )
                )
            else:
                opt_b = least_squares(
                    lambda th: _res_a(th, subset="all", sw=sw),
                    x0=opt_a.x,
                    bounds=([0.0, math.log(0.001), 0.1, -0.5 * span_phys], [0.15, math.log(1.0), 5.0, 0.5 * span_phys]),
                    method="trf",
                    x_scale=[0.01, 0.3, 0.1, 0.05 * span_phys],
                    max_nfev=40,
                )
                samples.append(
                    ActuatorParams(
                        tau_s=float(opt_b.x[0]),
                        wn_rads=1.0 / math.exp(float(opt_b.x[1])),
                        zeta=1.0,
                        vmax=float("inf"),
                        amax=float("inf"),
                        backlash=0.0,
                        deadband=0.0,
                        gain=float(opt_b.x[2]),
                        offset=float(opt_b.x[3]),
                        t1_s=math.exp(float(opt_b.x[1])),
                    )
                )

        param_fields = ["tau_s", "wn_rads", "zeta", "vmax", "amax", "backlash", "deadband", "gain", "offset"]
        if selected.name == "first_order_delay":
            param_fields.append("t1_s")
        for fld in param_fields:
            vals = [getattr(sp, fld) for sp in samples]
            vals_f = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
            if len(vals_f) >= 2:
                arr = np.asarray(vals_f, dtype=np.float64)
                uncertainties[fld] = {
                    "std": float(np.std(arr, ddof=1)),
                    "ci95_lo": float(np.percentile(arr, 2.5)),
                    "ci95_hi": float(np.percentile(arr, 97.5)),
                }

    try:
        equivalents = _fit_equivalent_models(blocks, run, groups, pb, pc, selected.params, n_frames, phys0, span_phys)
    except Exception as exc:          # a recommendation must never kill the whole analysis
        equivalents = {"error": f"{type(exc).__name__}: {exc}"}
    ariadna_rec, landsim_rec = _build_recommendations(run, sig, groups, selected.params, equivalents)

    return ModelIdentificationResult(
        selected_name=selected.name,
        selection_reason=reason,
        models=models,
        best_params=selected.params,
        uncertainties=uncertainties,
        y_pred_frames=selected.y_pred_frames,
        train_mask=train_mask,
        val_mask=val_mask,
        n_bootstrap=n_boot_eff,
        ariadna_recommendations=ariadna_rec,
        landsim_recommendations=landsim_rec,
        equivalent_models=equivalents,
    )
