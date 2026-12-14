"""
Synthetic ACTID video + `.actid` log generator for automated end-to-end verification and CI.

Simulates an actuator with known ground-truth parameters (tau, wn, zeta, Vmax, Amax,
backlash, deadband, static gain, offset), renders sub-pixel anti-aliased black/white
quadrant targets (moving + stationary reference with tripod shake) and the Master RGB LED
with:
- shutter motion blur (multi-substep exposure integration)
- sensor Gaussian noise
- rolling shutter (row-dependent capture timestamp)
- camera clock offset + crystal clock drift (e.g., +0.1%) + optional HFR container FPS mismatch
- dropped USB KS/KE lines and uint32 micros() wraparound in the `.actid` log
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .actid_parser import ActidRun, parse_actid_file
from .led_sync import LedRoi
from .model_fit import ActuatorParams, simulate_nonlinear_actuator
from .plan_loader import LED_NAMES, MASK_ALL, build_plan, plan_duration_ms, seg_led, seg_u
from .target_tracker import SetupConfig, TargetSpec

_LED_BGR_MAP: dict[str, tuple[int, int, int]] = {
    "off": (18, 18, 18),
    "white": (245, 245, 245),
    "blue": (245, 25, 20),
    "green": (25, 245, 25),
    "red": (20, 25, 245),
    "yellow": (20, 245, 245),
    "cyan": (245, 245, 20),
    "magenta": (245, 20, 245),
}


@dataclass
class SyntheticScenario:
    """Configuration for generating a synthetic ACTID run and video."""

    axis: str = "X"
    mask: int = MASK_ALL
    hold_ms: int = 600
    amax_deg: float = 5.0
    t0_us: int = 1_000_000
    tick_us: int = 5000
    drop_k_fraction: float = 0.08
    true_params: ActuatorParams = None  # type: ignore[assignment]
    # Camera & video parameters
    width: int = 480
    height: int = 360
    fps_true: float = 100.1          # e.g. 100 fps + 0.1% drift (+1000 ppm)
    fps_container: float = 25.0      # e.g. Sony a6300 HFR playback mismatch
    camera_lead_s: float = 0.45      # camera starts before Master t=0
    camera_trail_s: float = 0.45     # camera ends after Master t_end
    t_readout_s: float = 0.005       # 5.0 ms rolling shutter top->bottom
    shutter_s: float = 0.001         # 1/1000 s motion blur integration
    blur_substeps: int = 3
    noise_sigma_u8: float = 3.5
    shake_amp_px: float = 2.0
    # Geometry
    led_xy: tuple[float, float] = (70.0, 55.0)
    led_radius: int = 12
    pivot_xy: tuple[float, float] = (260.0, 420.0)
    arm_radius_px: float = 160.0
    target_radius_px: int = 24
    ref_xy: tuple[float, float] = (105.0, 240.0)
    clamp_deg_per_k: float = 60.0    # mechanical clamp travel deg per unit k
    seed: int = 2026

    def __post_init__(self) -> None:
        if self.true_params is None:
            if self.axis == "C":
                self.true_params = ActuatorParams(
                    tau_s=0.015, wn_rads=55.0, zeta=0.72,
                    vmax=10.5, amax=220.0, backlash=0.012, deadband=0.0,
                    gain=1.0, offset=0.0,
                )
            else:
                self.true_params = ActuatorParams(
                    tau_s=0.014, wn_rads=65.0, zeta=0.68,
                    vmax=160.0, amax=3500.0, backlash=0.14, deadband=0.0,
                    gain=0.96, offset=0.0,
                )


def generate_synthetic_actid_log(
    out_path: str | Path,
    scenario: SyntheticScenario,
    stop_after_s: float | None = None,
    stop_reason: str = "done",
) -> Path:
    """Write a realistic `.actid` log matching Master_MCU.ino section 3c."""
    rng = np.random.default_rng(scenario.seed)
    plan = build_plan(scenario.mask, scenario.hold_ms)
    if not plan:
        raise ValueError(f"Invalid plan mask={scenario.mask}, hold_ms={scenario.hold_ms}")

    axis = scenario.axis
    if axis == "C":
        sv, unit = 2, "k"
        phys0, phys_u = 0.55, 0.45
        us0, us_u = 1525.0, 375.0
        gui_params = {
            "srv.clamp_closed_us": 1150.0,
            "srv.clamp_open_us": 1900.0,
            "gim.servo_wn_rads": 60.0,
            "gim.lag_s": 0.010,
        }
    else:
        sv, unit = (0 if axis == "X" else 1), "deg_nozzle"
        phys0, phys_u = 0.0, scenario.amax_deg
        us0, us_u = 1500.0, scenario.amax_deg * 2.0 * 10.0
        gui_params = {
            "srv.tvc_x_trim_us": 1500.0,
            "srv.tvc_y_trim_us": 1500.0,
            "srv.tvc_us_per_deg": 10.0,
            "gim.servo_wn_rads": 60.0,
            "gim.lag_s": 0.010,
        }

    total_ms = plan_duration_ms(plan)
    kh_dict = {
        "axis": axis, "sv": sv, "ch": 5 + sv, "unit": unit,
        "phys0": phys0, "phys_per_u": phys_u, "us0": us0, "us_per_u": us_u,
        "us_lo": 900, "us_hi": 2100, "tvc_ratio": 2.0, "us_per_deg": 10.0,
        "pwm_hz": 339.0, "tick_us": scenario.tick_us,
        "mask": scenario.mask, "hold_ms": scenario.hold_ms,
        "nseg": len(plan), "total_ms": total_ms, "fw": 338,
        "t0_us": scenario.t0_us & 0xFFFFFFFF,
    }

    lines = [
        "# daidalos ACTID log 1",
        "# host_start 2026-06-01T12:00:00.000",
        "# gui_params " + json.dumps(gui_params, separators=(",", ":")),
        f"10.000000 OK ACTID {axis} {scenario.mask} {scenario.hold_ms} {scenario.amax_deg:.2f} {len(plan)} {total_ms}",
        f"10.000200 KH " + json.dumps(kh_dict, separators=(",", ":")),
    ]

    seg_starts_us: list[int] = []
    acc_us = 0
    for s in plan:
        seg_starts_us.append(acc_us)
        acc_us += int(s["dur_ms"]) * 1000
    total_us = acc_us
    if stop_after_s is not None:
        total_us = min(total_us, int(stop_after_s * 1e6))

    seq = 0
    seg_i = 0
    prev_led: str | None = None
    prev_seg_emitted = -1
    host_t0 = 10.001

    t_us = 0
    while t_us < total_us:
        while seg_i + 1 < len(plan) and t_us >= seg_starts_us[seg_i + 1]:
            seg_i += 1
        s = plan[seg_i]
        dt_s = (t_us - seg_starts_us[seg_i]) * 1e-6
        u_val = seg_u(s, dt_s)
        led = seg_led(s, dt_s)

        # PCA9685 pulse quantization matching firmware
        us_raw = min(max(us0 + u_val * us_u, 900.0), 2100.0)
        sc = 4096.0 * 339.0 * 1e-6
        us_q = round(us_raw * sc) / sc
        phys_val = phys0 + u_val * phys_u

        t_cmd_u32 = (scenario.t0_us + t_us) & 0xFFFFFFFF
        t_led_u32 = (scenario.t0_us + t_us + 100) & 0xFFFFFFFF  # +0.1 ms after cmd
        t_nom_u32 = (scenario.t0_us + seg_starts_us[seg_i]) & 0xFFFFFFFF
        host_t = host_t0 + t_us * 1e-6

        if seg_i != prev_seg_emitted:
            prev_seg_emitted = seg_i
            if rng.random() >= scenario.drop_k_fraction or seg_i == 0:
                lines.append(
                    f"{host_t:.6f} KS {seq} {t_nom_u32} {t_cmd_u32} {seg_i} {s['group']} "
                    f"{s['type']} {s['u0']:.4f} {s['u1']:.4f} {s['f_hz']:.3f} {s['dur_ms']}"
                )
            seq += 1

        if led != prev_led:
            prev_led = led
            # Never drop the very first edge so sync is anchored cleanly; randomly drop others
            if rng.random() >= scenario.drop_k_fraction or seq <= 2:
                lines.append(
                    f"{host_t + 0.0001:.6f} KE {seq} {t_led_u32} {t_cmd_u32} {led} "
                    f"{u_val:.4f} {us_q:.1f} {phys_val:.4f}"
                )
            seq += 1

        t_us += scenario.tick_us

    t_done_u32 = (scenario.t0_us + total_us) & 0xFFFFFFFF
    lines.append(f"{host_t0 + total_us * 1e-6:.6f} KD {seq} {t_done_u32} {stop_reason}")

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _draw_quadrant_disc(
    canvas_f32: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    theta_rad: float,
    weight: float = 1.0,
) -> None:
    """
    Render an anti-aliased circular black/white quadrant disc directly into canvas_f32
    (accumulating with `weight` for exact motion-blur sub-frame averaging).
    """
    h, w = canvas_f32.shape[:2]
    r_pad = radius + 2.5
    x0 = max(0, int(math.floor(cx - r_pad)))
    x1 = min(w, int(math.ceil(cx + r_pad)))
    y0 = max(0, int(math.floor(cy - r_pad)))
    y1 = min(h, int(math.ceil(cy + r_pad)))
    if x1 <= x0 or y1 <= y0:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = xx.astype(np.float32) - np.float32(cx)
    dy = yy.astype(np.float32) - np.float32(cy)
    rr = np.hypot(dx, dy)

    # Anti-aliased disc mask & thin white outer border
    disc_alpha = np.clip((radius - rr) + 0.5, 0.0, 1.0)
    border_alpha = np.clip(((radius + 2.0) - rr) + 0.5, 0.0, 1.0)

    # Rotate local coordinates by -theta so quadrant edges are at u=0 and v=0
    ct = np.float32(math.cos(theta_rad))
    st = np.float32(math.sin(theta_rad))
    u = dx * ct + dy * st
    v = -dx * st + dy * ct

    # Smooth anti-aliased edge transition across 1 pixel width along both X-junction lines
    su = np.clip(u, -0.7, 0.7) / 0.7
    sv = np.clip(v, -0.7, 0.7) / 0.7
    # Quadrant sign in [-1, +1] -> intensity in [25, 235]
    q_val = 130.0 + 105.0 * (su * sv)

    patch = canvas_f32[y0:y1, x0:x1]
    # Paint border (light gray) then quadrant interior, blended by weight
    bg = 128.0
    col = bg * (1.0 - border_alpha) + 210.0 * border_alpha
    col = col * (1.0 - disc_alpha) + q_val * disc_alpha
    # Blend only inside border_alpha > 0
    mask = border_alpha > 0.0
    for ch in range(3):
        p_ch = patch[:, :, ch]
        p_ch[mask] = p_ch[mask] + weight * (col[mask] - bg)


def generate_synthetic_dataset(
    out_dir: str | Path,
    scenario: SyntheticScenario,
) -> dict[str, Any]:
    """
    Generate both `.actid` log and synthetic `.mp4` video + ground-truth SetupConfig.
    Returns dict with paths (`video`, `actid`, `setup_json`), `setup`, and `ground_truth`.
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    stem = f"synth_{scenario.axis.lower()}"
    actid_path = generate_synthetic_actid_log(out_p / f"{stem}.actid", scenario)
    run: ActidRun = parse_actid_file(actid_path)

    # Simulate true actuator on fine 0.5 ms grid over full video span
    t_sim_start = -scenario.camera_lead_s - 0.1
    t_sim_end = run.t_end_s + scenario.camera_trail_s + 0.1
    dt_sim = 0.0005
    t_grid = np.arange(t_sim_start, t_sim_end, dt_sim, dtype=np.float64)
    cmd_grid = run.command_at(t_grid)["phys"] - run.phys0
    y_phys_grid = simulate_nonlinear_actuator(t_grid, cmd_grid, scenario.true_params, phys0=run.phys0)

    # Convert physical position to mechanical rotation angle of the moving target (radians)
    if scenario.axis == "C":
        theta_grid_rad = np.radians((y_phys_grid - run.phys0) * scenario.clamp_deg_per_k)
    else:
        theta_grid_rad = np.radians(y_phys_grid)

    # Precompute LED color timeline on Master clock
    edge_t = np.array([e.t_led_s for e in run.edges], dtype=np.float64)
    edge_names = [e.led for e in run.edges]

    def _led_at(t_m: float) -> str:
        if t_m < 0.0 or t_m > run.t_end_s or edge_t.size == 0:
            return "off"
        idx = int(np.searchsorted(edge_t, t_m, side="right") - 1)
        return edge_names[idx] if idx >= 0 else "off"

    # Frame timeline in Master time (top of frame, y=0)
    total_vid_s = scenario.camera_lead_s + run.t_end_s + scenario.camera_trail_s
    n_frames = int(math.ceil(total_vid_s * scenario.fps_true))
    t_top_master = -scenario.camera_lead_s + np.arange(n_frames, dtype=np.float64) / scenario.fps_true

    video_path = out_p / f"{stem}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, float(scenario.fps_container), (scenario.width, scenario.height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open cv2.VideoWriter for {video_path}")

    rng = np.random.default_rng(scenario.seed + 99)
    lx, ly = scenario.led_xy
    lr = scenario.led_radius
    px_piv, py_piv = scenario.pivot_xy
    r_arm = scenario.arm_radius_px
    r_tgt = float(scenario.target_radius_px)
    rx0, ry0 = scenario.ref_xy
    phi_base = -0.5 * math.pi  # neutral arm points straight up from pivot

    sub_offsets = (
        np.linspace(-0.5 * scenario.shutter_s, 0.5 * scenario.shutter_s, scenario.blur_substeps)
        if scenario.blur_substeps > 1
        else np.array([0.0])
    )
    sub_w = 1.0 / sub_offsets.size

    # Initial frame-0 target position for SetupConfig
    init_mov_xy: tuple[float, float] | None = None
    init_ref_xy: tuple[float, float] | None = None

    # Pre-generate a compact noise bank so synthetic rendering is fast in CI
    noise_bank = (
        rng.normal(0.0, scenario.noise_sigma_u8, size=(16, scenario.height, scenario.width, 3)).astype(np.float32)
        if scenario.noise_sigma_u8 > 0.0
        else None
    )

    try:
        for k in range(n_frames):
            t0_f = float(t_top_master[k])
            frame = np.full((scenario.height, scenario.width, 3), 128.0, dtype=np.float32)

            # Tripod shake (smooth low-frequency drift + small vibration)
            sx = scenario.shake_amp_px * math.sin(2.0 * math.pi * 0.35 * t0_f) + 0.4 * math.cos(2.0 * math.pi * 1.7 * t0_f)
            sy = scenario.shake_amp_px * 0.7 * math.cos(2.0 * math.pi * 0.27 * t0_f)

            # Rolling shutter timestamps for LED, ref target, and moving target
            t_led = t0_f + (ly / scenario.height) * scenario.t_readout_s
            led_name = _led_at(t_led)
            led_bgr = _LED_BGR_MAP.get(led_name, (18, 18, 18))

            # Draw LED with realistic glowing core + colored halo
            cv2.circle(frame, (int(round(lx)), int(round(ly))), lr + 2, (40.0, 40.0, 40.0), -1)
            cv2.circle(frame, (int(round(lx)), int(round(ly))), lr, tuple(float(c) for c in led_bgr), -1)
            if led_name != "off":
                core = tuple(min(255.0, float(c) * 1.05 + 10.0) for c in led_bgr)
                cv2.circle(frame, (int(round(lx)), int(round(ly))), max(2, lr // 2), core, -1)

            # Stationary reference target (with tripod shake)
            cur_rx = rx0 + sx
            cur_ry = ry0 + sy
            _draw_quadrant_disc(frame, cur_rx, cur_ry, r_tgt, 0.25, weight=1.0)

            # Moving target (motion-blurred across shutter window at its rolling-shutter row!)
            y_approx = py_piv + r_arm * math.sin(phi_base) + sy
            t_mov_center = t0_f + (y_approx / scenario.height) * scenario.t_readout_s
            th_c = float(np.interp(t_mov_center, t_grid, theta_grid_rad))
            y_exact = py_piv + r_arm * math.sin(phi_base + th_c) + sy
            t_mov_center = t0_f + (y_exact / scenario.height) * scenario.t_readout_s

            for dt_sub in sub_offsets:
                th_s = float(np.interp(t_mov_center + dt_sub, t_grid, theta_grid_rad))
                mx = px_piv + r_arm * math.cos(phi_base + th_s) + sx
                my = py_piv + r_arm * math.sin(phi_base + th_s) + sy
                _draw_quadrant_disc(frame, mx, my, r_tgt, 0.15 + th_s, weight=sub_w)

            if k == 0:
                th0 = float(np.interp(t_mov_center, t_grid, theta_grid_rad))
                init_mov_xy = (px_piv + r_arm * math.cos(phi_base + th0) + sx,
                               py_piv + r_arm * math.sin(phi_base + th0) + sy)
                init_ref_xy = (cur_rx, cur_ry)

            if noise_bank is not None:
                frame += np.roll(noise_bank[k & 15], (k * 7) % scenario.width, axis=1)

            frame_u8 = np.clip(np.round(frame), 0, 255).astype(np.uint8)
            writer.write(frame_u8)
    finally:
        writer.release()

    assert init_mov_xy is not None and init_ref_xy is not None
    setup = SetupConfig(
        led_roi=LedRoi(x=lx, y=ly, radius=lr),
        moving_targets=[TargetSpec(name="mov_1", x=init_mov_xy[0], y=init_mov_xy[1],
                                   radius=scenario.target_radius_px, role="moving")],
        ref_targets=[TargetSpec(name="ref_1", x=init_ref_xy[0], y=init_ref_xy[1],
                                radius=scenario.target_radius_px, role="reference")],
        mount="clamp" if scenario.axis == "C" else "nozzle",
        t_readout_ms=scenario.t_readout_s * 1e3,
    )
    setup_path = out_p / f"{stem}_actid_setup.json"
    setup.save(setup_path)

    return {
        "video": video_path,
        "actid": actid_path,
        "setup_json": setup_path,
        "setup": setup,
        "ground_truth": {
            "fps_true": scenario.fps_true,
            "fps_container": scenario.fps_container,
            "camera_lead_s": scenario.camera_lead_s,
            "t_readout_s": scenario.t_readout_s,
            "params": scenario.true_params,
        },
    }
