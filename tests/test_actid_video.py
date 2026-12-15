"""
Automated pytest suite for tools/actid_video (runs cleanly in CI without real video).

Covers:
1. Exact parity of plan_loader with Daidalos Ariadna_V2/Diagnostics/diag_actid.py
2. .actid parser edge cases: uint32 micros() wraparound, dropped USB K-lines (seq gaps),
   ERR ACTID rejection, interrupted runs (KD user/gui/rbf)
3. Automatic LED ROI detection, 8-class LED classification, DP sequence alignment,
   interval LP clock sync with HFR FPS mismatch + 0.1% clock drift + rolling shutter
4. End-to-end synthetic TVC video verification against strict recovery tolerances:
     tau  +- 1.0 ms
     Vmax +- 5 %
     wn   +- 10 %
     static gain +- 1 %
5. End-to-end synthetic thrust clamp ('C') verification (k + deg + DG_CLAMP_RATE comparison)
6. CLI execution & output artifacts (JSON, CSV, Czech HTML report)
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from actid_video.actid_parser import MicrosUnwrapper, parse_actid_file, parse_actid_text  # noqa: E402
from actid_video.actid_video import run_actid_video_pipeline  # noqa: E402
from actid_video.led_sync import auto_detect_led_roi  # noqa: E402
from actid_video.model_fit import ActuatorParams  # noqa: E402
from actid_video.plan_loader import (  # noqa: E402
    MASK_ALL,
    _fb_build_plan,
    _fb_parse_k,
    _fb_seg_led,
    _fb_seg_u,
    build_plan,
    load_diag_actid,
    plan_duration_ms,
)
from actid_video.synthetic import (  # noqa: E402
    SyntheticScenario,
    generate_synthetic_actid_log,
    generate_synthetic_dataset,
    simulate_master_run,
)


def test_plan_loader_matches_diag_actid_if_present():
    """Verify bundled plan mirror stays 100% identical to diag_actid.py (and valid for all masks)."""
    for bad in ((0, 1000), (MASK_ALL, 100), (MASK_ALL, 6000)):
        assert _fb_build_plan(*bad) == []
    full = build_plan(MASK_ALL, 1000)
    assert len(full) > 100
    assert plan_duration_ms(full) > 120_000

    ext_mod, _ = load_diag_actid()
    if ext_mod is not None:
        for mask in (1, 2, 4, 8, 16, MASK_ALL):
            for hold in (200, 1000, 2500):
                p_ext = ext_mod.build_plan(mask, hold)
                p_fb = _fb_build_plan(mask, hold)
                assert p_ext == p_fb
                for s in p_ext[:10]:
                    assert abs(ext_mod.seg_u(s, 0.13) - _fb_seg_u(s, 0.13)) < 1e-9
                    assert ext_mod.seg_led(s, 0.13) == _fb_seg_led(s, 0.13)
        sample_ke = "KE 42 1000100 1000000 green 0.5000 1550.0 2.5000"
        assert ext_mod.parse_k(sample_ke) == _fb_parse_k(sample_ke)


# =============================================================================
#  1. Parser tests: micros() wraparound, lost lines, ERR ACTID, interrupted KD
# =============================================================================
def test_micros_unwrapper_wraparound_and_backward_jitter():
    # Start 20 seconds before uint32 overflow (2^32 - 20_000_000)
    t0 = (1 << 32) - 20_000_000
    u = MicrosUnwrapper(t0)

    # 10 s after start (still before wrap)
    assert abs(u.unwrap_s((t0 + 10_000_000) & 0xFFFFFFFF) - 10.0) < 1e-6
    # Small backward jitter (t_nom slightly earlier than last t_cmd)
    assert abs(u.unwrap_s((t0 + 9_997_000) & 0xFFFFFFFF, advance=False) - 9.997) < 1e-6
    # Crosses wraparound: 35 s after start -> raw uint32 is +15_000_000
    assert abs(u.unwrap_s((t0 + 35_000_000) & 0xFFFFFFFF) - 35.0) < 1e-6
    # 180 s after start (well past wraparound)
    assert abs(u.unwrap_s((t0 + 180_000_000) & 0xFFFFFFFF) - 180.0) < 1e-6


def test_parser_wraparound_and_dropped_usb_lines(tmp_path: Path):
    # Start 3 seconds before uint32 wraparound, drop 20% of KS/KE lines!
    scen = SyntheticScenario(
        axis="X",
        mask=1 | 2,  # steps + ramps
        hold_ms=400,
        t0_us=(1 << 32) - 3_000_000,
        drop_k_fraction=0.20,
        seed=101,
    )
    log_path = generate_synthetic_actid_log(tmp_path / "wrap_drop.actid", scen)
    run = parse_actid_file(log_path)

    assert not run.rejected
    assert run.completed
    assert run.end_reason == "done"
    assert run.lost_lines > 0
    assert len(run.seq_gaps) > 0

    # Unwrapped end time must match nominal plan duration (~25+ s, well across wraparound)
    nom_s = plan_duration_ms(run.plan) * 1e-3
    assert abs(run.t_end_s - nom_s) < 0.05

    # All edge times must be strictly increasing despite uint32 wraparound and dropped KEs
    edge_t = np.array([e.t_led_s for e in run.edges])
    assert np.all(np.diff(edge_t) > 0.0)
    # Missing edges were inferred from build_plan
    assert any(e.inferred for e in run.edges)

    # Reconstructed continuous command must cover the full plan smoothly
    t_probe = np.linspace(0.0, run.t_end_s - 0.01, 500)
    cmd = run.command_at(t_probe)
    assert np.max(np.abs(cmd["u"])) > 0.95


def test_parser_err_actid_rejected():
    txt = """# daidalos ACTID log 1
# host_start 2026-06-01T12:00:00.000
# gui_params {}
12.345000 ERR ACTID insert the RBF tag first (pyros safe, no arming)
"""
    run = parse_actid_text(txt)
    assert run.rejected
    assert not run.completed
    assert run.end_reason == "error"
    assert len(run.errors) == 1
    assert "RBF" in run.errors[0]


@pytest.mark.parametrize("reason", ["user", "gui", "rbf", "state"])
def test_parser_interrupted_kd(tmp_path: Path, reason: str):
    scen = SyntheticScenario(axis="Y", mask=1 | 2, hold_ms=500, drop_k_fraction=0.05, seed=7)
    log_path = generate_synthetic_actid_log(
        tmp_path / f"abort_{reason}.actid", scen, stop_after_s=6.5, stop_reason=reason
    )
    run = parse_actid_file(log_path)
    assert not run.rejected
    assert not run.completed
    assert run.end_reason == reason
    assert abs(run.t_end_s - 6.5) < 0.05
    # Segments and edges must stop at t_end_s
    assert all(e.t_led_s <= run.t_end_s + 0.01 for e in run.edges)
    # Command after t_end_s returns to neutral 0
    cmd_after = run.command_at(np.array([run.t_end_s + 0.5]))
    assert abs(float(cmd_after["u"][0])) < 1e-6


@pytest.mark.parametrize("axis,drop,jump", [("X", 0.0, 0.45), ("X", 0.25, 0.45), ("C", 0.15, 0.30), ("Y", 0.30, None)])
def test_command_reconstruction_matches_firmware_ticks(tmp_path: Path, axis: str, drop: float, jump):
    """
    The Master's 5 ms tick grid is not aligned with t0_us and a loop overrun re-phases it
    (Master_MCU.ino loop()). The reconstructed command must still match the pulse the
    firmware really wrote, tick by tick, with up to 30 % of the K-lines lost; outside the
    program the axis is parked (servos_park(): TVC at trim, clamp OPEN).
    """
    scen = SyntheticScenario(axis=axis, mask=MASK_ALL, hold_ms=300, drop_k_fraction=drop,
                             phase_jump_at_frac=jump, write_latency_us=0, tick_phase_us=3100,
                             t0_us=(1 << 32) - 3_000_000, seed=5)
    run = parse_actid_file(generate_synthetic_actid_log(tmp_path / "ticks.actid", scen))
    truth = simulate_master_run(scen)
    t_end = truth["t_end_us"] * 1e-6
    assert abs(run.t_end_s - t_end) < 1e-3

    t = np.random.default_rng(1).uniform(-1.0, t_end + 1.0, 100_000)
    ct = truth["cmd_t_us"] * 1e-6
    k = np.searchsorted(ct, t, side="right") - 1
    ref = np.where(k >= 0, truth["cmd_phys"][np.clip(k, 0, None)], truth["park_phys"])
    ref = np.where(t >= t_end, truth["park_phys"], ref)
    est = run.command_at(t)["phys"]
    bad = np.abs(est - ref) > 1e-3 * abs(run.phys_per_u)
    # only the ticks between a re-phase and the next logged tick may differ
    assert bad.mean() < 0.005, f"{bad.mean() * 100:.2f} % of samples differ from the firmware command"

    park = run.command_at(np.array([-0.5, t_end + 0.5]))["u"]
    assert np.allclose(park, 1.0 if axis == "C" else 0.0)
    # every LED edge of the firmware is in the reconstructed list (observed or inferred)
    assert len(run.edges) == len(truth["led_c"])
    assert [e.led for e in run.edges] == list(truth["led_c"])


# =============================================================================
#  2. End-to-end synthetic TVC video verification (tau, wn, Vmax, gain tolerances)
# =============================================================================
def test_end_to_end_synthetic_tvc_recovery(tmp_path: Path):
    """
    Full synthetic video (100.1 fps = +0.1% drift, container 25 fps HFR mismatch,
    rolling shutter 5 ms, motion blur, Gaussian noise, tripod shake, dropped K-lines)
    must recover:
      - clock error < 1 ms and true FPS within 0.02 fps
      - tau within +-1.0 ms
      - Vmax within +-5%
      - wn within +-10%
      - static gain within +-1%
    """
    true_p = ActuatorParams(
        tau_s=0.016,        # 16.0 ms dead time
        wn_rads=58.0,       # 58 rad/s natural frequency
        zeta=0.68,          # damping
        vmax=85.0,          # 85 deg_nozzle/s (= 170 deg_servo/s) — clearly hit by fast ramps & large steps
        amax=3200.0,        # 3200 deg_nozzle/s^2
        backlash=0.12,      # 0.12 deg nozzle backlash
        deadband=0.0,
        gain=0.94,          # 6% static scale error to verify srv.tvc_us_per_deg correction!
        offset=0.0,
    )
    # Use steps + ramps + PRBS (mask = 1 | 2 | 16) with hold_ms=350 -> ~48 s synthetic video
    # (excites static gain, backlash, dead time, wn/zeta, and Vmax cleanly while running fast in CI)
    scen = SyntheticScenario(
        axis="X",
        mask=1 | 2 | 16,
        hold_ms=350,
        amax_deg=5.0,
        t0_us=(1 << 32) - 5_000_000,   # forces uint32 wraparound mid-run!
        drop_k_fraction=0.10,           # 10% lost USB lines!
        true_params=true_p,
        width=480,
        height=360,
        fps_true=100.1,                 # +0.1% crystal drift (+1000 ppm)
        fps_container=25.0,             # Sony HFR 4x playback metadata mismatch!
        camera_lead_s=0.40,
        camera_trail_s=0.40,
        t_readout_s=0.005,              # 5 ms rolling shutter
        shutter_s=0.001,                # 1/1000 s blur
        blur_substeps=3,
        noise_sigma_u8=3.5,
        shake_amp_px=2.5,
        seed=2026,
    )
    ds = generate_synthetic_dataset(tmp_path / "tvc_case", scen)

    # Verify automatic LED ROI detector finds the LED within 10 px
    auto_led = auto_detect_led_roi(ds["video"], max_scan_frames=400, downsample=2, roi_radius=12)
    led_err_px = float(np.hypot(auto_led.x - scen.led_xy[0], auto_led.y - scen.led_xy[1]))
    assert led_err_px < 10.0, f"Auto LED ROI off by {led_err_px:.1f} px"

    out_dir = tmp_path / "tvc_out"
    res = run_actid_video_pipeline(
        video_path=ds["video"],
        actid_path=ds["actid"],
        setup=ds["setup"],
        out_dir=out_dir,
        n_bootstrap=6,
    )

    clock = res["clock"]
    angles = res["angles"]
    model = res["model"]
    bp = model.best_params
    outputs = res["outputs"]

    # 1) Clock & LED verification
    assert abs(clock.fps_true - scen.fps_true) < 0.02, f"fps_true={clock.fps_true}"
    assert clock.a_uncertainty_ms < 1.0, f"a_uncertainty_ms={clock.a_uncertainty_ms}"
    assert clock.p95_interval_violation_ms < 1.0, f"p95_viol={clock.p95_interval_violation_ms}"
    assert clock.classification_accuracy > 0.98, f"LED acc={clock.classification_accuracy}"

    # 2) Trajectory vs orientation cross-check
    assert angles.comparison_rms_deg is not None and angles.comparison_rms_deg < 0.25

    # 3) Parameter recovery tolerances (STRICTLY from user spec!)
    tau_err_ms = abs(bp.tau_s - true_p.tau_s) * 1e3
    vmax_rel_err = abs(bp.vmax - true_p.vmax) / true_p.vmax
    wn_rel_err = abs(bp.wn_rads - true_p.wn_rads) / true_p.wn_rads
    gain_rel_err = abs(bp.gain - true_p.gain) / true_p.gain

    assert model.selected_name == "full_nonlinear"
    assert tau_err_ms <= 1.0, f"tau error {tau_err_ms:.3f} ms > 1.0 ms (fit={bp.tau_s*1e3:.2f}, true={true_p.tau_s*1e3:.2f})"
    assert vmax_rel_err <= 0.05, f"Vmax rel err {vmax_rel_err*100:.2f}% > 5% (fit={bp.vmax:.2f}, true={true_p.vmax:.2f})"
    assert wn_rel_err <= 0.10, f"wn rel err {wn_rel_err*100:.2f}% > 10% (fit={bp.wn_rads:.2f}, true={true_p.wn_rads:.2f})"
    assert gain_rel_err <= 0.01, f"gain rel err {gain_rel_err*100:.2f}% > 1% (fit={bp.gain:.4f}, true={true_p.gain:.4f})"

    # 4) Verify all output files & Ariadna / LandSim_Light recommendations
    assert outputs["json"].is_file()
    assert outputs["csv"].is_file()
    assert outputs["html"].is_file()

    jdata = json.loads(outputs["json"].read_text(encoding="utf-8"))
    assert "gim.servo_wn_rads" in jdata["ariadna_recommendations"]
    assert "gim.lag_s" in jdata["ariadna_recommendations"]
    assert "srv.tvc_us_per_deg" in jdata["ariadna_recommendations"]
    assert "srv.tvc_x_trim_us" in jdata["ariadna_recommendations"]
    # Recommended us_per_deg should compensate the 0.94 static gain -> ~10.0 / 0.94 = 10.64
    rec_upd = jdata["ariadna_recommendations"]["srv.tvc_us_per_deg"]["recommended"]
    assert abs(rec_upd - (10.0 / 0.94)) < 0.25

    # Trim cannot be seen on video (the zero is the u = 0 position): never "recommend" a change
    trim = jdata["ariadna_recommendations"]["srv.tvc_x_trim_us"]
    assert trim["measurable_from_video"] is False and trim["recommended"] == trim["current"]

    # gim.servo_wn_rads / gim.lag_s are for the firmware's own servo model (zeta fixed 0.7)
    rec_wn = jdata["ariadna_recommendations"]["gim.servo_wn_rads"]["recommended"]
    rec_lag = jdata["ariadna_recommendations"]["gim.lag_s"]["recommended"]
    assert abs(rec_wn - true_p.wn_rads) / true_p.wn_rads <= 0.10, f"gim.servo_wn_rads {rec_wn}"
    assert abs(rec_lag - true_p.tau_s) <= 0.003, f"gim.lag_s {rec_lag}"

    # LandSim_Light: its own servo model fitted (servo-shaft units), firmware constants kept
    ls_cfg = jdata["landsim_recommendations"]["config_fields"]
    assert abs(ls_cfg["servo_speed"] - (true_p.vmax * 2.0)) / (true_p.vmax * 2.0) <= 0.05
    assert abs(ls_cfg["servo_accel"] - (true_p.amax * 2.0)) / (true_p.amax * 2.0) <= 0.15
    assert ls_cfg["servo_quant"] == pytest.approx(0.15)
    assert ls_cfg["servo_max"] == pytest.approx(10.0)

    # Ramp tracking lag is measured against the gain-corrected command: tau + 2 zeta / wn
    # + half a 5 ms tick + a little backlash, NOT the (1 - K) * t error of a 6 % gain error
    lag = jdata["groups"]["ramps_summary"]["median_tracking_lag_ms"]
    lag_expected = (true_p.tau_s + 2.0 * true_p.zeta / true_p.wn_rads + 0.0025) * 1e3
    assert lag is not None and abs(lag - lag_expected) < 8.0, f"ramp lag {lag:.1f} ms, expected ~{lag_expected:.1f}"
    html_text = outputs["html"].read_text(encoding="utf-8")
    assert "Ověření synchronizace hodin a klasifikace LED" in html_text
    assert "data:image/png;base64," in html_text


# =============================================================================
#  3. End-to-end synthetic Clamp ('C') + Sine Bode test + CLI smoke test
# =============================================================================
def test_end_to_end_synthetic_clamp_and_cli(tmp_path: Path):
    """Verify clamp ('C') k <-> angle mapping, DG_CLAMP_RATE comparison, Bode sines, and CLI."""
    true_p = ActuatorParams(
        tau_s=0.014,
        wn_rads=52.0,
        zeta=0.72,
        vmax=9.5,         # k/s (compare against DG_CLAMP_RATE = 12.84 k/s)
        amax=260.0,       # k/s^2
        backlash=0.01,
        deadband=0.0,
        gain=1.0,
        offset=0.0,
    )
    scen = SyntheticScenario(
        axis="C",
        mask=1 | 2 | 4,   # steps + ramps + small sine (tests Bode!)
        hold_ms=300,
        drop_k_fraction=0.05,
        true_params=true_p,
        width=400,
        height=300,
        fps_true=100.0,
        fps_container=100.0,
        camera_lead_s=0.30,
        camera_trail_s=0.30,
        t_readout_s=0.004,
        shutter_s=0.001,
        blur_substeps=2,
        noise_sigma_u8=2.5,
        shake_amp_px=1.5,
        led_xy=(60.0, 50.0),
        pivot_xy=(220.0, 340.0),
        arm_radius_px=130.0,
        target_radius_px=20,
        ref_xy=(80.0, 200.0),
        seed=777,
    )
    ds = generate_synthetic_dataset(tmp_path / "clamp_case", scen)
    out_dir = tmp_path / "clamp_out"

    # Run via actual CLI command!
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "actid_video" / "actid_video.py"),
            str(ds["video"]),
            str(ds["actid"]),
            "--setup-json", str(ds["setup_json"]),
            "--out", str(out_dir),
            "--bootstrap", "4",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SYNCHRONIZACE HODIN A LED" in proc.stdout
    assert "Matice záměn LED" in proc.stdout

    res_json = out_dir / "actid_c_result.json"
    assert res_json.is_file()
    jdata = json.loads(res_json.read_text(encoding="utf-8"))

    assert jdata["metadata"]["axis"] == "C"
    assert jdata["metadata"]["unit"] == "k"
    assert jdata["ariadna_recommendations"]["DG_CLAMP_RATE"]["firmware_default"] == pytest.approx(12.84)
    rec_rate = jdata["ariadna_recommendations"]["DG_CLAMP_RATE"]["recommended"]
    assert rec_rate is not None and abs(rec_rate - true_p.vmax) / true_p.vmax <= 0.08
    thr = jdata["landsim_recommendations"]["config_fields"]["throttle_speed"]
    assert thr is not None and abs(thr - true_p.vmax) / true_p.vmax <= 0.08
    # k cannot be measured from video: the clamp pulses are reported, not changed
    assert jdata["ariadna_recommendations"]["srv.clamp_open_us"]["recommended"] == pytest.approx(1900.0)
    # Bode small sines should be populated
    assert jdata["groups"]["sines_summary"]["small"]["n_freqs"] >= 7
