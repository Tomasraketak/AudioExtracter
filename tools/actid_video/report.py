"""
Output generators for ACTID Video Analyser:
- actid_<axis>_result.json   (all parameters, uncertainties, units, Ariadna + LandSim_Light blocks)
- actid_<axis>_timeseries.csv
- actid_<axis>_report.html   (self-contained Czech HTML report with embedded matplotlib figures)
"""
from __future__ import annotations

import base64
import csv
from dataclasses import asdict
import datetime as _dt
import html as _html
import io
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import __version__
from .actid_parser import ActidRun
from .led_sync import ClockSyncResult
from .model_fit import ModelIdentificationResult
from .plan_loader import GROUP_NAMES, LED_NAMES
from .signal_analysis import ConditionedSignal, GroupAnalysisResult
from .target_tracker import AngleExtractionResult, SetupConfig


def _clean_json(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats into JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _fig_to_b64(fig: plt.Figure, dpi: int = 125) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fmt(val: Any, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(f):
        return "—"
    return f"{f:.{decimals}f}{suffix}"


def _fmt_pm(val: float | None, std: float | None, decimals: int = 2, scale: float = 1.0, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "—"
    v = val * scale
    if std is not None and math.isfinite(std):
        return f"{v:.{decimals}f} ± {std * scale:.{decimals}f}{suffix}"
    return f"{v:.{decimals}f}{suffix}"


def build_result_dict(
    video_path: str,
    actid_path: str,
    run: ActidRun,
    setup: SetupConfig,
    clock: ClockSyncResult,
    angles: AngleExtractionResult,
    sig: ConditionedSignal,
    groups: GroupAnalysisResult,
    model: ModelIdentificationResult,
) -> dict[str, Any]:
    """Assemble the complete structured JSON result payload."""
    bp = model.best_params
    ratio = run.tvc_ratio if run.axis in ("X", "Y") else 1.0
    unit_label = "deg_nozzle" if run.axis in ("X", "Y") else "k"

    params_multi_unit: dict[str, Any] = {
        "primary_unit": unit_label,
        "tau_s": bp.tau_s,
        "tau_ms": bp.tau_s * 1e3,
        "wn_rads": bp.wn_rads,
        "zeta": bp.zeta,
        "t1_s": bp.t1_s,
        "gain": bp.gain,
        "offset": bp.offset,
        "vmax_primary": bp.vmax,
        "amax_primary": bp.amax,
        "backlash_primary": bp.backlash,
        "deadband_primary": bp.deadband,
    }
    if run.axis in ("X", "Y"):
        params_multi_unit.update({
            "vmax_deg_nozzle_s": bp.vmax,
            "vmax_deg_servo_s": bp.vmax * ratio if math.isfinite(bp.vmax) else None,
            "amax_deg_nozzle_s2": bp.amax,
            "amax_deg_servo_s2": bp.amax * ratio if math.isfinite(bp.amax) else None,
            "backlash_deg_nozzle": bp.backlash,
            "backlash_deg_servo": bp.backlash * ratio,
            "deadband_deg_nozzle": bp.deadband,
            "deadband_deg_servo": bp.deadband * ratio,
            "offset_deg_nozzle": bp.offset,
            "offset_deg_servo": bp.offset * ratio,
        })
    elif sig.clamp_angle_to_k:
        dpk = abs(float(sig.clamp_angle_to_k.get("slope_deg_per_k") or 0.0))
        params_multi_unit.update({
            "vmax_k_s": bp.vmax,
            "vmax_deg_clamp_s": bp.vmax * dpk if (dpk > 0 and math.isfinite(bp.vmax)) else None,
            "amax_k_s2": bp.amax,
            "amax_deg_clamp_s2": bp.amax * dpk if (dpk > 0 and math.isfinite(bp.amax)) else None,
            "backlash_k": bp.backlash,
            "backlash_deg_clamp": bp.backlash * dpk if dpk > 0 else None,
            "deadband_k": bp.deadband,
            "deadband_deg_clamp": bp.deadband * dpk if dpk > 0 else None,
        })

    models_summary = {
        name: {
            "n_params": m.n_params,
            "train_rmse": m.train_rmse,
            "val_rmse": m.val_rmse,
            "full_rmse": m.full_rmse,
            "full_r2": m.full_r2,
            "bic": m.bic,
            "params": m.params.to_dict(),
        }
        for name, m in model.models.items()
    }

    payload = {
        "metadata": {
            "tool": "actid_video",
            "version": __version__,
            "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "video_path": str(video_path),
            "actid_path": str(actid_path),
            "diag_actid_source": run.diag_actid_source,
            "axis": run.axis,
            "unit": unit_label,
            "mount": setup.mount,
            "fw_version": run.kh.get("fw"),
            "end_reason": run.end_reason,
            "completed": run.completed,
            "lost_usb_lines": run.lost_lines,
            "n_frames": clock.n_frames,
            "n_valid_frames": int(np.count_nonzero(sig.valid)),
            "valid_fraction": float(np.mean(sig.valid)),
            "fps_container": clock.fps_container,
            "fps_true": clock.fps_true,
            "clock_drift_ppm": clock.clock_drift_ppm,
            "t_readout_ms": clock.t_readout_s * 1e3,
            "noise_sigma": sig.noise_sigma,
            "warnings": angles.warnings,
        },
        "clock_sync": {
            "a_led_s": clock.a_led_s,
            "a_frame0_s": clock.a_frame0_s,
            "b_scale": clock.b_scale,
            "fps_true": clock.fps_true,
            "clock_drift_ppm": clock.clock_drift_ppm,
            "a_uncertainty_ms": clock.a_uncertainty_ms,
            "b_uncertainty_ppm": clock.b_uncertainty_ppm,
            "n_matched_edges": len(clock.matched_edges),
            "n_inlier_edges": clock.n_inliers,
            "n_zero_violation_edges": clock.n_consistent_zero_violation,
            "rms_center_residual_ms": clock.rms_center_residual_ms,
            "p95_interval_violation_ms": clock.p95_interval_violation_ms,
            "max_interval_violation_ms": clock.max_interval_violation_ms,
            "led_classification_accuracy": clock.classification_accuracy,
            "led_classes": LED_NAMES,
            "led_confusion_matrix": clock.confusion_matrix.tolist(),
            "learned_thresholds": clock.learned_thresholds,
        },
        "target_geometry": {
            "primary_source": angles.primary_source,
            "geometry_model": angles.geometry_model,
            "pivot_xy_px": angles.pivot_xy_px,
            "radius_px": angles.radius_px,
            "ellipse_axes_px": angles.ellipse_axes_px,
            "trajectory_rms_px": angles.trajectory_rms_px,
            "trajectory_vs_orientation_rms_deg": angles.comparison_rms_deg,
            "trajectory_vs_orientation_gain_ratio": angles.comparison_gain_ratio,
        },
        "model": {
            "selected_name": model.selected_name,
            "selection_reason": model.selection_reason,
            "n_bootstrap": model.n_bootstrap,
            "parameters": params_multi_unit,
            "uncertainties": model.uncertainties,
            "comparison": models_summary,
        },
        "groups": {
            "steps_summary": groups.step_summary,
            "steps_by_amplitude": groups.steps_by_amp,
            "steps_detail": [asdict(s) for s in groups.steps],
            "ramps_summary": groups.ramp_summary,
            "ramps_detail": [asdict(r) for r in groups.ramps],
            "sines_summary": groups.sine_summary,
            "sines_small": [asdict(p) for p in groups.sines_small],
            "sines_large": [asdict(p) for p in groups.sines_large],
            "prbs_summary": groups.prbs_summary,
            "clamp_static_curve": sig.clamp_angle_to_k,
        },
        "equivalent_models": model.equivalent_models,
        "ariadna_recommendations": model.ariadna_recommendations,
        "landsim_recommendations": model.landsim_recommendations,
    }
    return _clean_json(payload)


def write_timeseries_csv(
    out_csv: Path,
    run: ActidRun,
    clock: ClockSyncResult,
    sig: ConditionedSignal,
    model: ModelIdentificationResult,
) -> None:
    """Export synchronized per-frame time series to CSV."""
    cmd = run.command_at(sig.t_s)
    n = sig.t_s.size
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "t_master_s", "frame", "u_cmd", "phys_cmd", "us_cmd",
            "group", "seg_idx", "led_log", "led_video",
            "angle_meas_deg", "phys_meas", "vel_meas", "acc_meas",
            "model_pred", "residual", "valid",
        ])
        for i in range(n):
            ll = LED_NAMES[int(clock.led_expected[i])] if 0 <= int(clock.led_expected[i]) < len(LED_NAMES) else ""
            lv = LED_NAMES[int(clock.led_pred[i])] if 0 <= int(clock.led_pred[i]) < len(LED_NAMES) else ""
            ym = sig.y_raw[i]
            yp = model.y_pred_frames[i]
            res = (ym - yp) if (math.isfinite(ym) and math.isfinite(yp)) else float("nan")
            w.writerow([
                f"{sig.t_s[i]:.6f}",
                i,
                f"{cmd['u'][i]:.5f}",
                f"{cmd['phys'][i]:.5f}",
                f"{cmd['us'][i]:.2f}",
                int(cmd["group"][i]),
                int(cmd["seg_idx"][i]),
                ll,
                lv,
                f"{sig.y_deg[i]:.5f}" if math.isfinite(sig.y_deg[i]) else "",
                f"{ym:.5f}" if math.isfinite(ym) else "",
                f"{sig.vel[i]:.4f}" if math.isfinite(sig.vel[i]) else "",
                f"{sig.acc[i]:.2f}" if math.isfinite(sig.acc[i]) else "",
                f"{yp:.5f}" if math.isfinite(yp) else "",
                f"{res:.5f}" if math.isfinite(res) else "",
                1 if sig.valid[i] else 0,
            ])


def _make_plots(
    run: ActidRun,
    clock: ClockSyncResult,
    angles: AngleExtractionResult,
    sig: ConditionedSignal,
    groups: GroupAnalysisResult,
    model: ModelIdentificationResult,
) -> dict[str, str]:
    """Render all diagnostic matplotlib charts as base64-encoded PNG strings."""
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "font.size": 9.5,
    })
    plots: dict[str, str] = {}
    unit_sym = "° trysky" if sig.unit == "deg_nozzle" else "k"
    cmd = run.command_at(sig.t_s)

    # 1) Clock residuals & LED Confusion Matrix (side-by-side)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    t_e = [e.t_led_master_s for e in clock.matched_edges if e.inlier]
    c_e = [e.center_residual_ms for e in clock.matched_edges if e.inlier]
    v_e = [e.interval_violation_ms for e in clock.matched_edges if e.inlier]
    t_out = [e.t_led_master_s for e in clock.matched_edges if not e.inlier]
    c_out = [e.center_residual_ms for e in clock.matched_edges if not e.inlier]
    half_fr = 0.5 * 1e3 / max(1.0, clock.fps_true)
    ax1.axhspan(-half_fr, half_fr, color="#dbeafe", alpha=0.55, label=f"±½ snímku (±{half_fr:.1f} ms)")
    if t_e:
        ax1.scatter(t_e, c_e, s=16, c="#1d4ed8", alpha=0.8, label="Středová rezidua (inliers)")
        ax1.scatter(t_e, v_e, s=14, c="#059669", marker="^", alpha=0.75, label="Překročení intervalu (ms)")
    if t_out:
        ax1.scatter(t_out, c_out, s=24, c="#dc2626", marker="x", label="Odlehlé hrany")
    ax1.axhline(0.0, color="#64748b", lw=0.8)
    ax1.set_title("Rezidua synchronizace hodin (LED hrany)")
    ax1.set_xlabel("Čas Masteru [s]")
    ax1.set_ylabel("Chyba [ms]")
    ax1.legend(loc="best", fontsize=8)

    cm = clock.confusion_matrix
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums
    im = ax2.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax2.set_xticks(range(len(LED_NAMES)))
    ax2.set_yticks(range(len(LED_NAMES)))
    ax2.set_xticklabels(LED_NAMES, rotation=40, ha="right", fontsize=8)
    ax2.set_yticklabels(LED_NAMES, fontsize=8)
    ax2.set_xlabel("Klasifikace z videa")
    ax2.set_ylabel("Očekávaná barva (log)")
    ax2.set_title(f"Matice záměn LED (přesnost {clock.classification_accuracy * 100:.1f} %)")
    for r in range(len(LED_NAMES)):
        for c in range(len(LED_NAMES)):
            if cm[r, c] > 0:
                color = "white" if cm_norm[r, c] > 0.55 else "#0f172a"
                ax2.text(c, r, str(int(cm[r, c])), ha="center", va="center", color=color, fontsize=7.5)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout()
    plots["clock_and_led"] = _fig_to_b64(fig)

    # 2) Full timeline: command vs actual vs model & residuals
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax1.plot(sig.t_s, cmd["phys"], color="#64748b", lw=1.0, ls="--", label="Příkaz Masteru")
    ax1.plot(sig.t_s, sig.y_raw, color="#2563eb", lw=1.1, label="Změřeno kamerou")
    ax1.plot(sig.t_s, model.y_pred_frames, color="#dc2626", lw=1.0, alpha=0.85, label=f"Model ({model.selected_name})")
    ax1.set_ylabel(f"Poloha [{unit_sym}]")
    ax1.set_title("Celkový průběh: příkaz vs. skutečnost vs. fit modelu")
    ax1.legend(loc="upper right", fontsize=8.5)

    resid = sig.y_raw - model.y_pred_frames
    ax2.plot(sig.t_s, resid, color="#0f766e", lw=0.8, label="Reziduum (měření − model)")
    if np.any(model.val_mask):
        ax2.scatter(sig.t_s[model.val_mask], resid[model.val_mask], s=6, color="#ea580c", alpha=0.6, label="Validační úseky")
    ax2.axhline(0.0, color="#64748b", lw=0.8)
    ax2.set_xlabel("Čas Masteru [s]")
    ax2.set_ylabel(f"Reziduum [{unit_sym}]")
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    plots["overview_fit"] = _fig_to_b64(fig)

    # 3) Per-group zoom panels (up to 4 active groups)
    present_groups = sorted({int(s.group) for s in run.segments if s.group in (1, 2, 3, 4, 5)})
    if present_groups:
        n_g = len(present_groups)
        fig, axes = plt.subplots(n_g, 1, figsize=(12.5, 2.5 * n_g))
        if n_g == 1:
            axes = [axes]
        for ax, g in zip(axes, present_groups):
            g_segs = [s for s in run.segments if s.group == g]
            t0, t1 = g_segs[0].t_nom_s - 0.1, g_segs[-1].t_end_s + 0.1
            m = (sig.t_s >= t0) & (sig.t_s <= t1)
            ax.plot(sig.t_s[m], cmd["phys"][m], color="#64748b", lw=1.0, ls="--", label="Příkaz")
            ax.plot(sig.t_s[m], sig.y_raw[m], color="#2563eb", lw=1.1, label="Měření")
            ax.plot(sig.t_s[m], model.y_pred_frames[m], color="#dc2626", lw=0.95, alpha=0.85, label="Model")
            ax.set_title(f"Skupina {g}: {GROUP_NAMES.get(g, str(g))}")
            ax.set_ylabel(unit_sym)
            ax.legend(loc="upper right", fontsize=8)
        axes[-1].set_xlabel("Čas Masteru [s]")
        fig.tight_layout()
        plots["groups_zoom"] = _fig_to_b64(fig)

    # 4) Step metrics vs amplitude
    if groups.steps_by_amp:
        amps = [row["amp_phys"] for row in groups.steps_by_amp]
        fig, axs = plt.subplots(2, 2, figsize=(12.0, 5.8))
        axs[0, 0].plot(amps, [row["dead_time_ms"] for row in groups.steps_by_amp], "o-", color="#2563eb", label="Mrtvý čas")
        axs[0, 0].plot(amps, [row["rise_time_ms"] for row in groups.steps_by_amp], "s-", color="#ea580c", label="Náběh 10–90 %")
        axs[0, 0].set_ylabel("Čas [ms]")
        axs[0, 0].set_title("Mrtvý čas a doba náběhu vs. amplituda")
        axs[0, 0].legend(fontsize=8)

        axs[0, 1].plot(amps, [row["v_max"] for row in groups.steps_by_amp], "o-", color="#059669")
        axs[0, 1].set_ylabel(f"Max. rychlost [{unit_sym}/s]")
        axs[0, 1].set_title("Špičková rychlost vs. amplituda skoku")

        axs[1, 0].plot(amps, [row["overshoot_pct"] for row in groups.steps_by_amp], "o-", color="#dc2626")
        axs[1, 0].set_xlabel(f"Amplituda skoku [{unit_sym}]")
        axs[1, 0].set_ylabel("Překmit [%]")
        axs[1, 0].set_title("Překmit vs. amplituda")

        axs[1, 1].plot(amps, [row["static_gain"] for row in groups.steps_by_amp], "o-", color="#7c3aed")
        axs[1, 1].axhline(1.0, color="#64748b", ls="--", lw=0.9)
        axs[1, 1].set_xlabel(f"Amplituda skoku [{unit_sym}]")
        axs[1, 1].set_ylabel("Statické zesílení [-]")
        axs[1, 1].set_title("Statické zesílení vs. amplituda")
        fig.tight_layout()
        plots["steps_vs_amp"] = _fig_to_b64(fig)

    # 5) Ramps tracking & saturation
    valid_ramps = [r for r in groups.ramps if r.valid]
    if valid_ramps:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.0))
        rc = [abs(r.rate_phys_cmd) for r in valid_ramps]
        rm = [abs(r.rate_phys_meas) for r in valid_ramps]
        cols = ["#dc2626" if r.saturated else "#2563eb" for r in valid_ramps]
        ax1.scatter(rc, rm, c=cols, s=36, zorder=3)
        lim = max(rc + rm) * 1.05
        ax1.plot([0, lim], [0, lim], "k--", lw=0.9, alpha=0.6, label="Ideální 1:1")
        if groups.ramp_summary.get("velocity_saturation"):
            vs = groups.ramp_summary["velocity_saturation"]
            ax1.axhline(vs, color="#dc2626", ls=":", lw=1.2, label=f"Saturace ≈ {vs:.1f} {unit_sym}/s")
        ax1.set_xlabel(f"Požadovaná rychlost [{unit_sym}/s]")
        ax1.set_ylabel(f"Skutečná rychlost [{unit_sym}/s]")
        ax1.set_title("Rampy: skutečná vs. požadovaná rychlost")
        ax1.legend(fontsize=8)

        lags = [(abs(r.rate_phys_cmd), r.tracking_lag_ms) for r in valid_ramps if math.isfinite(r.tracking_lag_ms)]
        if lags:
            ax2.plot([x[0] for x in lags], [x[1] for x in lags], "o-", color="#0f766e")
        ax2.set_xlabel(f"Rychlost rampy [{unit_sym}/s]")
        ax2.set_ylabel("Zpoždění sledování [ms]")
        ax2.set_title("Zpoždění při konstantní rychlosti")
        fig.tight_layout()
        plots["ramps"] = _fig_to_b64(fig)

    # 6) Bode plot (small vs large amplitude)
    vs = [p for p in groups.sines_small if p.valid]
    vl = [p for p in groups.sines_large if p.valid]
    if vs or vl:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 5.4), sharex=True)
        if vs:
            ax1.semilogx([p.f_hz for p in vs], [p.gain_db for p in vs], "o-", color="#2563eb", label="Malý sinus (A = 0,2)")
            ax2.semilogx([p.f_hz for p in vs], [p.phase_deg for p in vs], "o-", color="#2563eb", label="Malý sinus (A = 0,2)")
        if vl:
            ax1.semilogx([p.f_hz for p in vl], [p.gain_db for p in vl], "s--", color="#dc2626", label="Velký sinus (A = 0,8)")
            ax2.semilogx([p.f_hz for p in vl], [p.phase_deg for p in vl], "s--", color="#dc2626", label="Velký sinus (A = 0,8)")
        ax1.axhline(-3.0, color="#64748b", ls=":", lw=1.0, label="−3 dB")
        ax2.axhline(-90.0, color="#64748b", ls=":", lw=1.0, label="−90°")
        ax1.set_ylabel("Zisk [dB]")
        ax1.set_title("Bodeho charakteristika (malá vs. velká amplituda)")
        ax1.legend(loc="best", fontsize=8.5)
        ax2.set_xlabel("Frekvence [Hz]")
        ax2.set_ylabel("Fáze [°]")
        ax2.legend(loc="best", fontsize=8.5)
        fig.tight_layout()
        plots["bode"] = _fig_to_b64(fig)

    # 7) Target geometry & trajectory vs orientation cross-check
    if angles.angle_traj_deg is not None and angles.angle_orient_deg is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.0))
        ok = angles.valid
        ax1.scatter(angles.x_rel_px[ok], angles.y_rel_px[ok], s=3, alpha=0.5, color="#2563eb", label="Dráha terče")
        if angles.pivot_xy_px is not None:
            ax1.scatter([angles.pivot_xy_px[0]], [angles.pivot_xy_px[1]], s=60, c="#dc2626", marker="+", label="Fitovaný střed otáčení")
        ax1.invert_yaxis()
        ax1.set_aspect("equal", adjustable="datalim")
        ax1.set_title(f"Trajektorie terče ({angles.geometry_model})")
        ax1.set_xlabel("x [px]")
        ax1.set_ylabel("y [px]")
        ax1.legend(fontsize=8)

        ax2.plot(sig.t_s, angles.angle_traj_deg, color="#2563eb", lw=1.0, label="Z trajektorie kružnice/elipsy")
        ax2.plot(sig.t_s, angles.angle_orient_deg, color="#ea580c", lw=0.9, ls="--", alpha=0.85, label="Z natočení kvadrantů terče")
        ax2.set_xlabel("Čas Masteru [s]")
        ax2.set_ylabel("Mechanický úhel [°]")
        ax2.set_title(f"Porovnání obou odhadů úhlu (RMS = {_fmt(angles.comparison_rms_deg, 2, '°')})")
        ax2.legend(fontsize=8)
        fig.tight_layout()
        plots["geometry"] = _fig_to_b64(fig)

    return plots


def write_html_report(
    out_html: Path,
    result_dict: dict[str, Any],
    run: ActidRun,
    clock: ClockSyncResult,
    angles: AngleExtractionResult,
    sig: ConditionedSignal,
    groups: GroupAnalysisResult,
    model: ModelIdentificationResult,
) -> None:
    """Write a complete, self-contained Czech HTML report with embedded charts."""
    plots = _make_plots(run, clock, angles, sig, groups, model)
    meta = result_dict["metadata"]
    cs = result_dict["clock_sync"]
    bp = model.best_params
    unc = model.uncertainties
    unit_sym = "° trysky" if sig.unit == "deg_nozzle" else "k"

    def _u_std(k: str) -> float | None:
        return unc[k]["std"] if k in unc else None

    warnings_html = ""
    all_warnings = list(angles.warnings)
    if run.lost_lines > 0:
        all_warnings.append(f"V .actid logu chybělo {run.lost_lines} USB řádků – chybějící úseky/hrany byly doplněny z plánu.")
    if not run.completed:
        all_warnings.append(f"Běh ACTID nebyl dokončen až do konce (důvod ukončení: {run.end_reason}).")
    if cs["max_interval_violation_ms"] is not None and cs["max_interval_violation_ms"] > 1.0:
        all_warnings.append(
            f"Maximální překročení časového intervalu LED hran je {cs['max_interval_violation_ms']:.2f} ms (> 1 ms) — "
            "zkontrolujte graf reziduí hodin a matici záměn barev před použitím výsledků."
        )
    if all_warnings:
        items = "".join(f"<li>{_html.escape(w)}</li>" for w in all_warnings)
        warnings_html = f'<div class="warn"><strong>Upozornění:</strong><ul>{items}</ul></div>'

    # Step metrics table rows
    step_rows = ""
    for row in groups.steps_by_amp:
        step_rows += (
            f"<tr><td>{row['amp_u']:.2f}</td><td>{row['amp_phys']:.3f} {unit_sym}</td>"
            f"<td>{row['count']}</td><td>{_fmt(row['dead_time_ms'], 1)}</td>"
            f"<td>{_fmt(row['rise_time_ms'], 1)}</td><td>{_fmt(row['v_max'], 1)}</td>"
            f"<td>{_fmt(row['a_max'], 0)}</td><td>{_fmt(row['overshoot_pct'], 1)}</td>"
            f"<td>{_fmt(row['settle_2pct_ms'], 1)}</td><td>{_fmt(row['settle_5pct_ms'], 1)}</td>"
            f"<td>{_fmt(row['static_gain'], 3)}</td></tr>"
        )

    # Model comparison table rows
    mod_labels = {
        "first_order_delay": "1. řád + zpoždění",
        "second_order_delay": "2. řád + zpoždění",
        "full_nonlinear": "Plný nelineární (2. řád + τ + Vmax + Amax + vůle + DB)",
    }
    mod_rows = ""
    for mname, m in model.models.items():
        mark = " ✓" if mname == model.selected_name else ""
        cls = ' class="selected-row"' if mname == model.selected_name else ""
        mod_rows += (
            f"<tr{cls}><td>{_html.escape(mod_labels.get(mname, mname))}{mark}</td>"
            f"<td>{m.n_params}</td><td>{m.train_rmse:.4f}</td><td>{m.val_rmse:.4f}</td>"
            f"<td>{m.full_rmse:.4f}</td><td>{m.full_r2:.4f}</td><td>{m.bic:.1f}</td></tr>"
        )

    # Ariadna recommendations table
    ar_rows = ""
    for k, v in model.ariadna_recommendations.items():
        if isinstance(v, dict) and "recommended" in v:
            cur = v.get("current", v.get("firmware_default", "—"))
            rec = v["recommended"]
            rec_txt = "nelze z videa" if v.get("measurable_from_video") is False else str(rec)
            ar_rows += (
                f"<tr><td><code>{_html.escape(k)}</code></td>"
                f"<td><strong>{_html.escape(rec_txt)}</strong></td>"
                f"<td>{_html.escape(str(cur))}</td>"
                f"<td>{_html.escape(str(v.get('unit', '')))}</td>"
                f'<td class="note">{_html.escape(str(v.get("note", "")))}</td></tr>'
            )

    eq_rows = ""
    eq_labels = {"firmware_servo": "Model serva ve firmwaru (gim.comp)", "landsim": "LandSim_Light tvc_sim.py"}
    for key, e in (model.equivalent_models or {}).items():
        if not isinstance(e, dict):
            continue
        tau_v = e.get("tau_s")
        parts = [f"τ = {_fmt(tau_v * 1e3 if tau_v is not None else None, 2, ' ms')}"]
        if "wn_rads" in e:
            parts.append(f"ωn = {_fmt(e['wn_rads'], 1, ' rad/s')} (ζ = {_fmt(e.get('zeta'), 2)})")
        if "speed" in e:
            parts.append(f"rychlost = {_fmt(e['speed'], 2, f' {unit_sym}/s')}, zrychlení = {_fmt(e.get('accel'), 0, f' {unit_sym}/s²')}")
        eq_rows += (
            f"<tr><td>{_html.escape(eq_labels.get(key, key))}</td><td>{_html.escape(str(e.get('model', '')))}</td>"
            f"<td>{_html.escape(', '.join(parts))}</td><td>{_fmt(e.get('train_rmse'), 4)}</td>"
            f"<td>{_fmt(e.get('val_rmse'), 4)}</td></tr>"
        )
    ls_notes = "".join(f"<li>{_html.escape(str(n))}</li>" for n in model.landsim_recommendations.get("notes", []))

    landsim_json = _html.escape(json.dumps(model.landsim_recommendations, indent=2, ensure_ascii=False))

    def _img(key: str, alt: str) -> str:
        if key not in plots:
            return ""
        return f'<div class="fig"><img src="data:image/png;base64,{plots[key]}" alt="{_html.escape(alt)}"></div>'

    html_doc = f"""<!DOCTYPE html>
<html lang="cs">
<head>
<meta charset="utf-8">
<title>ACTID Video Analýza — Osa {_html.escape(run.axis)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: #f8fafc; color: #0f172a; line-height: 1.5; }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  h1 {{ margin-top: 0; font-size: 1.7rem; color: #0f172a; }}
  h2 {{ margin-top: 28px; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; color: #1e293b; font-size: 1.25rem; }}
  .meta {{ color: #475569; font-size: 0.9rem; margin-bottom: 16px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; margin: 16px 0; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
  .card .k {{ font-size: 0.78rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.03em; }}
  .card .v {{ font-size: 1.22rem; font-weight: 700; color: #0f172a; margin-top: 4px; }}
  .card .s {{ font-size: 0.8rem; color: #475569; margin-top: 2px; }}
  .warn {{ background: #fef3c7; border-left: 4px solid #d97706; padding: 12px 16px; border-radius: 6px; margin: 16px 0; }}
  .warn ul {{ margin: 6px 0 0 18px; padding: 0; }}
  .fig {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px; margin: 14px 0; text-align: center; }}
  .fig img {{ max-width: 100%; height: auto; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; margin: 12px 0; font-size: 0.88rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f1f5f9; color: #334155; font-weight: 600; }}
  tr.selected-row {{ background: #eff6ff; font-weight: 600; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 0.84rem; }}
  code {{ background: #e2e8f0; padding: 1px 5px; border-radius: 4px; font-size: 0.88em; }}
  td.note {{ text-align: left; color: #475569; font-size: 0.8rem; max-width: 460px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>ACTID Video Analýza — Daidalos / Ariadna V2 (Osa {_html.escape(run.axis)})</h1>
  <div class="meta">
    Video: <code>{_html.escape(Path(meta['video_path']).name)}</code> &nbsp;|&nbsp;
    Log: <code>{_html.escape(Path(meta['actid_path']).name)}</code> &nbsp;|&nbsp;
    Snímky: <strong>{meta['n_valid_frames']} / {meta['n_frames']}</strong> ({meta['valid_fraction']*100:.1f} % platných) &nbsp;|&nbsp;
    Vygenerováno: {_html.escape(meta['generated_at'])} &nbsp;|&nbsp;
    Verze: <code>actid_video {__version__}</code>
  </div>

  {warnings_html}

  <div class="cards">
    <div class="card"><div class="k">Skutečné FPS kamery</div><div class="v">{clock.fps_true:.3f} fps</div><div class="s">kontejner {clock.fps_container:.2f} fps, drift {clock.clock_drift_ppm:+.0f} ppm</div></div>
    <div class="card"><div class="k">Synchronizace hodin</div><div class="v">±{clock.a_uncertainty_ms:.2f} ms</div><div class="s">P95 překročení {clock.p95_interval_violation_ms:.2f} ms ({clock.n_inliers} hran)</div></div>
    <div class="card"><div class="k">Klasifikace LED</div><div class="v">{clock.classification_accuracy*100:.1f} %</div><div class="s">rolling shutter {clock.t_readout_s*1e3:.2f} ms</div></div>
    <div class="card"><div class="k">Mrtvý čas τ</div><div class="v">{_fmt_pm(bp.tau_s, _u_std('tau_s'), 2, 1e3, ' ms')}</div><div class="s">včetně PCA9685 339 Hz</div></div>
    <div class="card"><div class="k">Vlastní frekvence ωₙ</div><div class="v">{_fmt_pm(bp.wn_rads, _u_std('wn_rads'), 1, 1.0, ' rad/s')}</div><div class="s">tlumení ζ = {_fmt_pm(bp.zeta, _u_std('zeta'), 2)}</div></div>
    <div class="card"><div class="k">Max. rychlost Vmax</div><div class="v">{_fmt_pm(bp.vmax if math.isfinite(bp.vmax) else None, _u_std('vmax'), 1, 1.0, f' {unit_sym}/s')}</div><div class="s">Amax = {_fmt_pm(bp.amax if math.isfinite(bp.amax) else None, _u_std('amax'), 0, 1.0, f' {unit_sym}/s²')}</div></div>
    <div class="card"><div class="k">Statické zesílení K</div><div class="v">{_fmt_pm(bp.gain, _u_std('gain'), 4)}</div><div class="s">vůle b = {_fmt_pm(bp.backlash, _u_std('backlash'), 3, 1.0, f' {unit_sym}')}</div></div>
    <div class="card"><div class="k">Shoda modelu (R²)</div><div class="v">{model.models[model.selected_name].full_r2:.4f}</div><div class="s">val RMSE = {model.models[model.selected_name].val_rmse:.4f} {unit_sym}</div></div>
  </div>

  <h2>1. Ověření synchronizace hodin a klasifikace LED</h2>
  <p>Před použitím dynamických výsledků vždy zkontrolujte, zda rezidua LED hran leží v pásmu ±½ snímku bez systematického sklonu a zda je matice záměn barev diagonální.</p>
  {_img("clock_and_led", "Rezidua hodin a matice záměn LED")}

  <h2>2. Příkaz vs. skutečný pohyb a fit modelu</h2>
  <p>{_html.escape(model.selection_reason)}</p>
  {_img("overview_fit", "Celkový průběh příkazu a měření")}
  {_img("groups_zoom", "Detailní průběhy po skupinách")}

  <h2>3. Skoky (Skupina 1) — metriky podle amplitudy</h2>
  <p>
    Statické zesílení ze skoků: <strong>{_fmt(groups.step_summary.get('static_gain'), 4)}</strong> &nbsp;|&nbsp;
    Vůle/hystereze (+ vs −): <strong>{_fmt(groups.step_summary.get('backlash_hysteresis'), 3, f' {unit_sym}')}</strong> &nbsp;|&nbsp;
    Pásmo necitlivosti: <strong>{_fmt(groups.step_summary.get('deadband_est'), 3, f' {unit_sym}')}</strong>
  </p>
  {_img("steps_vs_amp", "Metriky skoků podle amplitudy")}
  <table>
    <thead><tr><th>Amplituda u</th><th>Amplituda [{unit_sym}]</th><th>Počet</th><th>Mrtvý čas [ms]</th><th>Náběh 10–90% [ms]</th><th>Max. rychlost [{unit_sym}/s]</th><th>Max. zrychl. [{unit_sym}/s²]</th><th>Překmit [%]</th><th>Ustál. 2% [ms]</th><th>Ustál. 5% [ms]</th><th>Zesílení</th></tr></thead>
    <tbody>{step_rows if step_rows else '<tr><td colspan="11">Skupina 1 nebyla přítomna.</td></tr>'}</tbody>
  </table>

  <h2>4. Rampy (Skupina 2)</h2>
  <p>
    Medián zpoždění při konstantní rychlosti: <strong>{_fmt(groups.ramp_summary.get('median_tracking_lag_ms'), 1, ' ms')}</strong> &nbsp;|&nbsp;
    Nejvyšší sledovaná rychlost: <strong>{_fmt(groups.ramp_summary.get('max_tracked_speed'), 1, f' {unit_sym}/s')}</strong> &nbsp;|&nbsp;
    Saturace rychlosti: <strong>{_fmt(groups.ramp_summary.get('velocity_saturation'), 1, f' {unit_sym}/s')}</strong>
  </p>
  {_img("ramps", "Rampy a saturace rychlosti")}

  <h2>5. Frekvenční odezva — Bodeho graf (Skupiny 3 a 4)</h2>
  <p>
    Malý sinus (A=0,2): šířka pásma −3 dB = <strong>{_fmt(groups.sine_summary.get('small', {}).get('bw_3db_hz'), 2, ' Hz')}</strong>,
    fáze −90° = <strong>{_fmt(groups.sine_summary.get('small', {}).get('phase_90_hz'), 2, ' Hz')}</strong> &nbsp;|&nbsp;
    Velký sinus (A=0,8): −3 dB = <strong>{_fmt(groups.sine_summary.get('large', {}).get('bw_3db_hz'), 2, ' Hz')}</strong>
  </p>
  {_img("bode", "Bodeho graf")}

  <h2>6. Geometrie terčů (trajektorie vs. natočení)</h2>
  <p>
    Primární zdroj úhlu: <strong>{_html.escape(angles.primary_source)}</strong> &nbsp;|&nbsp;
    Model dráhy: <strong>{_html.escape(angles.geometry_model)}</strong> &nbsp;|&nbsp;
    Poloměr dráhy: <strong>{_fmt(angles.radius_px, 1, ' px')}</strong> &nbsp;|&nbsp;
    RMS odchylka dráhy: <strong>{_fmt(angles.trajectory_rms_px, 3, ' px')}</strong> &nbsp;|&nbsp;
    Shoda trajektorie vs. natočení: RMS = <strong>{_fmt(angles.comparison_rms_deg, 3, '°')}</strong>, poměr zisku = <strong>{_fmt(angles.comparison_gain_ratio, 4)}</strong>
  </p>
  {_img("geometry", "Porovnání trajektorie a natočení terče")}

  <h2>7. Porovnání modelů aktuátoru</h2>
  <table>
    <thead><tr><th>Model</th><th>Parametrů</th><th>Train RMSE [{unit_sym}]</th><th>Val RMSE [{unit_sym}]</th><th>Full RMSE [{unit_sym}]</th><th>R²</th><th>BIC</th></tr></thead>
    <tbody>{mod_rows}</tbody>
  </table>

  <h2>8. Doporučené parametry pro Ariadnu V2 a LandSim_Light</h2>
  <p>Firmware i LandSim počítají s jednoduššími modely aktuátoru než fyzikální model výše. Doporučené
  hodnoty proto pocházejí z fitu PŘESNĚ těch modelů, které firmware a simulátor používají:</p>
  <table>
    <thead><tr><th>Spotřebitel</th><th>Model</th><th>Parametry</th><th>Train RMSE [{unit_sym}]</th><th>Val RMSE [{unit_sym}]</th></tr></thead>
    <tbody>{eq_rows if eq_rows else '<tr><td colspan="5">—</td></tr>'}</tbody>
  </table>
  <h3>Ariadna V2 (firmware parametry)</h3>
  <table>
    <thead><tr><th>Parametr</th><th>Doporučená hodnota</th><th>Původní / výchozí</th><th>Jednotka</th><th>Poznámka</th></tr></thead>
    <tbody>{ar_rows}</tbody>
  </table>
  <h3>LandSim_Light (<code>tvc_sim.py</code>)</h3>
  <ul>{ls_notes}</ul>
  <pre>{landsim_json}</pre>
</div>
</body>
</html>
"""
    out_html.write_text(html_doc, encoding="utf-8")


def save_all_outputs(
    out_dir: str | Path,
    video_path: str,
    actid_path: str,
    run: ActidRun,
    setup: SetupConfig,
    clock: ClockSyncResult,
    angles: AngleExtractionResult,
    sig: ConditionedSignal,
    groups: GroupAnalysisResult,
    model: ModelIdentificationResult,
) -> dict[str, Path]:
    """Write JSON, CSV, and Czech HTML report into out_dir and return their paths."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    axis_tag = run.axis.lower()

    json_path = out_path / f"actid_{axis_tag}_result.json"
    csv_path = out_path / f"actid_{axis_tag}_timeseries.csv"
    html_path = out_path / f"actid_{axis_tag}_report.html"

    result_dict = build_result_dict(
        video_path, actid_path, run, setup, clock, angles, sig, groups, model
    )
    json_path.write_text(json.dumps(result_dict, indent=2, ensure_ascii=False), encoding="utf-8")
    write_timeseries_csv(csv_path, run, clock, sig, model)
    write_html_report(html_path, result_dict, run, clock, angles, sig, groups, model)

    return {"json": json_path, "csv": csv_path, "html": html_path, "result": result_dict}
