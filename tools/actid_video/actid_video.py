#!/usr/bin/env python3
"""
actid_video — Camera-based actuator identification for Daidalos / Ariadna V2 TVC & thrust clamp.

Usage:
    python tools/actid_video/actid_video.py VIDEO.MP4 RUN.actid [--setup] [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np

# Allow running directly as `python tools/actid_video/actid_video.py ...`
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from actid_video import __version__  # noqa: E402
from actid_video.actid_parser import ActidRun, parse_actid_file  # noqa: E402
from actid_video.led_sync import (  # noqa: E402
    ClockSyncResult,
    probe_video,
    scan_video_led_and_callbacks,
    synchronize_clock_from_led_features,
)
from actid_video.model_fit import ModelIdentificationResult, identify_actuator_models  # noqa: E402
from actid_video.plan_loader import LED_NAMES  # noqa: E402
from actid_video.report import save_all_outputs  # noqa: E402
from actid_video.signal_analysis import (  # noqa: E402
    ConditionedSignal,
    GroupAnalysisResult,
    condition_signal,
    run_group_analyses,
)
from actid_video.target_tracker import (  # noqa: E402
    AngleExtractionResult,
    MultiTargetTracker,
    SetupConfig,
    extract_axis_angle,
)


def default_setup_json_path(video_path: str | Path, out_dir: str | Path | None = None) -> Path:
    vp = Path(video_path)
    base = Path(out_dir) if out_dir else vp.parent
    return base / f"{vp.stem}_actid_setup.json"


def format_confusion_matrix_text(cm: np.ndarray) -> str:
    """Format 8x8 LED confusion matrix as a readable monospace table."""
    hdr = "true\\pred | " + " ".join(f"{n[:5]:>5s}" for n in LED_NAMES)
    sep = "-" * len(hdr)
    lines = [hdr, sep]
    for i, name in enumerate(LED_NAMES):
        if int(cm[i].sum()) == 0 and int(cm[:, i].sum()) == 0:
            continue
        row = " ".join(f"{int(cm[i, j]):5d}" for j in range(len(LED_NAMES)))
        lines.append(f"{name[:9]:9s} | {row}")
    return "\n".join(lines)


def format_recommendations_text(model: ModelIdentificationResult) -> str:
    """Short Czech summary of the values to copy into Ariadna V2 and LandSim_Light."""
    lines = ["Doporučení pro Ariadnu V2:"]
    for key, v in model.ariadna_recommendations.items():
        if not isinstance(v, dict) or "recommended" not in v:
            continue
        cur = v.get("current", v.get("firmware_default", "—"))
        if v.get("measurable_from_video") is False:
            lines.append(f"  {key:22s} z videa nelze (ponechat {cur} {v.get('unit', '')})")
        else:
            lines.append(f"  {key:22s} {v['recommended']} {v.get('unit', '')} (nyní {cur})")
    cfg = model.landsim_recommendations.get("config_fields", {})
    if cfg:
        lines.append("LandSim_Light tvc_sim.py: " + ", ".join(f"{k}={v}" for k, v in cfg.items()))
    if "error" in (model.equivalent_models or {}):
        lines.append(f"  (fit modelů firmwaru/LandSim selhal: {model.equivalent_models['error']})")
    return "\n".join(lines)


def run_actid_video_pipeline(
    video_path: str | Path,
    actid_path: str | Path,
    setup: SetupConfig,
    out_dir: str | Path | None = None,
    t_readout_ms: float | None = None,
    mount: str | None = None,
    angle_source: str | None = None,
    n_bootstrap: int = 16,
    max_frames: int | None = None,
    progress_callback: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """
    Execute the complete ACTID video analysis pipeline in a single video decode pass.
    """
    t0_wall = time.perf_counter()
    vp = Path(video_path)
    ap = Path(actid_path)
    out_path = Path(out_dir) if out_dir else vp.parent

    def _prog(msg: str, frac: float) -> None:
        if progress_callback is not None:
            progress_callback(msg, frac)

    _prog("Načítám .actid záznam a sestavuji příkaz Masteru...", 0.02)
    run: ActidRun = parse_actid_file(ap)
    if run.rejected:
        raise RuntimeError(f"ACTID run was rejected by Master: {'; '.join(run.errors)}")

    use_mount = mount or setup.mount or ("clamp" if run.axis == "C" else "nozzle")
    use_source = angle_source or setup.angle_source or "auto"
    use_ro_ms = float(t_readout_ms if t_readout_ms is not None else setup.t_readout_ms)

    meta = probe_video(vp)
    all_specs = list(setup.moving_targets) + list(setup.ref_targets)
    if not setup.moving_targets:
        raise ValueError("SetupConfig must contain at least one moving target.")

    tracker = MultiTargetTracker(
        all_specs,
        n_frames_hint=max(256, meta.frame_count_est),
        search_margin_px=setup.search_margin_px,
        min_quality=setup.min_quality,
    )

    _prog(f"Čtu video ({meta.width}×{meta.height}, ~{meta.frame_count_est} snímků) a sleduji LED + terče...", 0.06)

    def _scan_progress(done: int, total: int) -> None:
        frac = 0.06 + 0.56 * min(1.0, done / max(1, total))
        _prog(f"Zpracováno {done}/{total} snímků...", frac)

    meta, t_video_s, led_features = scan_video_led_and_callbacks(
        vp,
        setup.led_roi,
        frame_callback=tracker.process_frame,
        progress_callback=_scan_progress,
        max_frames=max_frames,
    )

    _prog("Synchronizuji hodiny kamery s Masterem z hran RGB LED...", 0.65)
    clock: ClockSyncResult = synchronize_clock_from_led_features(
        led_features=led_features,
        t_video_s=t_video_s,
        fps_container=meta.fps_container,
        frame_height=meta.height,
        led_y_px=setup.led_roi.y,
        run=run,
        t_readout_s=use_ro_ms * 1e-3,
    )

    _prog("Počítám úhel mechanismu z trajektorie a natočení terčů...", 0.72)
    tracks = tracker.finalize()
    n_mov = len(setup.moving_targets)
    mov_tracks = tracks[:n_mov]
    ref_tracks = tracks[n_mov:]

    # Rolling-shutter corrected Master time at the moving target's image row y
    mov_y_raw = mov_tracks[0].y
    mov_y = np.where(np.isfinite(mov_y_raw), mov_y_raw, float(mov_tracks[0].spec.y))
    t_master_target = np.asarray(clock.frame_time_at_y(t_video_s, mov_y), dtype=np.float64)
    cmd_at_target = run.command_at(t_master_target)

    angles: AngleExtractionResult = extract_axis_angle(
        moving_tracks=mov_tracks,
        ref_tracks=ref_tracks,
        u_cmd=cmd_at_target["u"],
        group_arr=cmd_at_target["group"],
        mount=use_mount,
        tvc_ratio=run.tvc_ratio,
        angle_source=use_source,
    )

    _prog("Vyhlazuji signály a vyhodnocuji skoky, rampy, sinusy a PRBS...", 0.78)
    sig: ConditionedSignal = condition_signal(
        t_s=t_master_target,
        angle_deg=angles.angle_deg,
        valid=angles.valid,
        run=run,
        fps_true=clock.fps_true,
    )
    groups: GroupAnalysisResult = run_group_analyses(sig, run)

    _prog("Fituji společný nelineární model aktuátoru a nejistoty (bootstrap)...", 0.84)
    model: ModelIdentificationResult = identify_actuator_models(
        sig=sig,
        run=run,
        groups=groups,
        n_bootstrap=n_bootstrap,
    )

    _prog("Generuji JSON, CSV a českou HTML zprávu s grafy...", 0.95)
    outputs = save_all_outputs(
        out_dir=out_path,
        video_path=str(vp),
        actid_path=str(ap),
        run=run,
        setup=setup,
        clock=clock,
        angles=angles,
        sig=sig,
        groups=groups,
        model=model,
    )

    elapsed_s = time.perf_counter() - t0_wall
    _prog(f"Hotovo za {elapsed_s:.1f} s.", 1.0)

    return {
        "run": run,
        "setup": setup,
        "clock": clock,
        "angles": angles,
        "signal": sig,
        "groups": groups,
        "model": model,
        "outputs": outputs,
        "elapsed_s": elapsed_s,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="actid_video",
        description="Identifikace skutečné dynamiky TVC a klapky tahu Daidalos / Ariadna V2 z videa a .actid logu.",
    )
    p.add_argument("video", help="Cesta k video souboru (MP4/MOV/AVI, 24–100 fps)")
    p.add_argument("actid", help="Cesta k souboru .actid z diagnostické konzole")
    p.add_argument("--setup", action="store_true", help="Otevřít interaktivní okno pro označení LED a terčů")
    p.add_argument("--setup-json", default=None, help="Cesta k JSON souboru s pozicemi LED a terčů")
    p.add_argument("--out", default=None, help="Výstupní složka (výchozí: složka vedle videa)")
    p.add_argument("--mount", choices=["nozzle", "servo", "clamp"], default=None,
                   help="Kde je nalepen pohyblivý terč (výchozí: nozzle pro TVC, clamp pro klapku)")
    p.add_argument("--angle-source", choices=["auto", "trajectory", "orientation"], default=None,
                   help="Primární zdroj úhlu (auto / trajectory / orientation)")
    p.add_argument("--readout-ms", type=float, default=None,
                   help="Čas čtení rolling shutteru snímače [ms] (výchozí 4.5 ms pro Sony a6300 1080p100)")
    p.add_argument("--bootstrap", type=int, default=16, help="Počet bootstrap vzorků pro nejistoty (0 = vypnout)")
    p.add_argument("--gui", action="store_true", help="Po dokončení zobrazit přehledové okno (PyQt6 / prohlížeč)")
    p.add_argument("--version", action="version", version=f"actid_video {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    vp = Path(args.video)
    ap = Path(args.actid)
    out_dir = Path(args.out) if args.out else vp.parent
    setup_path = Path(args.setup_json) if args.setup_json else default_setup_json_path(vp, out_dir)

    run_preview = parse_actid_file(ap)
    existing_setup = SetupConfig.load(setup_path) if setup_path.is_file() else None

    if args.setup or existing_setup is None:
        from actid_video.gui import run_interactive_setup
        print(f"[actid_video] Spouštím interaktivní výběr LED a terčů ({vp.name})...")
        setup = run_interactive_setup(vp, existing_setup=existing_setup, axis=run_preview.axis)
        if setup is None:
            print("[actid_video] Nastavení zrušeno uživatelem.")
            return 1
        setup.save(setup_path)
        print(f"[actid_video] Nastavení uloženo do: {setup_path}")
    else:
        setup = existing_setup
        print(f"[actid_video] Načteno uložené nastavení: {setup_path}")

    def _cli_progress(msg: str, frac: float) -> None:
        print(f"[{int(frac * 100):3d}%] {msg}")

    res = run_actid_video_pipeline(
        video_path=vp,
        actid_path=ap,
        setup=setup,
        out_dir=out_dir,
        t_readout_ms=args.readout_ms,
        mount=args.mount,
        angle_source=args.angle_source,
        n_bootstrap=args.bootstrap,
        progress_callback=_cli_progress,
    )

    clock: ClockSyncResult = res["clock"]
    model: ModelIdentificationResult = res["model"]
    bp = model.best_params
    outputs = res["outputs"]

    print("\n================ SYNCHRONIZACE HODIN A LED ================")
    print(f"Skutečné FPS: {clock.fps_true:.3f} fps (kontejner: {clock.fps_container:.2f} fps, drift: {clock.clock_drift_ppm:+.1f} ppm)")
    print(f"Chyba hodin (LP pásmo): ±{clock.a_uncertainty_ms:.3f} ms | P95 překročení: {clock.p95_interval_violation_ms:.3f} ms | Max: {clock.max_interval_violation_ms:.3f} ms")
    print(f"Shodné hrany: {clock.n_inliers}/{len(clock.matched_edges)} (nulové překročení: {clock.n_consistent_zero_violation})")
    print(f"Přesnost klasifikace LED: {clock.classification_accuracy * 100:.2f} %")
    print("Matice záměn LED (řádky = log, sloupce = video):")
    print(format_confusion_matrix_text(clock.confusion_matrix))

    print("\n================ IDENTIFIKOVANÝ MODEL =====================")
    print(f"Vybraný model: {model.selected_name} (val RMSE = {model.models[model.selected_name].val_rmse:.4f}, R² = {model.models[model.selected_name].full_r2:.4f})")
    print(f"  tau = {bp.tau_s * 1e3:.2f} ms | wn = {bp.wn_rads:.1f} rad/s | zeta = {bp.zeta:.3f}")
    print(f"  Vmax = {bp.vmax:.2f} | Amax = {bp.amax:.1f} | backlash = {bp.backlash:.4f} | gain = {bp.gain:.4f}")
    print()
    print(format_recommendations_text(model))
    print(f"\nVýstupy uloženy do: {out_dir}")
    print(f"  JSON : {outputs['json']}")
    print(f"  CSV  : {outputs['csv']}")
    print(f"  HTML : {outputs['html']}")

    if args.gui:
        from actid_video.gui import show_results_window
        show_results_window(outputs["html"], outputs["result"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
