"""
Video frame reader, LED ROI auto-detector, 8-class HSV/RGB LED classifier,
DP sequence alignment, and interval-based Master clock + rolling-shutter synchronizer.

Key properties:
- Never trusts container FPS metadata (handles Sony a6300 HFR/S&Q playback speed mismatch
  and crystal clock drift).
- Two-pass LED classification: physics-based HSV/RGB initial pass -> DP alignment ->
  learned prototypes/thresholds from interior high-confidence log segments -> confusion matrix.
- Interval LP (Chebyshev center + L1 slack fallback) for t_master = a + b * t_video so clock
  error stays well below 1 ms across a full 3-minute run.
- Rolling shutter correction: t(k, y) = a_frame0 + b * t_video(k) + (y / H) * t_readout.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy.optimize import linprog

from .actid_parser import ActidRun, LedEdge
from .plan_loader import LED_NAMES

LED_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(LED_NAMES)}
N_LED_CLASSES = len(LED_NAMES)

# Ideal HSV hue targets in OpenCV [0, 180) scale for saturated classes
_HUE_TARGETS_CV: dict[str, float] = {
    "red": 0.0,
    "yellow": 30.0,
    "green": 60.0,
    "cyan": 90.0,
    "blue": 120.0,
    "magenta": 150.0,
}

# Ideal normalized RGB directions for saturated classes
_RGB_TARGETS: dict[str, np.ndarray] = {
    "red": np.array([1.0, 0.0, 0.0]),
    "yellow": np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0),
    "green": np.array([0.0, 1.0, 0.0]),
    "cyan": np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0),
    "blue": np.array([0.0, 0.0, 1.0]),
    "magenta": np.array([1.0, 0.0, 1.0]) / math.sqrt(2.0),
}


@dataclass
class VideoMeta:
    """Metadata read from the video container (nominal only; true FPS comes from LED sync)."""

    path: str
    width: int
    height: int
    fps_container: float
    frame_count_est: int
    backend: str = "opencv"


@dataclass
class LedRoi:
    """Square/rectangular ROI around the Master RGB LED."""

    x: float
    y: float
    radius: int = 12

    def bounds(self, width: int, height: int) -> tuple[int, int, int, int]:
        r = max(2, int(self.radius))
        x0 = max(0, int(round(self.x)) - r)
        y0 = max(0, int(round(self.y)) - r)
        x1 = min(width, int(round(self.x)) + r + 1)
        y1 = min(height, int(round(self.y)) + r + 1)
        return x0, y0, x1, y1


@dataclass
class MatchedEdge:
    """One LED transition matched between video frames [frame_lo, frame_hi] and Master log."""

    log_edge_idx: int
    t_led_master_s: float
    led_prev: str
    led_next: str
    frame_lo: int
    frame_hi: int
    t_vid_lo_s: float
    t_vid_hi_s: float
    inferred_log: bool = False
    inlier: bool = True
    center_residual_ms: float = 0.0
    interval_violation_ms: float = 0.0


@dataclass
class ClockSyncResult:
    """Complete LED classification and clock synchronization output."""

    a_led_s: float
    a_frame0_s: float
    b_scale: float
    fps_container: float
    fps_true: float
    clock_drift_ppm: float
    t_readout_s: float
    led_y_px: float
    frame_height: int
    n_frames: int
    t_video_s: np.ndarray
    t_master_led_s: np.ndarray
    led_features: np.ndarray  # shape (N, 6): R, G, B, H_cv, S_norm, V_norm
    led_pred_pass1: np.ndarray
    led_pred: np.ndarray
    led_expected: np.ndarray  # log class at each frame (-1 outside run)
    confusion_matrix: np.ndarray  # shape (8, 8): rows=true(log), cols=pred(video)
    classification_accuracy: float
    matched_edges: list[MatchedEdge]
    n_inliers: int
    n_consistent_zero_violation: int
    rms_center_residual_ms: float
    max_interval_violation_ms: float
    p95_interval_violation_ms: float
    a_uncertainty_ms: float
    b_uncertainty_ppm: float
    learned_thresholds: dict[str, Any] = field(default_factory=dict)

    def frame_time_at_y(self, t_video_s: np.ndarray | float, y_px: np.ndarray | float) -> np.ndarray | float:
        """Convert video timestamp(s) to Master time at image row y_px (rolling shutter corrected)."""
        frac_y = np.asarray(y_px, dtype=np.float64) / max(1.0, float(self.frame_height))
        t_m = self.a_frame0_s + self.b_scale * np.asarray(t_video_s, dtype=np.float64) + frac_y * self.t_readout_s
        if np.ndim(t_video_s) == 0 and np.ndim(y_px) == 0:
            return float(t_m)
        return t_m


def probe_video(path: str | Path) -> VideoMeta:
    """Inspect video resolution, nominal container FPS, and estimated frame count."""
    p = str(path)
    cap = cv2.VideoCapture(p)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {p}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 100.0
        n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return VideoMeta(path=p, width=width, height=height, fps_container=fps, frame_count_est=max(0, n_est))
    finally:
        cap.release()


def read_frame_at(path: str | Path, frame_idx: int = 0) -> np.ndarray:
    """Read a single BGR frame from the video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {path}")
    try:
        if frame_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame {frame_idx} from {path}")
        return frame
    finally:
        cap.release()


def extract_led_patch_feature(patch_bgr: np.ndarray) -> np.ndarray:
    """
    Extract robust 6-element LED feature [R, G, B, H_cv, S_norm, V_norm] from a small BGR patch.

    Handles both clean synthetic LEDs and overexposed real-camera LEDs whose core clips
    to white while the surrounding halo preserves chromaticity.
    """
    if patch_bgr.size == 0:
        return np.zeros(6, dtype=np.float32)

    rgb = patch_bgr[:, :, ::-1].astype(np.float32) / 255.0
    v_pix = np.max(rgb, axis=2)
    c_min = np.min(rgb, axis=2)
    delta = v_pix - c_min
    s_pix = np.where(v_pix > 1e-4, delta / np.maximum(v_pix, 1e-4), 0.0)

    # Peak brightness (95th percentile resists single hot pixels)
    v_peak = float(np.percentile(v_pix, 95))
    bright_mask = v_pix >= max(0.25 * v_peak, v_peak - 0.25)

    # Check if there is a bright non-clipped halo with strong saturation
    non_clipped = bright_mask & (v_pix < 0.97)
    halo_colored = non_clipped & (s_pix > 0.25) & (v_pix > 0.20)

    if int(np.count_nonzero(halo_colored)) >= 4 and float(np.percentile(s_pix[non_clipped], 85)) > 0.35:
        # Use saturation*brightness-weighted mean of colored halo pixels for hue/RGB
        w = (s_pix[halo_colored] * v_pix[halo_colored])[:, None]
        w_sum = float(np.sum(w))
        if w_sum > 1e-6:
            rgb_eff = np.sum(rgb[halo_colored] * w, axis=0) / w_sum
        else:
            rgb_eff = np.mean(rgb[bright_mask], axis=0)
        # Keep peak V from the LED core so brightness reflects LED on/off accurately
        max_c = float(np.max(rgb_eff))
        if max_c > 1e-5:
            rgb_eff = rgb_eff * (v_peak / max_c)
    else:
        # Either truly white, off, or cleanly exposed (not clipped)
        pix_sel = rgb[bright_mask]
        if pix_sel.size == 0:
            rgb_eff = np.mean(rgb.reshape(-1, 3), axis=0)
        else:
            rgb_eff = np.mean(pix_sel, axis=0)

    rgb_eff = np.clip(rgb_eff, 0.0, 1.0)
    bgr_u8 = np.uint8(np.round(rgb_eff[::-1] * 255.0)).reshape(1, 1, 3)
    hsv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2HSV)[0, 0]
    h_cv = float(hsv[0])  # [0, 180)
    s_norm = float(hsv[1]) / 255.0
    v_norm = float(v_peak)
    return np.array([rgb_eff[0], rgb_eff[1], rgb_eff[2], h_cv, s_norm, v_norm], dtype=np.float32)


def auto_detect_led_roi(
    video_path: str | Path,
    max_scan_frames: int = 2000,
    downsample: int = 4,
    roi_radius: int = 12,
) -> LedRoi:
    """
    Automatically locate the Master RGB LED in the video by searching for a compact
    bright spot exhibiting rapid on/off & color modulation (such as the 5 white sync flashes).
    """
    meta = probe_video(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    ds = max(1, int(downsample))
    sw = max(16, meta.width // ds)
    sh = max(16, meta.height // ds)
    n_scan = min(max_scan_frames, max(200, meta.frame_count_est or max_scan_frames))

    # Accumulate brightness & color statistics across scan window (subsampled every 2 frames)
    step = 2 if n_scan > 600 else 1
    v_stack: list[np.ndarray] = []
    sat_max = np.zeros((sh, sw), dtype=np.float32)
    v_max = np.zeros((sh, sw), dtype=np.float32)
    v_min = np.ones((sh, sw), dtype=np.float32)

    try:
        idx = 0
        while idx < n_scan:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % step == 0:
                small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                v = np.max(small, axis=2)
                cmin = np.min(small, axis=2)
                s = np.where(v > 0.15, (v - cmin) / np.maximum(v, 1e-4), 0.0)
                v_max = np.maximum(v_max, v)
                v_min = np.minimum(v_min, v)
                sat_max = np.maximum(sat_max, s * v)
                v_stack.append(v)
            idx += 1
    finally:
        cap.release()

    if len(v_stack) < 10:
        return LedRoi(x=meta.width * 0.5, y=meta.height * 0.5, radius=roi_radius)

    arr = np.stack(v_stack, axis=0)  # (T, sh, sw)
    v_range = v_max - v_min
    # Count crisp brightness transitions (blinks) per pixel
    dv = np.abs(np.diff(arr, axis=0))
    blink_score = np.sum(dv > 0.30, axis=0).astype(np.float32)

    # LED has high dynamic range, multiple crisp transitions, and high color saturation at some point
    # (or pure white blinks if only sync was scanned)
    score = v_range * (1.0 + 2.0 * sat_max) * np.minimum(blink_score, 40.0)
    # Suppress border artifacts
    if sh > 6 and sw > 6:
        score[:2, :] = 0
        score[-2:, :] = 0
        score[:, :2] = 0
        score[:, -2:] = 0

    best_flat = int(np.argmax(score))
    by, bx = divmod(best_flat, sw)

    # Refine centroid locally within 3x3 neighborhood on score map
    y0, y1 = max(0, by - 2), min(sh, by + 3)
    x0, x1 = max(0, bx - 2), min(sw, bx + 3)
    sub = score[y0:y1, x0:x1]
    s_sum = float(np.sum(sub))
    if s_sum > 1e-6:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        cy = float(np.sum(yy * sub) / s_sum)
        cx = float(np.sum(xx * sub) / s_sum)
    else:
        cx, cy = float(bx), float(by)

    return LedRoi(x=(cx + 0.5) * ds, y=(cy + 0.5) * ds, radius=roi_radius)


def classify_led_pass1(features: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """
    Initial physics-based 8-class LED classification from per-frame features [R,G,B,H_cv,S,V].

    Automatically adapts the off/on brightness threshold from the video's own V distribution.
    """
    n = features.shape[0]
    preds = np.zeros(n, dtype=np.int32)
    if n == 0:
        return preds, {}

    v = features[:, 5]
    s = features[:, 4]
    h = features[:, 3]

    v_low = float(np.percentile(v, 5))
    v_high = float(np.percentile(v, 95))
    if v_high - v_low < 0.10:
        v_off_thr = max(0.18, v_low + 0.10)
    else:
        # Midpoint biased slightly lower so dim colored frames aren't misclassified as off
        v_off_thr = v_low + 0.32 * (v_high - v_low)
    s_white_thr = 0.28

    hue_names = ["red", "yellow", "green", "cyan", "blue", "magenta"]
    hue_centers = np.array([_HUE_TARGETS_CV[k] for k in hue_names], dtype=np.float32)
    hue_class_ids = np.array([LED_TO_IDX[k] for k in hue_names], dtype=np.int32)

    on_mask = v >= v_off_thr
    white_mask = on_mask & (s < s_white_thr)
    color_mask = on_mask & (~white_mask)

    preds[white_mask] = LED_TO_IDX["white"]

    if np.any(color_mask):
        hc = h[color_mask][:, None]  # (K, 1)
        # Circular distance on [0, 180)
        diff = np.abs(hc - hue_centers[None, :])
        diff = np.minimum(diff, 180.0 - diff)
        best = np.argmin(diff, axis=1)
        preds[color_mask] = hue_class_ids[best]

    return preds, {"v_off_thr": v_off_thr, "s_white_thr": s_white_thr, "v_low": v_low, "v_high": v_high}


def _compress_runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """Compress integer label sequence into list of (label, start_idx, end_idx_inclusive)."""
    n = int(labels.size)
    if n == 0:
        return []
    changes = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes - 1, [n - 1]))
    return [(int(labels[s]), int(s), int(e)) for s, e in zip(starts, ends)]


def _dp_align_runs(
    log_colors: list[int],
    log_durations_s: list[float],
    vid_runs: list[tuple[int, int, int]],
) -> list[tuple[int, int]]:
    """
    Semi-global Needleman-Wunsch alignment between log LED states and video color runs.

    - Free leading/trailing video runs (camera starts before ACTID and stops after).
    - Resilient to missing short states (e.g. 20 ms PRBS / 25 ms sine half-wave at low fps)
      and spurious 1-frame transitional colors on edges.
    Returns list of matched (log_idx, vid_run_idx) pairs in strictly increasing order.
    """
    m = len(log_colors)
    r = len(vid_runs)
    if m == 0 or r == 0:
        return []

    # Distinctive rare colors get higher match bonus so alignment locks cleanly
    color_bonus = {
        LED_TO_IDX["white"]: 5.0,
        LED_TO_IDX["magenta"]: 5.0,
        LED_TO_IDX["yellow"]: 4.0,
        LED_TO_IDX["cyan"]: 4.0,
        LED_TO_IDX["blue"]: 3.0,
        LED_TO_IDX["green"]: 2.5,
        LED_TO_IDX["red"]: 2.5,
        LED_TO_IDX["off"]: 2.5,
    }

    # Precompute deletion cost of a log state (short states are cheaper to miss)
    log_del = np.zeros(m, dtype=np.float32)
    for i, dur in enumerate(log_durations_s):
        if dur < 0.035:
            log_del[i] = 0.6
        elif dur < 0.070:
            log_del[i] = 1.2
        elif dur < 0.180:
            log_del[i] = 2.2
        else:
            log_del[i] = 3.2

    # Precompute insertion cost of a spurious video run (1-frame edge glitch is cheap to skip)
    vid_ins = np.zeros(r, dtype=np.float32)
    for j, (_, s, e) in enumerate(vid_runs):
        length = e - s + 1
        if length == 1:
            vid_ins[j] = 0.4
        elif length == 2:
            vid_ins[j] = 1.0
        else:
            vid_ins[j] = 2.5

    # DP table: dp[i, j] = best score aligning log[:i] with vid[:j]
    # Semi-global on video: free start (dp[0, j] = 0) and free end (max over j at dp[m, j],
    # or also allow partial log truncation at end if video stopped early).
    dp = np.full((m + 1, r + 1), -1e9, dtype=np.float32)
    bt = np.zeros((m + 1, r + 1), dtype=np.uint8)  # 1=diag, 2=up(skip log), 3=left(skip vid)

    dp[0, :] = 0.0
    for i in range(1, m + 1):
        dp[i, 0] = dp[i - 1, 0] - log_del[i - 1]
        bt[i, 0] = 2

    vid_c = np.array([vr[0] for vr in vid_runs], dtype=np.int32)
    vid_len = np.array([vr[2] - vr[1] + 1 for vr in vid_runs], dtype=np.int32)

    for i in range(1, m + 1):
        lc = log_colors[i - 1]
        del_c = log_del[i - 1]
        bonus = color_bonus.get(lc, 2.5)
        prev_row = dp[i - 1]
        cur_row = dp[i]
        cur_bt = bt[i]

        # Vectorized diagonal + up candidates across j = 1..r
        match_scores = np.where(vid_c == lc, bonus, -4.0).astype(np.float32)
        # Small extra preference for multi-frame runs matching non-tiny log states
        if log_durations_s[i - 1] >= 0.08:
            match_scores = np.where((vid_c == lc) & (vid_len >= 2), match_scores + 0.5, match_scores)

        diag_vals = prev_row[:-1] + match_scores
        up_vals = prev_row[1:] - del_c

        use_diag = diag_vals >= up_vals
        best_du = np.where(use_diag, diag_vals, up_vals)
        bt_du = np.where(use_diag, 1, 2).astype(np.uint8)

        # Sequential left relaxation (skipping video runs)
        val_left = cur_row[0]
        for j in range(1, r + 1):
            cand_left = val_left - vid_ins[j - 1]
            cand_du = best_du[j - 1]
            if cand_left > cand_du:
                val_left = cand_left
                cur_row[j] = cand_left
                cur_bt[j] = 3
            else:
                val_left = cand_du
                cur_row[j] = cand_du
                cur_bt[j] = bt_du[j - 1]

    # Pick best ending point: prefer full log match (row m), but also check last column
    # in case the video ended slightly before the ACTID program finished.
    best_j_full = int(np.argmax(dp[m, :]))
    best_score = float(dp[m, best_j_full])
    end_i, end_j = m, best_j_full

    best_i_trunc = int(np.argmax(dp[:, r]))
    if float(dp[best_i_trunc, r]) > best_score:
        end_i, end_j = best_i_trunc, r

    # Backtrack
    pairs: list[tuple[int, int]] = []
    i, j = end_i, end_j
    while i > 0 and j > 0:
        move = int(bt[i, j])
        if move == 1:
            if log_colors[i - 1] == vid_runs[j - 1][0]:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        elif move == 3:
            j -= 1
        else:
            break
    pairs.reverse()
    return pairs


def _extract_matched_edges_from_alignment(
    edges: list[LedEdge],
    vid_runs: list[tuple[int, int, int]],
    pairs: list[tuple[int, int]],
    t_video_s: np.ndarray,
) -> list[MatchedEdge]:
    """Convert aligned (log_state, video_run) pairs into frame-bracketed transition edges."""
    matched: list[MatchedEdge] = []
    for k in range(1, len(pairs)):
        li_prev, vj_prev = pairs[k - 1]
        li_cur, vj_cur = pairs[k]
        # Require consecutive log states so the transition is genuinely a single edge!
        if li_cur != li_prev + 1:
            continue
        # Allow at most 1 transitional mixed-color frame/run between the two runs
        if vj_cur - vj_prev > 2:
            continue
        f_lo = vid_runs[vj_prev][2]  # last frame cleanly in previous state
        f_hi = vid_runs[vj_cur][1]   # first frame cleanly in next state
        if f_hi <= f_lo or (f_hi - f_lo) > 3:
            continue
        e = edges[li_cur]
        matched.append(
            MatchedEdge(
                log_edge_idx=li_cur,
                t_led_master_s=float(e.t_led_s),
                led_prev=edges[li_prev].led,
                led_next=e.led,
                frame_lo=int(f_lo),
                frame_hi=int(f_hi),
                t_vid_lo_s=float(t_video_s[f_lo]),
                t_vid_hi_s=float(t_video_s[f_hi]),
                inferred_log=bool(e.inferred),
            )
        )
    return matched


def _ransac_linear_clock(
    t_vid_mid: np.ndarray,
    t_master: np.ndarray,
    dt_vid_frame: float,
    n_iter: int = 800,
    seed: int = 42,
) -> tuple[float, float, np.ndarray]:
    """Robust RANSAC fit for t_master = a + b * t_vid_mid."""
    n = t_vid_mid.size
    if n < 2:
        raise ValueError(f"Need at least 2 matched LED edges for clock sync, got {n}")

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(n, dtype=bool)
    best_score = -1.0
    best_a, best_b = 0.0, 1.0

    # First evaluate simple endpoints + pairs
    pairs_to_try: list[tuple[int, int]] = [(0, n - 1)]
    if n <= 30:
        for i in range(n):
            for j in range(i + 1, n):
                pairs_to_try.append((i, j))
    else:
        for _ in range(n_iter):
            i = int(rng.integers(0, n))
            j = int(rng.integers(0, n))
            if i != j:
                pairs_to_try.append((i, j))

    for i, j in pairs_to_try:
        dx = t_vid_mid[j] - t_vid_mid[i]
        if abs(dx) < 0.05:
            continue
        b = (t_master[j] - t_master[i]) / dx
        # True fps must be physically plausible (e.g. 10..500 fps => b in [0.05, 10])
        if b <= 0.05 or b > 10.0:
            continue
        a = t_master[i] - b * t_vid_mid[i]
        res = np.abs(a + b * t_vid_mid - t_master)
        # Inlier tolerance: 2.0 true frame intervals (in Master seconds), minimum 15 ms
        tol = max(0.015, 2.0 * b * dt_vid_frame)
        inl = res <= tol
        cnt = int(np.count_nonzero(inl))
        if cnt > 0:
            # Break ties by lower median residual
            sc = cnt - float(np.mean(res[inl])) / tol
            if sc > best_score:
                best_score = sc
                best_inliers = inl
                best_a, best_b = float(a), float(b)

    if int(np.count_nonzero(best_inliers)) >= 2:
        x = t_vid_mid[best_inliers]
        y = t_master[best_inliers]
        A = np.column_stack([np.ones_like(x), x])
        sol, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        best_a, best_b = float(sol[0]), float(sol[1])
        tol = max(0.012, 1.8 * best_b * dt_vid_frame)
        best_inliers = np.abs(best_a + best_b * t_vid_mid - t_master) <= tol

    return best_a, best_b, best_inliers


def _fit_interval_clock_lp(
    t_lo: np.ndarray,
    t_hi: np.ndarray,
    t_master: np.ndarray,
    a_init: float,
    b_init: float,
) -> tuple[float, float, np.ndarray, float, float]:
    """
    Interval-constrained Linear Program for t_master = a + b * t_video.

    Every edge i requires:
        a + b * t_lo[i] <= t_master[i] <= a + b * t_hi[i]

    Step 1: Solve L1-slack LP to find minimum total interval violation and identify
            consistent edges.
    Step 2: On the consistent edge subset, maximize the interior margin m
            (Chebyshev center of the feasible polytope) and compute the polytope
            width (delta_a, delta_b) as rigorous clock uncertainty!
    """
    n = t_master.size
    if n < 2:
        return a_init, b_init, np.ones(n, dtype=bool), 5.0, 100.0

    # Center x around its mean for numerical conditioning!
    t_mid = 0.5 * (t_lo + t_hi)
    x_mean = float(np.mean(t_mid))
    xl = t_lo - x_mean
    xh = t_hi - x_mean
    # Parameterize: y = a_c + b * (x - x_mean), where a = a_c - b * x_mean
    a_c_init = a_init + b_init * x_mean

    # Step 1: L1-slack LP on all edges
    # Variables: [a_c, b, s_lo_0..s_lo_{n-1}, s_hi_0..s_hi_{n-1}]
    # Constraints:
    #   a_c + b * xl_i - s_lo_i <= y_i
    #  -a_c - b * xh_i - s_hi_i <= -y_i
    from scipy.sparse import lil_matrix

    n_vars = 2 + 2 * n
    c = np.zeros(n_vars, dtype=np.float64)
    c[2:] = 1.0

    A_ub = lil_matrix((2 * n, n_vars), dtype=np.float64)
    b_ub = np.zeros(2 * n, dtype=np.float64)
    for i in range(n):
        # a_c + b * xl_i - s_lo_i <= y_i
        A_ub[i, 0] = 1.0
        A_ub[i, 1] = xl[i]
        A_ub[i, 2 + i] = -1.0
        b_ub[i] = t_master[i]
        # -a_c - b * xh_i - s_hi_i <= -y_i
        A_ub[n + i, 0] = -1.0
        A_ub[n + i, 1] = -xh[i]
        A_ub[n + i, 2 + n + i] = -1.0
        b_ub[n + i] = -t_master[i]

    bounds = [(None, None), (0.01, 20.0)] + [(0.0, None)] * (2 * n)
    res1 = linprog(c, A_ub=A_ub.tocsc(), b_ub=b_ub, bounds=bounds, method="highs")

    if not res1.success:
        return a_init, b_init, np.ones(n, dtype=bool), 5.0, 100.0

    a_c1 = float(res1.x[0])
    b1 = float(res1.x[1])
    slacks = res1.x[2 : 2 + n] + res1.x[2 + n :]

    # Consistent inliers: edges with zero or sub-0.5ms slack (or < 1.5 ms if shutter/jitter exists)
    inliers = slacks <= 0.0005
    if int(np.count_nonzero(inliers)) < max(4, int(0.5 * n)):
        inliers = slacks <= 0.002
    if int(np.count_nonzero(inliers)) < 2:
        inliers = np.ones(n, dtype=bool)

    # Step 2: Chebyshev center on inliers
    # Variables: [a_c, b, m], maximize m (minimize -m)
    #   a_c + b * xl_i + m <= y_i
    #  -a_c - b * xh_i + m <= -y_i
    idx_in = np.flatnonzero(inliers)
    ni = idx_in.size
    A_ch = np.zeros((2 * ni, 3), dtype=np.float64)
    b_ch = np.zeros(2 * ni, dtype=np.float64)
    A_ch[:ni, 0] = 1.0
    A_ch[:ni, 1] = xl[idx_in]
    A_ch[:ni, 2] = 1.0
    b_ch[:ni] = t_master[idx_in]

    A_ch[ni:, 0] = -1.0
    A_ch[ni:, 1] = -xh[idx_in]
    A_ch[ni:, 2] = 1.0
    b_ch[ni:] = -t_master[idx_in]

    res2 = linprog(
        c=np.array([0.0, 0.0, -1.0]),
        A_ub=A_ch,
        b_ub=b_ch,
        bounds=[(None, None), (0.01, 20.0), (-0.05, 0.05)],
        method="highs",
    )

    if res2.success:
        a_c_best = float(res2.x[0])
        b_best = float(res2.x[1])
        margin = float(res2.x[2])
    else:
        a_c_best, b_best, margin = a_c1, b1, -float(np.max(slacks[idx_in]))

    # Step 3: Polytope width for rigorous uncertainty estimate
    # Allow epsilon = max(0, -margin) + 1e-6 so polytope is non-empty
    eps = max(0.0, -margin) + 1e-6
    A_poly = np.zeros((2 * ni, 2), dtype=np.float64)
    b_poly = np.zeros(2 * ni, dtype=np.float64)
    A_poly[:ni, 0] = 1.0
    A_poly[:ni, 1] = xl[idx_in]
    b_poly[:ni] = t_master[idx_in] + eps
    A_poly[ni:, 0] = -1.0
    A_poly[ni:, 1] = -xh[idx_in]
    b_poly[ni:] = -t_master[idx_in] + eps

    def _ext(vec: list[float]) -> float | None:
        r = linprog(c=np.array(vec), A_ub=A_poly, b_ub=b_poly, bounds=[(None, None), (0.01, 20.0)], method="highs")
        return float(r.fun) if r.success else None

    a_min = _ext([1.0, 0.0])
    a_max_neg = _ext([-1.0, 0.0])
    b_min = _ext([0.0, 1.0])
    b_max_neg = _ext([0.0, -1.0])

    if a_min is not None and a_max_neg is not None:
        a_unc_ms = 0.5 * ((-a_max_neg) - a_min) * 1e3
    else:
        a_unc_ms = 0.5 * float(np.median(t_hi - t_lo)) * b_best * 1e3

    if b_min is not None and b_max_neg is not None and b_best > 0:
        b_unc_ppm = 0.5 * ((-b_max_neg) - b_min) / b_best * 1e6
    else:
        b_unc_ppm = 50.0

    a_best = a_c_best - b_best * x_mean
    return float(a_best), float(b_best), inliers, float(max(0.0, a_unc_ms)), float(max(0.0, b_unc_ppm))


def _learn_and_reclassify_led(
    features: np.ndarray,
    t_video_s: np.ndarray,
    a_led: float,
    b_scale: float,
    run: ActidRun,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict[str, Any]]:
    """
    Pass 2: Learn class prototypes/thresholds from interior high-confidence frames
    where the log guarantees the LED color, then reclassify all frames and compute
    the 8x8 confusion matrix.
    """
    n = features.shape[0]
    t_master = a_led + b_scale * t_video_s
    dt_frame_master = float(np.median(np.diff(t_master))) if n > 1 else 0.01

    edges = run.edges
    edge_t = np.array([e.t_led_s for e in edges], dtype=np.float64)
    edge_c = np.array([LED_TO_IDX.get(e.led, 0) for e in edges], dtype=np.int32)

    expected = np.full(n, -1, dtype=np.int32)
    interior = np.zeros(n, dtype=bool)
    margin_s = max(0.012, 2.2 * dt_frame_master)

    if edge_t.size > 0:
        pos = np.searchsorted(edge_t, t_master, side="right") - 1
        in_run = (pos >= 0) & (t_master <= run.t_end_s)
        expected[in_run] = edge_c[pos[in_run]]

        # Distance to nearest LED transition
        dist_prev = np.where(pos >= 0, t_master - edge_t[np.clip(pos, 0, edge_t.size - 1)], np.inf)
        next_idx = np.clip(pos + 1, 0, edge_t.size - 1)
        dist_next = np.where(pos + 1 < edge_t.size, edge_t[next_idx] - t_master, run.t_end_s - t_master)
        interior = in_run & (dist_prev >= margin_s) & (dist_next >= margin_s)

    # Build RGB + S + V feature space for prototype learning
    # feat_vec = [R, G, B, S, V]
    f5 = np.column_stack([features[:, 0:3], features[:, 4:6]]).astype(np.float64)
    v_col = features[:, 5].astype(np.float64)
    s_col = features[:, 4].astype(np.float64)

    # Learn V_off threshold from interior "off" vs interior "on" frames
    off_mask = interior & (expected == LED_TO_IDX["off"])
    on_mask = interior & (expected > LED_TO_IDX["off"])
    white_mask = interior & (expected == LED_TO_IDX["white"])
    color_mask = interior & (expected >= LED_TO_IDX["blue"])

    v_off_thr = float(np.percentile(v_col, 5) + 0.30 * (np.percentile(v_col, 95) - np.percentile(v_col, 5)))
    if np.count_nonzero(off_mask) >= 5 and np.count_nonzero(on_mask) >= 10:
        v_off_hi = float(np.percentile(v_col[off_mask], 95))
        v_on_lo = float(np.percentile(v_col[on_mask], 5))
        v_off_thr = 0.5 * (v_off_hi + v_on_lo)

    s_white_thr = 0.28
    if np.count_nonzero(white_mask) >= 5 and np.count_nonzero(color_mask) >= 10:
        s_w_hi = float(np.percentile(s_col[white_mask], 95))
        s_c_lo = float(np.percentile(s_col[color_mask], 5))
        s_white_thr = 0.5 * (s_w_hi + s_c_lo)

    # Learn normalized RGB centroids for each colored class present in interior frames
    centroids: dict[int, np.ndarray] = {}
    learned_counts: dict[str, int] = {}
    for cname in ("blue", "green", "red", "yellow", "cyan", "magenta"):
        cid = LED_TO_IDX[cname]
        cm = interior & (expected == cid)
        cnt = int(np.count_nonzero(cm))
        learned_counts[cname] = cnt
        if cnt >= 4:
            rgb_m = np.median(f5[cm, :3], axis=0)
            nrm = float(np.linalg.norm(rgb_m))
            centroids[cid] = rgb_m / max(nrm, 1e-6)
        else:
            centroids[cid] = _RGB_TARGETS[cname].copy()

    # Classify all frames using learned thresholds + learned chromaticity prototypes
    preds = np.zeros(n, dtype=np.int32)
    is_on = v_col >= v_off_thr
    is_white = is_on & (s_col < s_white_thr)
    is_color = is_on & (~is_white)

    preds[is_white] = LED_TO_IDX["white"]

    if np.any(is_color):
        rgb_c = f5[is_color, :3]
        norms = np.linalg.norm(rgb_c, axis=1, keepdims=True)
        rgb_u = rgb_c / np.maximum(norms, 1e-6)
        cids = list(centroids.keys())
        mat = np.stack([centroids[cid] for cid in cids], axis=0)  # (6, 3)
        # Cosine similarity (highest wins)
        sims = rgb_u @ mat.T
        best = np.argmax(sims, axis=1)
        cid_arr = np.array(cids, dtype=np.int32)
        preds[is_color] = cid_arr[best]

    # Confusion matrix on interior frames (rows=true log class, cols=predicted video class)
    cm = np.zeros((N_LED_CLASSES, N_LED_CLASSES), dtype=np.int64)
    int_idx = np.flatnonzero(interior)
    for k in int_idx:
        cm[expected[k], preds[k]] += 1

    total_int = int(cm.sum())
    acc = float(np.trace(cm) / total_int) if total_int > 0 else 0.0

    info = {
        "v_off_thr": round(v_off_thr, 4),
        "s_white_thr": round(s_white_thr, 4),
        "interior_frames": total_int,
        "learned_class_frames": learned_counts,
        "centroids_rgb": {LED_NAMES[k]: [round(float(x), 4) for x in v] for k, v in centroids.items()},
    }
    return preds, expected, cm, acc, info


def synchronize_clock_from_led_features(
    led_features: np.ndarray,
    t_video_s: np.ndarray,
    fps_container: float,
    frame_height: int,
    led_y_px: float,
    run: ActidRun,
    t_readout_s: float = 0.0045,
) -> ClockSyncResult:
    """
    Full two-pass LED classification, DP sequence alignment, and interval LP clock sync.
    """
    n_frames = led_features.shape[0]
    if n_frames < 5:
        raise ValueError("Video has too few frames for LED synchronization.")
    if len(run.edges) < 3:
        raise ValueError("ACTID log has too few LED edges for synchronization.")

    dt_vid_frame = float(np.median(np.diff(t_video_s))) if n_frames > 1 else (1.0 / max(1.0, fps_container))

    # Build log color sequence & state durations
    log_colors = [LED_TO_IDX.get(e.led, 0) for e in run.edges]
    log_durs: list[float] = []
    for i, e in enumerate(run.edges):
        t_next = run.edges[i + 1].t_led_s if i + 1 < len(run.edges) else run.t_end_s
        log_durs.append(max(0.0, t_next - e.t_led_s))

    # --- PASS 1: initial classification + DP alignment + RANSAC ---
    pred1, _ = classify_led_pass1(led_features)
    runs1 = _compress_runs(pred1)
    pairs1 = _dp_align_runs(log_colors, log_durs, runs1)
    edges1 = _extract_matched_edges_from_alignment(run.edges, runs1, pairs1, t_video_s)

    if len(edges1) < 2:
        raise RuntimeError(
            f"LED sequence alignment failed (only {len(edges1)} transitions matched out of {len(run.edges)} log edges). "
            "Check the LED ROI position and make sure the LED is not clipped or occluded."
        )

    t_mid1 = np.array([0.5 * (e.t_vid_lo_s + e.t_vid_hi_s) for e in edges1], dtype=np.float64)
    t_mas1 = np.array([e.t_led_master_s for e in edges1], dtype=np.float64)
    a1, b1, inl1 = _ransac_linear_clock(t_mid1, t_mas1, dt_vid_frame)

    # --- PASS 2: supervised prototype learning + re-classification + DP + Interval LP ---
    pred2, expected2, cm2, acc2, learned_info = _learn_and_reclassify_led(
        led_features, t_video_s, a1, b1, run
    )
    runs2 = _compress_runs(pred2)
    pairs2 = _dp_align_runs(log_colors, log_durs, runs2)
    edges2 = _extract_matched_edges_from_alignment(run.edges, runs2, pairs2, t_video_s)

    # Use Pass 2 edges if alignment succeeded at least as well as Pass 1
    use_edges = edges2 if len(edges2) >= max(2, int(0.7 * len(edges1))) else edges1
    use_pred = pred2 if len(edges2) >= max(2, int(0.7 * len(edges1))) else pred1

    # Prefer observed (non-inferred) edges for the clock LP when enough exist
    obs_edges = [e for e in use_edges if not e.inferred_log]
    fit_edges = obs_edges if len(obs_edges) >= 10 else use_edges

    t_lo = np.array([e.t_vid_lo_s for e in fit_edges], dtype=np.float64)
    t_hi = np.array([e.t_vid_hi_s for e in fit_edges], dtype=np.float64)
    t_mas = np.array([e.t_led_master_s for e in fit_edges], dtype=np.float64)

    # Pre-filter gross outliers with RANSAC before LP
    a_r, b_r, inl_r = _ransac_linear_clock(0.5 * (t_lo + t_hi), t_mas, dt_vid_frame)
    r_idx = np.flatnonzero(inl_r)

    a_led, b_scale, lp_inl, a_unc_ms, b_unc_ppm = _fit_interval_clock_lp(
        t_lo[r_idx], t_hi[r_idx], t_mas[r_idx], a_r, b_r
    )

    # Recompute Pass 2 confusion matrix with the final exact LP clock!
    pred_final, expected_final, cm_final, acc_final, learned_info = _learn_and_reclassify_led(
        led_features, t_video_s, a_led, b_scale, run
    )
    if acc_final < acc2 - 0.05:
        pred_final, expected_final, cm_final, acc_final = use_pred, expected2, cm2, acc2

    # Evaluate residuals on ALL matched edges
    center_res_list: list[float] = []
    viol_list: list[float] = []
    n_inliers = 0
    n_zero_viol = 0
    dt_true_ms = b_scale * dt_vid_frame * 1e3

    for e in use_edges:
        tm_lo = a_led + b_scale * e.t_vid_lo_s
        tm_hi = a_led + b_scale * e.t_vid_hi_s
        tm_mid = 0.5 * (tm_lo + tm_hi)
        c_res_ms = (e.t_led_master_s - tm_mid) * 1e3
        if e.t_led_master_s < tm_lo:
            viol_ms = (tm_lo - e.t_led_master_s) * 1e3
        elif e.t_led_master_s > tm_hi:
            viol_ms = (e.t_led_master_s - tm_hi) * 1e3
        else:
            viol_ms = 0.0
        e.center_residual_ms = float(c_res_ms)
        e.interval_violation_ms = float(viol_ms)
        e.inlier = abs(c_res_ms) <= max(12.0, 1.8 * dt_true_ms) and viol_ms <= max(3.0, 0.5 * dt_true_ms)
        if e.inlier:
            n_inliers += 1
            center_res_list.append(c_res_ms)
            viol_list.append(viol_ms)
            if viol_ms <= 0.05:
                n_zero_viol += 1

    rms_center = float(np.sqrt(np.mean(np.square(center_res_list)))) if center_res_list else 0.0
    max_viol = float(np.max(viol_list)) if viol_list else 0.0
    p95_viol = float(np.percentile(viol_list, 95)) if viol_list else 0.0

    # Rolling shutter: a_led = a_frame0 + (y_led / H) * t_readout
    a_frame0_s = a_led - (float(led_y_px) / max(1.0, float(frame_height))) * float(t_readout_s)
    fps_true = 1.0 / (b_scale * dt_vid_frame) if b_scale * dt_vid_frame > 0 else fps_container
    # Clock drift relative to nearest standard integer/nominal fps or container fps
    nearest_std = min([24.0, 25.0, 30.0, 50.0, 60.0, 100.0, 120.0], key=lambda f: abs(f - fps_true))
    drift_ref = nearest_std if abs(fps_true - nearest_std) / nearest_std < 0.02 else fps_container
    drift_ppm = (fps_true - drift_ref) / drift_ref * 1e6

    return ClockSyncResult(
        a_led_s=float(a_led),
        a_frame0_s=float(a_frame0_s),
        b_scale=float(b_scale),
        fps_container=float(fps_container),
        fps_true=float(fps_true),
        clock_drift_ppm=float(drift_ppm),
        t_readout_s=float(t_readout_s),
        led_y_px=float(led_y_px),
        frame_height=int(frame_height),
        n_frames=int(n_frames),
        t_video_s=t_video_s,
        t_master_led_s=a_led + b_scale * t_video_s,
        led_features=led_features,
        led_pred_pass1=pred1,
        led_pred=pred_final,
        led_expected=expected_final,
        confusion_matrix=cm_final,
        classification_accuracy=float(acc_final),
        matched_edges=use_edges,
        n_inliers=int(n_inliers),
        n_consistent_zero_violation=int(n_zero_viol),
        rms_center_residual_ms=rms_center,
        max_interval_violation_ms=max_viol,
        p95_interval_violation_ms=p95_viol,
        a_uncertainty_ms=float(a_unc_ms),
        b_uncertainty_ppm=float(b_unc_ppm),
        learned_thresholds=learned_info,
    )


def estimate_readout_from_led_target_delay(
    y_led: float,
    y_target: float,
    frame_height: int,
    t_delay_obs_s: float,
    t_delay_ref_s: float,
) -> float | None:
    """
    Optional helper to estimate rolling shutter readout time from two targets or LED-target
    measurements at different vertical positions y.
    """
    dy_frac = (y_target - y_led) / max(1.0, float(frame_height))
    if abs(dy_frac) < 0.15:
        return None
    t_ro = (t_delay_obs_s - t_delay_ref_s) / dy_frac
    return float(np.clip(t_ro, 0.0, 0.020))


def scan_video_led_and_callbacks(
    video_path: str | Path,
    led_roi: LedRoi,
    frame_callback: Callable[[int, np.ndarray], None] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    max_frames: int | None = None,
) -> tuple[VideoMeta, np.ndarray, np.ndarray]:
    """
    Single sequential pass through the video extracting LED patch features and
    optionally invoking frame_callback(frame_idx, frame_bgr) for target tracking.

    Returns (meta, t_video_s, led_features).
    """
    meta = probe_video(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    x0, y0, x1, y1 = led_roi.bounds(meta.width, meta.height)
    n_cap = meta.frame_count_est if meta.frame_count_est > 0 else 1000
    if max_frames is not None:
        n_cap = min(n_cap, max_frames)

    feats: list[np.ndarray] = []
    pts_list: list[float] = []
    use_pts = True

    idx = 0
    try:
        while True:
            if max_frames is not None and idx >= max_frames:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if idx == 0:
                pts_list.append(0.0 if not math.isfinite(pos_msec) else pos_msec * 1e-3)
            else:
                if not math.isfinite(pos_msec) or (pos_msec * 1e-3) <= pts_list[-1] - 1e-6:
                    use_pts = False
                pts_list.append(pos_msec * 1e-3)

            patch = frame[y0:y1, x0:x1]
            feats.append(extract_led_patch_feature(patch))

            if frame_callback is not None:
                frame_callback(idx, frame)

            idx += 1
            if progress_callback is not None and (idx % 200 == 0 or idx == n_cap):
                progress_callback(idx, max(n_cap, idx))
    finally:
        cap.release()

    n = len(feats)
    if n == 0:
        raise RuntimeError(f"Video contained 0 readable frames: {video_path}")

    # Prefer strictly monotonic uniform frame index / fps_container if OpenCV POS_MSEC is jittery
    t_uniform = np.arange(n, dtype=np.float64) / meta.fps_container
    if use_pts and n > 2:
        pts_arr = np.asarray(pts_list, dtype=np.float64) - pts_list[0]
        diffs = np.diff(pts_arr)
        med_d = float(np.median(diffs))
        if med_d > 0.0 and float(np.std(diffs)) < 0.05 * med_d and float(np.min(diffs)) > 0.0:
            t_video_s = pts_arr
        else:
            t_video_s = t_uniform
    else:
        t_video_s = t_uniform

    led_features = np.stack(feats, axis=0) if n > 0 else np.zeros((0, 6), dtype=np.float32)
    return meta, t_video_s, led_features
