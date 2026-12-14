"""
Sub-pixel black/white quadrant target tracker, reference-target shake subtraction,
and mechanical angle extraction (trajectory circle/ellipse fit + direct quadrant
orientation, with automatic cross-check).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares

from .led_sync import LedRoi


@dataclass
class TargetSpec:
    """Initial specification of one quadrant target clicked in frame 0."""

    name: str
    x: float
    y: float
    radius: int = 20
    role: str = "moving"  # "moving" or "reference"


@dataclass
class SetupConfig:
    """Persistent ROI & geometry setup saved to JSON so re-runs need no clicking."""

    led_roi: LedRoi
    moving_targets: list[TargetSpec]
    ref_targets: list[TargetSpec] = field(default_factory=list)
    mount: str = "nozzle"  # "nozzle" | "servo" | "clamp"
    angle_source: str = "auto"  # "auto" | "trajectory" | "orientation"
    t_readout_ms: float = 4.5
    search_margin_px: int = 40
    min_quality: float = 0.32
    clamp_geom: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "led_roi": asdict(self.led_roi),
            "moving_targets": [asdict(t) for t in self.moving_targets],
            "ref_targets": [asdict(t) for t in self.ref_targets],
            "mount": self.mount,
            "angle_source": self.angle_source,
            "t_readout_ms": float(self.t_readout_ms),
            "search_margin_px": int(self.search_margin_px),
            "min_quality": float(self.min_quality),
            "clamp_geom": dict(self.clamp_geom),
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SetupConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        led = LedRoi(**data["led_roi"])
        mov = [TargetSpec(**t) for t in data.get("moving_targets", [])]
        ref = [TargetSpec(**t) for t in data.get("ref_targets", [])]
        return cls(
            led_roi=led,
            moving_targets=mov,
            ref_targets=ref,
            mount=str(data.get("mount", "nozzle")),
            angle_source=str(data.get("angle_source", "auto")),
            t_readout_ms=float(data.get("t_readout_ms", 4.5)),
            search_margin_px=int(data.get("search_margin_px", 40)),
            min_quality=float(data.get("min_quality", 0.32)),
            clamp_geom=dict(data.get("clamp_geom", {})),
        )


@dataclass
class TrackSeries:
    """Per-frame sub-pixel tracking output for one target."""

    spec: TargetSpec
    x: np.ndarray
    y: np.ndarray
    orient_rad: np.ndarray
    quality: np.ndarray
    sharpness: np.ndarray
    valid: np.ndarray


@dataclass
class AngleExtractionResult:
    """Angle time series extracted from tracked moving & reference targets."""

    angle_deg: np.ndarray           # Primary angle in axis physical unit (nozzle deg, or clamp deg)
    angle_raw_deg: np.ndarray       # Measured mechanical angle of the tracked part (deg)
    angle_traj_deg: np.ndarray | None
    angle_orient_deg: np.ndarray | None
    valid: np.ndarray
    target_y_px: np.ndarray         # Moving target row y per frame (for rolling shutter!)
    x_rel_px: np.ndarray            # Reference-subtracted moving target x
    y_rel_px: np.ndarray            # Reference-subtracted moving target y
    primary_source: str             # "trajectory" or "orientation"
    mount: str                      # "nozzle" | "servo" | "clamp"
    geometry_model: str             # "circle" | "ellipse" | "on_axis" | "none"
    pivot_xy_px: tuple[float, float] | None
    radius_px: float | None
    ellipse_axes_px: tuple[float, float] | None
    trajectory_rms_px: float | None
    comparison_rms_deg: float | None
    comparison_gain_ratio: float | None
    warnings: list[str] = field(default_factory=list)


def _measure_quadrant_orientation_and_quality(
    gray_f32: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
) -> tuple[float, float, float]:
    """
    Measure quadrant disc orientation (rad, modulo pi), normalized quadrant quality [0..1],
    and edge sharpness inside an annulus [0.22*R, 0.85*R] centered at (cx, cy).
    """
    h, w = gray_f32.shape
    r_out = max(4.0, 0.85 * radius)
    r_in = max(1.5, 0.22 * radius)

    x0 = max(0, int(math.floor(cx - r_out - 1)))
    x1 = min(w, int(math.ceil(cx + r_out + 2)))
    y0 = max(0, int(math.floor(cy - r_out - 1)))
    y1 = min(h, int(math.ceil(cy + r_out + 2)))
    if x1 - x0 < 5 or y1 - y0 < 5:
        return float("nan"), 0.0, 0.0

    patch = gray_f32[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = xx.astype(np.float64) - cx
    dy = yy.astype(np.float64) - cy
    rr = np.hypot(dx, dy)
    mask = (rr >= r_in) & (rr <= r_out)
    n_pix = int(np.count_nonzero(mask))
    if n_pix < 12:
        return float("nan"), 0.0, 0.0

    vals = patch[mask].astype(np.float64)
    mean_v = float(np.mean(vals))
    centered = vals - mean_v
    std_v = float(np.std(centered))
    if std_v < 4.0:
        return float("nan"), 0.0, 0.0

    phi = np.arctan2(dy[mask], dx[mask])
    # Radial weight tapers smoothly near inner/outer annulus edges to suppress aliasing
    r_mid = 0.5 * (r_in + r_out)
    r_half = max(1.0, 0.5 * (r_out - r_in))
    wr = np.clip(1.0 - 0.5 * np.square((rr[mask] - r_mid) / r_half), 0.2, 1.0)

    c2 = float(np.sum(wr * centered * np.cos(2.0 * phi)))
    s2 = float(np.sum(wr * centered * np.sin(2.0 * phi)))

    # For I(phi) = mu + A * sign(sin(2*(phi - theta))):
    #   sin(2*(phi - theta)) = sin(2*phi)*cos(2*theta) - cos(2*phi)*sin(2*theta)
    #   => s2 ~ +cos(2*theta), c2 ~ -sin(2*theta)
    #   => 2*theta = atan2(-c2, s2)
    theta = 0.5 * math.atan2(-c2, s2)

    # Ideal template correlation (invariant to contrast scaling)
    ideal = np.sign(np.sin(2.0 * (phi - theta)))
    num = float(np.sum(wr * centered * ideal))
    den = math.sqrt(float(np.sum(wr * np.square(centered))) * float(np.sum(wr * np.square(ideal))))
    quality = max(0.0, min(1.0, abs(num) / max(den, 1e-9)))

    # Sharpness: normalized gradient energy inside patch relative to dynamic range
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    contrast = float(np.percentile(vals, 95) - np.percentile(vals, 5))
    sharpness = float(np.percentile(grad_mag[mask], 90)) / max(contrast, 10.0)

    return float(theta), float(quality), float(sharpness)


def detect_quadrant_target_in_patch(
    gray_u8: np.ndarray,
    pred_x: float,
    pred_y: float,
    radius: int,
    search_margin: int = 36,
    min_quality: float = 0.32,
) -> tuple[float, float, float, float, float, bool]:
    """
    Locate a black/white quadrant target center with sub-pixel accuracy and its orientation.

    Algorithm:
    1. Crop local search ROI around (pred_x, pred_y).
    2. Compute Gaussian-smoothed Hessian saddle response: S = I_xy^2 - I_xx * I_yy
       (peaks sharply right at the black/white X-crossing).
    3. Weight by mild Gaussian prior near (pred_x, pred_y) when multiple candidates exist,
       take top candidate(s) and verify quadrant correlation.
    4. Refine center to sub-pixel precision using cv2.cornerSubPix (exact gradient
       orthogonality at X-junctions) + verify quadrant fit quality.
    5. Compute orientation via 2nd angular Fourier harmonic.

    Returns: (x, y, orient_rad, quality, sharpness, valid)
    """
    h, w = gray_u8.shape
    r = max(6, int(radius))
    margin = max(r + 6, int(search_margin))

    x0 = max(0, int(round(pred_x)) - margin)
    y0 = max(0, int(round(pred_y)) - margin)
    x1 = min(w, int(round(pred_x)) + margin + 1)
    y1 = min(h, int(round(pred_y)) + margin + 1)
    if (x1 - x0) < max(12, r) or (y1 - y0) < max(12, r):
        return float("nan"), float("nan"), float("nan"), 0.0, 0.0, False

    roi_u8 = gray_u8[y0:y1, x0:x1]
    roi_f = roi_u8.astype(np.float32)

    # Smooth at scale proportional to target radius to make the X-crossing a clean saddle
    sigma = max(1.2, min(6.0, 0.22 * r))
    ksize = int(2 * round(2.5 * sigma) + 1)
    blurred = cv2.GaussianBlur(roi_f, (ksize, ksize), sigma)

    # Second derivatives (Hessian)
    ixx = cv2.Sobel(blurred, cv2.CV_32F, 2, 0, ksize=3)
    iyy = cv2.Sobel(blurred, cv2.CV_32F, 0, 2, ksize=3)
    ixy = cv2.Sobel(blurred, cv2.CV_32F, 1, 1, ksize=3)

    # Negative Hessian determinant = I_xy^2 - I_xx*I_yy > 0 at saddle points!
    saddle = np.maximum(0.0, ixy * ixy - ixx * iyy)

    # Exclude ROI border where target cannot fit
    pad = max(3, min(r // 2, (roi_f.shape[0] - 4) // 2, (roi_f.shape[1] - 4) // 2))
    if pad > 0:
        saddle[:pad, :] = 0.0
        saddle[-pad:, :] = 0.0
        saddle[:, :pad] = 0.0
        saddle[:, -pad:] = 0.0

    # Find top local maxima of saddle response (up to 3 candidates)
    dil = cv2.dilate(saddle, np.ones((5, 5), np.uint8))
    max_val = float(np.max(saddle))
    if max_val <= 1e-3:
        return float("nan"), float("nan"), float("nan"), 0.0, 0.0, False

    local_max = (saddle == dil) & (saddle >= 0.25 * max_val)
    ys, xs = np.nonzero(local_max)
    if xs.size == 0:
        by, bx = divmod(int(np.argmax(saddle)), saddle.shape[1])
        cands = [(float(bx), float(by), float(saddle[by, bx]))]
    else:
        scores = saddle[ys, xs]
        order = np.argsort(-scores)[:4]
        cands = [(float(xs[i]), float(ys[i]), float(scores[i])) for i in order]

    # Pick candidate with best combination of quadrant correlation and proximity to prediction
    best_res = None
    best_comb = -1.0
    sub_win = max(3, min(11, int(round(0.45 * r))))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)

    for cx_loc, cy_loc, s_val in cands:
        # Sub-pixel refinement with cornerSubPix inside roi_u8
        pt = np.array([[[cx_loc, cy_loc]]], dtype=np.float32)
        try:
            ref_pt = cv2.cornerSubPix(roi_u8, pt, (sub_win, sub_win), (-1, -1), criteria)
            rx_loc = float(ref_pt[0, 0, 0])
            ry_loc = float(ref_pt[0, 0, 1])
        except cv2.error:
            rx_loc, ry_loc = cx_loc, cy_loc

        # Reject if cornerSubPix drifted unreasonably far from saddle peak
        if math.hypot(rx_loc - cx_loc, ry_loc - cy_loc) > max(3.0, 0.35 * r):
            rx_loc, ry_loc = cx_loc, cy_loc

        gx = x0 + rx_loc
        gy = y0 + ry_loc
        theta, qual, sharp = _measure_quadrant_orientation_and_quality(roi_f, rx_loc, ry_loc, float(r))
        if not math.isfinite(theta):
            continue

        dist = math.hypot(gx - pred_x, gy - pred_y)
        dist_weight = math.exp(-0.5 * (dist / max(10.0, 0.75 * margin)) ** 2)
        comb = qual * (0.4 + 0.6 * dist_weight) * (0.5 + 0.5 * (s_val / max_val))
        if comb > best_comb:
            best_comb = comb
            best_res = (gx, gy, theta, qual, sharp)
        # Fast path: if the strongest saddle peak already has very high quadrant correlation near prediction, accept!
        if qual >= 0.75 and dist < 0.6 * margin:
            break

    if best_res is None:
        return float("nan"), float("nan"), float("nan"), 0.0, 0.0, False

    gx, gy, theta, qual, sharp = best_res
    is_valid = bool(qual >= min_quality and sharp >= 0.08)
    if not is_valid:
        return float("nan"), float("nan"), float("nan"), float(qual), float(sharp), False
    return float(gx), float(gy), float(theta), float(qual), float(sharp), True


class MultiTargetTracker:
    """
    Stateful streaming tracker for multiple quadrant targets (moving + reference)
    designed to run inside a single sequential video decode pass.
    """

    def __init__(self, specs: list[TargetSpec], n_frames_hint: int = 1024,
                 search_margin_px: int = 40, min_quality: float = 0.32):
        self.specs = list(specs)
        self.search_margin_px = int(search_margin_px)
        self.min_quality = float(min_quality)
        cap = max(16, int(n_frames_hint))
        self._cap = cap
        self._count = 0

        nt = len(self.specs)
        self._x = np.full((nt, cap), np.nan, dtype=np.float64)
        self._y = np.full((nt, cap), np.nan, dtype=np.float64)
        self._theta = np.full((nt, cap), np.nan, dtype=np.float64)
        self._qual = np.zeros((nt, cap), dtype=np.float32)
        self._sharp = np.zeros((nt, cap), dtype=np.float32)
        self._valid = np.zeros((nt, cap), dtype=bool)

        self._last_xy: list[tuple[float, float]] = [(s.x, s.y) for s in self.specs]
        self._vel_xy: list[tuple[float, float]] = [(0.0, 0.0) for _ in self.specs]
        self._lost_streak: list[int] = [0 for _ in self.specs]

    def _ensure_capacity(self, idx: int) -> None:
        if idx < self._cap:
            return
        new_cap = max(idx + 1, int(self._cap * 1.5) + 256)
        nt = len(self.specs)

        def _grow(arr: np.ndarray, fill: Any) -> np.ndarray:
            out = np.full((nt, new_cap), fill, dtype=arr.dtype)
            out[:, : self._cap] = arr
            return out

        self._x = _grow(self._x, np.nan)
        self._y = _grow(self._y, np.nan)
        self._theta = _grow(self._theta, np.nan)
        self._qual = _grow(self._qual, 0.0)
        self._sharp = _grow(self._sharp, 0.0)
        self._valid = _grow(self._valid, False)
        self._cap = new_cap

    def process_frame(self, frame_idx: int, frame_bgr: np.ndarray) -> None:
        self._ensure_capacity(frame_idx)
        self._count = max(self._count, frame_idx + 1)
        if not self.specs:
            return

        h, w = frame_bgr.shape[:2]

        for ti, spec in enumerate(self.specs):
            lx, ly = self._last_xy[ti]
            vx, vy = self._vel_xy[ti]
            # Constant-velocity prediction dampened when lost
            damp = 0.5 if self._lost_streak[ti] == 0 else 0.0
            px = float(np.clip(lx + damp * vx, 0.0, w - 1.0))
            py = float(np.clip(ly + damp * vy, 0.0, h - 1.0))

            # Expand search window moderately if target was briefly lost (e.g. fast slew blur)
            extra = min(3, self._lost_streak[ti]) * 18
            margin = self.search_margin_px + extra

            # Crop only the small local BGR patch before BGR->GRAY (5x faster on 1080p!)
            pad_crop = max(spec.radius + 8, margin + 4)
            cx0 = max(0, int(round(px)) - pad_crop)
            cy0 = max(0, int(round(py)) - pad_crop)
            cx1 = min(w, int(round(px)) + pad_crop + 1)
            cy1 = min(h, int(round(py)) + pad_crop + 1)
            gray_crop = cv2.cvtColor(frame_bgr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2GRAY)

            gx_loc, gy_loc, th, q, sh, ok = detect_quadrant_target_in_patch(
                gray_crop, px - cx0, py - cy0, spec.radius, search_margin=margin, min_quality=self.min_quality
            )
            gx = gx_loc + cx0 if ok else float("nan")
            gy = gy_loc + cy0 if ok else float("nan")

            # If lost for several frames, also try re-acquiring around the initial frame-0 location
            if not ok and self._lost_streak[ti] >= 2:
                re_margin = int(self.search_margin_px * 1.8)
                rcx0 = max(0, int(round(spec.x)) - re_margin - 4)
                rcy0 = max(0, int(round(spec.y)) - re_margin - 4)
                rcx1 = min(w, int(round(spec.x)) + re_margin + 5)
                rcy1 = min(h, int(round(spec.y)) + re_margin + 5)
                rgray = cv2.cvtColor(frame_bgr[rcy0:rcy1, rcx0:rcx1], cv2.COLOR_BGR2GRAY)
                gx_loc, gy_loc, th, q, sh, ok = detect_quadrant_target_in_patch(
                    rgray, spec.x - rcx0, spec.y - rcy0, spec.radius,
                    search_margin=re_margin, min_quality=self.min_quality,
                )
                gx = gx_loc + rcx0 if ok else float("nan")
                gy = gy_loc + rcy0 if ok else float("nan")

            self._x[ti, frame_idx] = gx
            self._y[ti, frame_idx] = gy
            self._theta[ti, frame_idx] = th
            self._qual[ti, frame_idx] = q
            self._sharp[ti, frame_idx] = sh
            self._valid[ti, frame_idx] = ok

            if ok:
                if self._lost_streak[ti] == 0 and frame_idx > 0:
                    self._vel_xy[ti] = (gx - lx, gy - ly)
                else:
                    self._vel_xy[ti] = (0.0, 0.0)
                self._last_xy[ti] = (gx, gy)
                self._lost_streak[ti] = 0
            else:
                self._lost_streak[ti] += 1
                self._vel_xy[ti] = (0.0, 0.0)

    def finalize(self) -> list[TrackSeries]:
        n = self._count
        results: list[TrackSeries] = []
        for ti, spec in enumerate(self.specs):
            th = self._theta[ti, :n].copy()
            ok = self._valid[ti, :n].copy()
            # Unwrap orientation modulo pi on valid samples!
            idx_ok = np.flatnonzero(ok & np.isfinite(th))
            if idx_ok.size >= 2:
                th_unwrapped = np.unwrap(2.0 * th[idx_ok]) * 0.5
                th[idx_ok] = th_unwrapped
            results.append(
                TrackSeries(
                    spec=spec,
                    x=self._x[ti, :n].copy(),
                    y=self._y[ti, :n].copy(),
                    orient_rad=th,
                    quality=self._qual[ti, :n].copy(),
                    sharpness=self._sharp[ti, :n].copy(),
                    valid=ok,
                )
            )
        return results


def _fit_circle(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """
    Robust algebraic + nonlinear least-squares circle fit (xc, yc, R, rms_px).
    """
    xm, ym = float(np.mean(x)), float(np.mean(y))
    u = x - xm
    v = y - ym
    # Algebraic Kasa initial guess
    A = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
    b = u * u + v * v
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    xc0 = xm + float(sol[0])
    yc0 = ym + float(sol[1])
    r0 = float(np.mean(np.hypot(x - xc0, y - yc0)))
    r0 = max(1.0, r0)

    def _res(p: np.ndarray) -> np.ndarray:
        return np.hypot(x - p[0], y - p[1]) - p[2]

    opt = least_squares(_res, x0=np.array([xc0, yc0, r0]), loss="soft_l1", f_scale=0.5)
    xc, yc, rad = float(opt.x[0]), float(opt.x[1]), float(abs(opt.x[2]))
    rms = float(np.sqrt(np.mean(np.square(np.hypot(x - xc, y - yc) - rad))))
    return xc, yc, rad, rms


def _fit_ellipse_from_circle(
    x: np.ndarray,
    y: np.ndarray,
    xc0: float,
    yc0: float,
    r0: float,
) -> tuple[float, float, float, float, float, float] | None:
    """
    Fit an ellipse (xc, yc, a, b, tilt_rad, rms_px) initialized from a circle fit.
    Returns None if degenerate or poorly conditioned.
    """
    def _res(p: np.ndarray) -> np.ndarray:
        xc, yc, a, b, psi = p
        dx = x - xc
        dy = y - yc
        cp, sp = math.cos(psi), math.sin(psi)
        u = dx * cp + dy * sp
        v = -dx * sp + dy * cp
        # Algebraic Sampson-like radial distance approximation
        ell = np.hypot(u / max(a, 1e-3), v / max(b, 1e-3))
        return (ell - 1.0) * math.sqrt(max(a * b, 1.0))

    try:
        opt = least_squares(
            _res,
            x0=np.array([xc0, yc0, r0, r0 * 0.98, 0.0]),
            bounds=(
                [xc0 - 0.5 * r0, yc0 - 0.5 * r0, 0.4 * r0, 0.4 * r0, -math.pi],
                [xc0 + 0.5 * r0, yc0 + 0.5 * r0, 2.0 * r0, 2.0 * r0, math.pi],
            ),
            loss="soft_l1",
            f_scale=0.5,
            max_nfev=300,
        )
    except Exception:
        return None

    xc, yc, a, b, psi = [float(v) for v in opt.x]
    if a < 10.0 or b < 10.0:
        return None
    ratio = min(a, b) / max(a, b)
    if ratio < 0.5:
        return None
    rms = float(np.sqrt(np.mean(np.square(_res(opt.x)))))
    return xc, yc, a, b, psi, rms


def _align_angle_sign_and_zero(
    angle_deg: np.ndarray,
    valid: np.ndarray,
    u_cmd: np.ndarray | None,
) -> tuple[np.ndarray, float, float]:
    """
    Zero-center angle_deg using neutral command frames (|u| < 0.02) and orient sign
    so positive command u > 0 corresponds to positive angle.
    Returns (aligned_deg, zero_offset_deg, sign_used).
    """
    out = angle_deg.copy()
    ok = valid & np.isfinite(out)
    if int(np.count_nonzero(ok)) < 3:
        return out, 0.0, 1.0

    # Zero offset from neutral frames (or first 50 valid frames if u_cmd unavailable)
    if u_cmd is not None and u_cmd.size == out.size:
        neutral = ok & (np.abs(u_cmd) < 0.02)
        if int(np.count_nonzero(neutral)) >= 10:
            zero_off = float(np.median(out[neutral]))
        else:
            zero_off = float(np.median(out[ok][: min(50, int(np.count_nonzero(ok)))]))
    else:
        zero_off = float(np.median(out[ok][: min(50, int(np.count_nonzero(ok)))]))

    out = out - zero_off

    sign = 1.0
    if u_cmd is not None and u_cmd.size == out.size:
        active = ok & (np.abs(u_cmd) > 0.15)
        if int(np.count_nonzero(active)) >= 10:
            corr = float(np.dot(out[active], u_cmd[active]))
            if corr < 0.0:
                sign = -1.0
                out = -out

    return out, zero_off, sign


def extract_axis_angle(
    moving_tracks: list[TrackSeries],
    ref_tracks: list[TrackSeries],
    u_cmd: np.ndarray | None = None,
    group_arr: np.ndarray | None = None,
    mount: str = "nozzle",
    tvc_ratio: float = 2.0,
    angle_source: str = "auto",
) -> AngleExtractionResult:
    """
    Combine moving & reference target tracks into the calibrated axis angle time series.

    1. Subtracts reference target translation (and rotation if available) to reject tripod shake.
    2. Computes Method (a): trajectory circle/ellipse fit -> atan2 angle (scale-free!).
    3. Computes Method (b): direct quadrant disc rotation angle.
    4. Cross-checks (a) vs (b) and emits a warning if they disagree.
    5. Converts between servo angle and nozzle angle according to `mount` and `tvc_ratio`.
    """
    if not moving_tracks:
        raise ValueError("At least one moving target track is required.")

    mov = moving_tracks[0]
    n = mov.x.size
    warnings: list[str] = []

    x_rel = mov.x.copy()
    y_rel = mov.y.copy()
    th_rel = mov.orient_rad.copy()
    valid = mov.valid.copy() & np.isfinite(x_rel) & np.isfinite(y_rel)
    target_y = mov.y.copy()
    # Fill NaN target_y with nominal y so rolling shutter timestamp stays finite everywhere
    target_y = np.where(np.isfinite(target_y), target_y, float(mov.spec.y))

    # --- Subtract reference target motion (tripod shake) ---
    if ref_tracks:
        ref = ref_tracks[0]
        ref_ok = ref.valid & np.isfinite(ref.x) & np.isfinite(ref.y)
        if int(np.count_nonzero(ref_ok)) >= 5:
            x0_ref = float(np.median(ref.x[ref_ok][: min(50, int(np.count_nonzero(ref_ok)))]))
            y0_ref = float(np.median(ref.y[ref_ok][: min(50, int(np.count_nonzero(ref_ok)))]))
            dx_ref = ref.x - x0_ref
            dy_ref = ref.y - y0_ref

            # Reference rotation (either from 2 reference targets' baseline or ref target's own orientation)
            dth_ref = np.zeros(n, dtype=np.float64)
            if len(ref_tracks) >= 2:
                ref2 = ref_tracks[1]
                both_ok = ref_ok & ref2.valid & np.isfinite(ref2.x) & np.isfinite(ref2.y)
                if int(np.count_nonzero(both_ok)) >= 5:
                    ang_ref = np.arctan2(ref2.y - ref.y, ref2.x - ref.x)
                    ang_ref_u = ang_ref.copy()
                    b_idx = np.flatnonzero(both_ok)
                    ang_ref_u[b_idx] = np.unwrap(ang_ref[b_idx])
                    ang0 = float(np.median(ang_ref_u[b_idx[: min(50, b_idx.size)]]))
                    dth_ref = np.where(both_ok, ang_ref_u - ang0, 0.0)
            elif np.count_nonzero(ref_ok & np.isfinite(ref.orient_rad)) >= 5:
                r_idx = np.flatnonzero(ref_ok & np.isfinite(ref.orient_rad))
                th0_ref = float(np.median(ref.orient_rad[r_idx[: min(50, r_idx.size)]]))
                dth_ref = np.where(ref_ok & np.isfinite(ref.orient_rad), ref.orient_rad - th0_ref, 0.0)

            valid = valid & ref_ok
            # Rotate (x_mov - x_ref, y_mov - y_ref) back by -dth_ref around reference origin
            rx = x_rel - ref.x
            ry = y_rel - ref.y
            c_r = np.cos(-dth_ref)
            s_r = np.sin(-dth_ref)
            x_rel = x0_ref + rx * c_r - ry * s_r
            y_rel = y0_ref + rx * s_r + ry * c_r
            th_rel = th_rel - dth_ref
        else:
            warnings.append("Referenční terč byl ztracen na většině snímků – korekce otřesů stativu byla vynechána.")
    else:
        warnings.append("Nebyl zadán žádný referenční terč – případné otřesy stativu nejsou odečteny.")

    # Mask invalid frames cleanly to NaN (never fabricate!)
    x_rel = np.where(valid, x_rel, np.nan)
    y_rel = np.where(valid, y_rel, np.nan)
    th_rel = np.where(valid & np.isfinite(th_rel), th_rel, np.nan)

    # --- Method (b): Direct quadrant orientation angle ---
    orient_ok = valid & np.isfinite(th_rel)
    angle_orient_deg: np.ndarray | None = None
    if int(np.count_nonzero(orient_ok)) >= 10:
        angle_orient_deg, _, _ = _align_angle_sign_and_zero(np.degrees(th_rel), orient_ok, u_cmd)

    # --- Method (a): Trajectory circle / ellipse fit ---
    idx_valid = np.flatnonzero(valid)
    angle_traj_deg: np.ndarray | None = None
    geom_model = "none"
    pivot_xy: tuple[float, float] | None = None
    radius_px: float | None = None
    ellipse_axes: tuple[float, float] | None = None
    traj_rms_px: float | None = None

    if idx_valid.size >= 15:
        xv = x_rel[idx_valid]
        yv = y_rel[idx_valid]
        span_px = float(math.hypot(np.ptp(xv), np.ptp(yv)))

        if span_px < 4.0:
            geom_model = "on_axis"
            warnings.append(
                f"Dráha středu pohyblivého terče je jen {span_px:.2f} px (terč leží na ose otáčení) – "
                "úhel se určuje z natočení kvadrantů terče."
            )
        else:
            # Prefer ramp + step points for geometry fit (cleanest full-stroke arc), fall back to all valid
            if group_arr is not None and group_arr.size == n:
                fit_mask = valid & np.isin(group_arr, [1, 2])
                if int(np.count_nonzero(fit_mask)) < 40:
                    fit_mask = valid
            else:
                fit_mask = valid

            xf, yf = x_rel[fit_mask], y_rel[fit_mask]
            xc, yc, rad, rms_c = _fit_circle(xf, yf)

            # Compute total arc angular span
            phi_all = np.full(n, np.nan, dtype=np.float64)
            phi_v = np.unwrap(np.arctan2(yv - yc, xv - xc))
            phi_all[idx_valid] = phi_v
            arc_span_deg = float(np.degrees(np.ptp(phi_v)))

            # Sanity check: radius must be physically reasonable (not an almost-straight chord blowing up to infinity)
            if rad < 8.0 or rad > 1e5 or arc_span_deg < 0.5:
                geom_model = "degenerate_arc"
                warnings.append(
                    f"Fit kružnice trajektorie je špatně podmíněný (R={rad:.1f} px, rozsah {arc_span_deg:.2f}°); "
                    "použije se natočení terče."
                )
            else:
                geom_model = "circle"
                pivot_xy = (xc, yc)
                radius_px = rad
                traj_rms_px = rms_c

                # Test ellipse fit when arc span is large enough (> 20 deg) to resolve camera tilt
                if arc_span_deg >= 20.0:
                    ell = _fit_ellipse_from_circle(xf, yf, xc, yc, rad)
                    if ell is not None:
                        ex, ey, ea, eb, epsi, erms = ell
                        if erms < 0.72 * rms_c and (rms_c - erms) > 0.15:
                            geom_model = "ellipse"
                            pivot_xy = (ex, ey)
                            radius_px = 0.5 * (ea + eb)
                            ellipse_axes = (ea, eb)
                            traj_rms_px = erms
                            # Parametric ellipse angle
                            cp, sp = math.cos(epsi), math.sin(epsi)
                            dx_v = xv - ex
                            dy_v = yv - ey
                            u_e = (dx_v * cp + dy_v * sp) / ea
                            v_e = (-dx_v * sp + dy_v * cp) / eb
                            phi_v = np.unwrap(np.arctan2(v_e, u_e))
                            phi_all[idx_valid] = phi_v
                            warnings.append(
                                f"Detekován mírný náklon roviny pohybu vůči kameře (elipsa a={ea:.1f} px, b={eb:.1f} px, "
                                f"poměr {min(ea,eb)/max(ea,eb):.3f}) – použit eliptický fit trajektorie."
                            )

                angle_traj_deg, _, _ = _align_angle_sign_and_zero(np.degrees(phi_all), valid, u_cmd)

    # --- Compare Method (a) vs Method (b) ---
    comp_rms: float | None = None
    comp_ratio: float | None = None
    if angle_traj_deg is not None and angle_orient_deg is not None:
        both = valid & np.isfinite(angle_traj_deg) & np.isfinite(angle_orient_deg)
        if int(np.count_nonzero(both)) >= 15:
            a_t = angle_traj_deg[both]
            a_o = angle_orient_deg[both]
            diff = a_t - a_o
            comp_rms = float(np.sqrt(np.mean(np.square(diff))))
            den = float(np.dot(a_o, a_o))
            if den > 1e-3:
                comp_ratio = float(np.dot(a_t, a_o) / den)
            if comp_rms > 0.40 or (comp_ratio is not None and abs(comp_ratio - 1.0) > 0.06):
                warnings.append(
                    f"Rozdíl mezi úhlem z trajektorie kružnice a z natočení terče: RMS = {comp_rms:.2f}°, "
                    f"poměr zisku = {comp_ratio if comp_ratio is not None else float('nan'):.3f}. "
                    "Zkontrolujte kolmost kamery na rovinu pohybu, vzdálenost terče od osy a kvalitu ostření."
                )

    # --- Choose primary angle source ---
    if angle_source == "trajectory" and angle_traj_deg is not None:
        primary_source = "trajectory"
        raw_deg = angle_traj_deg
    elif angle_source == "orientation" and angle_orient_deg is not None:
        primary_source = "orientation"
        raw_deg = angle_orient_deg
    else:
        # "auto": on large arcs (high sagitta), circle/ellipse fit gives exact scale and low noise.
        # On small arcs (e.g. TVC +-5 deg, sagitta < 4 px), unconstrained 3-param circle radius has
        # curvature uncertainty of several %, whereas target quadrant orientation is scale-unbiased.
        # Fusing the low-noise trajectory waveform with the unbiased orientation scale gives both!
        if angle_traj_deg is not None and radius_px is not None and traj_rms_px is not None:
            traj_ang_noise_deg = math.degrees(traj_rms_px / max(radius_px, 1.0))
            if traj_ang_noise_deg < 0.25 and geom_model in ("circle", "ellipse"):
                used_fused = False
                if angle_orient_deg is not None and comp_ratio is not None and comp_ratio > 0.0:
                    both = valid & np.isfinite(angle_traj_deg) & np.isfinite(angle_orient_deg)
                    if int(np.count_nonzero(both)) >= 20:
                        a_t = angle_traj_deg[both]
                        a_o = angle_orient_deg[both]
                        span_o = float(np.percentile(a_o, 99) - np.percentile(a_o, 1))
                        sagitta_px = radius_px * (1.0 - math.cos(0.5 * math.radians(max(0.1, span_o))))
                        denom = float(np.std(a_t) * np.std(a_o))
                        r_corr = float(np.mean((a_t - np.mean(a_t)) * (a_o - np.mean(a_o))) / denom) if denom > 1e-9 else 0.0
                        if sagitta_px < 4.0 and r_corr > 0.985 and 0.65 < comp_ratio < 1.50:
                            # Calibrate small-arc trajectory radius using unbiased orientation scale
                            raw_deg = angle_traj_deg / comp_ratio
                            primary_source = "trajectory_orient_scaled"
                            used_fused = True
                if not used_fused:
                    primary_source = "trajectory"
                    raw_deg = angle_traj_deg
            elif angle_orient_deg is not None:
                primary_source = "orientation"
                raw_deg = angle_orient_deg
            else:
                primary_source = "trajectory"
                raw_deg = angle_traj_deg
        elif angle_orient_deg is not None:
            primary_source = "orientation"
            raw_deg = angle_orient_deg
        else:
            raise RuntimeError("Neither trajectory nor orientation angle could be extracted from target tracks.")

    # --- Apply mount ratio (servo vs nozzle) ---
    if mount == "servo" and tvc_ratio > 0.0:
        phys_deg = raw_deg / float(tvc_ratio)
    else:
        phys_deg = raw_deg.copy()

    return AngleExtractionResult(
        angle_deg=phys_deg,
        angle_raw_deg=raw_deg,
        angle_traj_deg=angle_traj_deg,
        angle_orient_deg=angle_orient_deg,
        valid=valid & np.isfinite(phys_deg),
        target_y_px=target_y,
        x_rel_px=x_rel,
        y_rel_px=y_rel,
        primary_source=primary_source,
        mount=mount,
        geometry_model=geom_model,
        pivot_xy_px=pivot_xy,
        radius_px=radius_px,
        ellipse_axes_px=ellipse_axes,
        trajectory_rms_px=traj_rms_px,
        comparison_rms_deg=comp_rms,
        comparison_gain_ratio=comp_ratio,
        warnings=warnings,
    )
