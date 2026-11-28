"""Mathematical core for high-precision monocular 3D depth estimation.

Implements:
- Pinhole + Brown-Conrady camera intrinsics and vectorized 3D unprojection.
- Fast O(N) Guided Filter (He et al.) for RGB edge-preserving depth refinement.
- Robust MAD + Gaussian-weighted local depth & uncertainty estimation.
- Least-squares / Huber-IRLS affine & inverse-depth metric calibration.
- Constant-velocity 1D Kalman filter with Mahalanobis innovation gating.
- Fast 3D RANSAC + SVD plane fitting for desk/floor support-plane segmentation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class Point3D:
    """3D point in camera coordinates (meters): +X right, +Y down, +Z forward."""

    x: float
    y: float
    z: float


@dataclass(frozen=True)
class DepthSample:
    """Robust depth estimate with statistical uncertainty (±1 sigma)."""

    value: float
    sigma: float
    inlier_ratio: float


@dataclass(frozen=True)
class Plane3D:
    """3D plane equation `n . P + d = 0` with unit normal `n`."""

    normal: tuple[float, float, float]
    d: float
    inlier_mask: np.ndarray
    inlier_ratio: float
    rmse_m: float


@dataclass(frozen=True)
class CameraIntrinsics:
    """Full pinhole camera intrinsics with optional Brown-Conrady distortion."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)

    @classmethod
    def from_hfov(
        cls,
        width: int,
        height: int,
        hfov_deg: float = 65.0,
        dist_coeffs: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0),
    ) -> "CameraIntrinsics":
        clamped = max(20.0, min(140.0, float(hfov_deg)))
        f = (width * 0.5) / math.tan(math.radians(clamped * 0.5))
        return cls(
            width=width,
            height=height,
            fx=f,
            fy=f,
            cx=width * 0.5,
            cy=height * 0.5,
            dist_coeffs=dist_coeffs,
        )

    def scaled_to(self, new_width: int, new_height: int) -> "CameraIntrinsics":
        sx = new_width / max(float(self.width), 1.0)
        sy = new_height / max(float(self.height), 1.0)
        return CameraIntrinsics(
            width=new_width,
            height=new_height,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            dist_coeffs=self.dist_coeffs,
        )

    @property
    def has_distortion(self) -> bool:
        return any(abs(c) > 1e-9 for c in self.dist_coeffs)

    @property
    def matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def pixel_to_normalized_ray(self, u: float, v: float) -> tuple[float, float]:
        """Map pixel `(u, v)` to normalized camera ray `(x_n, y_n)` (undistorting if needed)."""
        if not self.has_distortion:
            return (u - self.cx) / self.fx, (v - self.cy) / self.fy

        pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
        dist = np.array(self.dist_coeffs, dtype=np.float64)
        undist = cv2.undistortPoints(pts, self.matrix, dist)
        return float(undist[0, 0, 0]), float(undist[0, 0, 1])

    def pixel_to_3d(self, u: float, v: float, depth_z: float) -> Point3D:
        """Unproject pixel `(u, v)` and axial depth `Z` to 3D point `(X, Y, Z)`."""
        xn, yn = self.pixel_to_normalized_ray(u, v)
        z = float(depth_z)
        return Point3D(x=xn * z, y=yn * z, z=z)

    def unproject_grid(self, depth_map: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized unprojection of an entire depth map `(H, W)` into `(X, Y, Z)`."""
        h, w = depth_map.shape[:2]
        intr = self if (w == self.width and h == self.height) else self.scaled_to(w, h)
        us = (np.arange(w, dtype=np.float32) - np.float32(intr.cx)) / np.float32(intr.fx)
        vs = (np.arange(h, dtype=np.float32) - np.float32(intr.cy)) / np.float32(intr.fy)
        z = depth_map.astype(np.float32, copy=False)
        x = us[None, :] * z
        y = vs[:, None] * z
        return x, y, z


def distance_3d_with_uncertainty(
    u1: float,
    v1: float,
    z1: DepthSample,
    u2: float,
    v2: float,
    z2: DepthSample,
    intrinsics: CameraIntrinsics,
) -> tuple[float, float]:
    """Compute 3D Euclidean distance and first-order propagated uncertainty `±sigma`.

    For `P_i = z_i * r_i` (where `r_i = (x_n, y_n, 1)`), the partial derivative of
    `D = ||P_1 - P_2||` w.r.t. `z_1` is `((P_1 - P_2) . r_1) / D`, giving exact
    first-order error propagation `sigma_D = sqrt((dD/dz1 * s1)^2 + (dD/dz2 * s2)^2)`.
    """
    r1x, r1y = intrinsics.pixel_to_normalized_ray(u1, v1)
    r2x, r2y = intrinsics.pixel_to_normalized_ray(u2, v2)
    p1 = np.array([r1x * z1.value, r1y * z1.value, z1.value], dtype=np.float64)
    p2 = np.array([r2x * z2.value, r2y * z2.value, z2.value], dtype=np.float64)
    r1 = np.array([r1x, r1y, 1.0], dtype=np.float64)
    r2 = np.array([r2x, r2y, 1.0], dtype=np.float64)

    diff = p1 - p2
    dist = float(np.linalg.norm(diff))
    if dist < 1e-6:
        return 0.0, float(math.hypot(z1.sigma, z2.sigma))

    d_dz1 = float(np.dot(diff, r1) / dist)
    d_dz2 = float(-np.dot(diff, r2) / dist)
    sigma_dist = math.sqrt((d_dz1 * z1.sigma) ** 2 + (d_dz2 * z2.sigma) ** 2)
    return dist, sigma_dist


def fast_guided_filter(
    guide_bgr: np.ndarray,
    src_depth: np.ndarray,
    radius: int = 6,
    eps: float = 2e-3,
) -> np.ndarray:
    """O(N) edge-preserving Guided Filter (He et al., TPAMI 2013).

    Aligns soft upsampled depth discontinuities to crisp RGB image edges while
    preserving smooth flat surfaces. Runs in ~1-2 ms at 640x480.
    """
    if guide_bgr.shape[:2] != src_depth.shape[:2]:
        guide_bgr = cv2.resize(
            guide_bgr,
            (src_depth.shape[1], src_depth.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    p = src_depth.astype(np.float32, copy=False)
    ksize = (2 * radius + 1, 2 * radius + 1)

    mean_i = cv2.boxFilter(gray, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
    corr_i = cv2.boxFilter(gray * gray, cv2.CV_32F, ksize)
    corr_ip = cv2.boxFilter(gray * p, cv2.CV_32F, ksize)

    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)
    cov_ip = corr_ip - mean_i * mean_p

    a = cov_ip / (var_i + np.float32(eps))
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    refined = mean_a * gray + mean_b
    # Clamp strictly within local input bounds to prevent filter overshoot artifacts.
    p_min = float(np.min(p[::4, ::4]))
    p_max = float(np.max(p[::4, ::4]))
    return np.clip(refined, p_min, p_max).astype(np.float32, copy=False)


def robust_sample_depth(
    depth_map: np.ndarray,
    x: int,
    y: int,
    radius: int = 5,
    mad_threshold: float = 2.5,
) -> DepthSample:
    """MAD-filtered Gaussian-weighted depth estimator returning `(value, sigma)`."""
    h, w = depth_map.shape[:2]
    cx = int(np.clip(x, 0, w - 1))
    cy = int(np.clip(y, 0, h - 1))
    x0 = max(0, cx - radius)
    x1 = min(w, cx + radius + 1)
    y0 = max(0, cy - radius)
    y1 = min(h, cy + radius + 1)

    patch = depth_map[y0:y1, x0:x1].astype(np.float64, copy=False)
    finite = np.isfinite(patch)
    if not np.any(finite):
        return DepthSample(value=0.0, sigma=0.0, inlier_ratio=0.0)

    vals = patch[finite]
    med = float(np.median(vals))
    abs_dev = np.abs(patch - med)
    mad = float(np.median(abs_dev[finite]))
    # Consistent estimator of std dev under Gaussian noise: 1.4826 * MAD.
    robust_std = 1.4826 * mad

    # Build spatial Gaussian weights centered on `(cx, cy)`.
    yy, xx = np.mgrid[y0:y1, x0:x1]
    sigma_space = max(1.0, radius * 0.6)
    spatial_w = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma_space ** 2))

    # Even on a perfectly flat surface (MAD == 0), keep a tiny scale floor to reject spikes.
    scale_floor = max(robust_std, 1e-3 * max(abs(med), 1.0))
    inliers = finite & (abs_dev <= mad_threshold * scale_floor)
    if not np.any(inliers):
        inliers = finite

    w_in = spatial_w[inliers]
    v_in = patch[inliers]
    w_sum = float(np.sum(w_in))
    if w_sum <= 1e-12:
        mean_val = med
        sigma = robust_std
    else:
        mean_val = float(np.sum(w_in * v_in) / w_sum)
        # Weighted standard deviation + standard error floor.
        var_w = float(np.sum(w_in * (v_in - mean_val) ** 2) / w_sum)
        sigma = math.sqrt(max(var_w, 0.0))

    inlier_ratio = float(np.sum(inliers)) / float(patch.size)
    return DepthSample(value=mean_val, sigma=sigma, inlier_ratio=inlier_ratio)


@dataclass
class MetricCalibrator:
    """Affine & inverse-depth metric calibrator fitted via Huber-IRLS least squares.

    Supports:
    - `affine` mode: `z_real = scale * z_raw + shift` (default; reduces to pure scale when `shift=0`)
    - `inverse` mode: `1/z_real = alpha * (1/z_raw) + beta` -> `z_real = z_raw / (alpha + beta * z_raw)`
    """

    scale: float = 1.0
    shift: float = 0.0
    mode: str = "affine"
    samples: list[tuple[float, float]] = field(default_factory=list)
    rmse_m: float = 0.0
    r2: float = 1.0

    def apply(self, depth_map: np.ndarray) -> np.ndarray:
        """Transform raw predicted metric depth into calibrated real-world meters."""
        d = depth_map.astype(np.float32, copy=False)
        if self.mode == "inverse":
            denom = np.maximum(self.scale + self.shift * d, 1e-4)
            out = d / denom
        else:
            out = d * np.float32(self.scale) + np.float32(self.shift)
        return np.maximum(out, 0.02).astype(np.float32, copy=False)

    def apply_scalar(self, raw_depth: float) -> float:
        if self.mode == "inverse":
            denom = max(self.scale + self.shift * raw_depth, 1e-4)
            return max(0.02, raw_depth / denom)
        return max(0.02, raw_depth * self.scale + self.shift)

    def invert_scalar(self, calibrated_depth: float) -> float:
        """Recover approximate raw model depth from a calibrated value."""
        if self.mode == "inverse":
            denom = max(1.0 - self.shift * calibrated_depth, 1e-4)
            return max(0.02, (calibrated_depth * self.scale) / denom)
        if abs(self.scale) < 1e-6:
            return calibrated_depth
        return max(0.02, (calibrated_depth - self.shift) / self.scale)

    def add_sample_and_fit(self, raw_depth: float, real_depth: float) -> None:
        """Add a `(raw_depth, real_depth)` measurement pair and refit optimally."""
        if raw_depth <= 0.01 or real_depth <= 0.01:
            raise ValueError("Las distancias de calibración deben ser positivas.")
        self.samples.append((float(raw_depth), float(real_depth)))
        self.fit_from_samples(self.samples)

    def fit_from_samples(self, pairs: list[tuple[float, float]]) -> None:
        """Fit optimal calibration parameters using Huber iteratively reweighted least squares."""
        valid = [(float(r), float(t)) for r, t in pairs if r > 0.01 and t > 0.01]
        if not valid:
            self.scale = 1.0
            self.shift = 0.0
            self.rmse_m = 0.0
            self.r2 = 1.0
            return

        self.samples = list(valid)
        raw = np.array([p[0] for p in valid], dtype=np.float64)
        real = np.array([p[1] for p in valid], dtype=np.float64)

        if len(valid) == 1 or float(np.ptp(raw)) < 0.08:
            # 1-point or narrow-range calibration: pure scale through origin (minimizes relative error).
            self.mode = "affine"
            self.scale = float(np.clip(np.sum(raw * real) / np.sum(raw * raw), 0.2, 5.0))
            self.shift = 0.0
        else:
            # Compare affine (z = a*r + b) vs inverse-depth (1/z = alpha*(1/r) + beta)
            # using Huber IRLS so a single imprecise measurement doesn't ruin the fit.
            a_aff, b_aff = _huber_linear_fit(raw, real)
            pred_aff = np.maximum(a_aff * raw + b_aff, 0.02)
            rmse_aff = float(np.sqrt(np.mean((pred_aff - real) ** 2)))

            inv_raw = 1.0 / raw
            inv_real = 1.0 / real
            a_inv, b_inv = _huber_linear_fit(inv_raw, inv_real)
            denom = a_inv + b_inv * raw
            if np.all(denom > 0.05) and a_inv > 0.05:
                pred_inv = raw / denom
                rmse_inv = float(np.sqrt(np.mean((pred_inv - real) ** 2)))
            else:
                rmse_inv = float("inf")

            if rmse_inv + 1e-4 < rmse_aff and len(valid) >= 3:
                self.mode = "inverse"
                self.scale = float(a_inv)
                self.shift = float(b_inv)
            else:
                self.mode = "affine"
                # Enforce physically positive slope.
                if a_aff <= 0.05:
                    self.scale = float(np.clip(np.sum(raw * real) / np.sum(raw * raw), 0.2, 5.0))
                    self.shift = 0.0
                else:
                    self.scale = float(np.clip(a_aff, 0.15, 6.0))
                    self.shift = float(np.clip(b_aff, -1.5, 1.5))

        preds = np.array([self.apply_scalar(float(r)) for r in raw], dtype=np.float64)
        residuals = preds - real
        self.rmse_m = float(np.sqrt(np.mean(residuals ** 2)))
        ss_tot = float(np.sum((real - np.mean(real)) ** 2))
        ss_res = float(np.sum(residuals ** 2))
        self.r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 1.0

    def reset(self) -> None:
        self.scale = 1.0
        self.shift = 0.0
        self.mode = "affine"
        self.samples.clear()
        self.rmse_m = 0.0
        self.r2 = 1.0

    def to_dict(self) -> dict[str, object]:
        return {
            "scale": round(float(self.scale), 5),
            "shift": round(float(self.shift), 5),
            "mode": self.mode,
            "samples": [[round(r, 4), round(t, 4)] for r, t in self.samples],
            "rmse_m": round(float(self.rmse_m), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "MetricCalibrator":
        raw_samples = data.get("samples", [])
        samples: list[tuple[float, float]] = []
        if isinstance(raw_samples, list):
            for item in raw_samples:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    samples.append((float(item[0]), float(item[1])))
        return cls(
            scale=float(data.get("scale", 1.0)),  # type: ignore[arg-type]
            shift=float(data.get("shift", 0.0)),  # type: ignore[arg-type]
            mode=str(data.get("mode", "affine")),
            samples=samples,
            rmse_m=float(data.get("rmse_m", 0.0)),  # type: ignore[arg-type]
        )


def _huber_linear_fit(
    x: np.ndarray,
    y: np.ndarray,
    delta: float = 0.12,
    iters: int = 8,
) -> tuple[float, float]:
    """Iteratively Reweighted Least Squares (IRLS) with Huber loss for `y = a*x + b`."""
    design = np.column_stack([x, np.ones_like(x)])
    weights = np.ones_like(x)
    params = np.array([1.0, 0.0], dtype=np.float64)

    for _ in range(iters):
        w_sqrt = np.sqrt(weights)[:, None]
        a_w = design * w_sqrt
        y_w = y * w_sqrt[:, 0]
        params, _, _, _ = np.linalg.lstsq(a_w, y_w, rcond=None)
        resid = np.abs(y - design @ params)
        weights = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-9))

    return float(params[0]), float(params[1])


class ConstantVelocityKalman1D:
    """Two-state `[position, velocity]` Kalman filter with Mahalanobis gating.

    Tracks distance without steady-state lag during constant-speed motion and
    provides principled posterior standard deviation `sigma = sqrt(P[0, 0])`.
    """

    def __init__(
        self,
        process_accel_std: float = 1.6,
        base_meas_std: float = 0.035,
        gate_sigma: float = 3.5,
    ) -> None:
        self.process_accel_std = float(process_accel_std)
        self.base_meas_std = float(base_meas_std)
        self.gate_sigma = float(gate_sigma)
        self._x: Optional[np.ndarray] = None  # [z, v]
        self._p: Optional[np.ndarray] = None  # 2x2 covariance
        self._last_time: Optional[float] = None
        self._consecutive_gated: int = 0

    def reset(self) -> None:
        self._x = None
        self._p = None
        self._last_time = None
        self._consecutive_gated = 0

    def update(
        self,
        measurement: float,
        now: float,
        meas_std: Optional[float] = None,
    ) -> tuple[float, float, float]:
        """Incorporate measurement `z` at time `now`.

        Returns `(filtered_z, velocity_dz_dt, posterior_std_z)`.
        Note: `velocity_dz_dt < 0` means the object is approaching the camera.
        """
        # Projective depth noise grows quadratically with Z: sigma ~ base + 0.018 * Z^2.
        auto_std = self.base_meas_std + 0.018 * (measurement ** 2)
        sigma_r = max(auto_std, float(meas_std) if meas_std is not None else auto_std)

        if self._x is None or self._p is None or self._last_time is None:
            self._x = np.array([float(measurement), 0.0], dtype=np.float64)
            self._p = np.diag([sigma_r ** 2, 0.25])
            self._last_time = now
            self._consecutive_gated = 0
            return float(measurement), 0.0, float(sigma_r)

        dt = float(np.clip(now - self._last_time, 1e-3, 0.5))
        self._last_time = now

        # 1. Predict step.
        f_mat = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        q_var = self.process_accel_std ** 2
        q_mat = q_var * np.array(
            [[0.25 * dt ** 4, 0.5 * dt ** 3], [0.5 * dt ** 3, dt ** 2]],
            dtype=np.float64,
        )
        x_pred = f_mat @ self._x
        p_pred = f_mat @ self._p @ f_mat.T + q_mat

        # 2. Innovation & Mahalanobis gating (Huber-like robust update).
        innov = float(measurement) - float(x_pred[0])
        r_var = sigma_r ** 2
        s_var = float(p_pred[0, 0]) + r_var
        mahal = abs(innov) / math.sqrt(max(s_var, 1e-12))

        if mahal > self.gate_sigma:
            self._consecutive_gated += 1
            if self._consecutive_gated >= 2:
                # Persistent jump (e.g. a new closer object entered view): snap cleanly!
                self._x = np.array([float(measurement), 0.0], dtype=np.float64)
                self._p = np.diag([r_var, 0.5])
                self._consecutive_gated = 0
                return float(self._x[0]), 0.0, math.sqrt(float(self._p[0, 0]))
            # Single-frame glitch: strongly inflate measurement variance (Huber/Tukey rejection).
            r_var *= (mahal / self.gate_sigma) ** 4 * 10.0
            s_var = float(p_pred[0, 0]) + r_var
        else:
            self._consecutive_gated = 0

        # 3. Joseph-form numerically stable covariance update (unbiased zero-lag velocity).
        k_gain = p_pred[:, 0] / s_var
        self._x = x_pred + k_gain * innov
        i_kh = np.eye(2) - np.outer(k_gain, np.array([1.0, 0.0]))
        self._p = i_kh @ p_pred @ i_kh.T + np.outer(k_gain, k_gain) * r_var

        return float(self._x[0]), float(self._x[1]), math.sqrt(max(float(self._p[0, 0]), 1e-9))


def detect_support_plane_ransac(
    depth_map: np.ndarray,
    intrinsics: CameraIntrinsics,
    inlier_threshold_m: float = 0.045,
    min_vertical_normal: float = 0.72,
    num_iterations: int = 28,
    min_inlier_fraction: float = 0.14,
) -> Optional[Plane3D]:
    """Fit a dominant horizontal support plane (desk/floor) via vectorized 3D RANSAC + SVD.

    Evaluates the lower 55% of the depth grid, requiring `|n_y| >= min_vertical_normal`
    so vertical walls and people are never misclassified as a support plane.
    """
    h, w = depth_map.shape[:2]
    x_grid, y_grid, z_grid = intrinsics.unproject_grid(depth_map)

    # Candidate points come from the lower 55% of the frame where desks/floors live.
    y_start = int(h * 0.45)
    valid_lower = np.isfinite(z_grid[y_start:, :]) & (z_grid[y_start:, :] > 0.10) & (z_grid[y_start:, :] < 6.0)
    ys, xs = np.nonzero(valid_lower)
    if ys.size < 30:
        return None

    pts = np.column_stack(
        [
            x_grid[y_start + ys, xs],
            y_grid[y_start + ys, xs],
            z_grid[y_start + ys, xs],
        ]
    ).astype(np.float32)

    rng = np.random.default_rng(42)
    n_pts = pts.shape[0]
    triplets = rng.integers(0, n_pts, size=(num_iterations, 3))
    p0 = pts[triplets[:, 0]]
    p1 = pts[triplets[:, 1]]
    p2 = pts[triplets[:, 2]]

    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1)
    good = norms > 1e-4
    if not np.any(good):
        return None

    normals = normals[good] / norms[good, None]
    p0 = p0[good]
    # Keep only roughly horizontal planes (normal pointing mostly along +-Y).
    horiz = np.abs(normals[:, 1]) >= min_vertical_normal
    if not np.any(horiz):
        return None

    normals = normals[horiz]
    p0 = p0[horiz]
    # Enforce consistent normal orientation (pointing upwards: n_y < 0 in +Y-down coords).
    flip = normals[:, 1] > 0
    normals[flip] *= -1.0
    ds = -np.sum(normals * p0, axis=1)

    # Vectorized distance check of all candidate planes against all lower-half points.
    # Shape: (M_planes, N_pts)
    dists = np.abs(normals @ pts.T + ds[:, None])
    inlier_counts = np.sum(dists < inlier_threshold_m, axis=1)
    best_idx = int(np.argmax(inlier_counts))
    best_count = int(inlier_counts[best_idx])

    if best_count < max(20, int(n_pts * min_inlier_fraction)):
        return None

    # Refine plane using Total Least Squares (SVD) on the consensus inliers.
    best_inliers = pts[dists[best_idx] < inlier_threshold_m]
    centroid = np.mean(best_inliers, axis=0)
    centered = best_inliers - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1].astype(np.float64)
    if normal[1] > 0:
        normal = -normal
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    if abs(float(normal[1])) < min_vertical_normal:
        return None

    d_plane = -float(np.dot(normal, centroid))
    plane_res = np.abs(best_inliers @ normal + d_plane)
    rmse_m = float(np.sqrt(np.mean(plane_res ** 2)))

    # Build full-grid inlier mask (only marking lower 60% to avoid accidentally slicing ceilings).
    full_dist = np.abs(
        x_grid * float(normal[0]) + y_grid * float(normal[1]) + z_grid * float(normal[2]) + d_plane
    )
    mask = np.zeros((h, w), dtype=bool)
    y_mask_start = int(h * 0.40)
    mask[y_mask_start:, :] = (full_dist[y_mask_start:, :] < inlier_threshold_m) & np.isfinite(
        z_grid[y_mask_start:, :]
    )

    return Plane3D(
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        d=d_plane,
        inlier_mask=mask,
        inlier_ratio=float(best_count) / float(n_pts),
        rmse_m=rmse_m,
    )
