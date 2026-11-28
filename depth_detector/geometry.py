"""3D pinhole geometry, virtual 2D LiDAR radar, depth effects, and calibration persistence."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from depth_detector.math_core import (
    CameraIntrinsics,
    ConstantVelocityKalman1D,
    MetricCalibrator,
    Point3D,
    detect_support_plane_ransac,
)


@dataclass(frozen=True)
class NearestObstacle:
    """Detailed 3D telemetry for the closest coherent physical object in view."""

    x: int
    y: int
    distance: float
    depth_z: float
    bbox: tuple[int, int, int, int]
    bearing_deg: float
    area_ratio: float
    width_m: float
    height_m: float
    approach_speed_mps: float = 0.0
    ttc_seconds: Optional[float] = None
    confidence: float = 1.0
    distance_sigma_m: float = 0.0
    plane_filtered: bool = False

    @property
    def direction_label(self) -> str:
        if self.bearing_deg < -6.0:
            return f"IZQ {abs(self.bearing_deg):.0f} deg"
        if self.bearing_deg > 6.0:
            return f"DER {self.bearing_deg:.0f} deg"
        return "CENTRO"


def compute_focal_length_px(frame_width: int, hfov_deg: float = 65.0) -> float:
    """Estimate horizontal focal length in pixels from horizontal FOV."""
    return CameraIntrinsics.from_hfov(frame_width, frame_width, hfov_deg).fx


def pixel_to_3d(
    u: int,
    v: int,
    depth_m: float,
    frame_width: int,
    frame_height: int,
    hfov_deg: float = 65.0,
) -> Point3D:
    """Unproject a pixel `(u, v)` and metric depth `Z` into 3D camera coordinates."""
    intr = CameraIntrinsics.from_hfov(frame_width, frame_height, hfov_deg)
    return intr.pixel_to_3d(u, v, depth_m)


def distance_3d(p1: Point3D, p2: Point3D) -> float:
    """Euclidean distance between two 3D points in meters."""
    return math.sqrt(
        (p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2
    )


def find_nearest_point(
    depth_map: np.ndarray,
    is_metric: bool,
    hfov_deg: float = 65.0,
    margin_ratio: float = 0.05,
    ignore_bottom_ratio: float = 0.05,
    min_area_ratio: float = 0.004,
    exclude_support_plane: bool = False,
) -> NearestObstacle:
    """Segment and measure the closest coherent physical object seen by the camera.

    Uses median filtering, optional 3D RANSAC desk/floor plane removal, connected-component
    foreground segmentation, front-surface percentile estimation, and exact 3D Euclidean range.
    """
    h, w = depth_map.shape[:2]
    grid_w, grid_h = 96, 72
    small = cv2.resize(
        depth_map.astype(np.float32, copy=False),
        (grid_w, grid_h),
        interpolation=cv2.INTER_AREA,
    )
    filtered = cv2.medianBlur(small, 3)

    plane_mask_full: Optional[np.ndarray] = None
    plane_filtered = False
    if exclude_support_plane and is_metric:
        grid_intr = CameraIntrinsics.from_hfov(grid_w, grid_h, hfov_deg)
        plane = detect_support_plane_ransac(filtered, grid_intr)
        if plane is not None:
            plane_mask_full = plane.inlier_mask
            plane_filtered = True

    mx = max(1, int(grid_w * margin_ratio))
    my_top = max(1, int(grid_h * margin_ratio))
    effective_bottom = margin_ratio if plane_filtered else max(margin_ratio, min(0.45, ignore_bottom_ratio))
    my_bot = max(1, int(grid_h * effective_bottom))
    if my_top + my_bot >= grid_h - 4:
        my_bot = max(1, grid_h - my_top - 4)

    roi = filtered[my_top : grid_h - my_bot, mx : grid_w - mx]
    finite_mask = np.isfinite(roi)
    if plane_mask_full is not None:
        plane_roi = plane_mask_full[my_top : grid_h - my_bot, mx : grid_w - mx]
        non_plane = finite_mask & (~plane_roi)
        if int(np.sum(non_plane)) >= 20:
            finite_mask = non_plane
        else:
            plane_filtered = False

    if not np.any(finite_mask):
        return NearestObstacle(
            x=w // 2,
            y=h // 2,
            distance=0.0,
            depth_z=0.0,
            bbox=(w // 2, h // 2, 1, 1),
            bearing_deg=0.0,
            area_ratio=0.0,
            width_m=0.0,
            height_m=0.0,
            confidence=0.0,
            distance_sigma_m=0.0,
            plane_filtered=plane_filtered,
        )

    if is_metric:
        positive_mask = finite_mask & (roi > 0.05)
        valid_mask = positive_mask if np.any(positive_mask) else finite_mask
        valid_vals = roi[valid_mask]
        near_anchor = float(np.percentile(valid_vals, 2.0))
        band = max(0.10, near_anchor * 0.14)
        fg_mask = valid_mask & (roi <= near_anchor + band)
    else:
        valid_vals = roi[finite_mask]
        lo, hi = np.percentile(valid_vals, [5.0, 98.0])
        band = max(float(hi - lo) * 0.12, 1e-4)
        fg_mask = finite_mask & (roi >= float(hi) - band)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        fg_mask.astype(np.uint8),
        connectivity=8,
    )

    min_cells = max(3, int(roi.size * min_area_ratio))
    best_label = -1
    best_depth = float("inf") if is_metric else float("-inf")
    best_area = 0
    best_spread = 0.0

    for min_required in (min_cells, 1):
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_required:
                continue
            comp_vals = roi[labels == lbl]
            if is_metric:
                comp_z = float(np.percentile(comp_vals, 20.0))
                is_closer = comp_z < best_depth
            else:
                comp_z = float(np.percentile(comp_vals, 80.0))
                is_closer = comp_z > best_depth
            if is_closer:
                best_depth = comp_z
                best_label = lbl
                best_area = area
                best_spread = float(np.percentile(comp_vals, 75.0) - np.percentile(comp_vals, 25.0))
        if best_label != -1:
            break

    scale_x = w / float(grid_w)
    scale_y = h / float(grid_h)

    if best_label != -1:
        bx_g = int(stats[best_label, cv2.CC_STAT_LEFT]) + mx
        by_g = int(stats[best_label, cv2.CC_STAT_TOP]) + my_top
        bw_g = int(stats[best_label, cv2.CC_STAT_WIDTH])
        bh_g = int(stats[best_label, cv2.CC_STAT_HEIGHT])
        cx_g = float(centroids[best_label][0]) + mx
        cy_g = float(centroids[best_label][1]) + my_top
        area_ratio = best_area / float(grid_w * grid_h)
        depth_z = best_depth
    else:
        flat_idx = int(np.argmin(roi) if is_metric else np.argmax(roi))
        ry, rx = divmod(flat_idx, roi.shape[1])
        bx_g, by_g, bw_g, bh_g = rx + mx, ry + my_top, 2, 2
        cx_g, cy_g = rx + mx + 0.5, ry + my_top + 0.5
        area_ratio = 1.0 / float(grid_w * grid_h)
        depth_z = float(roi[ry, rx])

    px = int(np.clip(round(cx_g * scale_x), 0, w - 1))
    py = int(np.clip(round(cy_g * scale_y), 0, h - 1))
    bx = int(np.clip(round(bx_g * scale_x), 0, w - 1))
    by = int(np.clip(round(by_g * scale_y), 0, h - 1))
    bw = max(8, min(w - bx, int(round(bw_g * scale_x))))
    bh = max(8, min(h - by, int(round(bh_g * scale_y))))

    intr = CameraIntrinsics.from_hfov(w, h, hfov_deg)
    bearing_deg = math.degrees(math.atan2(px - intr.cx, intr.fx))

    if is_metric:
        pt3d = intr.pixel_to_3d(px, py, depth_z)
        range_3d = math.sqrt(pt3d.x ** 2 + pt3d.y ** 2 + pt3d.z ** 2)
        width_m = bw * depth_z / intr.fx
        height_m = bh * depth_z / intr.fy
        # Convert IQR to Gaussian-equivalent standard deviation: sigma ~= IQR / 1.349.
        surface_sigma_m = max(0.01, best_spread / 1.349)
        rel_spread = best_spread / max(depth_z, 0.25)
        area_conf = min(1.0, area_ratio / 0.015)
        consistency_conf = float(np.clip(1.0 - rel_spread * 1.5, 0.25, 1.0))
        confidence = float(np.clip(0.55 * area_conf + 0.45 * consistency_conf, 0.1, 1.0))
    else:
        range_3d = depth_z
        width_m = 0.0
        height_m = 0.0
        surface_sigma_m = 0.0
        confidence = float(np.clip(area_ratio / 0.015, 0.1, 1.0))

    return NearestObstacle(
        x=px,
        y=py,
        distance=range_3d,
        depth_z=depth_z,
        bbox=(bx, by, bw, bh),
        bearing_deg=bearing_deg,
        area_ratio=area_ratio,
        width_m=width_m,
        height_m=height_m,
        confidence=confidence,
        distance_sigma_m=surface_sigma_m,
        plane_filtered=plane_filtered,
    )


class NearestObjectTracker:
    """Kalman-filtered nearest-object tracker with zero-lag velocity, TTC, and ±sigma uncertainty."""

    def __init__(self, smoothing: float = 0.35) -> None:
        self.smoothing = float(np.clip(smoothing, 0.05, 1.0))
        self._kalman_range = ConstantVelocityKalman1D(
            process_accel_std=1.8,
            base_meas_std=0.03,
            gate_sigma=3.5,
        )
        self._kalman_z = ConstantVelocityKalman1D(
            process_accel_std=1.8,
            base_meas_std=0.03,
            gate_sigma=3.5,
        )
        self._prev: Optional[NearestObstacle] = None

    def reset(self) -> None:
        self._kalman_range.reset()
        self._kalman_z.reset()
        self._prev = None

    def update(
        self,
        depth_map: np.ndarray,
        is_metric: bool,
        now: float,
        hfov_deg: float = 65.0,
        ignore_bottom_ratio: float = 0.05,
        exclude_support_plane: bool = False,
    ) -> NearestObstacle:
        raw = find_nearest_point(
            depth_map,
            is_metric=is_metric,
            hfov_deg=hfov_deg,
            ignore_bottom_ratio=ignore_bottom_ratio,
            exclude_support_plane=exclude_support_plane,
        )

        if is_metric:
            kf_dist, dz_dt, post_sigma = self._kalman_range.update(
                raw.distance,
                now=now,
                meas_std=max(0.025, raw.distance_sigma_m),
            )
            kf_z, _, _ = self._kalman_z.update(
                raw.depth_z,
                now=now,
                meas_std=max(0.025, raw.distance_sigma_m),
            )
            # Positive approach_speed_mps = object approaching camera (dz/dt < 0).
            approach_speed = -dz_dt
            if abs(approach_speed) < 0.07:
                approach_speed = 0.0
            ttc = (
                (kf_dist / approach_speed)
                if (approach_speed > 0.14 and 0.05 < kf_dist < 4.5)
                else None
            )
            combined_sigma = math.sqrt(post_sigma ** 2 + (0.35 * raw.distance_sigma_m) ** 2)
        else:
            kf_dist = raw.distance
            kf_z = raw.depth_z
            approach_speed = 0.0
            ttc = None
            combined_sigma = 0.0

        if self._prev is None:
            tracked = NearestObstacle(
                x=raw.x,
                y=raw.y,
                distance=kf_dist,
                depth_z=kf_z,
                bbox=raw.bbox,
                bearing_deg=raw.bearing_deg,
                area_ratio=raw.area_ratio,
                width_m=raw.width_m,
                height_m=raw.height_m,
                approach_speed_mps=approach_speed,
                ttc_seconds=ttc,
                confidence=raw.confidence,
                distance_sigma_m=combined_sigma,
                plane_filtered=raw.plane_filtered,
            )
            self._prev = tracked
            return tracked

        prev = self._prev
        dist_delta = abs(raw.distance - prev.distance) / max(abs(prev.distance), 0.25)
        pos_delta = math.hypot(raw.x - prev.x, raw.y - prev.y) / max(depth_map.shape[1], 1)
        a_pos = float(np.clip(self.smoothing + pos_delta * 1.5, self.smoothing, 0.80))
        if pos_delta > 0.25 and dist_delta < 0.08:
            a_pos = min(a_pos, 0.25)

        sm_x = int(round(a_pos * raw.x + (1.0 - a_pos) * prev.x))
        sm_y = int(round(a_pos * raw.y + (1.0 - a_pos) * prev.y))
        px0, py0, pw0, ph0 = prev.bbox
        rx0, ry0, rw0, rh0 = raw.bbox
        sm_bbox = (
            int(round(a_pos * rx0 + (1.0 - a_pos) * px0)),
            int(round(a_pos * ry0 + (1.0 - a_pos) * py0)),
            max(8, int(round(a_pos * rw0 + (1.0 - a_pos) * pw0))),
            max(8, int(round(a_pos * rh0 + (1.0 - a_pos) * ph0))),
        )
        sm_bearing = a_pos * raw.bearing_deg + (1.0 - a_pos) * prev.bearing_deg
        sm_w = a_pos * raw.width_m + (1.0 - a_pos) * prev.width_m
        sm_h = a_pos * raw.height_m + (1.0 - a_pos) * prev.height_m

        tracked = NearestObstacle(
            x=sm_x,
            y=sm_y,
            distance=kf_dist,
            depth_z=kf_z,
            bbox=sm_bbox,
            bearing_deg=sm_bearing,
            area_ratio=raw.area_ratio,
            width_m=sm_w,
            height_m=sm_h,
            approach_speed_mps=approach_speed,
            ttc_seconds=ttc,
            confidence=raw.confidence,
            distance_sigma_m=combined_sigma,
            plane_filtered=raw.plane_filtered,
        )
        self._prev = tracked
        return tracked


def render_lidar_radar(
    depth_map: np.ndarray,
    is_metric: bool,
    hfov_deg: float = 65.0,
    max_range_m: float = 4.5,
    size: int = 190,
) -> np.ndarray:
    """Render a top-down 2D virtual LiDAR radar from a central horizontal depth band."""
    radar = np.full((size, size, 3), 18, dtype=np.uint8)
    origin_x = size // 2
    origin_y = size - 18
    radius_px = size - 34

    # Draw range arcs and distance labels.
    half_fov = hfov_deg * 0.5
    start_angle = 270.0 - half_fov
    end_angle = 270.0 + half_fov
    rings = (1.0, 2.0, 3.0, 4.0) if is_metric else (0.25, 0.5, 0.75, 1.0)
    for r_val in rings:
        frac = (r_val / max_range_m) if is_metric else r_val
        r_px = int(round(frac * radius_px))
        if r_px < 10 or r_px > radius_px:
            continue
        cv2.ellipse(
            radar,
            (origin_x, origin_y),
            (r_px, r_px),
            0.0,
            start_angle,
            end_angle,
            (52, 60, 52),
            1,
            cv2.LINE_AA,
        )
        if is_metric:
            cv2.putText(
                radar,
                f"{r_val:.0f}m",
                (origin_x + 3, origin_y - r_px + 11),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                (110, 130, 110),
                1,
                cv2.LINE_AA,
            )

    # Draw FOV boundary rays.
    for deg in (-half_fov, 0.0, half_fov):
        rad = math.radians(deg)
        ex = int(round(origin_x + math.sin(rad) * radius_px))
        ey = int(round(origin_y - math.cos(rad) * radius_px))
        color = (45, 75, 45) if deg == 0.0 else (65, 95, 65)
        cv2.line(radar, (origin_x, origin_y), (ex, ey), color, 1, cv2.LINE_AA)

    # Sample horizontal scanline band (middle 20% of image).
    h, w = depth_map.shape[:2]
    band = depth_map[int(h * 0.40) : int(h * 0.60), :]
    num_rays = 72
    sampled_cols = np.linspace(0, w - 1, num_rays, dtype=np.int32)
    # 20th percentile per column detects obstacles without single-pixel noise.
    if is_metric:
        profile = np.percentile(band[:, sampled_cols], 20, axis=0)
    else:
        raw_p = np.percentile(band[:, sampled_cols], 80, axis=0)
        p_min, p_max = float(np.min(raw_p)), float(np.max(raw_p))
        span = max(p_max - p_min, 1e-5)
        # Convert relative disparity into normalized distance [0.2 .. 1.0] * max_range_m.
        profile = (1.0 - (raw_p - p_min) / span) * (max_range_m * 0.85) + (max_range_m * 0.15)

    angles = np.linspace(-math.radians(half_fov), math.radians(half_fov), num_rays)
    pts: list[tuple[int, int]] = []
    for dist_m, ang in zip(profile, angles):
        d = float(np.clip(dist_m, 0.15, max_range_m))
        r_px = (d / max_range_m) * radius_px
        px = int(round(origin_x + math.sin(ang) * r_px))
        py = int(round(origin_y - math.cos(ang) * r_px))
        pts.append((px, py))

        if d < 0.9:
            dot_color = (60, 60, 255)
        elif d < 1.8:
            dot_color = (0, 210, 255)
        else:
            dot_color = (80, 240, 120)
        cv2.circle(radar, (px, py), 2, dot_color, -1, cv2.LINE_AA)

    if len(pts) >= 2:
        poly = np.array(pts, dtype=np.int32)
        cv2.polylines(radar, [poly], False, (100, 255, 160), 1, cv2.LINE_AA)

    # Camera icon at bottom center.
    cv2.circle(radar, (origin_x, origin_y), 4, (255, 255, 255), -1, cv2.LINE_AA)

    # Sector clearance summary (Left / Center / Right).
    cv2.putText(
        radar,
        "RADAR 2D (VIRTUAL)",
        (8, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (200, 235, 200),
        1,
        cv2.LINE_AA,
    )
    if is_metric:
        third = num_rays // 3
        l_min = float(np.min(profile[:third]))
        c_min = float(np.min(profile[third : 2 * third]))
        r_min = float(np.min(profile[2 * third :]))
        cv2.putText(
            radar,
            f"I:{l_min:.1f}m C:{c_min:.1f}m D:{r_min:.1f}m",
            (6, size - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (180, 205, 180),
            1,
            cv2.LINE_AA,
        )

    cv2.rectangle(radar, (0, 0), (size - 1, size - 1), (70, 95, 70), 1)
    return radar


def render_iso_contours(
    frame_bgr: np.ndarray,
    depth_map: np.ndarray,
    is_metric: bool,
    step_m: float = 0.5,
) -> np.ndarray:
    """Overlay topographic iso-depth contour bands onto the RGB camera image."""
    # Smooth slightly so contour lines are clean rather than jagged.
    smooth = cv2.GaussianBlur(depth_map, (5, 5), 0)
    if is_metric:
        quantized = np.floor(smooth / max(step_m, 0.1)).astype(np.int32)
    else:
        lo, hi = float(np.percentile(smooth[::4, ::4], 2)), float(np.percentile(smooth[::4, ::4], 98))
        span = max(hi - lo, 1e-5)
        quantized = np.floor(((smooth - lo) / span) * 8.0).astype(np.int32)

    edge_h = quantized[:, 1:] != quantized[:, :-1]
    edge_v = quantized[1:, :] != quantized[:-1, :]
    edges = np.zeros(quantized.shape, dtype=bool)
    edges[:, 1:] |= edge_h
    edges[1:, :] |= edge_v

    # Dilate edges by 1px for crisp visibility.
    edge_mask = cv2.dilate(edges.astype(np.uint8) * 255, np.ones((2, 2), np.uint8)) > 0

    out = (frame_bgr.astype(np.float32) * 0.78).astype(np.uint8)
    out[edge_mask] = (60, 245, 255)
    return out


def render_depth_bokeh(
    frame_bgr: np.ndarray,
    depth_map: np.ndarray,
    focus_depth: float,
    is_metric: bool,
    dof_width: float = 0.45,
) -> np.ndarray:
    """Create a real-time virtual Portrait/Bokeh effect using only monocular depth."""
    blurred = cv2.GaussianBlur(frame_bgr, (25, 25), 0)

    if is_metric:
        dist_from_focus = np.abs(depth_map - focus_depth)
        alpha = np.clip((dist_from_focus - dof_width * 0.4) / max(dof_width, 0.1), 0.0, 1.0)
    else:
        span = max(float(np.percentile(depth_map[::4, ::4], 98) - np.percentile(depth_map[::4, ::4], 2)), 1e-5)
        dist_from_focus = np.abs(depth_map - focus_depth) / span
        alpha = np.clip((dist_from_focus - 0.08) / 0.18, 0.0, 1.0)

    # Smooth transition mask to avoid harsh halos around edges.
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (9, 9), 0)[..., None]
    blended = frame_bgr.astype(np.float32) * (1.0 - alpha) + blurred.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


class CalibrationStore:
    """Persists per-camera affine/inverse metric calibration and FOV settings to JSON."""

    def __init__(self, path: Path = Path(".depth_calibration.json")) -> None:
        self.path = path

    def load(self, camera_key: str) -> Optional[dict[str, object]]:
        if not self.path.exists():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            entry = data.get(camera_key)
            if isinstance(entry, dict):
                return {
                    "scale": float(entry.get("scale", 1.0)),
                    "shift": float(entry.get("shift", 0.0)),
                    "mode": str(entry.get("mode", "affine")),
                    "samples": entry.get("samples", []),
                    "rmse_m": float(entry.get("rmse_m", 0.0)),
                    "fov": float(entry.get("fov", 65.0)),
                }
        except (OSError, ValueError, TypeError):
            return None
        return None

    def load_calibrator(self, camera_key: str) -> Optional[tuple[MetricCalibrator, float]]:
        entry = self.load(camera_key)
        if entry is None:
            return None
        return MetricCalibrator.from_dict(entry), float(entry["fov"])  # type: ignore[arg-type]

    def save(
        self,
        camera_key: str,
        scale: float,
        fov: float,
        calibrator: Optional[MetricCalibrator] = None,
    ) -> None:
        data: dict[str, dict[str, object]] = {}
        if self.path.exists():
            try:
                existing = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    data = existing
            except (OSError, ValueError):
                data = {}
        if calibrator is not None:
            payload = calibrator.to_dict()
            payload["fov"] = round(float(fov), 2)
        else:
            payload = {
                "scale": round(float(scale), 5),
                "shift": 0.0,
                "mode": "affine",
                "samples": [],
                "rmse_m": 0.0,
                "fov": round(float(fov), 2),
            }
        data[camera_key] = payload
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
