"""Nearest-object segmentation, 3D pinhole projection, and Kalman-stabilized tracking."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np

from depth_detector.math_core import (
    CameraIntrinsics,
    ConstantVelocityKalman1D,
    ConstantVelocityKalman3D,
    Plane3D,
    Point3D,
    detect_support_plane_ransac,
)


@dataclass(frozen=True)
class DetectedObject:
    """Compact 3D summary of a foreground obstacle detected in the scene."""

    x: int
    y: int
    distance: float
    depth_z: float
    bearing_deg: float
    bbox: tuple[int, int, int, int]
    width_m: float
    height_m: float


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
    velocity_3d: tuple[float, float, float] = (0.0, 0.0, 0.0)
    secondary_obstacles: tuple[DetectedObject, ...] = ()

    @property
    def direction_label(self) -> str:
        if self.bearing_deg < -6.0:
            return f"LEFT {abs(self.bearing_deg):.0f} deg"
        if self.bearing_deg > 6.0:
            return f"RIGHT {self.bearing_deg:.0f} deg"
        return "CENTER"

    @property
    def lateral_speed_mps(self) -> float:
        return float(self.velocity_3d[0])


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


def _analyze_nearest_scene(
    depth_map: np.ndarray,
    is_metric: bool,
    hfov_deg: float = 65.0,
    margin_ratio: float = 0.05,
    ignore_bottom_ratio: float = 0.05,
    min_area_ratio: float = 0.004,
    exclude_support_plane: bool = False,
    confidence_map: Optional[np.ndarray] = None,
    prev_plane: Optional[Plane3D] = None,
    max_secondary: int = 2,
) -> tuple[NearestObstacle, Optional[Plane3D]]:
    """Segment the closest physical obstacle (and optional secondary obstacles) + support plane."""
    h, w = depth_map.shape[:2]
    grid_w, grid_h = 96, 72
    small = cv2.resize(
        depth_map.astype(np.float32, copy=False),
        (grid_w, grid_h),
        interpolation=cv2.INTER_LINEAR,
    )
    filtered = cv2.medianBlur(small, 3)

    conf_grid: Optional[np.ndarray] = None
    if confidence_map is not None and confidence_map.shape[:2] == (h, w):
        conf_grid = cv2.resize(
            confidence_map.astype(np.float32, copy=False),
            (grid_w, grid_h),
            interpolation=cv2.INTER_LINEAR,
        )

    detected_plane: Optional[Plane3D] = None
    plane_mask_full: Optional[np.ndarray] = None
    plane_filtered = False
    if exclude_support_plane and is_metric:
        grid_intr = CameraIntrinsics.from_hfov(grid_w, grid_h, hfov_deg)
        detected_plane = detect_support_plane_ransac(filtered, grid_intr, prev_plane=prev_plane)
        if detected_plane is not None:
            plane_mask_full = detected_plane.inlier_mask
            plane_filtered = True

    mx = max(1, int(grid_w * margin_ratio))
    my_top = max(1, int(grid_h * margin_ratio))
    effective_bottom = (
        margin_ratio if plane_filtered else max(margin_ratio, min(0.45, ignore_bottom_ratio))
    )
    my_bot = max(1, int(grid_h * effective_bottom))
    if my_top + my_bot >= grid_h - 4:
        my_bot = max(1, grid_h - my_top - 4)

    roi = filtered[my_top : grid_h - my_bot, mx : grid_w - mx]
    finite_mask = np.isfinite(roi)
    if conf_grid is not None:
        conf_roi = conf_grid[my_top : grid_h - my_bot, mx : grid_w - mx]
        reliable = finite_mask & (conf_roi >= 0.22)
        if int(np.sum(reliable)) >= 30:
            finite_mask = reliable
    if plane_mask_full is not None:
        plane_roi = plane_mask_full[my_top : grid_h - my_bot, mx : grid_w - mx]
        non_plane = finite_mask & (~plane_roi)
        if int(np.sum(non_plane)) >= 20:
            finite_mask = non_plane
        else:
            plane_filtered = False

    if not np.any(finite_mask):
        return (
            NearestObstacle(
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
            ),
            detected_plane,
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
    candidates: list[tuple[float, int, int, float]] = []
    for min_required in (min_cells, 1):
        candidates.clear()
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_required:
                continue
            comp_vals = roi[labels == lbl]
            comp_z = float(np.percentile(comp_vals, 20.0 if is_metric else 80.0))
            comp_spread = float(
                np.percentile(comp_vals, 75.0) - np.percentile(comp_vals, 25.0)
            )
            candidates.append((comp_z, lbl, area, comp_spread))
        if candidates:
            break

    candidates.sort(key=lambda item: item[0], reverse=not is_metric)

    scale_x = w / float(grid_w)
    scale_y = h / float(grid_h)
    intr = CameraIntrinsics.from_hfov(w, h, hfov_deg)

    if candidates:
        best_depth, best_label, best_area, best_spread = candidates[0]
        bx_g = int(stats[best_label, cv2.CC_STAT_LEFT]) + mx
        by_g = int(stats[best_label, cv2.CC_STAT_TOP]) + my_top
        bw_g = int(stats[best_label, cv2.CC_STAT_WIDTH])
        bh_g = int(stats[best_label, cv2.CC_STAT_HEIGHT])
        cx_g = float(centroids[best_label][0]) + mx
        cy_g = float(centroids[best_label][1]) + my_top
        area_ratio = best_area / float(grid_w * grid_h)
        depth_z = best_depth
    else:
        best_label = -1
        best_spread = 0.0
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
    bearing_deg = math.degrees(math.atan2(px - intr.cx, intr.fx))

    # Build optional secondary distinct foreground obstacles (for multi-object radar & HUD).
    secondary: list[DetectedObject] = []
    if max_secondary > 0 and len(candidates) > 1:
        for sec_z, sec_lbl, sec_area, _ in candidates[1:]:
            if sec_area < min_cells:
                continue
            sbx = int(np.clip(round((int(stats[sec_lbl, cv2.CC_STAT_LEFT]) + mx) * scale_x), 0, w - 1))
            sby = int(np.clip(round((int(stats[sec_lbl, cv2.CC_STAT_TOP]) + my_top) * scale_y), 0, h - 1))
            sbw = max(8, min(w - sbx, int(round(int(stats[sec_lbl, cv2.CC_STAT_WIDTH]) * scale_x))))
            sbh = max(8, min(h - sby, int(round(int(stats[sec_lbl, cv2.CC_STAT_HEIGHT]) * scale_y))))
            spx = int(np.clip(round((float(centroids[sec_lbl][0]) + mx) * scale_x), 0, w - 1))
            spy = int(np.clip(round((float(centroids[sec_lbl][1]) + my_top) * scale_y), 0, h - 1))
            sbear = math.degrees(math.atan2(spx - intr.cx, intr.fx))
            if is_metric:
                spt3 = intr.pixel_to_3d(spx, spy, sec_z)
                sdist = math.sqrt(spt3.x ** 2 + spt3.y ** 2 + spt3.z ** 2)
                sw_m = sbw * sec_z / intr.fx
                sh_m = sbh * sec_z / intr.fy
            else:
                sdist, sw_m, sh_m = sec_z, 0.0, 0.0
            secondary.append(
                DetectedObject(
                    x=spx,
                    y=spy,
                    distance=sdist,
                    depth_z=sec_z,
                    bearing_deg=sbear,
                    bbox=(sbx, sby, sbw, sbh),
                    width_m=sw_m,
                    height_m=sh_m,
                )
            )
            if len(secondary) >= max_secondary:
                break

    if is_metric:
        pt3d = intr.pixel_to_3d(px, py, depth_z)
        range_3d = math.sqrt(pt3d.x ** 2 + pt3d.y ** 2 + pt3d.z ** 2)
        width_m = bw * depth_z / intr.fx
        height_m = bh * depth_z / intr.fy
        surface_sigma_m = max(0.01, best_spread / 1.349)
        rel_spread = best_spread / max(depth_z, 0.25)
        area_conf = min(1.0, area_ratio / 0.015)
        consistency_conf = float(np.clip(1.0 - rel_spread * 1.5, 0.25, 1.0))
        local_conf = 1.0
        if conf_grid is not None and best_label != -1:
            local_conf = float(np.mean(conf_grid[my_top : grid_h - my_bot, mx : grid_w - mx][labels == best_label]))
        confidence = float(
            np.clip((0.50 * area_conf + 0.35 * consistency_conf + 0.15 * local_conf), 0.1, 1.0)
        )
    else:
        range_3d = depth_z
        width_m = 0.0
        height_m = 0.0
        surface_sigma_m = 0.0
        confidence = float(np.clip(area_ratio / 0.015, 0.1, 1.0))

    obstacle = NearestObstacle(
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
        secondary_obstacles=tuple(secondary),
    )
    return obstacle, detected_plane


def find_nearest_point(
    depth_map: np.ndarray,
    is_metric: bool,
    hfov_deg: float = 65.0,
    margin_ratio: float = 0.05,
    ignore_bottom_ratio: float = 0.05,
    min_area_ratio: float = 0.004,
    exclude_support_plane: bool = False,
    confidence_map: Optional[np.ndarray] = None,
) -> NearestObstacle:
    """Segment and measure the closest coherent physical object seen by the camera.

    Uses median filtering, optional normal-guided 3D RANSAC desk/floor plane removal,
    confidence-aware connected-component segmentation, and exact 3D Euclidean range.
    """
    obstacle, _ = _analyze_nearest_scene(
        depth_map,
        is_metric=is_metric,
        hfov_deg=hfov_deg,
        margin_ratio=margin_ratio,
        ignore_bottom_ratio=ignore_bottom_ratio,
        min_area_ratio=min_area_ratio,
        exclude_support_plane=exclude_support_plane,
        confidence_map=confidence_map,
    )
    return obstacle


class NearestObjectTracker:
    """3D Kalman-filtered nearest-object tracker with zero-lag 3D velocity, TTC, and plane memory."""

    def __init__(self, smoothing: float = 0.35) -> None:
        self.smoothing = float(np.clip(smoothing, 0.05, 1.0))
        self._kalman_range = ConstantVelocityKalman1D(
            process_accel_std=1.8,
            base_meas_std=0.03,
            gate_sigma=3.5,
        )
        self._kalman_3d = ConstantVelocityKalman3D(
            process_accel_std=1.8,
            base_meas_std=0.03,
            gate_sigma=4.0,
        )
        self._prev: Optional[NearestObstacle] = None
        self._last_plane: Optional[Plane3D] = None

    @property
    def last_plane(self) -> Optional[Plane3D]:
        return self._last_plane

    def reset(self) -> None:
        self._kalman_range.reset()
        self._kalman_3d.reset()
        self._prev = None
        self._last_plane = None

    def update(
        self,
        depth_map: np.ndarray,
        is_metric: bool,
        now: float,
        hfov_deg: float = 65.0,
        ignore_bottom_ratio: float = 0.05,
        exclude_support_plane: bool = False,
        confidence_map: Optional[np.ndarray] = None,
    ) -> NearestObstacle:
        raw, plane = _analyze_nearest_scene(
            depth_map,
            is_metric=is_metric,
            hfov_deg=hfov_deg,
            ignore_bottom_ratio=ignore_bottom_ratio,
            exclude_support_plane=exclude_support_plane,
            confidence_map=confidence_map,
            prev_plane=self._last_plane if exclude_support_plane else None,
        )
        self._last_plane = plane if exclude_support_plane else None

        if is_metric:
            h, w = depth_map.shape[:2]
            intr = CameraIntrinsics.from_hfov(w, h, hfov_deg)
            raw_pt3d = intr.pixel_to_3d(raw.x, raw.y, raw.depth_z)
            meas_std = max(0.025, raw.distance_sigma_m)

            kf_dist, dz_dt, post_sigma = self._kalman_range.update(
                raw.distance,
                now=now,
                meas_std=meas_std,
            )
            kf_pt3d, vel_3d, _ = self._kalman_3d.update(
                raw_pt3d,
                now=now,
                z_meas_std=meas_std,
            )
            kf_z = max(0.05, kf_pt3d.z)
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
            vel_3d = (0.0, 0.0, 0.0)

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
                velocity_3d=vel_3d,
                secondary_obstacles=raw.secondary_obstacles,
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
            velocity_3d=vel_3d,
            secondary_obstacles=raw.secondary_obstacles,
        )
        self._prev = tracked
        return tracked
