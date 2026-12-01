"""Depth-driven visual effects: 2D virtual LiDAR radar, iso-depth contours, 3D bokeh, normals, and confidence."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import cv2
import numpy as np

from depth_detector.math_core import (
    CameraIntrinsics,
    colorize_surface_normals,
    compute_depth_confidence,
    compute_surface_normals,
)

if TYPE_CHECKING:
    from depth_detector.tracker import NearestObstacle


def render_lidar_radar(
    depth_map: np.ndarray,
    is_metric: bool,
    hfov_deg: float = 65.0,
    max_range_m: float = 4.5,
    size: int = 190,
    plane_mask: Optional[np.ndarray] = None,
    nearest: Optional["NearestObstacle"] = None,
) -> np.ndarray:
    """Render a top-down 2D virtual LiDAR radar with ground-plane exclusion and velocity vector."""
    radar = np.full((size, size, 3), 18, dtype=np.uint8)
    origin_x = size // 2
    origin_y = size - 18
    radius_px = size - 34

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

    for deg in (-half_fov, 0.0, half_fov):
        rad = math.radians(deg)
        ex = int(round(origin_x + math.sin(rad) * radius_px))
        ey = int(round(origin_y - math.cos(rad) * radius_px))
        color = (45, 75, 45) if deg == 0.0 else (65, 95, 65)
        cv2.line(radar, (origin_x, origin_y), (ex, ey), color, 1, cv2.LINE_AA)

    h, w = depth_map.shape[:2]
    num_rays = 72
    sampled_cols = np.linspace(0, w - 1, num_rays, dtype=np.int32)
    y0, y1 = int(h * 0.24), int(h * 0.74)
    band = depth_map[y0:y1, sampled_cols]

    # Exclude floor/desk support plane pixels when available so only true obstacles show on radar.
    if plane_mask is not None and is_metric:
        pm_h, pm_w = plane_mask.shape[:2]
        pm_cols = np.clip(np.round(sampled_cols * (pm_w / max(float(w), 1.0))).astype(np.int32), 0, pm_w - 1)
        pm_rows = np.clip(np.linspace(y0, y1 - 1, max(1, y1 - y0)) * (pm_h / max(float(h), 1.0)), 0, pm_h - 1).astype(np.int32)
        pm_band = plane_mask[np.ix_(pm_rows, pm_cols)]
        masked_band = np.where(pm_band, np.nan, band)
        # Fallback per column if an entire column belongs to the floor plane.
        with np.errstate(all="ignore"):
            profile = np.nanpercentile(masked_band, 15, axis=0)
        fallback = np.percentile(band, 20, axis=0)
        profile = np.where(np.isfinite(profile), profile, fallback)
    elif is_metric:
        profile = np.percentile(band, 15, axis=0)
    else:
        raw_p = np.percentile(band, 85, axis=0)
        p_min, p_max = float(np.min(raw_p)), float(np.max(raw_p))
        span = max(p_max - p_min, 1e-5)
        profile = (1.0 - (raw_p - p_min) / span) * (max_range_m * 0.85) + (max_range_m * 0.15)

    angles = np.linspace(-math.radians(half_fov), math.radians(half_fov), num_rays)
    pts: list[tuple[int, int]] = []
    for dist_m, ang in zip(profile, angles):
        d = float(np.clip(dist_m, 0.15, max_range_m))
        r_px = (d / max_range_m) * radius_px
        px = int(round(origin_x + math.sin(ang) * r_px))
        py = int(round(origin_y - math.cos(ang) * r_px))
        pts.append((px, py))

    # Subtle semi-transparent free-space corridor fill behind the LiDAR scan curve.
    if len(pts) >= 2:
        wedge = np.array([(origin_x, origin_y), *pts], dtype=np.int32)
        overlay = radar.copy()
        cv2.fillPoly(overlay, [wedge], (28, 52, 34))
        cv2.addWeighted(overlay, 0.45, radar, 0.55, 0, radar)

        poly = np.array(pts, dtype=np.int32)
        cv2.polylines(radar, [poly], False, (100, 255, 160), 1, cv2.LINE_AA)

    for (px, py), dist_m in zip(pts, profile):
        d = float(np.clip(dist_m, 0.15, max_range_m))
        if d < 0.9:
            dot_color = (60, 60, 255)
        elif d < 1.8:
            dot_color = (0, 210, 255)
        else:
            dot_color = (80, 240, 120)
        cv2.circle(radar, (px, py), 2, dot_color, -1, cv2.LINE_AA)

    # Plot tracked multi-object blips and primary target velocity arrow on the top-down radar.
    if is_metric and nearest is not None and nearest.distance > 0.05:
        for sec in nearest.secondary_obstacles:
            sd = float(np.clip(sec.distance, 0.15, max_range_m))
            sang = math.radians(float(np.clip(sec.bearing_deg, -half_fov, half_fov)))
            sx = int(round(origin_x + math.sin(sang) * (sd / max_range_m) * radius_px))
            sy = int(round(origin_y - math.cos(sang) * (sd / max_range_m) * radius_px))
            cv2.circle(radar, (sx, sy), 4, (255, 200, 80), 1, cv2.LINE_AA)

        nd = float(np.clip(nearest.distance, 0.15, max_range_m))
        nang = math.radians(float(np.clip(nearest.bearing_deg, -half_fov, half_fov)))
        nx = int(round(origin_x + math.sin(nang) * (nd / max_range_m) * radius_px))
        ny = int(round(origin_y - math.cos(nang) * (nd / max_range_m) * radius_px))
        cv2.circle(radar, (nx, ny), 5, (70, 90, 255), 1, cv2.LINE_AA)
        cv2.circle(radar, (nx, ny), 2, (255, 255, 255), -1, cv2.LINE_AA)

        vx, _, vz = nearest.velocity_3d
        speed_xz = math.hypot(vx, vz)
        if speed_xz > 0.12:
            # Project 0.5s predicted motion vector onto radar pixels (+X right, +Z up on radar).
            scale_px = (radius_px / max_range_m) * 0.5
            tx = int(np.clip(round(nx + vx * scale_px), 4, size - 5))
            ty = int(np.clip(round(ny - vz * scale_px), 4, size - 5))
            cv2.arrowedLine(radar, (nx, ny), (tx, ty), (90, 235, 255), 1, cv2.LINE_AA, tipLength=0.35)

    cv2.circle(radar, (origin_x, origin_y), 4, (255, 255, 255), -1, cv2.LINE_AA)

    cv2.putText(
        radar,
        "2D RADAR (3D SCAN)" if plane_mask is not None else "2D RADAR (VIRTUAL)",
        (8, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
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
            f"L:{l_min:.1f}m C:{c_min:.1f}m R:{r_min:.1f}m",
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
    """Overlay topographic iso-depth contour bands onto the RGB camera image (SIMD-accelerated)."""
    smooth = cv2.boxFilter(depth_map.astype(np.float32, copy=False), cv2.CV_32F, (5, 5))
    if is_metric:
        inv_step = np.float32(1.0 / max(step_m, 0.1))
        quantized = np.floor(smooth * inv_step).astype(np.int16)
    else:
        sub = smooth[::4, ::4]
        lo, hi = np.percentile(sub, [2.0, 98.0])
        inv_span = np.float32(8.0 / max(float(hi - lo), 1e-5))
        quantized = np.floor((smooth - np.float32(lo)) * inv_span).astype(np.int16)

    edges = np.zeros(quantized.shape, dtype=np.uint8)
    edges[:, 1:] |= (quantized[:, 1:] != quantized[:, :-1]).view(np.uint8)
    edges[1:, :] |= (quantized[1:, :] != quantized[:-1, :]).view(np.uint8)
    edge_mask = cv2.dilate(edges, np.ones((2, 2), np.uint8)) > 0

    out = cv2.convertScaleAbs(frame_bgr, alpha=0.78, beta=0.0)
    out[edge_mask] = (60, 245, 255)
    return out


def render_depth_bokeh(
    frame_bgr: np.ndarray,
    depth_map: np.ndarray,
    focus_depth: float,
    is_metric: bool,
    dof_width: float = 0.45,
) -> np.ndarray:
    """Create a fast real-time virtual Portrait/Bokeh effect using half-resolution optical blur."""
    h, w = frame_bgr.shape[:2]
    # Computing heavy lens bokeh blur at half resolution is optically indistinguishable and ~4x faster.
    if max(h, w) >= 320:
        small = cv2.resize(frame_bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        blurred_small = cv2.GaussianBlur(small, (13, 13), 0)
        blurred = cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        blurred = cv2.GaussianBlur(frame_bgr, (25, 25), 0)

    d32 = depth_map.astype(np.float32, copy=False)
    if is_metric:
        dist_from_focus = np.abs(d32 - np.float32(focus_depth))
        alpha = np.clip(
            (dist_from_focus - np.float32(dof_width * 0.4)) * np.float32(1.0 / max(dof_width, 0.1)),
            0.0,
            1.0,
        )
    else:
        sub = d32[::4, ::4]
        p2, p98 = np.percentile(sub, [2.0, 98.0])
        span = max(float(p98 - p2), 1e-5)
        dist_from_focus = np.abs(d32 - np.float32(focus_depth)) * np.float32(1.0 / span)
        alpha = np.clip((dist_from_focus - np.float32(0.08)) * np.float32(1.0 / 0.18), 0.0, 1.0)

    alpha = cv2.boxFilter(alpha, cv2.CV_32F, (7, 7))
    # Fixed-point integer alpha blend avoids 3-channel float32 full-frame allocations.
    a_u16 = (alpha * np.float32(256.0)).astype(np.uint16)[..., None]
    inv_u16 = np.uint16(256) - a_u16
    blended = (frame_bgr.astype(np.uint16) * inv_u16 + blurred.astype(np.uint16) * a_u16) >> 8
    return blended.astype(np.uint8)


def render_surface_normals(
    depth_map: np.ndarray,
    hfov_deg: float = 65.0,
) -> np.ndarray:
    """Render a real-time RGB 3D surface normal map from monocular depth and camera intrinsics."""
    h, w = depth_map.shape[:2]
    intr = CameraIntrinsics.from_hfov(w, h, hfov_deg)
    normals = compute_surface_normals(depth_map, intr, smooth_ksize=5)
    return colorize_surface_normals(normals)


def render_confidence_overlay(
    frame_bgr: np.ndarray,
    depth_map: np.ndarray,
    is_metric: bool = True,
    confidence_map: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Visualize per-pixel LiDAR-free monocular depth confidence overlaid onto the RGB image."""
    conf = (
        confidence_map
        if (confidence_map is not None and confidence_map.shape[:2] == depth_map.shape[:2])
        else compute_depth_confidence(frame_bgr, depth_map, is_metric=is_metric)
    )
    conf_u8 = np.clip(conf * np.float32(255.0), 0.0, 255.0).astype(np.uint8)
    heat = cv2.applyColorMap(conf_u8, cv2.COLORMAP_TURBO)
    return cv2.addWeighted(frame_bgr, 0.48, heat, 0.52, 0)
