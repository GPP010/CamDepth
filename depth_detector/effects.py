"""Depth-driven visual effects: 2D virtual LiDAR radar, iso-depth contours, and 3D bokeh."""

from __future__ import annotations

import math

import cv2
import numpy as np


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
    band = depth_map[int(h * 0.40) : int(h * 0.60), :]
    num_rays = 72
    sampled_cols = np.linspace(0, w - 1, num_rays, dtype=np.int32)
    if is_metric:
        profile = np.percentile(band[:, sampled_cols], 20, axis=0)
    else:
        raw_p = np.percentile(band[:, sampled_cols], 80, axis=0)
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

    cv2.circle(radar, (origin_x, origin_y), 4, (255, 255, 255), -1, cv2.LINE_AA)

    cv2.putText(
        radar,
        "2D RADAR (VIRTUAL)",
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
    """Overlay topographic iso-depth contour bands onto the RGB camera image."""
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
        span = max(
            float(np.percentile(depth_map[::4, ::4], 98) - np.percentile(depth_map[::4, ::4], 2)),
            1e-5,
        )
        dist_from_focus = np.abs(depth_map - focus_depth) / span
        alpha = np.clip((dist_from_focus - 0.08) / 0.18, 0.0, 1.0)

    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (9, 9), 0)[..., None]
    blended = frame_bgr.astype(np.float32) * (1.0 - alpha) + blurred.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)
