"""UI state, measurement overlays, telemetry cards, and composite frame rendering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from depth_detector.auto_scale import FaceMetricObservation
from depth_detector.config import (
    COLORMAPS,
    HUD_HEIGHT,
    LEGEND_WIDTH,
    VIEW_LABELS,
    VIEW_MODES,
)
from depth_detector.effects import (
    render_confidence_overlay,
    render_depth_bokeh,
    render_iso_contours,
    render_lidar_radar,
    render_surface_normals,
)
from depth_detector.estimator import (
    DepthResult,
    DynamicRangeTracker,
    colorize_depth,
    sample_region_depth,
    sample_region_with_uncertainty,
)
from depth_detector.math_core import CameraIntrinsics, distance_3d_with_uncertainty
from depth_detector.tracker import NearestObjectTracker, NearestObstacle


@dataclass
class ViewerState:
    """Mutable interactive UI state for the OpenCV window."""

    view_mode_idx: int = 0
    colormap_idx: int = 0
    paused: bool = False
    show_alert: bool = False
    show_radar: bool = True
    show_nearest: bool = True
    show_ruler: bool = True
    show_help: bool = False
    recording: bool = False
    alert_threshold_m: float = 0.8
    hfov_deg: float = 65.0
    ignore_bottom_ratio: float = 0.05
    exclude_support_plane: bool = False
    pins: list[tuple[int, int]] = field(default_factory=list)
    hover_pos: Optional[tuple[int, int]] = None
    status_message: str = ""
    status_until: float = 0.0
    ui_version: int = 0
    range_tracker: DynamicRangeTracker = field(default_factory=DynamicRangeTracker)
    nearest_tracker: NearestObjectTracker = field(default_factory=NearestObjectTracker)
    _last_depth_token: Optional[tuple[int, float, bool]] = None
    _cached_nearest: Optional[NearestObstacle] = None

    @property
    def view_mode(self) -> str:
        return VIEW_MODES[self.view_mode_idx]

    @property
    def colormap_name(self) -> str:
        return COLORMAPS[self.colormap_idx][0]

    @property
    def colormap_code(self) -> int:
        return COLORMAPS[self.colormap_idx][1]


def format_depth_label(value: float, is_metric: bool) -> str:
    """Format a depth measurement as meters/cm (metric) or relative score."""
    if is_metric:
        if value < 1.0:
            return f"{value * 100.0:.0f} cm"
        return f"{value:.2f} m"
    return f"rel {value:.1f}"


def format_depth_with_sigma(value: float, sigma: float, is_metric: bool) -> str:
    """Format depth along with statistical uncertainty `+/-cm` when metric."""
    base = format_depth_label(value, is_metric)
    if is_metric and sigma >= 0.005:
        sigma_cm = max(1, int(round(sigma * 100.0)))
        return f"{base} +/-{sigma_cm}cm"
    return base


def _proximity_color(
    distance: float,
    is_metric: bool,
    alert_threshold_m: float,
) -> tuple[int, int, int]:
    """Return a BGR color indicating proximity urgency (red=close, amber=mid, green=safe)."""
    if not is_metric:
        return (70, 175, 255)
    if distance < alert_threshold_m:
        return (60, 70, 255)
    if distance < max(1.8, alert_threshold_m * 2.0):
        return (40, 195, 255)
    return (100, 240, 130)


def _draw_pill_label(
    canvas: np.ndarray,
    x: int,
    y: int,
    text: str,
    fg: tuple[int, int, int],
    bg: tuple[int, int, int] = (18, 20, 24),
    font_scale: float = 0.48,
) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    bx = int(np.clip(x, 6, max(6, canvas.shape[1] - tw - 12)))
    by = int(np.clip(y, th + 10, max(th + 10, canvas.shape[0] - 8)))
    cv2.rectangle(canvas, (bx - 4, by - th - 5), (bx + tw + 5, by + 4), bg, -1)
    cv2.rectangle(canvas, (bx - 4, by - th - 5), (bx + tw + 5, by + 4), fg, 1)
    cv2.putText(
        canvas,
        text,
        (bx, by),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        fg,
        1,
        cv2.LINE_AA,
    )


def _draw_pin(
    canvas: np.ndarray,
    x: int,
    y: int,
    label: str,
    color: tuple[int, int, int] = (0, 245, 255),
) -> None:
    cv2.circle(canvas, (x, y), 6, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), 4, color, -1, cv2.LINE_AA)
    _draw_pill_label(canvas, x + 10, y - 6, label, fg=color)


def _draw_crosshair(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    label: str,
) -> None:
    size = 11
    cv2.line(canvas, (cx - size, cy), (cx + size, cy), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy - size), (cx, cy + size), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 3, (0, 220, 255), -1, cv2.LINE_AA)
    _draw_pill_label(canvas, cx + 12, cy - 10, f"Center: {label}", fg=(245, 245, 245))


def _draw_ruler_segments(
    panel: np.ndarray,
    pins: list[tuple[int, int]],
    depth_map: np.ndarray,
    is_metric: bool,
    hfov_deg: float,
    confidence_map: Optional[np.ndarray] = None,
) -> None:
    if len(pins) < 2:
        return
    h, w = depth_map.shape[:2]
    intr = CameraIntrinsics.from_hfov(w, h, hfov_deg)
    for i in range(len(pins) - 1):
        p1_xy = pins[i]
        p2_xy = pins[i + 1]
        cv2.line(panel, p1_xy, p2_xy, (90, 255, 190), 2, cv2.LINE_AA)
        if is_metric:
            s1 = sample_region_with_uncertainty(
                depth_map, p1_xy[0], p1_xy[1], confidence_map=confidence_map
            )
            s2 = sample_region_with_uncertainty(
                depth_map, p2_xy[0], p2_xy[1], confidence_map=confidence_map
            )
            dist, sigma_d = distance_3d_with_uncertainty(
                p1_xy[0], p1_xy[1], s1, p2_xy[0], p2_xy[1], s2, intr
            )
            mid_x = (p1_xy[0] + p2_xy[0]) // 2
            mid_y = (p1_xy[1] + p2_xy[1]) // 2
            _draw_pill_label(
                panel,
                mid_x + 6,
                mid_y - 6,
                f"3D: {format_depth_with_sigma(dist, sigma_d, True)}",
                fg=(110, 255, 200),
            )


def _draw_nearest_target(
    panel: np.ndarray,
    nearest: NearestObstacle,
    is_metric: bool,
    alert_threshold_m: float,
    ignore_bottom_ratio: float,
) -> None:
    """Draw corner brackets, subtle highlight, centroid lock, and distance badge on closest object."""
    h, w = panel.shape[:2]
    color = _proximity_color(nearest.distance, is_metric, alert_threshold_m)
    bx, by, bw, bh = nearest.bbox
    x0 = max(0, bx)
    y0 = max(0, by)
    x1 = min(w - 1, bx + bw)
    y1 = min(h - 1, by + bh)

    if x1 > x0 + 4 and y1 > y0 + 4:
        roi = panel[y0:y1, x0:x1]
        tint = np.empty_like(roi)
        tint[:] = color
        cv2.addWeighted(tint, 0.12, roi, 0.88, 0, roi)

    corner = max(10, min(26, min(bw, bh) // 3))
    thick = 2
    cv2.line(panel, (x0, y0), (min(x1, x0 + corner), y0), color, thick, cv2.LINE_AA)
    cv2.line(panel, (x0, y0), (x0, min(y1, y0 + corner)), color, thick, cv2.LINE_AA)
    cv2.line(panel, (x1, y0), (max(x0, x1 - corner), y0), color, thick, cv2.LINE_AA)
    cv2.line(panel, (x1, y0), (x1, min(y1, y0 + corner)), color, thick, cv2.LINE_AA)
    cv2.line(panel, (x0, y1), (min(x1, x0 + corner), y1), color, thick, cv2.LINE_AA)
    cv2.line(panel, (x0, y1), (x0, max(y0, y1 - corner)), color, thick, cv2.LINE_AA)
    cv2.line(panel, (x1, y1), (max(x0, x1 - corner), y1), color, thick, cv2.LINE_AA)
    cv2.line(panel, (x1, y1), (x1, max(y0, y1 - corner)), color, thick, cv2.LINE_AA)

    cv2.circle(panel, (nearest.x, nearest.y), 7, color, 1, cv2.LINE_AA)
    cv2.circle(panel, (nearest.x, nearest.y), 3, color, -1, cv2.LINE_AA)

    label = f"NEAREST: {format_depth_label(nearest.distance, is_metric)}"
    _draw_pill_label(panel, x0, max(26, y0 - 8), label, fg=color, font_scale=0.50)

    # Subtle secondary obstacle markers for multi-object awareness.
    for sec in nearest.secondary_obstacles:
        sx, sy, sw, sh = sec.bbox
        sx0 = max(0, sx)
        sy0 = max(0, sy)
        sx1 = min(w - 1, sx + sw)
        sy1 = min(h - 1, sy + sh)
        if sx1 > sx0 + 6 and sy1 > sy0 + 6:
            cv2.rectangle(panel, (sx0, sy0), (sx1, sy1), (220, 185, 80), 1, cv2.LINE_AA)
            _draw_pill_label(
                panel,
                sx0,
                max(22, sy0 - 5),
                format_depth_label(sec.distance, is_metric),
                fg=(230, 200, 100),
                font_scale=0.38,
            )

    if ignore_bottom_ratio > 0.10:
        cut_y = int(round(h * (1.0 - ignore_bottom_ratio)))
        for x_dash in range(0, w, 16):
            cv2.line(
                panel,
                (x_dash, cut_y),
                (min(w - 1, x_dash + 8), cut_y),
                (140, 140, 140),
                1,
            )
        cv2.putText(
            panel,
            "Desk/floor zone ignored (G)",
            (10, max(16, cut_y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (175, 175, 175),
            1,
            cv2.LINE_AA,
        )


def _overlay_nearest_card(
    canvas: np.ndarray,
    nearest: NearestObstacle,
    is_metric: bool,
    alert_threshold_m: float,
) -> None:
    """Draw a dedicated bottom-left telemetry card for the closest detected object."""
    ch, cw = canvas.shape[:2]
    card_w = min(292, cw - 20)
    card_h = 92 if is_metric else 62
    if card_w < 170 or card_h + 44 > ch:
        return

    x0 = 10
    y1 = ch - 10
    y0 = y1 - card_h
    x1 = x0 + card_w
    color = _proximity_color(nearest.distance, is_metric, alert_threshold_m)

    roi = canvas[y0:y1, x0:x1]
    bg = np.full_like(roi, (18, 20, 24))
    cv2.addWeighted(bg, 0.80, roi, 0.20, 0, roi)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 1)

    header = f"NEAREST OBJECT ({int(round(nearest.confidence * 100))}%)"
    if nearest.plane_filtered:
        header += " [3D Plane]"
    cv2.putText(
        canvas,
        header,
        (x0 + 8, y0 + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (190, 200, 205),
        1,
        cv2.LINE_AA,
    )

    dist_txt = format_depth_label(nearest.distance, is_metric)
    cv2.putText(
        canvas,
        dist_txt,
        (x0 + 8, y0 + 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.80,
        color,
        2,
        cv2.LINE_AA,
    )

    if is_metric:
        sigma_cm = max(1, int(round(nearest.distance_sigma_m * 100.0)))
        cv2.putText(
            canvas,
            f"+/-{sigma_cm}cm | {nearest.direction_label}",
            (x0 + 128, y0 + 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (230, 235, 240),
            1,
            cv2.LINE_AA,
        )

        bar_x0 = x0 + 8
        bar_x1 = x1 - 8
        bar_y0 = y0 + 49
        bar_y1 = y0 + 57
        cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x1, bar_y1), (45, 50, 56), -1)
        closeness = float(np.clip(1.0 - (nearest.distance - 0.25) / 3.25, 0.05, 1.0))
        fill_x = bar_x0 + int(round((bar_x1 - bar_x0) * closeness))
        cv2.rectangle(canvas, (bar_x0, bar_y0), (fill_x, bar_y1), color, -1)

        size_w_cm = int(round(nearest.width_m * 100.0))
        size_h_cm = int(round(nearest.height_m * 100.0))
        detail = f"Z: {nearest.depth_z:.2f}m | Size: ~{size_w_cm}x{size_h_cm}cm"
        cv2.putText(
            canvas,
            detail,
            (x0 + 8, y0 + 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            (185, 195, 200),
            1,
            cv2.LINE_AA,
        )

        if nearest.approach_speed_mps > 0.10:
            motion = f"Approaching {nearest.approach_speed_mps:.2f} m/s"
            if nearest.ttc_seconds is not None and nearest.ttc_seconds < 10.0:
                motion += f" (TTC {nearest.ttc_seconds:.1f}s)"
            m_color = (70, 95, 255)
        elif nearest.approach_speed_mps < -0.10:
            motion = f"Receding {abs(nearest.approach_speed_mps):.2f} m/s"
            m_color = (255, 210, 90)
        elif abs(nearest.lateral_speed_mps) > 0.18:
            side = "right" if nearest.lateral_speed_mps > 0 else "left"
            motion = f"Crossing {side} {abs(nearest.lateral_speed_mps):.2f} m/s"
            m_color = (110, 225, 255)
        else:
            motion = "Motion: Steady"
            m_color = (150, 160, 165)

        cv2.putText(
            canvas,
            motion,
            (x0 + 8, y0 + 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            m_color,
            1,
            cv2.LINE_AA,
        )


def _build_legend(
    height: int,
    colormap_code: int,
    v_min: float,
    v_max: float,
    is_metric: bool,
) -> np.ndarray:
    """Create a vertical colorbar legend matching `colorize_depth` orientation."""
    legend = np.full((height, LEGEND_WIDTH, 3), 20, dtype=np.uint8)
    bar_top = 30
    bar_bottom = max(bar_top + 24, height - 30)
    bar_h = bar_bottom - bar_top

    gradient = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape(bar_h, 1)
    gradient_2d = np.repeat(gradient, 18, axis=1)
    colored_bar = cv2.applyColorMap(gradient_2d, colormap_code)
    legend[bar_top:bar_bottom, 10:28] = colored_bar
    cv2.rectangle(legend, (10, bar_top), (28, bar_bottom), (85, 85, 85), 1)

    if is_metric:
        top_text = f"{v_min:.1f}m"
        mid_text = f"{(v_min + v_max) * 0.5:.1f}m"
        bot_text = f"{v_max:.1f}m"
        cv2.putText(
            legend,
            mid_text,
            (32, (bar_top + bar_bottom) // 2 + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
    else:
        top_text = "Near"
        bot_text = "Far"

    cv2.putText(
        legend,
        top_text,
        (6, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        legend,
        bot_text,
        (6, height - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (175, 175, 175),
        1,
        cv2.LINE_AA,
    )
    return legend


def _overlay_radar(canvas: np.ndarray, radar: np.ndarray) -> None:
    rh, rw = radar.shape[:2]
    ch, cw = canvas.shape[:2]
    if rh + 16 > ch or rw + 16 > cw:
        return
    x1 = cw - 10
    y1 = ch - 10
    x0 = x1 - rw
    y0 = y1 - rh
    roi = canvas[y0:y1, x0:x1]
    blended = cv2.addWeighted(roi, 0.22, radar, 0.78, 0)
    canvas[y0:y1, x0:x1] = blended


def _draw_biometric_anchor(
    panel: np.ndarray,
    face_obs: FaceMetricObservation,
) -> None:
    """Draw a subtle cyan IPD biometric scale-lock indicator on the RGB panel."""
    rx, ry = int(round(face_obs.right_eye[0])), int(round(face_obs.right_eye[1]))
    lx, ly = int(round(face_obs.left_eye[0])), int(round(face_obs.left_eye[1]))
    color = (240, 225, 60)
    cv2.line(panel, (rx, ry), (lx, ly), color, 1, cv2.LINE_AA)
    cv2.circle(panel, (rx, ry), 3, color, 1, cv2.LINE_AA)
    cv2.circle(panel, (lx, ly), 3, color, 1, cv2.LINE_AA)
    mid_x = (rx + lx) // 2
    tag_y = max(20, min(ry, ly) - 16)
    _draw_pill_label(
        panel,
        mid_x - 36,
        tag_y,
        f"IPD {format_depth_label(face_obs.biometric_z_m, True)}",
        fg=color,
        font_scale=0.38,
    )


def _overlay_help(canvas: np.ndarray) -> None:
    lines = [
        "KEYBOARD SHORTCUTS (H to close)",
        "Left click    : Place pin (2+ pins = 3D ruler with +/-cm)",
        "Right click/C : Clear all pins",
        "1..7          : Split / Depth / Overlay / Contours / Bokeh / Normals / Conf",
        "T / N / D / A : 2D Radar / Nearest object / 3D Ruler / Alert",
        "G / F / U     : 3D RANSAC plane / RGB Guided Filter / Flip TTA",
        "X / B / L     : Biometric Auto-Cal / Scale lock / Adaptive auto-res",
        "+ / -         : Increase or decrease AI inference resolution",
        "M             : Cycle colormap",
        "[ ] / , . / K : Adjust scale / offset / Save calibration (R reset)",
        "Space         : Pause / resume",
        "S / P / V     : Snapshot PNG+NPY / Export 3D PLY cloud / Record MP4",
        "Q / Esc       : Quit",
    ]
    box_w = min(630, canvas.shape[1] - 24)
    box_h = 23 * len(lines) + 22
    x0 = max(12, (canvas.shape[1] - box_w) // 2)
    y0 = max(12, (canvas.shape[0] - box_h) // 2)
    x1 = min(canvas.shape[1] - 12, x0 + box_w)
    y1 = min(canvas.shape[0] - 12, y0 + box_h)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (16, 18, 22), -1)
    cv2.addWeighted(overlay, 0.86, canvas, 0.14, 0, canvas)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (90, 210, 255), 1)

    for idx, text in enumerate(lines):
        color = (90, 225, 255) if idx == 0 else (230, 230, 230)
        cv2.putText(
            canvas,
            text,
            (x0 + 14, y0 + 25 + idx * 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            color,
            1,
            cv2.LINE_AA,
        )


def render_composite_frame(
    frame_bgr: np.ndarray,
    result: DepthResult,
    state: ViewerState,
    fps: float,
    device_badge: str,
    calibration_scale: float,
    now: float,
    cam_fps: Optional[float] = None,
    calibration_shift: float = 0.0,
    guided_filter: bool = True,
    use_tta: bool = False,
    scale_stabilize: bool = True,
    auto_resolution: bool = False,
    auto_scale: bool = False,
) -> np.ndarray:
    """Compose RGB, colorized depth, 3D overlays, virtual LiDAR radar, legend, and HUD."""
    frame_h, frame_w = frame_bgr.shape[:2]
    mode = state.view_mode
    depth_bgr, v_min, v_max = colorize_depth(
        result.depth_map,
        is_metric=result.is_metric,
        colormap=state.colormap_code,
        range_tracker=state.range_tracker,
    )

    cx, cy = frame_w // 2, frame_h // 2
    center_sample = sample_region_with_uncertainty(
        result.depth_map, cx, cy, confidence_map=result.confidence_map
    )
    center_val = center_sample.value
    center_label = format_depth_with_sigma(center_val, center_sample.sigma, result.is_metric)

    nearest: Optional[NearestObstacle] = None
    if state.show_nearest or state.show_alert or state.show_radar:
        depth_token = (
            id(result.depth_map),
            state.ignore_bottom_ratio,
            state.exclude_support_plane,
        )
        if state._last_depth_token != depth_token or state._cached_nearest is None:
            state._cached_nearest = state.nearest_tracker.update(
                result.depth_map,
                is_metric=result.is_metric,
                now=now,
                hfov_deg=state.hfov_deg,
                ignore_bottom_ratio=state.ignore_bottom_ratio,
                exclude_support_plane=state.exclude_support_plane,
                confidence_map=result.confidence_map,
            )
            state._last_depth_token = depth_token
        nearest = state._cached_nearest

    if mode == "split":
        panels = [frame_bgr.copy(), depth_bgr.copy()]
    elif mode == "depth":
        panels = [depth_bgr.copy()]
    elif mode == "overlay":
        panels = [cv2.addWeighted(frame_bgr, 0.45, depth_bgr, 0.55, 0)]
    elif mode == "contours":
        panels = [render_iso_contours(frame_bgr, result.depth_map, result.is_metric, step_m=0.5)]
    elif mode == "normals" and not result.is_metric:
        notice = np.full_like(frame_bgr, 20)
        _draw_pill_label(notice, 12, frame_h // 3, "3D normals need a metric model", fg=(240, 240, 240))
        panels = [notice]
    elif mode == "normals":
        panels = [render_surface_normals(result.depth_map, hfov_deg=state.hfov_deg)]
    elif mode == "confidence":
        panels = [
            render_confidence_overlay(
                frame_bgr,
                result.depth_map,
                is_metric=result.is_metric,
                confidence_map=result.confidence_map,
            )
        ]
    else:
        panels = [
            render_depth_bokeh(
                frame_bgr,
                result.depth_map,
                focus_depth=center_val,
                is_metric=result.is_metric,
            )
        ]

    if result.face_observation is not None and result.auto_scale_locked and panels:
        _draw_biometric_anchor(panels[0], result.face_observation)

    for panel in panels:
        _draw_crosshair(panel, cx, cy, center_label)
        if state.show_nearest and nearest is not None:
            _draw_nearest_target(
                panel,
                nearest,
                is_metric=result.is_metric,
                alert_threshold_m=state.alert_threshold_m,
                ignore_bottom_ratio=0.0 if nearest.plane_filtered else state.ignore_bottom_ratio,
            )
        if state.show_ruler:
            _draw_ruler_segments(
                panel,
                state.pins,
                result.depth_map,
                result.is_metric,
                state.hfov_deg,
                confidence_map=result.confidence_map,
            )
        for idx, (px, py) in enumerate(state.pins, start=1):
            pin_sample = sample_region_with_uncertainty(
                result.depth_map, px, py, confidence_map=result.confidence_map
            )
            _draw_pin(
                panel,
                px,
                py,
                f"#{idx} {format_depth_with_sigma(pin_sample.value, pin_sample.sigma, result.is_metric)}",
            )

        if state.hover_pos is not None:
            hx, hy = state.hover_pos
            hover_val = sample_region_depth(
                result.depth_map, hx, hy, confidence_map=result.confidence_map
            )
            _draw_pin(
                panel,
                hx,
                hy,
                format_depth_label(hover_val, result.is_metric),
                color=(120, 255, 130),
            )

    if mode == "split":
        _draw_pill_label(panels[0], 12, 24, "RGB Camera (No LiDAR)", fg=(240, 240, 240))
        _draw_pill_label(
            panels[1],
            12,
            24,
            f"Depth Map ({state.colormap_name})",
            fg=(240, 240, 240),
        )
        body = np.hstack(panels)
    else:
        _draw_pill_label(
            panels[0],
            12,
            24,
            f"View: {VIEW_LABELS[mode]}",
            fg=(240, 240, 240),
        )
        body = panels[0]

    if state.show_nearest and nearest is not None:
        _overlay_nearest_card(
            body,
            nearest,
            is_metric=result.is_metric,
            alert_threshold_m=state.alert_threshold_m,
        )

    if state.show_radar:
        radar_size = min(190, max(130, frame_h // 2))
        plane = state.nearest_tracker.last_plane
        radar = render_lidar_radar(
            result.depth_map,
            is_metric=result.is_metric,
            hfov_deg=state.hfov_deg,
            size=radar_size,
            plane_mask=plane.inlier_mask if (plane is not None and state.exclude_support_plane) else None,
            nearest=nearest,
        )
        _overlay_radar(body, radar)

    legend = _build_legend(frame_h, state.colormap_code, v_min, v_max, result.is_metric)
    body_with_legend = np.hstack([body, legend])

    if state.show_alert and result.is_metric and nearest is not None:
        if nearest.distance < state.alert_threshold_m:
            cv2.rectangle(
                body_with_legend,
                (0, 0),
                (body_with_legend.shape[1], 36),
                (0, 0, 215),
                -1,
            )
            alert_msg = (
                f"PROXIMITY ALERT: nearest object at "
                f"{format_depth_label(nearest.distance, True)} ({nearest.direction_label})"
            )
            cv2.putText(
                body_with_legend,
                alert_msg,
                (14, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    if state.recording:
        cv2.circle(body_with_legend, (body_with_legend.shape[1] - 96, 20), 6, (40, 40, 255), -1)
        cv2.putText(
            body_with_legend,
            "REC",
            (body_with_legend.shape[1] - 84, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (80, 80, 255),
            2,
            cv2.LINE_AA,
        )

    if state.show_help:
        _overlay_help(body_with_legend)

    hud = np.full((HUD_HEIGHT, body_with_legend.shape[1], 3), 18, dtype=np.uint8)
    fps_txt = f"AI: {fps:.1f} FPS ({result.inference_ms:.0f}ms)"
    if cam_fps is not None and cam_fps > 0:
        fps_txt = f"Cam: {cam_fps:.0f} | " + fps_txt

    flags: list[str] = []
    if guided_filter:
        flags.append("GF")
    if use_tta:
        flags.append("TTA")
    if state.exclude_support_plane:
        flags.append("RANSAC")
    if scale_stabilize:
        flags.append("LOCK")
    if auto_resolution:
        flags.append("AUTO")
    if result.auto_scale_locked:
        flags.append("AUTOCAL")
    elif auto_scale and result.is_metric:
        flags.append("CAL...")
    flag_str = f" [{','.join(flags)}]" if flags else ""

    status_parts = [
        fps_txt,
        f"{device_badge} {result.inference_size}px{flag_str}",
        f"Center: {format_depth_label(center_val, result.is_metric)}",
    ]
    if nearest is not None:
        status_parts.append(f"Nearest: {format_depth_label(nearest.distance, result.is_metric)}")
    if result.is_metric:
        if abs(calibration_shift) >= 0.005:
            status_parts.append(f"Cal: x{calibration_scale:.2f}{calibration_shift:+.2f}m")
        else:
            status_parts.append(f"Scale: x{calibration_scale:.2f}")
    if state.paused:
        status_parts.append("PAUSED")
    if state.status_message and now < state.status_until:
        status_parts.append(state.status_message)

    cv2.putText(
        hud,
        " | ".join(status_parts),
        (12, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        hud,
        "Click: measure/3D ruler | 1-7: views | X: auto-cal | G: 3D plane | F: edges | B: lock | L: auto-res | P: 3D PLY | H: help | Q: quit",
        (12, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (160, 170, 175),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([body_with_legend, hud])
