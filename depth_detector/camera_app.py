"""Interactive OpenCV viewer for high-performance monocular depth estimation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np

from depth_detector.estimator import (
    COLORMAPS,
    DepthResult,
    DynamicRangeTracker,
    MonocularDepthEstimator,
    colorize_depth,
    sample_region_depth,
    sample_region_with_uncertainty,
)
from depth_detector.geometry import (
    CalibrationStore,
    NearestObjectTracker,
    NearestObstacle,
    render_depth_bokeh,
    render_iso_contours,
    render_lidar_radar,
)
from depth_detector.math_core import CameraIntrinsics, distance_3d_with_uncertainty
from depth_detector.pipeline import AsyncDepthWorker, LatestFrameGrabber

LEGEND_WIDTH = 72
HUD_HEIGHT = 48
VIEW_MODES = ("split", "depth", "overlay", "contours", "bokeh")
VIEW_LABELS = {
    "split": "Dividida",
    "depth": "Profundidad",
    "overlay": "Superposicion",
    "contours": "Curvas 0.5m",
    "bokeh": "Bokeh 3D",
}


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


def map_display_to_image(
    display_x: int,
    display_y: int,
    frame_width: int,
    frame_height: int,
    view_mode: str,
) -> Optional[tuple[int, int]]:
    """Map a mouse coordinate inside the composite canvas back to `(img_x, img_y)`."""
    if display_y < 0 or display_y >= frame_height:
        return None

    if view_mode == "split":
        if 0 <= display_x < frame_width:
            return (display_x, display_y)
        if frame_width <= display_x < 2 * frame_width:
            return (display_x - frame_width, display_y)
        return None

    if 0 <= display_x < frame_width:
        return (display_x, display_y)
    return None


def format_depth_label(value: float, is_metric: bool) -> str:
    """Format a depth measurement as meters/cm (metric) or relative score."""
    if is_metric:
        if value < 1.0:
            return f"{value * 100.0:.0f} cm"
        return f"{value:.2f} m"
    return f"rel {value:.1f}"


def format_depth_with_sigma(value: float, sigma: float, is_metric: bool) -> str:
    """Format depth along with statistical uncertainty `±cm` when metric."""
    base = format_depth_label(value, is_metric)
    if is_metric and sigma >= 0.005:
        sigma_cm = max(1, int(round(sigma * 100.0)))
        return f"{base} +/-{sigma_cm}cm"
    return base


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
    _draw_pill_label(canvas, cx + 12, cy - 10, f"Centro: {label}", fg=(245, 245, 245))


def _draw_ruler_segments(
    panel: np.ndarray,
    pins: list[tuple[int, int]],
    depth_map: np.ndarray,
    is_metric: bool,
    hfov_deg: float,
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
            s1 = sample_region_with_uncertainty(depth_map, p1_xy[0], p1_xy[1])
            s2 = sample_region_with_uncertainty(depth_map, p2_xy[0], p2_xy[1])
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
        top_text = "Cerca"
        bot_text = "Lejos"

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

    # Subtle translucent highlight inside the detected nearest object's bounding box.
    if x1 > x0 + 4 and y1 > y0 + 4:
        roi = panel[y0:y1, x0:x1]
        tint = np.empty_like(roi)
        tint[:] = color
        cv2.addWeighted(tint, 0.12, roi, 0.88, 0, roi)

    # Corner target brackets.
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

    # Centroid lock reticle.
    cv2.circle(panel, (nearest.x, nearest.y), 7, color, 1, cv2.LINE_AA)
    cv2.circle(panel, (nearest.x, nearest.y), 3, color, -1, cv2.LINE_AA)

    label = f"MAS CERCANO: {format_depth_label(nearest.distance, is_metric)}"
    _draw_pill_label(panel, x0, max(26, y0 - 8), label, fg=color, font_scale=0.50)

    # Visual guide when bottom desk/floor exclusion filter is active.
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
            "Zona mesa/suelo ignorada (G)",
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
    card_w = min(286, cw - 20)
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

    header = f"OBJETO MAS CERCANO ({int(round(nearest.confidence * 100))}%)"
    if nearest.plane_filtered:
        header += " [Plano 3D]"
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

        # Horizontal proximity gauge bar (fuller = closer, range 0.2m..3.5m).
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
        detail = f"Z: {nearest.depth_z:.2f}m | Tam: ~{size_w_cm}x{size_h_cm}cm"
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
            motion = f"Acercandose {nearest.approach_speed_mps:.2f} m/s"
            if nearest.ttc_seconds is not None and nearest.ttc_seconds < 10.0:
                motion += f" (TTC {nearest.ttc_seconds:.1f}s)"
            m_color = (70, 95, 255)
        elif nearest.approach_speed_mps < -0.10:
            motion = f"Alejandose {abs(nearest.approach_speed_mps):.2f} m/s"
            m_color = (255, 210, 90)
        else:
            motion = "Movimiento: Estable"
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


def _overlay_help(canvas: np.ndarray) -> None:
    lines = [
        "ATAJOS DE TECLADO (H para cerrar)",
        "Clic izq      : Fijar marcador (2+ puntos = regla 3D con +/-cm)",
        "Clic der / C  : Borrar marcadores",
        "1..5          : Dividida / Profundidad / Overlay / Curvas / Bokeh",
        "T / N / D / A : Radar 2D / Mas cercano / Regla 3D / Alerta",
        "G             : Filtro plano 3D RANSAC (ignora mesa/suelo real)",
        "F / U         : Filtro guiado RGB (bordes) / Ultra-precision TTA",
        "+ / -         : Subir o bajar resolucion IA en vivo",
        "M             : Cambiar paleta de color",
        "[ ] / , . / K : Calibrar escala / offset / Guardar calibracion (R reset)",
        "Espacio       : Pausar / reanudar",
        "S / V         : Guardar foto+NPY / Grabar video MP4",
        "Q / Esc       : Salir",
    ]
    box_w = min(610, canvas.shape[1] - 24)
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
) -> np.ndarray:
    """Compose RGB, colorized depth, 3D overlays, virtual LiDAR radar, legend, and HUD."""
    frame_h, frame_w = frame_bgr.shape[:2]
    depth_bgr, v_min, v_max = colorize_depth(
        result.depth_map,
        is_metric=result.is_metric,
        colormap=state.colormap_code,
        range_tracker=state.range_tracker,
    )

    cx, cy = frame_w // 2, frame_h // 2
    center_sample = sample_region_with_uncertainty(result.depth_map, cx, cy)
    center_val = center_sample.value
    center_label = format_depth_with_sigma(center_val, center_sample.sigma, result.is_metric)

    nearest: Optional[NearestObstacle] = None
    if state.show_nearest or state.show_alert:
        depth_token = (id(result.depth_map), state.ignore_bottom_ratio, state.exclude_support_plane)
        if state._last_depth_token != depth_token or state._cached_nearest is None:
            state._cached_nearest = state.nearest_tracker.update(
                result.depth_map,
                is_metric=result.is_metric,
                now=now,
                hfov_deg=state.hfov_deg,
                ignore_bottom_ratio=state.ignore_bottom_ratio,
                exclude_support_plane=state.exclude_support_plane,
            )
            state._last_depth_token = depth_token
        nearest = state._cached_nearest

    mode = state.view_mode
    if mode == "split":
        panels = [frame_bgr.copy(), depth_bgr.copy()]
    elif mode == "depth":
        panels = [depth_bgr.copy()]
    elif mode == "overlay":
        panels = [cv2.addWeighted(frame_bgr, 0.45, depth_bgr, 0.55, 0)]
    elif mode == "contours":
        panels = [render_iso_contours(frame_bgr, result.depth_map, result.is_metric, step_m=0.5)]
    else:
        panels = [
            render_depth_bokeh(
                frame_bgr,
                result.depth_map,
                focus_depth=center_val,
                is_metric=result.is_metric,
            )
        ]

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
            )
        for idx, (px, py) in enumerate(state.pins, start=1):
            pin_sample = sample_region_with_uncertainty(result.depth_map, px, py)
            _draw_pin(
                panel,
                px,
                py,
                f"#{idx} {format_depth_with_sigma(pin_sample.value, pin_sample.sigma, result.is_metric)}",
            )

        if state.hover_pos is not None:
            hx, hy = state.hover_pos
            hover_val = sample_region_depth(result.depth_map, hx, hy)
            _draw_pin(
                panel,
                hx,
                hy,
                format_depth_label(hover_val, result.is_metric),
                color=(120, 255, 130),
            )

    if mode == "split":
        _draw_pill_label(panels[0], 12, 24, "Camara RGB (sin LiDAR)", fg=(240, 240, 240))
        _draw_pill_label(
            panels[1],
            12,
            24,
            f"Profundidad ({state.colormap_name})",
            fg=(240, 240, 240),
        )
        body = np.hstack(panels)
    else:
        _draw_pill_label(
            panels[0],
            12,
            24,
            f"Vista: {VIEW_LABELS[mode]}",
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
        radar = render_lidar_radar(
            result.depth_map,
            is_metric=result.is_metric,
            hfov_deg=state.hfov_deg,
            size=radar_size,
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
                f"ALERTA PROXIMIDAD: objeto mas cercano a "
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

    # Bottom HUD bar.
    hud = np.full((HUD_HEIGHT, body_with_legend.shape[1], 3), 18, dtype=np.uint8)
    fps_txt = f"IA: {fps:.1f} FPS ({result.inference_ms:.0f}ms)"
    if cam_fps is not None and cam_fps > 0:
        fps_txt = f"Cam: {cam_fps:.0f} | " + fps_txt

    flags: list[str] = []
    if guided_filter:
        flags.append("GF")
    if use_tta:
        flags.append("TTA")
    if state.exclude_support_plane:
        flags.append("RANSAC")
    flag_str = f" [{','.join(flags)}]" if flags else ""

    status_parts = [
        fps_txt,
        f"{device_badge} {result.inference_size}px{flag_str}",
        f"Centro: {format_depth_label(center_val, result.is_metric)}",
    ]
    if nearest is not None:
        status_parts.append(f"Min: {format_depth_label(nearest.distance, result.is_metric)}")
    if result.is_metric:
        if abs(calibration_shift) >= 0.005:
            status_parts.append(f"Cal: x{calibration_scale:.2f}{calibration_shift:+.2f}m")
        else:
            status_parts.append(f"Escala: x{calibration_scale:.2f}")
    if state.paused:
        status_parts.append("PAUSA")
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
        "Clic: medir/regla 3D | 1-5: vistas | G: plano 3D | F: bordes | U: TTA | +/-: res | [] ,. K: calibrar | H: ayuda | Q: salir",
        (12, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (160, 170, 175),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([body_with_legend, hud])


def _save_snapshot(
    canvas: np.ndarray,
    depth_map: Optional[np.ndarray] = None,
    output_dir: Path = Path("captures"),
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    img_path = output_dir / f"depth_{stamp}.png"
    cv2.imwrite(str(img_path), canvas)
    if depth_map is not None:
        np.save(str(output_dir / f"depth_{stamp}.npy"), depth_map)
    return img_path


def _open_video_writer(
    canvas_shape: tuple[int, int],
    fps: float = 24.0,
    output_dir: Path = Path("captures"),
) -> tuple[cv2.VideoWriter, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"depth_rec_{stamp}.mp4"
    h, w = canvas_shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, max(10.0, min(30.0, fps)), (w, h))
    return writer, out_path


def _handle_key(
    key: int,
    state: ViewerState,
    estimator: MonocularDepthEstimator,
    last_canvas: Optional[np.ndarray],
    last_depth: Optional[np.ndarray],
    now: float,
    camera_key: str,
    calibration_store: CalibrationStore,
) -> tuple[bool, Optional[str]]:
    """Process keyboard shortcuts. Returns `(keep_running, action_tag)`."""
    if key == -1:
        return True, None
    ch = key & 0xFF
    if ch in (ord("q"), 27):
        return False, None
    if ch in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
        state.view_mode_idx = ch - ord("1")
    elif ch == ord("m"):
        state.colormap_idx = (state.colormap_idx + 1) % len(COLORMAPS)
    elif ch == ord("c"):
        state.pins.clear()
    elif ch == ord(" "):
        state.paused = not state.paused
        return True, "toggle_pause"
    elif ch == ord("a"):
        state.show_alert = not state.show_alert
    elif ch == ord("t"):
        state.show_radar = not state.show_radar
    elif ch == ord("n"):
        state.show_nearest = not state.show_nearest
        if state.show_nearest:
            state.nearest_tracker.reset()
    elif ch == ord("g"):
        state.exclude_support_plane = not state.exclude_support_plane
        if state.exclude_support_plane:
            state.status_message = "Filtro plano 3D RANSAC (mesa/suelo): ON"
        else:
            state.status_message = "Filtro plano 3D RANSAC: OFF"
        state.nearest_tracker.reset()
        state.status_until = now + 2.2
    elif ch == ord("f"):
        estimator.guided_filter = not estimator.guided_filter
        state.status_message = (
            "Filtro guiado RGB (bordes): ON" if estimator.guided_filter else "Filtro guiado RGB: OFF"
        )
        state.status_until = now + 2.2
    elif ch == ord("u"):
        estimator.use_tta = not estimator.use_tta
        state.status_message = (
            "Ultra-precision TTA (Flip): ON" if estimator.use_tta else "Ultra-precision TTA: OFF"
        )
        state.status_until = now + 2.2
    elif ch == ord("d"):
        state.show_ruler = not state.show_ruler
    elif ch == ord("h"):
        state.show_help = not state.show_help
    elif ch in (ord("+"), ord("=")):
        new_sz = estimator.step_inference_size(+1)
        state.status_message = f"Resolucion IA: {new_sz}px"
        state.status_until = now + 2.0
    elif ch in (ord("-"), ord("_")):
        new_sz = estimator.step_inference_size(-1)
        state.status_message = f"Resolucion IA: {new_sz}px"
        state.status_until = now + 2.0
    elif ch == ord("["):
        estimator.calibration_scale = max(0.2, round(estimator.calibration_scale - 0.05, 2))
        state.nearest_tracker.reset()
    elif ch == ord("]"):
        estimator.calibration_scale = min(5.0, round(estimator.calibration_scale + 0.05, 2))
        state.nearest_tracker.reset()
    elif ch == ord(","):
        estimator.calibration_shift = max(-1.5, round(estimator.calibration_shift - 0.02, 2))
        state.nearest_tracker.reset()
    elif ch == ord("."):
        estimator.calibration_shift = min(1.5, round(estimator.calibration_shift + 0.02, 2))
        state.nearest_tracker.reset()
    elif ch == ord("r"):
        estimator.calibrator.reset()
        state.range_tracker.reset()
        state.nearest_tracker.reset()
        state.status_message = "Calibracion reiniciada (x1.00 +0.00m)"
        state.status_until = now + 2.0
    elif ch == ord("k"):
        calibration_store.save(
            camera_key,
            estimator.calibration_scale,
            state.hfov_deg,
            calibrator=estimator.calibrator,
        )
        state.status_message = (
            f"Calibracion guardada (x{estimator.calibration_scale:.2f} {estimator.calibration_shift:+.2f}m)"
        )
        state.status_until = now + 2.5
    elif ch == ord("s") and last_canvas is not None:
        saved = _save_snapshot(last_canvas, last_depth)
        state.status_message = f"Guardado: {saved.name} + .npy"
        state.status_until = now + 2.5
    elif ch == ord("v"):
        return True, "toggle_record"
    return True, None


def _attach_mouse_handler(
    window_name: str,
    state: ViewerState,
    frame_size_ref: list[tuple[int, int]],
) -> None:
    def on_mouse(event: int, x: int, y: int, _flags: int, _userdata: object) -> None:
        frame_w, frame_h = frame_size_ref[0]
        mapped = map_display_to_image(x, y, frame_w, frame_h, state.view_mode)
        if event == cv2.EVENT_MOUSEMOVE:
            state.hover_pos = mapped
        elif event == cv2.EVENT_LBUTTONDOWN and mapped is not None:
            state.pins.append(mapped)
        elif event == cv2.EVENT_RBUTTONDOWN:
            state.pins.clear()

    cv2.setMouseCallback(window_name, on_mouse)


def run_image_mode(
    estimator: MonocularDepthEstimator,
    image_path: Path,
    output_path: Optional[Path] = None,
    alert_distance: float = 0.8,
    hfov_deg: float = 65.0,
    show_radar: bool = True,
    ignore_bottom_ratio: float = 0.05,
    exclude_support_plane: bool = False,
) -> None:
    """Run depth estimation on a static image (headless save or interactive window)."""
    frame_bgr = cv2.imread(str(image_path))
    if frame_bgr is None:
        raise FileNotFoundError(f"No se pudo abrir la imagen: {image_path}")

    if output_path is None and max(frame_bgr.shape[:2]) > 720:
        h, w = frame_bgr.shape[:2]
        scale = 720.0 / max(h, w)
        frame_bgr = cv2.resize(
            frame_bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    saved_cal = estimator.calibrator
    # Compute uncalibrated depth once so live scale/shift adjustments remain exact.
    estimator.calibrator = type(saved_cal)(scale=1.0, shift=0.0)
    try:
        raw_result = estimator.predict(frame_bgr)
    finally:
        estimator.calibrator = saved_cal

    calibrated_depth = (
        estimator.calibrator.apply(raw_result.depth_map)
        if raw_result.is_metric
        else raw_result.depth_map
    )
    result = DepthResult(
        depth_map=calibrated_depth,
        is_metric=raw_result.is_metric,
        min_value=float(np.min(calibrated_depth)),
        max_value=float(np.max(calibrated_depth)),
        inference_ms=raw_result.inference_ms,
        inference_size=raw_result.inference_size,
    )
    state = ViewerState(
        alert_threshold_m=alert_distance,
        hfov_deg=hfov_deg,
        show_radar=show_radar,
        ignore_bottom_ratio=ignore_bottom_ratio,
        exclude_support_plane=exclude_support_plane,
    )

    if output_path is not None:
        canvas = render_composite_frame(
            frame_bgr,
            result,
            state,
            fps=1000.0 / max(result.inference_ms, 1.0),
            device_badge=estimator.profile.badge,
            calibration_scale=estimator.calibration_scale,
            now=0.0,
            calibration_shift=estimator.calibration_shift,
            guided_filter=estimator.guided_filter,
            use_tta=estimator.use_tta,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), canvas)
        print(f"Resultado guardado en: {output_path}")
        return

    window_name = "Depth Detector Pro (Camara RGB)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    frame_h, frame_w = frame_bgr.shape[:2]
    _attach_mouse_handler(window_name, state, [(frame_w, frame_h)])
    cal_store = CalibrationStore()

    while True:
        now = time.perf_counter()
        scaled_depth = (
            estimator.calibrator.apply(raw_result.depth_map)
            if raw_result.is_metric
            else raw_result.depth_map
        )
        scaled_result = DepthResult(
            depth_map=scaled_depth,
            is_metric=raw_result.is_metric,
            min_value=float(np.min(scaled_depth)),
            max_value=float(np.max(scaled_depth)),
            inference_ms=raw_result.inference_ms,
            inference_size=raw_result.inference_size,
        )
        canvas = render_composite_frame(
            frame_bgr,
            scaled_result,
            state,
            fps=1000.0 / max(raw_result.inference_ms, 1.0),
            device_badge=estimator.profile.badge,
            calibration_scale=estimator.calibration_scale,
            now=now,
            calibration_shift=estimator.calibration_shift,
            guided_filter=estimator.guided_filter,
            use_tta=estimator.use_tta,
        )
        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(25)
        keep, _ = _handle_key(
            key, state, estimator, canvas, scaled_depth, now, "image", cal_store
        )
        if not keep or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


def run_capture_loop(
    estimator: MonocularDepthEstimator,
    camera_index: int = 0,
    video_path: Optional[Path] = None,
    width: int = 640,
    height: int = 480,
    alert_distance: float = 0.8,
    hfov_deg: float = 65.0,
    show_radar: bool = True,
    use_async: bool = True,
    ignore_bottom_ratio: float = 0.05,
    exclude_support_plane: bool = False,
) -> None:
    """Run live monocular depth detection on a webcam (async) or video file (sync)."""
    source: int | str = str(video_path) if video_path is not None else camera_index
    cap = cv2.VideoCapture(source)

    if video_path is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        if video_path is not None:
            raise RuntimeError(f"No se pudo abrir el video: {video_path}")
        raise RuntimeError(
            f"No se pudo abrir la cámara {camera_index}. "
            "En macOS, verifica Ajustes del Sistema -> Privacidad y seguridad -> Cámara "
            "para tu terminal o IDE."
        )

    window_name = "Depth Detector Pro (Camara RGB)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    state = ViewerState(
        alert_threshold_m=alert_distance,
        hfov_deg=hfov_deg,
        show_radar=show_radar,
        ignore_bottom_ratio=ignore_bottom_ratio,
        exclude_support_plane=exclude_support_plane,
    )
    camera_key = f"camera_{camera_index}" if video_path is None else f"video_{video_path.name}"
    cal_store = CalibrationStore()
    frame_size_ref = [(width, height)]
    _attach_mouse_handler(window_name, state, frame_size_ref)

    last_frame: Optional[np.ndarray] = None
    last_result: Optional[DepthResult] = None
    last_canvas: Optional[np.ndarray] = None
    writer: Optional[cv2.VideoWriter] = None
    writer_size: Optional[tuple[int, int]] = None

    async_enabled = use_async and video_path is None
    grabber: Optional[LatestFrameGrabber] = None
    worker: Optional[AsyncDepthWorker] = None
    sync_fps = 0.0
    prev_tick = time.perf_counter()

    try:
        if async_enabled:
            grabber = LatestFrameGrabber(cap)
            worker = AsyncDepthWorker(grabber, estimator)
            grabber.start()
            worker.start()

        while True:
            if async_enabled:
                assert worker is not None and grabber is not None
                _, frame_bgr, result = worker.latest()
                if frame_bgr is not None and result is not None:
                    last_frame = frame_bgr
                    last_result = result
                    frame_size_ref[0] = (frame_bgr.shape[1], frame_bgr.shape[0])
                ai_fps = worker.fps
                cam_fps: Optional[float] = grabber.fps
            else:
                if not state.paused or last_frame is None:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        if video_path is not None:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            estimator.reset_temporal_state()
                            continue
                        raise RuntimeError("Se perdió la señal de la cámara.")

                    last_frame = frame_bgr
                    frame_size_ref[0] = (frame_bgr.shape[1], frame_bgr.shape[0])
                    last_result = estimator.predict(frame_bgr)

                    now_t = time.perf_counter()
                    inst = 1.0 / max(now_t - prev_tick, 1e-4)
                    prev_tick = now_t
                    sync_fps = inst if sync_fps == 0.0 else 0.85 * sync_fps + 0.15 * inst
                ai_fps = sync_fps
                cam_fps = None

            now_sec = time.perf_counter()
            if last_frame is not None and last_result is not None:
                last_canvas = render_composite_frame(
                    last_frame,
                    last_result,
                    state,
                    fps=ai_fps,
                    device_badge=estimator.profile.badge,
                    calibration_scale=estimator.calibration_scale,
                    now=now_sec,
                    cam_fps=cam_fps,
                    calibration_shift=estimator.calibration_shift,
                    guided_filter=estimator.guided_filter,
                    use_tta=estimator.use_tta,
                )
                cv2.imshow(window_name, last_canvas)

                if state.recording and writer is not None:
                    ch, cw = last_canvas.shape[:2]
                    if writer_size == (ch, cw):
                        writer.write(last_canvas)
                    else:
                        # View mode changed canvas width while recording: resize frame to match writer.
                        assert writer_size is not None
                        writer.write(cv2.resize(last_canvas, (writer_size[1], writer_size[0])))

            key = cv2.waitKey(1 if not async_enabled else 8)
            keep, action = _handle_key(
                key,
                state,
                estimator,
                last_canvas,
                last_result.depth_map if last_result is not None else None,
                now_sec,
                camera_key,
                cal_store,
            )
            if action == "toggle_pause" and worker is not None:
                worker.set_paused(state.paused)
            elif action == "toggle_record" and last_canvas is not None:
                if not state.recording:
                    writer_size = (last_canvas.shape[0], last_canvas.shape[1])
                    writer, rec_path = _open_video_writer(writer_size, fps=max(ai_fps, 20.0))
                    state.recording = True
                    state.status_message = f"Grabando: {rec_path.name}"
                    state.status_until = now_sec + 2.5
                else:
                    if writer is not None:
                        writer.release()
                        writer = None
                    state.recording = False
                    state.status_message = "Grabacion detenida"
                    state.status_until = now_sec + 2.5

            if not keep or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if worker is not None:
            worker.stop()
        if grabber is not None:
            grabber.stop()
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()
