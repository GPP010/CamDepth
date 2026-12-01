"""Central configuration constants, model presets, colormaps, and view modes."""

from __future__ import annotations

from dataclasses import dataclass

import cv2


@dataclass(frozen=True)
class ModelPreset:
    """Configuration for a pretrained monocular depth estimation model."""

    key: str
    model_id: str
    is_metric: bool
    description: str


MODEL_PRESETS: dict[str, ModelPreset] = {
    "indoor": ModelPreset(
        key="indoor",
        model_id="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        is_metric=True,
        description="Indoor metric depth in meters (fast - Small)",
    ),
    "indoor-base": ModelPreset(
        key="indoor-base",
        model_id="depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
        is_metric=True,
        description="Indoor metric depth in meters (higher accuracy - Base)",
    ),
    "indoor-large": ModelPreset(
        key="indoor-large",
        model_id="depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
        is_metric=True,
        description="Indoor metric depth in meters (maximum accuracy - Large)",
    ),
    "outdoor": ModelPreset(
        key="outdoor",
        model_id="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        is_metric=True,
        description="Outdoor metric depth in meters (fast - Small)",
    ),
    "outdoor-base": ModelPreset(
        key="outdoor-base",
        model_id="depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
        is_metric=True,
        description="Outdoor metric depth in meters (higher accuracy - Base)",
    ),
    "relative": ModelPreset(
        key="relative",
        model_id="depth-anything/Depth-Anything-V2-Small-hf",
        is_metric=False,
        description="Relative depth map without metric calibration (fastest)",
    ),
}

COLORMAPS: list[tuple[str, int]] = [
    ("TURBO", cv2.COLORMAP_TURBO),
    ("INFERNO", cv2.COLORMAP_INFERNO),
    ("MAGMA", cv2.COLORMAP_MAGMA),
    ("PLASMA", cv2.COLORMAP_PLASMA),
    ("VIRIDIS", cv2.COLORMAP_VIRIDIS),
]

VIEW_MODES: tuple[str, ...] = (
    "split",
    "depth",
    "overlay",
    "contours",
    "bokeh",
    "normals",
    "confidence",
)
VIEW_LABELS: dict[str, str] = {
    "split": "Split",
    "depth": "Depth",
    "overlay": "Overlay",
    "contours": "Contours 0.5m",
    "bokeh": "3D Bokeh",
    "normals": "3D Normals",
    "confidence": "Confidence",
}

LEGEND_WIDTH = 72
HUD_HEIGHT = 48
