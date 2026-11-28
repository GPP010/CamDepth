"""High-performance monocular camera depth estimation package (no LiDAR required)."""

from depth_detector.app import map_display_to_image, run_capture_loop, run_image_mode
from depth_detector.calibration import CalibrationStore
from depth_detector.config import (
    COLORMAPS,
    HUD_HEIGHT,
    LEGEND_WIDTH,
    MODEL_PRESETS,
    VIEW_LABELS,
    VIEW_MODES,
    ModelPreset,
)
from depth_detector.effects import (
    render_depth_bokeh,
    render_iso_contours,
    render_lidar_radar,
)
from depth_detector.estimator import (
    DepthResult,
    DynamicRangeTracker,
    MonocularDepthEstimator,
    adaptive_temporal_smooth,
    colorize_depth,
    run_benchmark,
    sample_region_depth,
    sample_region_with_uncertainty,
)
from depth_detector.math_core import (
    CameraIntrinsics,
    ConstantVelocityKalman1D,
    DepthSample,
    MetricCalibrator,
    Plane3D,
    Point3D,
    detect_support_plane_ransac,
    distance_3d_with_uncertainty,
    fast_guided_filter,
    robust_sample_depth,
)
from depth_detector.rendering import (
    ViewerState,
    format_depth_label,
    format_depth_with_sigma,
    render_composite_frame,
)
from depth_detector.runtime import HardwareProfile, configure_runtime, select_device
from depth_detector.tracker import (
    NearestObjectTracker,
    NearestObstacle,
    compute_focal_length_px,
    distance_3d,
    find_nearest_point,
    pixel_to_3d,
)

__all__ = [
    "COLORMAPS",
    "HUD_HEIGHT",
    "LEGEND_WIDTH",
    "MODEL_PRESETS",
    "VIEW_LABELS",
    "VIEW_MODES",
    "CalibrationStore",
    "CameraIntrinsics",
    "ConstantVelocityKalman1D",
    "DepthResult",
    "DepthSample",
    "DynamicRangeTracker",
    "HardwareProfile",
    "MetricCalibrator",
    "ModelPreset",
    "MonocularDepthEstimator",
    "NearestObjectTracker",
    "NearestObstacle",
    "Plane3D",
    "Point3D",
    "ViewerState",
    "adaptive_temporal_smooth",
    "colorize_depth",
    "compute_focal_length_px",
    "configure_runtime",
    "detect_support_plane_ransac",
    "distance_3d",
    "distance_3d_with_uncertainty",
    "fast_guided_filter",
    "find_nearest_point",
    "format_depth_label",
    "format_depth_with_sigma",
    "map_display_to_image",
    "pixel_to_3d",
    "render_composite_frame",
    "render_depth_bokeh",
    "render_iso_contours",
    "render_lidar_radar",
    "robust_sample_depth",
    "run_benchmark",
    "run_capture_loop",
    "run_image_mode",
    "sample_region_depth",
    "sample_region_with_uncertainty",
    "select_device",
]
