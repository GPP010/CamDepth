"""Unit and integration tests for monocular depth estimation and runtime tuning."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import torch

from depth_detector.camera_app import (
    HUD_HEIGHT,
    LEGEND_WIDTH,
    ViewerState,
    map_display_to_image,
    render_composite_frame,
)
from depth_detector.estimator import (
    DepthResult,
    DynamicRangeTracker,
    MonocularDepthEstimator,
    adaptive_temporal_smooth,
    colorize_depth,
    sample_region_depth,
)
from depth_detector.runtime import configure_runtime


def test_configure_runtime_cpu_and_auto_profiles() -> None:
    cpu_prof = configure_runtime(preferred_device="cpu", precision="auto")
    assert cpu_prof.device.type == "cpu"
    assert cpu_prof.dtype == torch.float32
    assert cpu_prof.recommended_inference_size == 280

    auto_prof = configure_runtime(preferred_device="auto", precision="auto")
    assert auto_prof.device.type in ("cuda", "mps", "xpu", "cpu")
    assert auto_prof.cpu_threads >= 1
    assert "px" in auto_prof.summary()


def test_adaptive_temporal_smooth_reduces_jitter_but_tracks_fast_motion() -> None:
    prev = np.full((32, 32), 2.0, dtype=np.float32)
    curr = np.full((32, 32), 2.02, dtype=np.float32)  # tiny 1% static noise
    curr[0:8, 0:8] = 0.8  # sudden fast moving object (60% change)

    smoothed = adaptive_temporal_smooth(curr, prev, base_alpha=0.2)
    # Static region should remain strongly smoothed near 2.004
    assert smoothed[20, 20] == pytest.approx(2.004, abs=1e-3)
    # Fast-moving region should snap immediately to 0.8 (zero ghosting)
    assert smoothed[4, 4] == pytest.approx(0.8, abs=1e-3)


def test_colorize_depth_metric_inverts_so_closer_is_brighter_channel() -> None:
    depth = np.tile(np.linspace(1.0, 5.0, 100, dtype=np.float32), (50, 1))
    colored, v_min, v_max = colorize_depth(
        depth,
        is_metric=True,
        colormap=cv2.COLORMAP_INFERNO,
        low_percentile=0.0,
        high_percentile=100.0,
    )
    assert colored.shape == (50, 100, 3)
    assert pytest.approx(v_min, abs=1e-4) == 1.0
    assert pytest.approx(v_max, abs=1e-4) == 5.0
    assert int(colored[25, 0].sum()) > int(colored[25, -1].sum())


def test_colorize_depth_handles_constant_map_and_range_tracker() -> None:
    depth = np.full((20, 30), 2.5, dtype=np.float32)
    tracker = DynamicRangeTracker(smoothing=0.5)
    colored, v_min, v_max = colorize_depth(depth, is_metric=True, range_tracker=tracker)
    assert colored.shape == (20, 30, 3)
    assert v_min == 2.5
    assert v_max == 2.5

    lo, hi = tracker.update(1.5, 4.5)
    assert lo == pytest.approx(2.0)
    assert hi == pytest.approx(3.5)


def test_sample_region_depth_is_median_and_clamped() -> None:
    depth = np.ones((20, 20), dtype=np.float32) * 2.0
    depth[10, 10] = 99.0
    assert sample_region_depth(depth, 10, 10, radius=2) == pytest.approx(2.0)
    assert sample_region_depth(depth, -100, 500, radius=2) == pytest.approx(2.0)


def test_map_display_to_image_split_and_single_modes() -> None:
    assert map_display_to_image(100, 50, 640, 480, "split") == (100, 50)
    assert map_display_to_image(740, 50, 640, 480, "split") == (100, 50)
    assert map_display_to_image(1300, 50, 640, 480, "split") is None
    assert map_display_to_image(100, 490, 640, 480, "split") is None

    assert map_display_to_image(100, 50, 640, 480, "depth") == (100, 50)
    assert map_display_to_image(700, 50, 640, 480, "depth") is None


def test_render_composite_frame_all_view_modes() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    depth = np.tile(np.linspace(0.5, 3.5, 320, dtype=np.float32), (240, 1))
    result = DepthResult(
        depth_map=depth,
        is_metric=True,
        min_value=0.5,
        max_value=3.5,
        inference_ms=22.0,
        inference_size=392,
    )
    state = ViewerState(
        pins=[(40, 40), (200, 120)],
        hover_pos=(80, 60),
        show_alert=True,
        show_radar=True,
        show_nearest=True,
        show_ruler=True,
        recording=True,
    )

    # Mode 0: split
    canvas = render_composite_frame(
        frame, result, state, fps=35.0, device_badge="MPS FP16", calibration_scale=1.0, now=1.0, cam_fps=30.0
    )
    assert canvas.shape == (240 + HUD_HEIGHT, 320 * 2 + LEGEND_WIDTH, 3)

    # Modes 1..4: depth, overlay, contours, bokeh
    for mode_idx in (1, 2, 3, 4):
        state.view_mode_idx = mode_idx
        state.show_help = mode_idx == 4
        c = render_composite_frame(
            frame, result, state, fps=35.0, device_badge="MPS FP16", calibration_scale=1.0, now=1.0
        )
        assert c.shape == (240 + HUD_HEIGHT, 320 + LEGEND_WIDTH, 3)


def test_estimator_rejects_invalid_params() -> None:
    with pytest.raises(ValueError):
        MonocularDepthEstimator("indoor", calibration_scale=0.0)
    with pytest.raises(ValueError):
        MonocularDepthEstimator("indoor", temporal_alpha=1.5)


def test_estimator_inference_resolution_stepping_and_calibration_smoke() -> None:
    est = MonocularDepthEstimator("indoor", inference_size=280, calibration_scale=1.0)
    assert est.step_inference_size(+1) == 336
    assert est.step_inference_size(-1) == 280

    img = np.zeros((240, 320, 3), dtype=np.uint8)
    res1 = est.predict(img)
    assert res1.depth_map.shape == (240, 320)
    assert res1.is_metric is True
    assert res1.min_value >= 0.0
    assert np.isfinite(res1.depth_map).all()

    est.calibration_scale = 2.0
    est.temporal_alpha = 0.0
    res2 = est.predict(img)
    assert np.allclose(res2.depth_map, res1.depth_map * 2.0, rtol=1e-2)
