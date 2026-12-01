"""Tests for 3D tracking, virtual radar, depth effects, calibration store, and async pipeline."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from depth_detector.calibration import CalibrationStore
from depth_detector.effects import (
    render_confidence_overlay,
    render_depth_bokeh,
    render_iso_contours,
    render_lidar_radar,
    render_surface_normals,
)
from depth_detector.estimator import DepthResult
from depth_detector.pipeline import AsyncDepthWorker, LatestFrameGrabber
from depth_detector.tracker import (
    NearestObjectTracker,
    distance_3d,
    find_nearest_point,
    pixel_to_3d,
)


def test_pixel_to_3d_and_distance_3d() -> None:
    center = pixel_to_3d(320, 240, 2.0, frame_width=640, frame_height=480, hfov_deg=90.0)
    assert center.x == pytest.approx(0.0, abs=1e-6)
    assert center.y == pytest.approx(0.0, abs=1e-6)
    assert center.z == pytest.approx(2.0)

    right_edge = pixel_to_3d(640, 240, 2.0, frame_width=640, frame_height=480, hfov_deg=90.0)
    assert right_edge.x == pytest.approx(2.0, abs=1e-4)
    assert distance_3d(center, right_edge) == pytest.approx(2.0, abs=1e-4)


def test_find_nearest_point_metric_and_relative() -> None:
    metric_map = np.full((240, 320), 4.0, dtype=np.float32)
    metric_map[100:140, 210:260] = 0.75
    metric_map[30, 40] = 0.12  # single-pixel glare spike ignored by median + area filtering
    nearest = find_nearest_point(metric_map, is_metric=True, hfov_deg=65.0)
    assert 205 <= nearest.x <= 265
    assert 95 <= nearest.y <= 145
    assert nearest.depth_z == pytest.approx(0.75, abs=0.05)
    assert nearest.distance > nearest.depth_z
    assert nearest.bearing_deg > 5.0
    assert "RIGHT" in nearest.direction_label
    assert nearest.width_m > 0.05
    assert nearest.height_m > 0.05
    assert nearest.bbox[2] >= 30 and nearest.bbox[3] >= 25

    rel_map = np.full((240, 320), 10.0, dtype=np.float32)
    rel_map[40:80, 80:120] = 95.0
    nearest_rel = find_nearest_point(rel_map, is_metric=False)
    assert 75 <= nearest_rel.x <= 125
    assert 35 <= nearest_rel.y <= 85


def test_find_nearest_ignores_bottom_desk_region() -> None:
    depth = np.full((240, 320), 3.0, dtype=np.float32)
    depth[198:240, :] = 0.35
    depth[80:140, 120:200] = 1.10

    without_filter = find_nearest_point(depth, is_metric=True, ignore_bottom_ratio=0.05)
    assert without_filter.depth_z < 0.6

    with_filter = find_nearest_point(depth, is_metric=True, ignore_bottom_ratio=0.22)
    assert with_filter.depth_z == pytest.approx(1.10, abs=0.08)
    assert 110 <= with_filter.x <= 210
    assert 70 <= with_filter.y <= 150


def test_nearest_object_tracker_estimates_approach_speed_and_ttc() -> None:
    tracker = NearestObjectTracker(smoothing=0.6)
    depths = [2.0, 1.8, 1.6, 1.4, 1.2]
    tracked = None
    for idx, d in enumerate(depths):
        m = np.full((240, 320), 4.5, dtype=np.float32)
        m[80:160, 120:200] = d
        tracked = tracker.update(m, is_metric=True, now=idx * 0.2)

    assert tracked is not None
    assert tracked.distance < 1.45
    assert tracked.approach_speed_mps > 0.4
    assert tracked.ttc_seconds is not None and 0.5 < tracked.ttc_seconds < 4.0


def test_radar_contours_and_bokeh_render_valid_images() -> None:
    frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    depth = np.tile(np.linspace(0.5, 4.0, 320, dtype=np.float32), (240, 1))

    radar = render_lidar_radar(depth, is_metric=True, size=180)
    assert radar.shape == (180, 180, 3)

    contours = render_iso_contours(frame, depth, is_metric=True, step_m=0.5)
    assert contours.shape == frame.shape
    assert contours.dtype == np.uint8

    bokeh = render_depth_bokeh(frame, depth, focus_depth=1.5, is_metric=True)
    assert bokeh.shape == frame.shape
    assert bokeh.dtype == np.uint8

    normals_img = render_surface_normals(depth, hfov_deg=65.0)
    assert normals_img.shape == frame.shape
    assert normals_img.dtype == np.uint8

    conf_img = render_confidence_overlay(frame, depth, is_metric=True)
    assert conf_img.shape == frame.shape
    assert conf_img.dtype == np.uint8


def test_multi_object_detection_and_radar_with_plane_mask() -> None:
    depth = np.full((240, 320), 4.0, dtype=np.float32)
    # Two distinct foreground obstacles at similar depth on left and right.
    depth[70:150, 40:100] = 0.90
    depth[70:150, 210:275] = 0.98

    nearest = find_nearest_point(depth, is_metric=True, hfov_deg=65.0)
    assert nearest.depth_z == pytest.approx(0.90, abs=0.06)
    assert len(nearest.secondary_obstacles) >= 1
    assert nearest.secondary_obstacles[0].depth_z == pytest.approx(0.98, abs=0.06)

    plane_mask = np.zeros((72, 96), dtype=bool)
    plane_mask[50:, :] = True
    radar = render_lidar_radar(depth, is_metric=True, size=180, plane_mask=plane_mask, nearest=nearest)
    assert radar.shape == (180, 180, 3)


def test_calibration_store_roundtrip(tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path / "cal.json")
    assert store.load("camera_0") is None

    store.save("camera_0", scale=1.25, fov=72.0)
    loaded = store.load("camera_0")
    assert loaded is not None
    assert loaded["scale"] == pytest.approx(1.25)
    assert loaded["fov"] == pytest.approx(72.0)


def test_async_capture_and_depth_worker_pipeline() -> None:
    class FakeCapture:
        def __init__(self) -> None:
            self.count = 0

        def read(self) -> tuple[bool, np.ndarray]:
            self.count += 1
            time.sleep(0.003)
            return True, np.full((60, 80, 3), self.count % 255, dtype=np.uint8)

    class FakeEstimator:
        def predict(self, frame_bgr: np.ndarray) -> DepthResult:
            h, w = frame_bgr.shape[:2]
            d = np.full((h, w), 1.5, dtype=np.float32)
            return DepthResult(
                depth_map=d,
                is_metric=True,
                min_value=1.5,
                max_value=1.5,
                inference_ms=2.0,
                inference_size=280,
            )

    grabber = LatestFrameGrabber(FakeCapture())  # type: ignore[arg-type]
    worker = AsyncDepthWorker(grabber, FakeEstimator())  # type: ignore[arg-type]
    try:
        grabber.start()
        worker.start()

        deadline = time.perf_counter() + 2.0
        result = None
        while time.perf_counter() < deadline:
            _, _, result = worker.latest()
            if result is not None:
                break
            time.sleep(0.01)

        assert result is not None
        assert result.depth_map.shape == (60, 80)
        assert worker.fps > 0.0
        assert grabber.fps > 0.0

        worker.set_paused(True)
        time.sleep(0.03)
        worker.set_paused(False)
    finally:
        worker.stop()
        grabber.stop()
