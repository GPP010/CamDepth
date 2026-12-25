"""Regression tests that run without downloading a depth model."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pytest

from depth_detector import app
from depth_detector.calibration import CalibrationStore
from depth_detector.estimator import DepthResult
from depth_detector.math_core import MetricCalibrator
from depth_detector.rendering import ViewerState, render_composite_frame
from main import _resolve_user_paths


def _inverse_calibrator() -> MetricCalibrator:
    cal = MetricCalibrator()
    cal.fit_from_samples([(r, r / (0.85 + 0.15 * r)) for r in (0.5, 1.0, 2.0, 4.0, 6.0)])
    assert cal.mode == "inverse"
    return cal


@pytest.mark.parametrize("make", [MetricCalibrator, _inverse_calibrator])
def test_raising_manual_scale_or_shift_increases_distance(make) -> None:
    cal = make()
    before = cal.apply_scalar(2.0)
    cal.user_scale += 0.05
    scaled = cal.apply_scalar(2.0)
    assert scaled > before
    cal.user_shift += 0.02
    assert cal.apply_scalar(2.0) == pytest.approx(scaled + 0.02, abs=1e-5)
    assert cal.apply(np.array([[2.0]]))[0, 0] == pytest.approx(cal.apply_scalar(2.0), abs=1e-5)
    assert cal.invert_scalar(cal.apply_scalar(2.0)) == pytest.approx(2.0, abs=1e-4)


def test_inverse_manual_trim_survives_save_and_reset_clears_it(tmp_path: Path) -> None:
    cal = _inverse_calibrator()
    cal.user_scale = 1.10
    cal.user_shift = 0.04
    store = CalibrationStore(tmp_path / "cal.json")
    store.save("camera_0", cal.user_scale, 65.0, calibrator=cal)
    loaded = store.load_calibrator("camera_0")
    assert loaded is not None
    assert loaded[0].apply_scalar(2.0) == pytest.approx(cal.apply_scalar(2.0), abs=1e-3)
    cal.reset()
    assert cal.apply_scalar(2.0) == pytest.approx(2.0)


class _UnreadableCapture:
    def __init__(self, *_args) -> None:
        self.reads = 0

    def isOpened(self) -> bool:
        return True

    def read(self):
        self.reads += 1
        assert self.reads < 10, "video loop never gave up"
        return False, None

    def set(self, *_args) -> None:
        pass

    def get(self, *_args) -> float:
        return 0.0

    def release(self) -> None:
        pass


@pytest.mark.parametrize("output", [None, Path("out.mp4")])
def test_unreadable_video_raises_instead_of_looping(monkeypatch, output) -> None:
    monkeypatch.setattr(cv2, "VideoCapture", _UnreadableCapture)
    for name in ("namedWindow", "setMouseCallback", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *_args: None)
    with pytest.raises(RuntimeError, match="Could not read frames"):
        app.run_capture_loop(object(), video_path=Path("broken.mp4"), output_path=output)


class _FakeWriter:
    def __init__(self) -> None:
        self.frames = 0

    def write(self, _frame) -> None:
        self.frames += 1


@pytest.mark.parametrize("redraw_fps", [8, 60])
def test_recording_length_matches_elapsed_time(redraw_fps: int) -> None:
    writer = _FakeWriter()
    recorder = app._TimedRecorder(writer, (4, 4), fps=24.0, now=0.0)
    for i in range(redraw_fps * 2 + 1):  # two seconds of redraws
        recorder.write(np.zeros((4, 4, 3), np.uint8), i / redraw_fps)
    assert writer.frames == pytest.approx(48, abs=1)


def _relative_result() -> DepthResult:
    depth = np.tile(np.linspace(1.0, 9.0, 320, dtype=np.float32), (240, 1))
    return DepthResult(depth_map=depth, is_metric=False, min_value=1.0, max_value=9.0, inference_ms=1.0)


def test_relative_depth_refuses_point_cloud(tmp_path: Path) -> None:
    out = tmp_path / "cloud.ply"
    with pytest.raises(ValueError, match="metric model"):
        app._save_point_cloud(np.zeros((240, 320, 3), np.uint8), _relative_result(), 65.0, output_path=out)
    assert not out.exists()


def test_relative_normals_view_shows_notice_not_geometry() -> None:
    state = ViewerState(show_radar=False, show_nearest=False)
    state.view_mode_idx = 5  # normals
    canvas = render_composite_frame(
        np.zeros((240, 320, 3), np.uint8), _relative_result(), state,
        fps=1.0, device_badge="CPU", calibration_scale=1.0, now=0.0,
    )
    assert tuple(canvas[200, 50]) == (20, 20, 20)


def test_relative_paths_resolve_against_launch_directory(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CAMDEPTH_CALLER_DIR", str(tmp_path))
    args = argparse.Namespace(
        image=Path("photo.jpg"), video=None, output=Path("/abs/out.png"), export_ply=Path("a/b.ply")
    )
    _resolve_user_paths(args)
    assert args.image == tmp_path / "photo.jpg"
    assert args.video is None
    assert args.output == Path("/abs/out.png")
    assert args.export_ply == tmp_path / "a" / "b.ply"
