"""Tests for motion-compensated stabilization, and `predict` without a download."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from depth_detector import estimator as est_mod
from depth_detector.stabilizer import MotionCompensatedStabilizer


def _textured(seed: int, h: int = 240, w: int = 320) -> np.ndarray:
    noise = np.random.default_rng(seed).uniform(40, 215, (h // 8, w // 8)).astype(np.float32)
    return cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8)


def test_stabilizer_removes_breathing_but_keeps_real_approach() -> None:
    gray = _textured(1)
    stab = MotionCompensatedStabilizer()
    still = [
        float(np.median(stab.update(gray, np.full((240, 320), 2.0 * (1 + 0.05 * np.sin(t)), np.float32), 0.3)[0]))
        for t in range(30)
    ]
    assert np.ptp(still[5:]) < 0.05  # the input swings by 0.20 m

    big = _textured(2, 480, 640)
    stab.reset()
    for t in range(40):
        z = 2.0 - 0.02 * t
        half_w, half_h = 160 * z / 2.0, 120 * z / 2.0  # a wall filling the view as we approach
        view = big[int(240 - half_h) : int(240 + half_h), int(320 - half_w) : int(320 + half_w)]
        out, _ = stab.update(cv2.resize(view, (320, 240)), np.full((240, 320), z, np.float32), 0.3)
    assert float(np.median(out)) == pytest.approx(z, rel=0.04)


def test_stabilizer_restarts_on_scene_cut() -> None:
    stab = MotionCompensatedStabilizer()
    stab.update(_textured(3), np.full((240, 320), 3.0, np.float32), 0.3)
    out, scale = stab.update(_textured(4), np.full((240, 320), 1.0, np.float32), 0.3)
    assert scale == 1.0
    assert float(np.median(out)) == pytest.approx(1.0, abs=0.01)


class _FakeNetwork(torch.nn.Module):
    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        n, _, h, w = pixel_values.shape
        depth = torch.full((n, h, w), 3.0, dtype=pixel_values.dtype)
        depth[:, h // 4 : 3 * h // 4, w // 3 : 2 * w // 3] = 1.0
        return SimpleNamespace(predicted_depth=depth)


@pytest.mark.parametrize("model", ["indoor", "relative"])
@pytest.mark.parametrize("shape", [(480, 640), (1080, 1920), (333, 251)])
def test_predict_runs_every_filter_combination(monkeypatch, model: str, shape: tuple[int, int]) -> None:
    monkeypatch.setattr(
        est_mod, "AutoImageProcessor", SimpleNamespace(from_pretrained=lambda _id: SimpleNamespace())
    )
    monkeypatch.setattr(
        est_mod, "AutoModelForDepthEstimation", SimpleNamespace(from_pretrained=lambda _id, dtype: _FakeNetwork())
    )
    est = est_mod.MonocularDepthEstimator(model, device="cpu", inference_size=280, auto_scale=False)
    frame = cv2.cvtColor(_textured(5, *shape), cv2.COLOR_GRAY2BGR)
    est.warmup(shape)
    for guided, alpha, lock in ((True, 0.3, True), (False, 0.3, False), (True, 0.0, True)):
        est.guided_filter, est.temporal_alpha, est.scale_stabilize = guided, alpha, lock
        for _ in range(2):
            result = est.predict(frame)
            assert result.depth_map.shape == shape
            assert result.depth_map.dtype == np.float32
            assert np.isfinite(result.depth_map).all()
    assert float(result.depth_map[shape[0] // 2, shape[1] // 2]) == pytest.approx(1.0, abs=0.02)
    if model == "indoor":
        est.calibration_scale = 2.0
        assert float(est.predict(frame).depth_map[4, 4]) == pytest.approx(6.0, abs=0.05)
