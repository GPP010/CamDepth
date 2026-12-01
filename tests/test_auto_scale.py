"""Unit and integration tests for biometric IPD auto-calibration and drift safety."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from depth_detector.auto_scale import (
    DEFAULT_FACE_BOX_WIDTH_M,
    DEFAULT_IPD_M,
    BiometricScaleAnchor,
    FaceMetricObservation,
    estimate_biometric_face_depth,
)
from depth_detector.estimator import DepthResult, MonocularDepthEstimator
from depth_detector.math_core import CameraIntrinsics
from depth_detector.rendering import ViewerState, render_composite_frame


def _make_frontal_face_landmarks(
    z_true_m: float,
    width: int = 640,
    height: int = 480,
    hfov_deg: float = 65.0,
    ipd_m: float = DEFAULT_IPD_M,
    cx_px: float = 320.0,
    cy_px: float = 220.0,
    yaw_u_offset: float = 0.0,
    roll_deg: float = 0.0,
    box_width_scale: float = 1.0,
    clip_vertical_bbox: bool = False,
):
    intr = CameraIntrinsics.from_hfov(width, height, hfov_deg)
    eye_px = (intr.fx * ipd_m) / z_true_m
    bw = ((intr.fx * DEFAULT_FACE_BOX_WIDTH_M) / z_true_m) * box_width_scale
    bh = bw * 1.32

    rad = math.radians(roll_deg)
    dx = 0.5 * eye_px * math.cos(rad)
    dy = 0.5 * eye_px * math.sin(rad)

    re = (cx_px - dx, cy_px - dy)
    le = (cx_px + dx, cy_px + dy)
    nose = (cx_px + yaw_u_offset * eye_px, cy_px + 0.42 * eye_px)
    rm = (cx_px - 0.35 * eye_px, cy_px + 0.85 * eye_px)
    lm = (cx_px + 0.35 * eye_px, cy_px + 0.85 * eye_px)

    bx = cx_px - 0.5 * bw
    by = 0.0 if clip_vertical_bbox else cy_px - 0.40 * bh
    if clip_vertical_bbox:
        bh = float(height)
    return re, le, nose, rm, lm, (bx, by, bw, bh)


def test_estimate_biometric_face_depth_recovers_exact_close_range() -> None:
    for hfov in (65.0, 72.0):
        for z_true in (0.35, 0.45, 0.80, 1.40):
            re, le, nose, rm, lm, bbox = _make_frontal_face_landmarks(
                z_true_m=z_true,
                hfov_deg=hfov,
            )
            res = estimate_biometric_face_depth(
                right_eye=re,
                left_eye=le,
                nose=nose,
                mouth_right=rm,
                mouth_left=lm,
                bbox=bbox,
                frame_width=640,
                frame_height=480,
                hfov_deg=hfov,
            )
            assert res is not None
            z_est, yaw_cos = res
            assert z_est == pytest.approx(z_true, abs=0.01)
            assert yaw_cos == pytest.approx(1.0, abs=1e-3)

    # Very close face (30 cm) whose forehead/chin touch vertical frame borders must still work
    # as long as eyes and nose are cleanly inside.
    re, le, nose, rm, lm, bbox = _make_frontal_face_landmarks(
        z_true_m=0.30,
        clip_vertical_bbox=True,
    )
    close_res = estimate_biometric_face_depth(
        right_eye=re,
        left_eye=le,
        nose=nose,
        mouth_right=rm,
        mouth_left=lm,
        bbox=bbox,
        frame_width=640,
        frame_height=480,
        hfov_deg=65.0,
    )
    assert close_res is not None
    assert close_res[0] == pytest.approx(0.30, abs=0.01)


def test_estimate_biometric_face_depth_rejects_invalid_poses() -> None:
    # Side profile yaw (u_nose = 0.82 -> offset 0.32 > 0.17)
    re, le, nose, rm, lm, bbox = _make_frontal_face_landmarks(0.45, yaw_u_offset=0.32)
    assert estimate_biometric_face_depth(re, le, nose, rm, lm, bbox, 640, 480) is None

    # Steep head roll (35 deg > 25 deg)
    re, le, nose, rm, lm, bbox = _make_frontal_face_landmarks(0.45, roll_deg=35.0)
    assert estimate_biometric_face_depth(re, le, nose, rm, lm, bbox, 640, 480) is None

    # Clipped eyes near left frame edge
    re, le, nose, rm, lm, bbox = _make_frontal_face_landmarks(0.45, cx_px=25.0)
    assert estimate_biometric_face_depth(re, le, nose, rm, lm, bbox, 640, 480) is None

    # Swapped/inverted eyes
    re, le, nose, rm, lm, bbox = _make_frontal_face_landmarks(0.45)
    assert estimate_biometric_face_depth(le, re, nose, rm, lm, bbox, 640, 480) is None

    # Impossible face-box width mismatch (e.g. false positive or half-occluded face)
    re, le, nose, rm, lm, bbox = _make_frontal_face_landmarks(0.45, box_width_scale=2.5)
    assert estimate_biometric_face_depth(re, le, nose, rm, lm, bbox, 640, 480) is None


def test_biometric_scale_anchor_instant_lock_and_affine_upgrade() -> None:
    anchor = BiometricScaleAnchor(enabled=True)
    assert anchor.locked is False

    # User's exact scenario: face is 45 cm away, raw Hypersim model predicts 1.25 m.
    scale, shift = anchor.ingest_measurement(raw_depth_m=1.25, biometric_z_m=0.45)
    assert anchor.locked is True
    assert shift == pytest.approx(0.0, abs=1e-6)
    assert scale * 1.25 + shift == pytest.approx(0.45, abs=0.01)

    # Also handles severe CPU low-res overestimation (e.g. raw 2.25 m -> true 0.42 m, ratio 0.187).
    cpu_anchor = BiometricScaleAnchor(enabled=True)
    s_cpu, _ = cpu_anchor.ingest_measurement(raw_depth_m=2.25, biometric_z_m=0.42)
    assert cpu_anchor.locked is True
    assert s_cpu * 2.25 == pytest.approx(0.42, abs=0.01)

    # Multi-depth movement obeying Hypersim close-range affine bias: z_real = 0.72 * z_raw - 0.45.
    aff_anchor = BiometricScaleAnchor(enabled=True)
    for z_true in (0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 0.45, 0.85, 0.40, 0.90):
        z_raw = (z_true + 0.45) / 0.72
        aff_anchor.ingest_measurement(raw_depth_m=z_raw, biometric_z_m=z_true)
    # Feed 25 more stationary observations at 45 cm; stratified eviction must preserve far points!
    for _ in range(25):
        z_raw_45 = (0.45 + 0.45) / 0.72
        aff_anchor.ingest_measurement(raw_depth_m=z_raw_45, biometric_z_m=0.45)

    assert aff_anchor.shift < -0.25
    pred_45 = aff_anchor.scale * ((0.45 + 0.45) / 0.72) + aff_anchor.shift
    pred_90 = aff_anchor.scale * ((0.90 + 0.45) / 0.72) + aff_anchor.shift
    assert pred_45 == pytest.approx(0.45, abs=0.03)
    assert pred_90 == pytest.approx(0.90, abs=0.04)


def test_biometric_scale_anchor_resolution_change_and_missing_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        BiometricScaleAnchor(ipd_m=0.01)

    anchor = BiometricScaleAnchor(enabled=True, model_path=tmp_path / "does_not_exist.onnx")
    dummy_img = np.zeros((240, 320, 3), dtype=np.uint8)
    dummy_depth = np.ones((240, 320), dtype=np.float32)
    assert anchor.observe(dummy_img, dummy_depth) is None
    assert anchor.available is False

    # Resolution switch clears samples, holds existing scale, and snaps on next measurement.
    anchor.ingest_measurement(raw_depth_m=1.20, biometric_z_m=0.48)
    assert anchor.scale == pytest.approx(0.40, abs=1e-3)
    anchor.on_resolution_changed()
    assert anchor.sample_count == 0
    assert anchor.scale == pytest.approx(0.40, abs=1e-3)
    anchor.ingest_measurement(raw_depth_m=1.50, biometric_z_m=0.45)
    assert anchor.scale == pytest.approx(0.30, abs=1e-3)


def test_estimator_auto_scale_and_no_temporal_drift_smoke() -> None:
    est = MonocularDepthEstimator("indoor", inference_size=280, temporal_alpha=0.30, auto_scale=True)
    assert est.auto_scale is True

    # Explicit manual calibration keeps auto_scale disabled so user scale is respected.
    est_manual = MonocularDepthEstimator("indoor", inference_size=280, calibration_scale=0.55)
    assert est_manual.auto_scale is False

    # Repeated identical textured frames must not drift over time.
    rng = np.random.default_rng(99)
    frame = rng.integers(40, 220, size=(240, 320, 3), dtype=np.uint8)
    r0 = est.predict(frame)
    med0 = float(np.median(r0.depth_map))
    last_med = med0
    for _ in range(8):
        ri = est.predict(frame)
        last_med = float(np.median(ri.depth_map))
    assert abs(last_med - med0) / max(med0, 0.1) < 0.03

    # Manual scale setter disables auto_scale cleanly.
    est.calibration_scale = 0.75
    assert est.auto_scale is False

    # Composite renderer handles biometric face observation overlay cleanly.
    obs = FaceMetricObservation(
        bbox=(200, 100, 120, 160),
        right_eye=(235.0, 155.0),
        left_eye=(295.0, 155.0),
        nose=(265.0, 185.0),
        biometric_z_m=0.45,
        raw_depth_m=1.20,
        implied_scale=0.375,
        yaw_cos=1.0,
        score=0.96,
    )
    res_with_face = DepthResult(
        depth_map=r0.depth_map,
        is_metric=True,
        min_value=r0.min_value,
        max_value=r0.max_value,
        inference_ms=20.0,
        inference_size=280,
        face_observation=obs,
        auto_scale_locked=True,
    )
    canvas = render_composite_frame(
        frame,
        res_with_face,
        ViewerState(),
        fps=30.0,
        device_badge="MPS FP16",
        calibration_scale=0.38,
        now=1.0,
        auto_scale=True,
    )
    assert canvas.shape[0] > frame.shape[0]
    assert canvas.shape[1] > frame.shape[1]
