"""Rigorous mathematical tests for depth_detector.math_core and precision upgrades."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from depth_detector.estimator import MonocularDepthEstimator
from depth_detector.math_core import (
    CameraIntrinsics,
    ConstantVelocityKalman1D,
    ConstantVelocityKalman3D,
    DepthSample,
    MetricCalibrator,
    Point3D,
    colorize_surface_normals,
    compute_depth_confidence,
    compute_surface_normals,
    detect_support_plane_ransac,
    distance_3d_with_uncertainty,
    export_point_cloud_ply,
    fast_guided_filter,
    robust_sample_depth,
)
from depth_detector.tracker import find_nearest_point


def test_fast_guided_filter_snaps_blurred_depth_to_rgb_edge() -> None:
    h, w = 120, 160
    guide = np.zeros((h, w, 3), dtype=np.uint8)
    guide[:, :80] = 230  # bright foreground left half
    guide[:, 80:] = 25   # dark background right half

    # Ground-truth sharp depth edge at x=80, blurred as when upsampled from low-res ViT.
    gt_depth = np.where(np.arange(w)[None, :] < 80, 1.0, 3.0).astype(np.float32)
    gt_depth = np.repeat(gt_depth, h, axis=0)
    blurry = cv2.GaussianBlur(gt_depth, (15, 15), 3.0)

    refined = fast_guided_filter(guide, blurry, radius=8, eps=1e-3)
    # Near the boundary (x=74..86), guided filter reduces MAE and sharpens the 1px step >3x.
    err_blur = float(np.mean(np.abs(blurry[:, 74:86] - gt_depth[:, 74:86])))
    err_refined = float(np.mean(np.abs(refined[:, 74:86] - gt_depth[:, 74:86])))
    jump_blur = float(np.mean(np.abs(blurry[:, 80] - blurry[:, 79])))
    jump_refined = float(np.mean(np.abs(refined[:, 80] - refined[:, 79])))
    assert err_refined < err_blur * 0.72
    assert jump_refined > jump_blur * 3.0
    assert float(np.min(refined)) >= float(np.min(blurry)) - 1e-4
    assert float(np.max(refined)) <= float(np.max(blurry)) + 1e-4


def test_robust_sample_depth_rejects_outliers_and_estimates_sigma() -> None:
    rng = np.random.default_rng(7)
    depth = rng.normal(loc=1.50, scale=0.02, size=(40, 40)).astype(np.float32)
    # Corrupt 20% of pixels inside the sample patch with huge background spikes.
    depth[16:18, 16:24] = 8.5

    sample = robust_sample_depth(depth, x=20, y=20, radius=5)
    assert sample.value == pytest.approx(1.50, abs=0.02)
    assert 0.005 < sample.sigma < 0.05
    assert 0.5 < sample.inlier_ratio < 0.95


def test_metric_calibrator_huber_irls_affine_and_inverse_fits() -> None:
    # 1. Affine truth: z_real = 1.25 * z_raw - 0.18, plus one bad outlier human measurement.
    cal = MetricCalibrator()
    samples = [
        (0.60, 1.25 * 0.60 - 0.18),
        (1.20, 1.25 * 1.20 - 0.18),
        (2.00, 1.25 * 2.00 - 0.18),
        (3.00, 1.25 * 3.00 - 0.18),
        (1.60, 2.90),  # corrupted outlier measurement
    ]
    cal.fit_from_samples(samples)
    assert cal.mode == "affine"
    assert cal.scale == pytest.approx(1.25, abs=0.06)
    assert cal.shift == pytest.approx(-0.18, abs=0.08)
    assert cal.apply_scalar(2.0) == pytest.approx(2.32, abs=0.05)

    # 2. Inverse-depth truth: z_real = z_raw / (0.85 + 0.15 * z_raw)
    cal_inv = MetricCalibrator()
    inv_samples = [(r, r / (0.85 + 0.15 * r)) for r in (0.5, 1.0, 2.0, 4.0, 6.0)]
    cal_inv.fit_from_samples(inv_samples)
    assert cal_inv.mode == "inverse"
    assert cal_inv.rmse_m < 0.01
    assert cal_inv.apply_scalar(3.0) == pytest.approx(3.0 / (0.85 + 0.45), abs=0.01)


def test_kalman_tracks_constant_velocity_and_gates_single_frame_glitch() -> None:
    kf = ConstantVelocityKalman1D(process_accel_std=1.5, base_meas_std=0.02, gate_sigma=3.5)
    # Target approaching linearly at 0.8 m/s: z(t) = 3.0 - 0.8 * t
    z_est, v_est, sigma = 0.0, 0.0, 0.0
    for step in range(25):
        t = step * 0.05
        z_true = 3.0 - 0.8 * t
        # Inject a massive 1-frame glitch at step 15
        meas = z_true + 1.8 if step == 15 else z_true
        z_est, v_est, sigma = kf.update(meas, now=t, meas_std=0.02)

    final_true = 3.0 - 0.8 * (24 * 0.05)
    assert z_est == pytest.approx(final_true, abs=0.06)
    assert v_est == pytest.approx(-0.8, abs=0.15)
    assert 0.005 < sigma < 0.08


def test_distance_3d_uncertainty_matches_monte_carlo() -> None:
    intr = CameraIntrinsics.from_hfov(640, 480, hfov_deg=70.0)
    s1 = DepthSample(value=1.20, sigma=0.03, inlier_ratio=1.0)
    s2 = DepthSample(value=1.80, sigma=0.04, inlier_ratio=1.0)
    u1, v1 = 200.0, 240.0
    u2, v2 = 460.0, 220.0

    dist, analytical_sigma = distance_3d_with_uncertainty(u1, v1, s1, u2, v2, s2, intr)

    rng = np.random.default_rng(123)
    z1_mc = rng.normal(s1.value, s1.sigma, size=40_000)
    z2_mc = rng.normal(s2.value, s2.sigma, size=40_000)
    r1x, r1y = intr.pixel_to_normalized_ray(u1, v1)
    r2x, r2y = intr.pixel_to_normalized_ray(u2, v2)
    dx = r1x * z1_mc - r2x * z2_mc
    dy = r1y * z1_mc - r2y * z2_mc
    dz = z1_mc - z2_mc
    mc_dists = np.sqrt(dx * dx + dy * dy + dz * dz)

    assert dist == pytest.approx(float(np.mean(mc_dists)), abs=0.01)
    assert analytical_sigma == pytest.approx(float(np.std(mc_dists)), rel=0.05)


def test_ransac_plane_fit_excludes_tilted_desk_but_keeps_object_on_top() -> None:
    h, w = 72, 96
    intr = CameraIntrinsics.from_hfov(w, h, hfov_deg=65.0)
    # Build a synthetic 3D scene:
    # Back wall at Z = 3.5 m
    depth = np.full((h, w), 3.5, dtype=np.float32)

    # Horizontal desk at Y = +0.30 m below optical axis (in +Y-down coords: y_n * Z = 0.30 -> Z = 0.30 / y_n)
    us = (np.arange(w, dtype=np.float32) - intr.cx) / intr.fx
    vs = (np.arange(h, dtype=np.float32) - intr.cy) / intr.fy
    for row in range(h):
        if vs[row] > 0.12:
            z_desk = 0.30 / vs[row]
            if 0.45 < z_desk < 3.2:
                depth[row, :] = z_desk

    # Place a real mug/object resting ON TOP of the desk in the middle-lower region at Z = 1.05 m!
    depth[28:52, 38:56] = 1.05

    plane = detect_support_plane_ransac(depth, intr)
    assert plane is not None
    # True plane normal is (0, -1, 0) (pointing upward in +Y-down camera coords).
    nx, ny, nz = plane.normal
    angle_deg = math.degrees(math.acos(min(1.0, abs(ny))))
    assert angle_deg < 3.0
    assert plane.rmse_m < 0.02

    # Upscale depth to camera resolution and verify find_nearest_point with RANSAC plane filter
    # ignores the closer front edge of the desk (~0.6m) and locks onto the mug at 1.05m!
    full_depth = cv2.resize(depth, (320, 240), interpolation=cv2.INTER_NEAREST)
    without_plane = find_nearest_point(full_depth, is_metric=True, exclude_support_plane=False)
    with_plane = find_nearest_point(full_depth, is_metric=True, exclude_support_plane=True)

    assert without_plane.depth_z < 0.85  # picks front edge of the desk
    assert with_plane.plane_filtered is True
    assert with_plane.depth_z == pytest.approx(1.05, abs=0.06)


def test_estimator_guided_filter_and_tta_smoke() -> None:
    est = MonocularDepthEstimator(
        "indoor",
        inference_size=280,
        guided_filter=True,
        use_tta=True,
        temporal_alpha=0.0,
    )
    frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    res = est.predict(frame)
    assert res.depth_map.shape == (240, 320)
    assert np.isfinite(res.depth_map).all()
    assert res.min_value >= 0.02
    assert res.confidence_map is not None
    assert res.confidence_map.shape == (240, 320)


def test_surface_normals_exact_on_wall_and_horizontal_desk() -> None:
    h, w = 80, 100
    intr = CameraIntrinsics.from_hfov(w, h, hfov_deg=65.0)

    # 1. Flat vertical wall at Z = 2.0 m -> normal must be (0, 0, -1).
    wall_depth = np.full((h, w), 2.0, dtype=np.float32)
    wall_normals = compute_surface_normals(wall_depth, intr, smooth_ksize=1)
    center_n = wall_normals[h // 2, w // 2]
    assert center_n[0] == pytest.approx(0.0, abs=1e-4)
    assert center_n[1] == pytest.approx(0.0, abs=1e-4)
    assert center_n[2] == pytest.approx(-1.0, abs=1e-4)

    # 2. Horizontal desk at Y = +0.40 m -> normal must point upward (0, -1, 0) in +Y-down coords.
    vs = (np.arange(h, dtype=np.float32) - intr.cy) / intr.fy
    desk_depth = np.full((h, w), 2.0, dtype=np.float32)
    for r in range(h):
        if vs[r] > 0.15:
            desk_depth[r, :] = 0.40 / vs[r]
    desk_normals = compute_surface_normals(desk_depth, intr, smooth_ksize=1)
    dn = desk_normals[int(h * 0.8), w // 2]
    assert abs(float(dn[1])) > 0.98
    assert float(dn[1]) < -0.98

    vis = colorize_surface_normals(desk_normals)
    assert vis.shape == (h, w, 3) and vis.dtype == np.uint8


def test_depth_confidence_penalizes_glare_and_flying_pixel_edges() -> None:
    h, w = 120, 160
    rng = np.random.default_rng(11)
    frame = rng.integers(90, 150, size=(h, w, 3), dtype=np.uint8)
    depth = np.full((h, w), 1.5, dtype=np.float32)

    # Add overexposed glare patch (left) and sharp foreground/background discontinuity (right).
    frame[20:50, 20:50] = 255
    depth[:, 110:] = 4.0

    conf = compute_depth_confidence(frame, depth, is_metric=True)
    assert conf.shape == (h, w)
    assert float(np.min(conf)) >= 0.0 and float(np.max(conf)) <= 1.0
    # Textured clean interior must have higher confidence than glare and the discontinuity edge.
    clean_c = float(np.mean(conf[70:100, 30:70]))
    glare_c = float(np.mean(conf[25:45, 25:45]))
    edge_c = float(np.mean(conf[30:90, 108:112]))
    assert clean_c > glare_c + 0.25
    assert clean_c > edge_c + 0.20


def test_kalman_3d_tracks_velocity_and_gates_spike() -> None:
    kf = ConstantVelocityKalman3D(process_accel_std=1.5, base_meas_std=0.02, gate_sigma=4.0)
    pt_est = Point3D(0.0, 0.0, 2.0)
    vel = (0.0, 0.0, 0.0)
    for step in range(25):
        t = step * 0.05
        p_true = Point3D(x=-0.4 + 0.6 * t, y=0.1, z=2.5 - 0.5 * t)
        meas = Point3D(p_true.x, p_true.y, p_true.z + 2.0) if step == 14 else p_true
        pt_est, vel, sigma_z = kf.update(meas, now=t, z_meas_std=0.02)
        assert sigma_z > 0.0

    t_end = 24 * 0.05
    assert pt_est.x == pytest.approx(-0.4 + 0.6 * t_end, abs=0.08)
    assert pt_est.z == pytest.approx(2.5 - 0.5 * t_end, abs=0.08)
    assert vel[0] == pytest.approx(0.6, abs=0.18)
    assert vel[2] == pytest.approx(-0.5, abs=0.18)


def test_export_point_cloud_ply_filters_low_confidence(tmp_path) -> None:
    h, w = 40, 50
    frame = np.full((h, w, 3), (30, 120, 220), dtype=np.uint8)
    depth = np.full((h, w), 1.5, dtype=np.float32)
    conf = np.full((h, w), 0.9, dtype=np.float32)
    conf[:10, :] = 0.1  # low-confidence flying pixels to exclude

    intr = CameraIntrinsics.from_hfov(w, h, hfov_deg=65.0)
    out_ply = tmp_path / "scene.ply"
    n_verts = export_point_cloud_ply(
        out_ply, frame, depth, intr, confidence_map=conf, min_confidence=0.5, stride=1
    )
    assert n_verts == (h - 10) * w
    raw = out_ply.read_bytes()
    assert raw.startswith(b"ply\nformat binary_little_endian 1.0\n")
    assert f"element vertex {n_verts}\n".encode("ascii") in raw
