"""Automatic LiDAR-free metric scale calibration using biometric facial geometry (IPD).

Monocular metric depth networks trained on architectural datasets (e.g. Hypersim @ 60° HFOV)
frequently suffer from systematic multiplicative scale error on wide-angle laptop/USB webcams
and close-range subjects (<0.6 m), often predicting >1.0 m for a face at 0.45 m.

This module uses OpenCV's lightweight built-in YuNet neural face + 5-point landmark detector
(~233 KB ONNX, ~1.7 ms at 320x240, amortized to ~0.3 ms/frame) to recover real-world metric
depth from human inter-pupillary distance (IPD = 63 mm ± 3 mm across adults), with strict
frontal-pose yaw validation, face-width cross-checking, and Huber-IRLS multi-depth fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from depth_detector.math_core import (
    CameraIntrinsics,
    _huber_linear_fit,
    robust_sample_depth,
)

# Anthropometric adult constants (meters):
# Mean adult inter-pupillary distance (IPD) = 63 mm (95% of adults lie within 58-68 mm).
DEFAULT_IPD_M: float = 0.063
# Approximate physical width corresponding to YuNet's tight frontal face bounding box.
DEFAULT_FACE_BOX_WIDTH_M: float = 0.148
_YUNET_REPO = "opencv/face_detection_yunet"
_YUNET_FILE = "face_detection_yunet_2023mar.onnx"


@dataclass(frozen=True)
class FaceMetricObservation:
    """Validated biometric depth measurement from a frontal human face."""

    bbox: tuple[int, int, int, int]
    right_eye: tuple[float, float]
    left_eye: tuple[float, float]
    nose: tuple[float, float]
    biometric_z_m: float
    raw_depth_m: float
    implied_scale: float
    yaw_cos: float
    score: float


def estimate_biometric_face_depth(
    right_eye: tuple[float, float],
    left_eye: tuple[float, float],
    nose: tuple[float, float],
    mouth_right: tuple[float, float],
    mouth_left: tuple[float, float],
    bbox: tuple[float, int | float, float, float],
    frame_width: int,
    frame_height: int,
    hfov_deg: float = 65.0,
    ipd_m: float = DEFAULT_IPD_M,
) -> Optional[tuple[float, float]]:
    """Estimate metric eye-plane distance `(z_meters, yaw_cos)` from 5-point facial landmarks.

    Returns `None` if eyes/nose are clipped at image borders, rolled excessively, turned in profile,
    anatomically inconsistent, or fail IPD vs face-width cross-validation. Allows close-range
    faces (<35 cm) whose forehead/chin touch top/bottom borders as long as eyes & nose are clean.
    """
    bx, by, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    if bw < 28.0 or bh < 32.0:
        return None

    # Eyes and nose must sit cleanly inside the frame (never clipped at edges).
    lm_margin_x = frame_width * 0.03
    lm_margin_y = frame_height * 0.03
    for lx, ly in (right_eye, left_eye, nose):
        if (
            lx < lm_margin_x
            or lx > (frame_width - lm_margin_x)
            or ly < lm_margin_y
            or ly > (frame_height - lm_margin_y)
        ):
            return None

    dx_eye = float(left_eye[0] - right_eye[0])
    dy_eye = float(left_eye[1] - right_eye[1])
    eye_dist_px = math.hypot(dx_eye, dy_eye)
    if eye_dist_px < 14.0:
        return None

    # Reject steep head roll (>25 deg) or swapped/inverted eye landmarks.
    if dx_eye <= 0.0:
        return None
    roll_deg = abs(math.degrees(math.atan2(dy_eye, dx_eye)))
    if roll_deg > 25.0:
        return None

    # Anatomical vertical ordering: eyes above nose, nose above mouth.
    eye_mid_y = 0.5 * (right_eye[1] + left_eye[1])
    mouth_mid_y = 0.5 * (mouth_right[1] + mouth_left[1])
    if not (eye_mid_y < nose[1] < mouth_mid_y):
        return None

    # Frontal yaw symmetry check: project nose onto the inter-eye segment.
    # For a frontal face, u_nose ~ 0.50; profile views push u_nose toward 0 or 1.
    u_nose = (
        (nose[0] - right_eye[0]) * dx_eye + (nose[1] - right_eye[1]) * dy_eye
    ) / (eye_dist_px * eye_dist_px)
    yaw_offset = abs(u_nose - 0.5)
    if yaw_offset > 0.17:
        return None

    # Mild cosine foreshortening compensation for slight head turn (<= ~25 deg).
    yaw_cos = math.sqrt(max(0.75, 1.0 - (2.2 * yaw_offset) ** 2))
    corrected_eye_px = eye_dist_px / yaw_cos

    intr = CameraIntrinsics.from_hfov(frame_width, frame_height, hfov_deg)
    z_ipd = (intr.fx * ipd_m) / corrected_eye_px

    # Cross-check against face bounding-box width when left/right edges aren't clipped.
    horiz_margin = frame_width * 0.015
    if bx >= horiz_margin and (bx + bw) <= (frame_width - horiz_margin):
        z_box = (intr.fx * DEFAULT_FACE_BOX_WIDTH_M) / max(bw / yaw_cos, 1.0)
        ratio = z_ipd / max(z_box, 1e-4)
        if not (0.58 <= ratio <= 1.65):
            return None
        # Blend 85% IPD (higher anatomical precision) + 15% face-box width for stability.
        z_bio = 0.85 * z_ipd + 0.15 * z_box
    else:
        z_bio = z_ipd

    if not (0.14 <= z_bio <= 3.5):
        return None
    return float(z_bio), float(yaw_cos)


def _resolve_yunet_model(explicit_path: Optional[Path] = None) -> Optional[Path]:
    """Locate (offline-first) or download the lightweight 233 KB OpenCV YuNet ONNX model."""
    if explicit_path is not None:
        return explicit_path if explicit_path.exists() else None
    try:
        from huggingface_hub import hf_hub_download

        try:
            cached = hf_hub_download(_YUNET_REPO, _YUNET_FILE, local_files_only=True)
            p = Path(cached)
            if p.exists():
                return p
        except Exception:
            pass
        downloaded = hf_hub_download(_YUNET_REPO, _YUNET_FILE)
        p = Path(downloaded)
        return p if p.exists() else None
    except Exception:
        return None


class BiometricScaleAnchor:
    """Online LiDAR-free metric self-calibrator anchored by frontal facial IPD geometry."""

    def __init__(
        self,
        enabled: bool = True,
        detect_interval: int = 6,
        ipd_m: float = DEFAULT_IPD_M,
        model_path: Optional[Path] = None,
        min_score: float = 0.80,
    ) -> None:
        if not (0.04 <= ipd_m <= 0.085):
            raise ValueError("ipd_m must be between 0.04 m (40 mm) and 0.085 m (85 mm).")
        self.enabled = bool(enabled)
        self.detect_interval = max(1, int(detect_interval))
        self.ipd_m = float(ipd_m)
        self.min_score = float(min_score)
        self._model_path = model_path
        self._detector: Optional[object] = None
        self._init_attempted: bool = False
        self._available: bool = False

        self._frame_counter: int = 0
        self._max_samples: int = 24
        self._samples: list[tuple[float, float]] = []
        self._scale: float = 1.0
        self._shift: float = 0.0
        self._locked: bool = False
        self._needs_relock: bool = False
        self._last_obs: Optional[FaceMetricObservation] = None

    def _ensure_detector(self) -> bool:
        if self._init_attempted:
            return self._available
        self._init_attempted = True
        if not hasattr(cv2, "FaceDetectorYN"):
            self._available = False
            return False
        onnx_path = _resolve_yunet_model(self._model_path)
        if onnx_path is None:
            self._available = False
            return False
        try:
            self._detector = cv2.FaceDetectorYN.create(
                str(onnx_path),
                "",
                (320, 240),
                self.min_score,
                0.3,
                5,
            )
            self._available = True
        except Exception:
            self._detector = None
            self._available = False
        return self._available

    @property
    def available(self) -> bool:
        return self._available

    @property
    def locked(self) -> bool:
        return self._locked

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def shift(self) -> float:
        return self._shift

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def last_observation(self) -> Optional[FaceMetricObservation]:
        return self._last_obs

    def reset(self) -> None:
        self._frame_counter = 0
        self._samples.clear()
        self._scale = 1.0
        self._shift = 0.0
        self._locked = False
        self._needs_relock = False
        self._last_obs = None

    def on_resolution_changed(self) -> None:
        """Clear resolution-specific samples while holding current scale until next face lock."""
        self._samples.clear()
        if self._locked:
            self._needs_relock = True

    def _append_stratified(self, raw_depth_m: float, biometric_z_m: float) -> None:
        """Append sample while preserving depth-range diversity across 10 cm distance bins."""
        if len(self._samples) >= self._max_samples:
            bin_counts: dict[int, int] = {}
            for _, bz in self._samples:
                b = int(bz * 10.0)
                bin_counts[b] = bin_counts.get(b, 0) + 1
            crowded_bin = max(bin_counts.items(), key=lambda kv: kv[1])[0]
            for idx, (_, bz) in enumerate(self._samples):
                if int(bz * 10.0) == crowded_bin:
                    self._samples.pop(idx)
                    break
        self._samples.append((float(raw_depth_m), float(biometric_z_m)))

    def ingest_measurement(self, raw_depth_m: float, biometric_z_m: float) -> tuple[float, float]:
        """Record a validated `(raw_depth_m, biometric_z_m)` pair and update `(scale, shift)`.

        - Uses robust median multiplicative scale immediately (safe from 0.14 m to 10 m).
        - Automatically upgrades to a tightly regularized Huber-IRLS affine fit `(a, b)` once
          observations span >=0.25 m across >=8 samples and affine cuts residual RMSE by >=20%.
        """
        if raw_depth_m <= 0.05 or biometric_z_m <= 0.12:
            return self._scale, self._shift

        implied = biometric_z_m / raw_depth_m
        if not (0.12 <= implied <= 2.80):
            return self._scale, self._shift

        self._append_stratified(raw_depth_m, biometric_z_m)
        raw_arr = np.array([s[0] for s in self._samples], dtype=np.float64)
        bio_arr = np.array([s[1] for s in self._samples], dtype=np.float64)

        ratios = bio_arr / np.maximum(raw_arr, 1e-4)
        med_scale = float(np.clip(np.median(ratios), 0.12, 2.60))
        target_scale = med_scale
        target_shift = 0.0

        # If observations span a meaningful depth range, test regularized affine refinement.
        if (
            len(self._samples) >= 8
            and float(np.ptp(bio_arr)) >= 0.25
            and float(np.ptp(raw_arr)) >= 0.25
        ):
            scale_rmse = float(np.sqrt(np.mean((med_scale * raw_arr - bio_arr) ** 2)))
            a_aff, b_aff = _huber_linear_fit(raw_arr, bio_arr, delta=0.06, iters=8)
            if (
                0.20 <= a_aff <= 2.50
                and -0.85 <= b_aff <= 0.30
                and float(np.min(a_aff * raw_arr + b_aff)) >= 0.08
            ):
                aff_pred = np.maximum(a_aff * raw_arr + b_aff, 0.05)
                aff_rmse = float(np.sqrt(np.mean((aff_pred - bio_arr) ** 2)))
                if aff_rmse < scale_rmse * 0.80:
                    target_scale = float(a_aff)
                    target_shift = float(b_aff)

        if not self._locked or self._needs_relock:
            # Snap immediately on first lock or after resolution step for instant accuracy.
            self._scale = target_scale
            self._shift = target_shift
            self._locked = True
            self._needs_relock = False
        else:
            alpha = 0.35 if len(self._samples) <= 4 else 0.18
            self._scale = alpha * target_scale + (1.0 - alpha) * self._scale
            self._shift = alpha * target_shift + (1.0 - alpha) * self._shift

        return self._scale, self._shift

    def observe(
        self,
        frame_bgr: np.ndarray,
        raw_depth_map: np.ndarray,
        hfov_deg: float = 65.0,
        confidence_map: Optional[np.ndarray] = None,
        force: bool = False,
    ) -> Optional[FaceMetricObservation]:
        """Run periodic YuNet detection and refine the live metric scale anchor."""
        if not self.enabled:
            return None

        self._frame_counter += 1
        # Run immediately on frame 1 / relock / force; otherwise throttle to keep CPU overhead ~0.3 ms/frame.
        if not force and self._frame_counter > 1 and not self._needs_relock:
            interval = self.detect_interval if self._locked else max(3, self.detect_interval // 2)
            if self._frame_counter % interval != 0:
                return self._last_obs

        if not self._ensure_detector():
            return None
        assert self._detector is not None

        h, w = frame_bgr.shape[:2]
        det_w = 320
        det_h = max(120, int(round(h * (det_w / max(float(w), 1.0)))))
        small_bgr = cv2.resize(frame_bgr, (det_w, det_h), interpolation=cv2.INTER_LINEAR)

        self._detector.setInputSize((det_w, det_h))  # type: ignore[attr-defined]
        _, faces = self._detector.detect(small_bgr)  # type: ignore[attr-defined]
        if faces is None or len(faces) == 0:
            self._last_obs = None
            return None

        sx = w / float(det_w)
        sy = h / float(det_h)

        # Pick the highest-confidence, largest valid frontal face.
        best_obs: Optional[FaceMetricObservation] = None
        best_area = 0.0
        for row in faces:
            score = float(row[14])
            if score < self.min_score:
                continue
            bx = float(row[0]) * sx
            by = float(row[1]) * sy
            bw = float(row[2]) * sx
            bh = float(row[3]) * sy
            re = (float(row[4]) * sx, float(row[5]) * sy)
            le = (float(row[6]) * sx, float(row[7]) * sy)
            nose = (float(row[8]) * sx, float(row[9]) * sy)
            rm = (float(row[10]) * sx, float(row[11]) * sy)
            lm = (float(row[12]) * sx, float(row[13]) * sy)

            bio = estimate_biometric_face_depth(
                right_eye=re,
                left_eye=le,
                nose=nose,
                mouth_right=rm,
                mouth_left=lm,
                bbox=(bx, by, bw, bh),
                frame_width=w,
                frame_height=h,
                hfov_deg=hfov_deg,
                ipd_m=self.ipd_m,
            )
            if bio is None:
                continue
            bio_z, yaw_cos = bio

            # Sample raw uncalibrated model depth around the nose bridge / center of face
            # (eye-nose midpoint is flat, front-facing, and less sensitive to glasses/hair).
            sample_x = int(round(0.5 * (0.5 * (re[0] + le[0]) + nose[0])))
            sample_y = int(round(0.5 * (0.5 * (re[1] + le[1]) + nose[1])))
            sample_rad = max(5, int(round(min(bw, bh) * 0.12)))
            depth_sample = robust_sample_depth(
                raw_depth_map,
                sample_x,
                sample_y,
                radius=sample_rad,
                confidence_map=confidence_map,
            )
            if (
                depth_sample.value <= 0.05
                or depth_sample.inlier_ratio < 0.50
                or (depth_sample.sigma / max(depth_sample.value, 0.1)) > 0.25
            ):
                continue

            area = bw * bh
            if area > best_area:
                best_area = area
                best_obs = FaceMetricObservation(
                    bbox=(int(round(bx)), int(round(by)), int(round(bw)), int(round(bh))),
                    right_eye=re,
                    left_eye=le,
                    nose=nose,
                    biometric_z_m=bio_z,
                    raw_depth_m=depth_sample.value,
                    implied_scale=bio_z / depth_sample.value,
                    yaw_cos=yaw_cos,
                    score=score,
                )

        self._last_obs = best_obs
        if best_obs is not None:
            self.ingest_measurement(best_obs.raw_depth_m, best_obs.biometric_z_m)
        return best_obs
