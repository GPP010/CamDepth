"""High-performance cross-architecture monocular depth estimation (no LiDAR)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from depth_detector.auto_scale import (
    DEFAULT_IPD_M,
    BiometricScaleAnchor,
    FaceMetricObservation,
)
from depth_detector.config import COLORMAPS, MODEL_PRESETS, ModelPreset
from depth_detector.math_core import (
    DepthSample,
    MetricCalibrator,
    compute_depth_confidence,
    fast_guided_filter,
    robust_sample_depth,
)
from depth_detector.runtime import (
    VALID_INFERENCE_SIZES,
    HardwareProfile,
    configure_runtime,
    optimize_depth_model,
    select_device,
    synchronize_device,
)


@dataclass
class DepthResult:
    """Output from running monocular depth inference on one frame."""

    depth_map: np.ndarray
    is_metric: bool
    min_value: float
    max_value: float
    inference_ms: float
    inference_size: int = 392
    confidence_map: Optional[np.ndarray] = None
    scale_anchor: float = 1.0
    face_observation: Optional[FaceMetricObservation] = None
    auto_scale_locked: bool = False


def _snap_to_patch(value: int, patch_size: int = 14) -> int:
    """Round an image dimension to a valid DINOv2 ViT patch-size multiple."""
    return max(patch_size, (value // patch_size) * patch_size)


def adaptive_temporal_smooth(
    current: np.ndarray,
    previous: Optional[np.ndarray],
    base_alpha: float,
) -> np.ndarray:
    """Motion-aware temporal filter: smooths static noise without motion ghosting."""
    if previous is None or previous.shape != current.shape or base_alpha <= 0.0:
        return current
    if base_alpha >= 1.0:
        return current

    denom = np.maximum(np.abs(previous), np.float32(0.25))
    rel_delta = np.abs(current - previous)
    rel_delta /= denom
    # Pixels changing <2% stay heavily smoothed; pixels changing >16% snap immediately.
    motion_blend = np.clip((rel_delta - np.float32(0.02)) * np.float32(1.0 / 0.14), 0.0, 1.0)
    alpha = np.float32(base_alpha) + np.float32(1.0 - base_alpha) * motion_blend
    out = alpha * current
    out += (np.float32(1.0) - alpha) * previous
    return out.astype(np.float32, copy=False)


def smart_temporal_smooth(
    current: np.ndarray,
    previous: Optional[np.ndarray],
    base_alpha: float,
    curr_gray_small: Optional[np.ndarray] = None,
    prev_gray_small: Optional[np.ndarray] = None,
    scale_stabilize: bool = True,
    is_metric: bool = True,
) -> tuple[np.ndarray, float]:
    """Photometric + depth motion-aware temporal filter with monocular scale-breathing lock.

    Solves two classic LiDAR-free monocular video artifacts in <0.5 ms:
    1. Global scale breathing / exposure pumping: when >=45% of the scene is photometrically
       static (`|I_t - I_{t-1}| < 8`), anchors global metric scale to the previous frame's
       median static background depth. Disengages instantly on camera pans or scene cuts.
    2. Appearance-driven motion snapping: combines RGB appearance delta with depth delta so
       moving objects snap immediately even across similar-depth backgrounds.
    """
    if previous is None or previous.shape != current.shape or base_alpha <= 0.0:
        return current, 1.0
    if base_alpha >= 1.0:
        return current, 1.0

    anchor = 1.0
    work_curr = current
    photo_motion_full: Optional[np.ndarray] = None

    if (
        curr_gray_small is not None
        and prev_gray_small is not None
        and curr_gray_small.shape == prev_gray_small.shape
    ):
        g_diff = np.abs(
            curr_gray_small.astype(np.float32) - prev_gray_small.astype(np.float32)
        )
        static_mask = g_diff < np.float32(8.0)
        static_ratio = float(np.mean(static_mask))

        # Suppress monocular scale breathing when background is mostly static (zero-copy stride!).
        if scale_stabilize and is_metric and static_ratio >= 0.45:
            h, w = current.shape[:2]
            sh, sw = curr_gray_small.shape[:2]
            sy = max(1, h // sh)
            sx = max(1, w // sw)
            c_sub = current[::sy, ::sx][:sh, :sw]
            p_sub = previous[::sy, ::sx][:sh, :sw]
            s_mask = static_mask[: c_sub.shape[0], : c_sub.shape[1]]
            valid = s_mask & (c_sub > np.float32(0.15)) & (p_sub > np.float32(0.15))
            if int(np.sum(valid)) >= 40:
                ratios = p_sub[valid] / c_sub[valid]
                med_ratio = float(np.median(ratios))
                # Only correct realistic monocular breathing drift (<=12%); clamp anchor tightly to prevent drift.
                if 0.88 <= med_ratio <= 1.14:
                    anchor = float(np.clip(0.65 * med_ratio + 0.35, 0.93, 1.07))
                    if abs(anchor - 1.0) > 1e-3:
                        work_curr = current * np.float32(anchor)

        # Upsample compact photometric motion cue only if motion actually occurred.
        if static_ratio < 0.995:
            photo_small = np.clip((g_diff - np.float32(6.0)) * np.float32(1.0 / 26.0), 0.0, 1.0)
            photo_motion_full = cv2.resize(
                photo_small,
                (current.shape[1], current.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

    denom = np.maximum(np.abs(previous), np.float32(0.25))
    rel_delta = np.abs(work_curr - previous)
    rel_delta /= denom
    depth_motion = np.clip((rel_delta - np.float32(0.02)) * np.float32(1.0 / 0.14), 0.0, 1.0)
    if photo_motion_full is not None:
        np.maximum(depth_motion, photo_motion_full, out=depth_motion)

    alpha = depth_motion
    alpha *= np.float32(1.0 - base_alpha)
    alpha += np.float32(base_alpha)
    out = alpha * work_curr
    out += (np.float32(1.0) - alpha) * previous
    return out.astype(np.float32, copy=False), anchor


class AdaptiveResolutionController:
    """Hysteresis-based dynamic resolution governor keeping real-time FPS smooth on any hardware."""

    def __init__(
        self,
        target_fps: float = 24.0,
        min_size: int = 224,
        max_size: int = 518,
        cooldown_frames: int = 18,
    ) -> None:
        self.target_fps = float(max(8.0, target_fps))
        self.min_size = int(min_size)
        self.max_size = int(max_size)
        self.cooldown_frames = max(5, int(cooldown_frames))
        self._ema_ms: float = 0.0
        self._frames_since_step: int = 0

    def reset(self) -> None:
        self._ema_ms = 0.0
        self._frames_since_step = 0

    def observe(self, inference_ms: float, current_size: int) -> Optional[int]:
        """Observe latest frame latency and return a new recommended size (or None if steady)."""
        self._ema_ms = inference_ms if self._ema_ms == 0.0 else 0.80 * self._ema_ms + 0.20 * inference_ms
        self._frames_since_step += 1
        if self._frames_since_step < self.cooldown_frames:
            return None

        target_ms = 1000.0 / self.target_fps
        candidates = [s for s in VALID_INFERENCE_SIZES if self.min_size <= s <= self.max_size]
        if not candidates:
            return None
        idx = min(range(len(candidates)), key=lambda i: abs(candidates[i] - current_size))

        # Step down if lagging >25% behind target frame budget.
        if self._ema_ms > target_ms * 1.25 and idx > 0:
            self._frames_since_step = 0
            self._ema_ms = 0.0
            return candidates[idx - 1]
        # Step up if comfortably fast (<58% of frame budget) for sharper 3D geometry.
        if self._ema_ms < target_ms * 0.58 and idx < len(candidates) - 1:
            self._frames_since_step = 0
            self._ema_ms = 0.0
            return candidates[idx + 1]
        return None


class MonocularDepthEstimator:
    """Optimized monocular depth estimator tuned for CUDA, MPS, XPU, and CPU."""

    def __init__(
        self,
        preset_or_model: str = "indoor",
        device: Optional[str] = None,
        precision: str = "auto",
        inference_size: Optional[int] = None,
        calibration_scale: float = 1.0,
        calibration_shift: float = 0.0,
        calibrator: Optional[MetricCalibrator] = None,
        temporal_alpha: float = 0.30,
        guided_filter: bool = True,
        use_tta: bool = False,
        compile_model: bool = False,
        scale_stabilize: bool = True,
        compute_confidence: bool = True,
        auto_resolution: bool = False,
        target_fps: float = 24.0,
        auto_scale: bool = True,
        hfov_deg: float = 65.0,
        ipd_m: float = DEFAULT_IPD_M,
    ) -> None:
        if preset_or_model in MODEL_PRESETS:
            preset = MODEL_PRESETS[preset_or_model]
            self.model_id = preset.model_id
            self.is_metric = preset.is_metric
            self.preset_key = preset.key
        else:
            self.model_id = preset_or_model
            self.is_metric = "metric" in preset_or_model.lower()
            self.preset_key = preset_or_model

        if calibration_scale <= 0:
            raise ValueError("calibration_scale must be greater than 0.")
        if not 0.0 <= temporal_alpha <= 1.0:
            raise ValueError("temporal_alpha must be between 0.0 and 1.0.")

        self.profile: HardwareProfile = configure_runtime(
            preferred_device=device,
            precision=precision,
        )
        self.device = self.profile.device
        self.dtype = self.profile.dtype
        self.inference_size = (
            int(inference_size)
            if inference_size is not None
            else self.profile.recommended_inference_size
        )
        self.calibrator: MetricCalibrator = (
            calibrator
            if calibrator is not None
            else MetricCalibrator(scale=float(calibration_scale), shift=float(calibration_shift))
        )
        has_explicit_cal = (
            abs(self.calibrator.scale - 1.0) > 1e-4
            or abs(self.calibrator.shift) > 1e-4
            or bool(self.calibrator.samples)
        )
        self.hfov_deg = float(hfov_deg)
        self.auto_anchor = BiometricScaleAnchor(
            enabled=bool(auto_scale and self.is_metric and not has_explicit_cal),
            ipd_m=ipd_m,
        )
        self.temporal_alpha = float(temporal_alpha)
        self.guided_filter = bool(guided_filter)
        self.use_tta = bool(use_tta)
        self.scale_stabilize = bool(scale_stabilize)
        self.compute_confidence = bool(compute_confidence)
        self.auto_resolution = bool(auto_resolution)
        self._res_governor = AdaptiveResolutionController(target_fps=target_fps)
        self._ema_depth: Optional[np.ndarray] = None
        self._prev_gray_small: Optional[np.ndarray] = None
        self._temporal_frame_idx: int = 0
        self._pinned_rgb_cache: dict[tuple[int, int], torch.Tensor] = {}

        # Read normalization constants once and fuse rescale/mean/std into 1 affine op (x*a + b).
        processor = AutoImageProcessor.from_pretrained(self.model_id)
        mean_vals = getattr(processor, "image_mean", (0.485, 0.456, 0.406))
        std_vals = getattr(processor, "image_std", (0.229, 0.224, 0.225))
        rescale = float(getattr(processor, "rescale_factor", 1.0 / 255.0))
        scale_t = [rescale / float(s) for s in std_vals]
        bias_t = [-float(m) / float(s) for m, s in zip(mean_vals, std_vals)]
        self._norm_scale = torch.tensor(scale_t, device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
        self._norm_bias = torch.tensor(bias_t, device=self.device, dtype=self.dtype).view(1, 3, 1, 1)

        self.model = AutoModelForDepthEstimation.from_pretrained(
            self.model_id,
            dtype=self.dtype,
        )
        self.model.to(self.device)
        self.model.eval()
        self.graph_optimizations = optimize_depth_model(self.model, self.device)

        if compile_model and hasattr(torch, "compile") and self.device.type in ("cuda", "cpu"):
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead")
            except Exception:
                pass

    @property
    def auto_scale(self) -> bool:
        return self.auto_anchor.enabled

    @auto_scale.setter
    def auto_scale(self, value: bool) -> None:
        self.auto_anchor.enabled = bool(value and self.is_metric)

    @property
    def calibration_scale(self) -> float:
        return self.calibrator.user_scale

    @calibration_scale.setter
    def calibration_scale(self, value: float) -> None:
        if value <= 0:
            raise ValueError("calibration_scale must be greater than 0.")
        self.auto_anchor.enabled = False
        self.calibrator.user_scale = float(value)
        self._ema_depth = None
        self._temporal_frame_idx = 0

    @property
    def calibration_shift(self) -> float:
        return self.calibrator.user_shift

    @calibration_shift.setter
    def calibration_shift(self, value: float) -> None:
        self.auto_anchor.enabled = False
        self.calibrator.user_shift = float(value)
        self._ema_depth = None
        self._temporal_frame_idx = 0

    def reset_temporal_state(self) -> None:
        """Clear temporal filter & photometric buffers (e.g. after switching scenes)."""
        self._ema_depth = None
        self._prev_gray_small = None
        self._temporal_frame_idx = 0
        self._res_governor.reset()

    def set_inference_size(self, size: int) -> int:
        """Update internal inference resolution on the fly."""
        clamped = _snap_to_patch(int(np.clip(size, 168, 700)))
        if clamped != self.inference_size:
            self.inference_size = clamped
            self.auto_anchor.on_resolution_changed()
        return clamped

    def step_inference_size(self, delta: int) -> int:
        """Step inference size up (+1) or down (-1) through standard presets."""
        nearest_idx = min(
            range(len(VALID_INFERENCE_SIZES)),
            key=lambda i: abs(VALID_INFERENCE_SIZES[i] - self.inference_size),
        )
        next_idx = int(np.clip(nearest_idx + delta, 0, len(VALID_INFERENCE_SIZES) - 1))
        new_size = VALID_INFERENCE_SIZES[next_idx]
        if new_size != self.inference_size:
            self.inference_size = new_size
            self.auto_anchor.on_resolution_changed()
        return self.inference_size

    def warmup(self, frame_shape: tuple[int, int] = (480, 640)) -> float:
        """Run one dummy pass to pre-compile Metal/CUDA kernels before live capture."""
        h, w = frame_shape
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        prev_alpha = self.temporal_alpha
        prev_auto = self.auto_resolution
        prev_auto_scale = self.auto_anchor.enabled
        self.temporal_alpha = 0.0
        self.auto_resolution = False
        self.auto_anchor.enabled = False
        try:
            res = self.predict(dummy)
            synchronize_device(self.device)
        finally:
            self.temporal_alpha = prev_alpha
            self.auto_resolution = prev_auto
            self.auto_anchor.enabled = prev_auto_scale
            self._ema_depth = None
            self._prev_gray_small = None
            self._temporal_frame_idx = 0
        return res.inference_ms

    def _preprocess_fast(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """Fast SIMD OpenCV resize + fused affine tensor normalization with pinned-buffer reuse."""
        h, w = frame_bgr.shape[:2]
        scale = self.inference_size / float(max(h, w))
        target_w = _snap_to_patch(int(round(w * scale)))
        target_h = _snap_to_patch(int(round(h * scale)))

        resized_bgr = cv2.resize(
            frame_bgr,
            (target_w, target_h),
            interpolation=cv2.INTER_LINEAR,
        )
        resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

        if self.profile.supports_pinned_memory:
            key = (target_h, target_w)
            pinned = self._pinned_rgb_cache.get(key)
            if pinned is None:
                if len(self._pinned_rgb_cache) >= 8:
                    self._pinned_rgb_cache.clear()
                pinned = torch.empty((target_h, target_w, 3), dtype=torch.uint8, pin_memory=True)
                self._pinned_rgb_cache[key] = pinned
            pinned.copy_(torch.from_numpy(resized_rgb))
            tensor = pinned.to(self.device, non_blocking=True)
        elif self.device.type != "cpu":
            tensor = torch.from_numpy(resized_rgb).to(self.device, non_blocking=True)
        else:
            tensor = torch.from_numpy(resized_rgb)

        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(dtype=self.dtype)
        tensor.mul_(self._norm_scale).add_(self._norm_bias)
        return tensor

    def predict(self, frame_bgr: np.ndarray) -> DepthResult:
        """Estimate a full-resolution depth map (and confidence map) from a BGR OpenCV frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame is empty.")

        start = time.perf_counter()
        frame_h, frame_w = frame_bgr.shape[:2]
        used_size = self.inference_size
        pixel_values = self._preprocess_fast(frame_bgr)

        with torch.inference_mode():
            if self.use_tta:
                # Batched horizontal-flip TTA reduces ViT spatial asymmetry & variance.
                flipped = torch.flip(pixel_values, dims=(3,))
                batch = torch.cat([pixel_values, flipped], dim=0)
                pred_batch = self.model(pixel_values=batch).predicted_depth
                raw_depth = 0.5 * (pred_batch[0] + torch.flip(pred_batch[1], dims=(1,)))
            else:
                raw_depth = self.model(pixel_values=pixel_values).predicted_depth.squeeze(0)
            # Transfer compact raw depth map to CPU first, then SIMD resize with OpenCV.
            compact_depth = raw_depth.float().cpu().numpy()

        depth_map = cv2.resize(
            compact_depth,
            (frame_w, frame_h),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32, copy=False)

        gray_full: Optional[np.ndarray] = None
        if self.guided_filter or self.compute_confidence or (0.0 < self.temporal_alpha < 1.0):
            gray_full = (
                cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                if frame_bgr.ndim == 3
                else frame_bgr
            )

        if self.guided_filter:
            assert gray_full is not None
            depth_map = fast_guided_filter(gray_full, depth_map, radius=8, eps=1e-3)

        face_obs: Optional[FaceMetricObservation] = None
        if self.is_metric:
            np.maximum(depth_map, 0.0, out=depth_map)
            raw_metric_depth = depth_map
            if self.auto_anchor.enabled:
                prev_scale = self.calibrator.scale
                prev_shift = self.calibrator.shift
                face_obs = self.auto_anchor.observe(
                    frame_bgr,
                    raw_metric_depth,
                    hfov_deg=self.hfov_deg,
                )
                if self.auto_anchor.locked:
                    self.calibrator.mode = "affine"
                    self.calibrator.scale = self.auto_anchor.scale
                    self.calibrator.shift = self.auto_anchor.shift
                    scale_jump = abs(self.calibrator.scale - prev_scale) / max(prev_scale, 0.05)
                    shift_jump = abs(self.calibrator.shift - prev_shift)
                    if scale_jump > 0.05 or shift_jump > 0.04:
                        self._ema_depth = None
                        self._temporal_frame_idx = 0
            depth_map = self.calibrator.apply(raw_metric_depth)

        anchor = 1.0
        if 0.0 < self.temporal_alpha < 1.0:
            assert gray_full is not None
            sy = max(1, frame_h // 72)
            sx = max(1, frame_w // 96)
            gray_small = gray_full[::sy, ::sx]
            # Wait 3 frames after startup/reset so webcam auto-exposure settles before scale locking.
            allow_scale_lock = self.scale_stabilize and self._temporal_frame_idx >= 3
            depth_map, anchor = smart_temporal_smooth(
                depth_map,
                self._ema_depth,
                self.temporal_alpha,
                curr_gray_small=gray_small,
                prev_gray_small=self._prev_gray_small,
                scale_stabilize=allow_scale_lock,
                is_metric=self.is_metric,
            )
            self._prev_gray_small = gray_small
            self._ema_depth = depth_map
            self._temporal_frame_idx += 1
        else:
            self._ema_depth = None
            self._prev_gray_small = None
            self._temporal_frame_idx = 0

        conf_map = (
            compute_depth_confidence(
                gray_full if gray_full is not None else frame_bgr,
                depth_map,
                is_metric=self.is_metric,
            )
            if self.compute_confidence
            else None
        )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if self.auto_resolution:
            new_sz = self._res_governor.observe(elapsed_ms, used_size)
            if new_sz is not None and new_sz != self.inference_size:
                self.inference_size = new_sz
                self.auto_anchor.on_resolution_changed()

        sample = depth_map[::4, ::4]
        return DepthResult(
            depth_map=depth_map,
            is_metric=self.is_metric,
            min_value=float(np.min(sample)),
            max_value=float(np.max(sample)),
            inference_ms=elapsed_ms,
            inference_size=used_size,
            confidence_map=conf_map,
            scale_anchor=anchor,
            face_observation=face_obs,
            auto_scale_locked=bool(self.auto_anchor.enabled and self.auto_anchor.locked),
        )


class DynamicRangeTracker:
    """Smooths colormap min/max bounds across frames to prevent color flickering."""

    def __init__(self, smoothing: float = 0.18) -> None:
        self.smoothing = smoothing
        self._v_min: Optional[float] = None
        self._v_max: Optional[float] = None

    def update(self, v_min: float, v_max: float) -> tuple[float, float]:
        if self._v_min is None or self._v_max is None:
            self._v_min, self._v_max = v_min, v_max
        else:
            a = self.smoothing
            self._v_min = a * v_min + (1.0 - a) * self._v_min
            self._v_max = a * v_max + (1.0 - a) * self._v_max
        return self._v_min, self._v_max

    def reset(self) -> None:
        self._v_min = None
        self._v_max = None


def colorize_depth(
    depth_map: np.ndarray,
    is_metric: bool,
    colormap: int = cv2.COLORMAP_TURBO,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
    range_tracker: Optional[DynamicRangeTracker] = None,
) -> tuple[np.ndarray, float, float]:
    """Convert a float depth map to a BGR visualization where warm colors = closer."""
    stride = 4 if depth_map.size > 16384 else 1
    sub = depth_map[::stride, ::stride]
    valid = sub[np.isfinite(sub)]
    if valid.size == 0:
        blank = np.zeros((*depth_map.shape, 3), dtype=np.uint8)
        return blank, 0.0, 0.0

    v_min, v_max = np.percentile(valid, [low_percentile, high_percentile])
    v_min = float(v_min)
    v_max = float(v_max)
    if v_max - v_min < 1e-6:
        v_min = float(np.min(valid))
        v_max = float(np.max(valid))

    if range_tracker is not None:
        v_min, v_max = range_tracker.update(v_min, v_max)

    if v_max - v_min < 1e-6:
        uint8_map = np.zeros(depth_map.shape, dtype=np.uint8)
    else:
        inv_span = 255.0 / (v_max - v_min)
        # Single-pass C++ SIMD affine quantization into uint8 with saturation.
        d32 = depth_map.astype(np.float32, copy=False)
        if is_metric:
            # Metric depth: smaller = closer -> 255 (warm/bright).
            uint8_map = cv2.convertScaleAbs(d32, alpha=-inv_span, beta=v_max * inv_span)
            # Clamp values beyond v_max (convertScaleAbs takes abs() of negative numbers!).
            uint8_map[d32 >= v_max] = 0
        else:
            uint8_map = cv2.convertScaleAbs(d32, alpha=inv_span, beta=-v_min * inv_span)
            uint8_map[d32 <= v_min] = 0

    colored = cv2.applyColorMap(uint8_map, colormap)
    return colored, v_min, v_max


def sample_region_with_uncertainty(
    depth_map: np.ndarray,
    x: int,
    y: int,
    radius: int = 5,
    confidence_map: Optional[np.ndarray] = None,
) -> DepthSample:
    """Return robust MAD-filtered Gaussian-weighted depth and uncertainty `(value, sigma)`."""
    return robust_sample_depth(
        depth_map,
        x,
        y,
        radius=radius,
        confidence_map=confidence_map,
    )


def sample_region_depth(
    depth_map: np.ndarray,
    x: int,
    y: int,
    radius: int = 4,
    confidence_map: Optional[np.ndarray] = None,
) -> float:
    """Return a robust MAD-filtered depth value around pixel `(x, y)`."""
    return robust_sample_depth(
        depth_map,
        x,
        y,
        radius=radius,
        confidence_map=confidence_map,
    ).value


def run_benchmark(
    preset_or_model: str = "indoor",
    device: Optional[str] = None,
    precision: str = "auto",
    runs: int = 12,
) -> list[dict[str, float | int | str]]:
    """Benchmark inference speed across resolutions on the current architecture."""
    est = MonocularDepthEstimator(
        preset_or_model=preset_or_model,
        device=device,
        precision=precision,
        temporal_alpha=0.0,
        auto_scale=False,
    )
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    print(f"Hardware: {est.profile.summary()}")
    print(f"Model:    {est.model_id}")
    print("-" * 58)
    rows: list[dict[str, float | int | str]] = []
    for sz in (224, 280, 336, 392, 518):
        est.set_inference_size(sz)
        est.warmup((480, 640))
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = est.predict(frame)
        synchronize_device(est.device)
        avg_ms = (time.perf_counter() - t0) / runs * 1000.0
        fps = 1000.0 / max(avg_ms, 1e-3)
        rec = "  <-- recommended" if sz == est.profile.recommended_inference_size else ""
        print(f"  {sz:3d} px | {avg_ms:6.1f} ms/frame | {fps:5.1f} FPS{rec}")
        rows.append({"size": sz, "avg_ms": avg_ms, "fps": fps})
    return rows


__all__ = [
    "COLORMAPS",
    "MODEL_PRESETS",
    "AdaptiveResolutionController",
    "DepthResult",
    "DynamicRangeTracker",
    "ModelPreset",
    "MonocularDepthEstimator",
    "adaptive_temporal_smooth",
    "colorize_depth",
    "run_benchmark",
    "sample_region_depth",
    "sample_region_with_uncertainty",
    "select_device",
    "smart_temporal_smooth",
]
