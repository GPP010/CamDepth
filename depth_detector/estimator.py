"""High-performance cross-architecture monocular depth estimation (no LiDAR)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from depth_detector.math_core import (
    DepthSample,
    MetricCalibrator,
    fast_guided_filter,
    robust_sample_depth,
)
from depth_detector.runtime import (
    VALID_INFERENCE_SIZES,
    HardwareProfile,
    configure_runtime,
    select_device,
    synchronize_device,
)


@dataclass(frozen=True)
class ModelPreset:
    """Configuration for a pretrained monocular depth model."""

    key: str
    model_id: str
    is_metric: bool
    description: str


MODEL_PRESETS: dict[str, ModelPreset] = {
    "indoor": ModelPreset(
        key="indoor",
        model_id="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        is_metric=True,
        description="Profundidad métrica en interiores (metros, rápido - Small)",
    ),
    "indoor-base": ModelPreset(
        key="indoor-base",
        model_id="depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
        is_metric=True,
        description="Profundidad métrica en interiores (metros, alta precisión - Base)",
    ),
    "outdoor": ModelPreset(
        key="outdoor",
        model_id="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        is_metric=True,
        description="Profundidad métrica en exteriores (metros, rápido - Small)",
    ),
    "relative": ModelPreset(
        key="relative",
        model_id="depth-anything/Depth-Anything-V2-Small-hf",
        is_metric=False,
        description="Profundidad relativa sin calibración métrica (muy rápido)",
    ),
}

COLORMAPS: list[tuple[str, int]] = [
    ("TURBO", cv2.COLORMAP_TURBO),
    ("INFERNO", cv2.COLORMAP_INFERNO),
    ("MAGMA", cv2.COLORMAP_MAGMA),
    ("PLASMA", cv2.COLORMAP_PLASMA),
    ("VIRIDIS", cv2.COLORMAP_VIRIDIS),
]


@dataclass
class DepthResult:
    """Output from running monocular depth inference on one frame."""

    depth_map: np.ndarray
    is_metric: bool
    min_value: float
    max_value: float
    inference_ms: float
    inference_size: int = 392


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

    denom = np.maximum(np.abs(previous), 0.25)
    rel_delta = np.abs(current - previous) / denom
    # Pixels changing <2% stay heavily smoothed; pixels changing >16% snap immediately.
    motion_blend = np.clip((rel_delta - 0.02) / 0.14, 0.0, 1.0)
    alpha = base_alpha + (1.0 - base_alpha) * motion_blend
    return (alpha * current + (1.0 - alpha) * previous).astype(np.float32)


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
            raise ValueError("calibration_scale debe ser mayor que 0.")
        if not 0.0 <= temporal_alpha <= 1.0:
            raise ValueError("temporal_alpha debe estar entre 0.0 y 1.0.")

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
        self.temporal_alpha = float(temporal_alpha)
        self.guided_filter = bool(guided_filter)
        self.use_tta = bool(use_tta)
        self._ema_depth: Optional[np.ndarray] = None

        # Read normalization constants once so the hot loop bypasses PIL/AutoImageProcessor.
        processor = AutoImageProcessor.from_pretrained(self.model_id)
        mean_vals = getattr(processor, "image_mean", (0.485, 0.456, 0.406))
        std_vals = getattr(processor, "image_std", (0.229, 0.224, 0.225))
        self._rescale_factor = float(getattr(processor, "rescale_factor", 1.0 / 255.0))
        self._mean = torch.tensor(mean_vals, device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
        self._std = torch.tensor(std_vals, device=self.device, dtype=self.dtype).view(1, 3, 1, 1)

        self.model = AutoModelForDepthEstimation.from_pretrained(
            self.model_id,
            dtype=self.dtype,
        )
        self.model.to(self.device)
        self.model.eval()

        if compile_model and hasattr(torch, "compile"):
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead")
            except Exception:
                # Some platforms/backends (e.g. certain MPS ops) don't support inductor compile.
                pass

    @property
    def calibration_scale(self) -> float:
        return self.calibrator.scale

    @calibration_scale.setter
    def calibration_scale(self, value: float) -> None:
        if value <= 0:
            raise ValueError("calibration_scale debe ser mayor que 0.")
        self.calibrator.scale = float(value)

    @property
    def calibration_shift(self) -> float:
        return self.calibrator.shift

    @calibration_shift.setter
    def calibration_shift(self, value: float) -> None:
        self.calibrator.shift = float(value)

    def reset_temporal_state(self) -> None:
        """Clear the temporal filter buffer (e.g. after switching scenes)."""
        self._ema_depth = None

    def set_inference_size(self, size: int) -> int:
        """Update internal inference resolution on the fly."""
        clamped = _snap_to_patch(int(np.clip(size, 168, 700)))
        self.inference_size = clamped
        return clamped

    def step_inference_size(self, delta: int) -> int:
        """Step inference size up (+1) or down (-1) through standard presets."""
        nearest_idx = min(
            range(len(VALID_INFERENCE_SIZES)),
            key=lambda i: abs(VALID_INFERENCE_SIZES[i] - self.inference_size),
        )
        next_idx = int(np.clip(nearest_idx + delta, 0, len(VALID_INFERENCE_SIZES) - 1))
        self.inference_size = VALID_INFERENCE_SIZES[next_idx]
        return self.inference_size

    def warmup(self, frame_shape: tuple[int, int] = (480, 640)) -> float:
        """Run one dummy pass to pre-compile Metal/CUDA kernels before live capture."""
        h, w = frame_shape
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        prev_alpha = self.temporal_alpha
        self.temporal_alpha = 0.0
        try:
            res = self.predict(dummy)
            synchronize_device(self.device)
        finally:
            self.temporal_alpha = prev_alpha
            self._ema_depth = None
        return res.inference_ms

    def _preprocess_fast(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """Fast SIMD OpenCV resize + zero-PIL tensor normalization directly on target device."""
        h, w = frame_bgr.shape[:2]
        scale = self.inference_size / float(max(h, w))
        target_w = _snap_to_patch(int(round(w * scale)))
        target_h = _snap_to_patch(int(round(h * scale)))

        resized_bgr = cv2.resize(
            frame_bgr,
            (target_w, target_h),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )
        resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

        tensor = torch.from_numpy(resized_rgb)
        if self.device.type == "cuda":
            tensor = tensor.pin_memory().to(self.device, non_blocking=True)
        elif self.device.type != "cpu":
            tensor = tensor.to(self.device, non_blocking=True)

        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(dtype=self.dtype)
        tensor.mul_(self._rescale_factor).sub_(self._mean).div_(self._std)
        return tensor

    def predict(self, frame_bgr: np.ndarray) -> DepthResult:
        """Estimate a full-resolution depth map from a BGR OpenCV frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("El frame de entrada está vacío.")

        start = time.perf_counter()
        frame_h, frame_w = frame_bgr.shape[:2]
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

        if self.guided_filter:
            depth_map = fast_guided_filter(frame_bgr, depth_map, radius=8, eps=1e-3)

        if self.is_metric:
            np.maximum(depth_map, 0.0, out=depth_map)
            depth_map = self.calibrator.apply(depth_map)

        depth_map = adaptive_temporal_smooth(depth_map, self._ema_depth, self.temporal_alpha)
        self._ema_depth = depth_map.copy()

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        sample = depth_map[::4, ::4]
        return DepthResult(
            depth_map=depth_map,
            is_metric=self.is_metric,
            min_value=float(np.min(sample)),
            max_value=float(np.max(sample)),
            inference_ms=elapsed_ms,
            inference_size=self.inference_size,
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
        if is_metric:
            # Metric depth: smaller = closer -> 255 (warm/bright).
            scaled = (v_max - depth_map) * inv_span
        else:
            scaled = (depth_map - v_min) * inv_span
        uint8_map = np.clip(scaled, 0.0, 255.0).astype(np.uint8)

    colored = cv2.applyColorMap(uint8_map, colormap)
    return colored, v_min, v_max


def sample_region_with_uncertainty(
    depth_map: np.ndarray,
    x: int,
    y: int,
    radius: int = 5,
) -> DepthSample:
    """Return robust MAD-filtered Gaussian-weighted depth and uncertainty `(value, sigma)`."""
    return robust_sample_depth(depth_map, x, y, radius=radius)


def sample_region_depth(
    depth_map: np.ndarray,
    x: int,
    y: int,
    radius: int = 4,
) -> float:
    """Return a robust MAD-filtered depth value around pixel `(x, y)`."""
    return robust_sample_depth(depth_map, x, y, radius=radius).value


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
    )
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    print(f"Hardware: {est.profile.summary()}")
    print(f"Modelo:   {est.model_id}")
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
        rec = "  <-- recomendado" if sz == est.profile.recommended_inference_size else ""
        print(f"  {sz:3d} px | {avg_ms:6.1f} ms/frame | {fps:5.1f} FPS{rec}")
        rows.append({"size": sz, "avg_ms": avg_ms, "fps": fps})
    return rows


__all__ = [
    "COLORMAPS",
    "MODEL_PRESETS",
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
]
