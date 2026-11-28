"""Cross-architecture hardware detection and PyTorch runtime optimization."""

from __future__ import annotations

from dataclasses import dataclass
import os
import platform
from typing import Optional

import torch

VALID_INFERENCE_SIZES: tuple[int, ...] = (224, 280, 336, 392, 448, 518)


@dataclass(frozen=True)
class HardwareProfile:
    """Detected hardware characteristics and tuned runtime defaults."""

    device: torch.device
    dtype: torch.dtype
    recommended_inference_size: int
    arch: str
    os_name: str
    accelerator_name: str
    cpu_threads: int

    @property
    def dtype_label(self) -> str:
        if self.dtype == torch.float16:
            return "FP16"
        if self.dtype == torch.bfloat16:
            return "BF16"
        return "FP32"

    @property
    def badge(self) -> str:
        return f"{self.device.type.upper()} {self.dtype_label}"

    def summary(self) -> str:
        return (
            f"{self.badge} ({self.accelerator_name}) | "
            f"{self.os_name}/{self.arch} | "
            f"threads={self.cpu_threads} | rec={self.recommended_inference_size}px"
        )


def _has_xpu() -> bool:
    xpu = getattr(torch, "xpu", None)
    return bool(xpu is not None and xpu.is_available())


def select_device(preferred: Optional[str] = None) -> torch.device:
    """Select the fastest available accelerator across macOS, Linux, and Windows."""
    if preferred and preferred.lower() != "auto":
        name = preferred.lower()
        if name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA no está disponible en este sistema.")
        if name == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS no está disponible en este sistema.")
        if name == "xpu" and not _has_xpu():
            raise RuntimeError("Intel XPU no está disponible en este sistema.")
        return torch.device(name)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if _has_xpu():
        return torch.device("xpu")
    return torch.device("cpu")


def _select_dtype(device: torch.device, precision: str = "auto") -> torch.dtype:
    mode = precision.lower()
    if mode == "fp32":
        return torch.float32
    if mode == "fp16":
        if device.type == "cpu":
            # float16 matmul/conv on many CPUs lacks native fast kernels; warn via fallback.
            return torch.bfloat16 if _cpu_supports_bf16() else torch.float32
        return torch.float16
    if mode == "bf16":
        return torch.bfloat16
    if mode != "auto":
        raise ValueError(f"Precisión no válida: {precision!r}. Usa auto, fp16, bf16 o fp32.")

    # Auto precision tuning per architecture.
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if device.type == "mps":
        # Apple Silicon Metal shaders accelerate FP16 natively (~35% faster than FP32).
        return torch.float16
    if device.type == "xpu":
        return torch.float16
    # CPU: FP32 is universally fast and accurate across ARM64 NEON and x86_64 AVX.
    return torch.float32


def _cpu_supports_bf16() -> bool:
    return bool(
        getattr(torch.backends, "mkldnn", None) is not None
        and torch.backends.mkldnn.is_available()
        and platform.machine().lower() in ("x86_64", "amd64")
    )


def _accelerator_name(device: torch.device) -> str:
    if device.type == "cuda":
        try:
            return torch.cuda.get_device_name(device)
        except Exception:
            return "NVIDIA/AMD GPU"
    if device.type == "mps":
        return "Apple Silicon GPU"
    if device.type == "xpu":
        return "Intel XPU"
    return platform.processor() or platform.machine() or "CPU"


def _recommended_size_for(device: torch.device) -> int:
    if device.type == "cuda":
        return 518
    if device.type in ("mps", "xpu"):
        return 392
    # CPU fallback: compact size keeps real-time FPS even without a discrete GPU.
    return 280


def configure_runtime(
    preferred_device: Optional[str] = None,
    precision: str = "auto",
) -> HardwareProfile:
    """Detect hardware and apply architecture-specific PyTorch speed optimizations."""
    device = select_device(preferred_device)
    dtype = _select_dtype(device, precision)

    logical_cores = os.cpu_count() or 4
    # On CPU inference, using ~physical cores avoids hyper-threading contention;
    # on GPU inference, keeping moderate CPU threads avoids starving capture/UI threads.
    if device.type == "cpu":
        cpu_threads = max(1, min(logical_cores, max(4, logical_cores - 1)))
    else:
        cpu_threads = max(1, min(4, logical_cores // 2 or 1))

    torch.set_num_threads(cpu_threads)

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    return HardwareProfile(
        device=device,
        dtype=dtype,
        recommended_inference_size=_recommended_size_for(device),
        arch=platform.machine() or "unknown",
        os_name=platform.system() or "unknown",
        accelerator_name=_accelerator_name(device),
        cpu_threads=cpu_threads,
    )


def synchronize_device(device: torch.device) -> None:
    """Synchronize asynchronous GPU streams (used for accurate benchmarking)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "xpu" and _has_xpu():
        torch.xpu.synchronize()
