"""Cross-architecture hardware detection and PyTorch runtime optimization."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import subprocess
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    physical_cores: int = 4
    supports_pinned_memory: bool = False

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
            f"threads={self.cpu_threads}/{self.physical_cores}p | rec={self.recommended_inference_size}px"
        )


def _has_xpu() -> bool:
    xpu = getattr(torch, "xpu", None)
    return bool(xpu is not None and xpu.is_available())


def _detect_physical_cores() -> int:
    """Detect high-performance physical core count across macOS, Linux, and Windows.

    On heterogeneous Apple Silicon (M1-M5), restricting CPU inference to P-cores avoids
    E-core straggler latency and improves ViT throughput by ~10-15%.
    """
    logical = os.cpu_count() or 4
    sys_name = platform.system()

    if sys_name == "Darwin":
        for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
            try:
                out = subprocess.check_output(
                    ["sysctl", "-n", key],
                    stderr=subprocess.DEVNULL,
                    timeout=1.0,
                ).decode().strip()
                val = int(out)
                if val > 0:
                    return val
            except Exception:
                continue

    if sys_name == "Linux":
        try:
            core_ids: set[tuple[str, str]] = set()
            cpu_root = Path("/sys/devices/system/cpu")
            for topo in cpu_root.glob("cpu[0-9]*/topology"):
                pkg_f = topo / "physical_package_id"
                cid_f = topo / "core_id"
                if pkg_f.exists() and cid_f.exists():
                    core_ids.add((pkg_f.read_text().strip(), cid_f.read_text().strip()))
            if core_ids:
                return len(core_ids)
        except Exception:
            pass

    if platform.machine().lower() in ("x86_64", "amd64") and logical >= 4:
        return max(2, logical // 2)
    return max(1, logical)


def select_device(preferred: Optional[str] = None) -> torch.device:
    """Select the fastest available accelerator across macOS, Linux, and Windows."""
    if preferred and preferred.lower() != "auto":
        name = preferred.lower()
        if name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available on this system.")
        if name == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available on this system.")
        if name == "xpu" and not _has_xpu():
            raise RuntimeError("Intel XPU is not available on this system.")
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
            # float16 matmul/conv on many CPUs lacks native fast kernels; fallback cleanly.
            return torch.bfloat16 if _cpu_supports_bf16() else torch.float32
        return torch.float16
    if mode == "bf16":
        return torch.bfloat16
    if mode != "auto":
        raise ValueError(f"Invalid precision: {precision!r}. Use auto, fp16, bf16, or fp32.")

    # Auto precision tuning per architecture.
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if device.type == "mps":
        # Apple Silicon Metal shaders accelerate FP16 natively (~35% faster than FP32).
        return torch.float16
    if device.type == "xpu":
        return torch.bfloat16 if getattr(torch.xpu, "is_bf16_supported", lambda: False)() else torch.float16
    # CPU: FP32 is universally fast and accurate across ARM64 NEON and x86_64 AVX2.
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
            name = torch.cuda.get_device_name(device)
            if getattr(torch.version, "hip", None):
                return f"{name} (ROCm)"
            return name
        except Exception:
            return "NVIDIA/AMD GPU"
    if device.type == "mps":
        if platform.system() == "Darwin":
            try:
                brand = subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"],
                    stderr=subprocess.DEVNULL,
                    timeout=1.0,
                ).decode().strip()
                if brand:
                    return f"{brand} GPU"
            except Exception:
                pass
        return "Apple Silicon GPU"
    if device.type == "xpu":
        try:
            return str(torch.xpu.get_device_name(device))
        except Exception:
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

    physical_cores = _detect_physical_cores()
    # On CPU inference, matching physical performance cores avoids E-core & HT contention;
    # on GPU inference, keeping moderate CPU threads avoids starving capture/UI threads.
    if device.type == "cpu":
        cpu_threads = max(1, min(physical_cores, 8))
    else:
        cpu_threads = max(1, min(4, max(2, physical_cores // 2)))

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
        physical_cores=physical_cores,
        supports_pinned_memory=(device.type == "cuda"),
    )


class _FusedSDPAAttentionLegacy(nn.Module):
    """Fused QKV + PyTorch SDPA replacement for transformers 4.x eager Dinov2SelfAttention."""

    def __init__(self, orig: nn.Module) -> None:
        super().__init__()
        self.num_attention_heads = int(orig.num_attention_heads)  # type: ignore[arg-type]
        self.attention_head_size = int(orig.attention_head_size)  # type: ignore[arg-type]
        self.all_head_size = int(orig.all_head_size)  # type: ignore[arg-type]
        q, k, v = orig.query, orig.key, orig.value  # type: ignore[attr-defined]
        has_bias = q.bias is not None
        self.qkv = nn.Linear(
            q.in_features,
            3 * self.all_head_size,
            bias=has_bias,
            device=q.weight.device,
            dtype=q.weight.dtype,
        )
        with torch.no_grad():
            self.qkv.weight.copy_(torch.cat([q.weight, k.weight, v.weight], dim=0))
            if has_bias:
                self.qkv.bias.copy_(torch.cat([q.bias, k.bias, v.bias], dim=0))

    def forward(
        self,
        hidden_states: torch.Tensor,
        head_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        bsz, seq_len, _ = hidden_states.shape
        qkv = self.qkv(hidden_states).reshape(
            bsz, seq_len, 3, self.num_attention_heads, self.attention_head_size
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.all_head_size)
        return (out,)


def optimize_depth_model(model: nn.Module, device: torch.device) -> dict[str, int | bool]:
    """Apply architecture-agnostic graph optimizations to a Depth Anything V2 model.

    1. Caches interpolated DINOv2 2D positional encodings per `(H, W, dtype, device)` so
       bicubic interpolation is computed once per resolution instead of every frame.
    2. On transformers 4.x where Dinov2SelfAttention defaults to eager attention, upgrades
       attention blocks to fused QKV + PyTorch Flash/Memory-Efficient SDPA.
    """
    info: dict[str, int | bool] = {"pos_cache": False, "sdpa_patched": 0}

    # 1. Positional encoding interpolation cache (eliminates per-frame bicubic resize overhead).
    backbone = getattr(model, "backbone", None)
    embeddings = getattr(backbone, "embeddings", None)
    if embeddings is not None and hasattr(embeddings, "interpolate_pos_encoding"):
        orig_interp = embeddings.interpolate_pos_encoding
        if not getattr(orig_interp, "_camdepth_cached", False):
            pos_cache: dict[tuple[int, int, torch.dtype, torch.device], torch.Tensor] = {}

            def cached_interpolate(
                emb_tensor: torch.Tensor,
                height: int,
                width: int,
            ) -> torch.Tensor:
                key = (int(height), int(width), emb_tensor.dtype, emb_tensor.device)
                cached = pos_cache.get(key)
                if cached is None:
                    if len(pos_cache) >= 16:
                        pos_cache.clear()
                    cached = orig_interp(emb_tensor, height, width)
                    pos_cache[key] = cached
                return cached

            cached_interpolate._camdepth_cached = True  # type: ignore[attr-defined]
            embeddings.interpolate_pos_encoding = cached_interpolate
            info["pos_cache"] = True

    # 2. Upgrade transformers 4.x eager Dinov2SelfAttention -> fused QKV + SDPA.
    patched = 0
    for mod in model.modules():
        att = getattr(mod, "attention", None)
        if (
            att is not None
            and hasattr(att, "query")
            and hasattr(att, "key")
            and hasattr(att, "value")
            and hasattr(att, "num_attention_heads")
            and not isinstance(att, _FusedSDPAAttentionLegacy)
        ):
            mod.attention = _FusedSDPAAttentionLegacy(att)
            patched += 1
    info["sdpa_patched"] = patched
    _ = device
    return info


def synchronize_device(device: torch.device) -> None:
    """Synchronize asynchronous GPU streams (used for accurate benchmarking)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "xpu" and _has_xpu():
        torch.xpu.synchronize()
