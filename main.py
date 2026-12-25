"""CLI entrypoint for the real-time camera-only monocular 3D depth detector."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Optional

from depth_detector.app import RELATIVE_PLY_ERROR, run_capture_loop, run_image_mode
from depth_detector.calibration import CalibrationStore
from depth_detector.config import MODEL_PRESETS
from depth_detector.estimator import MonocularDepthEstimator, run_benchmark
from depth_detector.math_core import MetricCalibrator


def _parse_calibration_samples(spec: str) -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise argparse.ArgumentTypeError(
                f"Invalid format '{token}'. Use 'measured:actual' (e.g. '0.62:0.50,1.85:1.50')."
            )
        raw_s, real_s = token.split(":", 1)
        pairs.append((float(raw_s), float(real_s)))
    if not pairs:
        raise argparse.ArgumentTypeError("Provide at least one 'measured:actual' pair.")
    return pairs


def _parse_inference_size(value: str) -> Optional[int]:
    if value.lower() == "auto":
        return None
    parsed = int(value)
    if parsed < 140 or parsed > 1024:
        raise argparse.ArgumentTypeError("inference-size must be between 140 and 1024 (or 'auto').")
    return parsed


def _resolve_user_paths(args: argparse.Namespace) -> None:
    """Resolve file arguments against the directory `start.sh` was launched from."""
    base = os.environ.get("CAMDEPTH_CALLER_DIR")
    if not base:
        return
    for name in ("image", "video", "output", "export_ply"):
        path = getattr(args, name)
        if path is not None and not path.is_absolute():
            setattr(args, name, Path(base) / path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "CamDepth: Real-time 3D monocular depth detector using only a standard RGB camera "
            "(no LiDAR), optimized for CUDA, Apple Silicon MPS, Intel XPU, and CPU."
        ),
    )
    parser.add_argument(
        "--model",
        default="indoor",
        help=(
            "Model preset or Hugging Face repo ID. Presets: "
            + ", ".join(MODEL_PRESETS.keys())
            + " (default: indoor)"
        ),
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available model presets and exit.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Benchmark inference speed across resolutions on your hardware and exit.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Run depth estimation on a static image instead of live camera.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Run depth estimation on a video file instead of live camera.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="With --image or --video: save rendered result headlessly to this path.",
    )
    parser.add_argument(
        "--export-ply",
        type=Path,
        default=None,
        help="With --image: export a colored 3D point cloud (.ply) from monocular depth.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Camera capture width (default: 640).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Camera capture height (default: 480).",
    )
    parser.add_argument(
        "--inference-size",
        type=_parse_inference_size,
        default=None,
        help="Internal inference resolution (default: auto-tuned per GPU/CPU).",
    )
    parser.add_argument(
        "--precision",
        choices=["auto", "fp16", "bf16", "fp32"],
        default="auto",
        help="Numerical precision (default: auto -> FP16 on MPS/CUDA, FP32 on CPU).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "mps", "xpu", "cpu"],
        default="auto",
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Metric calibration scale 'a' in z = a*z_raw + b.",
    )
    parser.add_argument(
        "--shift",
        type=float,
        default=None,
        help="Metric calibration offset 'b' (meters) in z = a*z_raw + b.",
    )
    parser.add_argument(
        "--calibrate-samples",
        type=_parse_calibration_samples,
        default=None,
        help="Fit & save Huber-IRLS calibration from 'measured:actual' pairs (e.g. '0.62:0.50,1.85:1.50').",
    )
    parser.add_argument(
        "--fov",
        type=float,
        default=None,
        help="Horizontal camera FOV (degrees) for 3D geometry and 2D radar (default: 65).",
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=0.30,
        help="Motion-aware temporal smoothing factor (0 disables, 0.30 recommended).",
    )
    parser.add_argument(
        "--alert-distance",
        type=float,
        default=0.8,
        help="Proximity alert threshold in meters (toggle with A).",
    )
    parser.add_argument(
        "--ignore-bottom",
        type=float,
        default=0.05,
        help="Bottom frame fraction to ignore when 3D plane filter is off (e.g. 0.22 for desk).",
    )
    parser.add_argument(
        "--filter-plane",
        action="store_true",
        help="Enable 3D RANSAC support-plane filter on startup (ignores desk/floor, keeps objects on top).",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Enable horizontal-flip Test-Time Augmentation for lower variance.",
    )
    parser.add_argument(
        "--guided-filter",
        action="store_true",
        help="Enable the RGB guided filter (toggle with F).",
    )
    # Accepted so existing commands keep working; the filter is now off by default.
    parser.add_argument(
        "--no-guided-filter",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--no-scale-anchor",
        action="store_true",
        help="Disable photometric scale-breathing stabilization in video/webcam mode.",
    )
    parser.add_argument(
        "--no-auto-scale",
        action="store_true",
        help="Disable automatic biometric IPD metric self-calibration from frontal faces.",
    )
    parser.add_argument(
        "--ipd",
        type=float,
        default=63.0,
        help="Adult inter-pupillary distance in mm for biometric auto-calibration (default: 63.0).",
    )
    parser.add_argument(
        "--auto-res",
        action="store_true",
        help="Enable adaptive resolution governor to maintain smooth target FPS on any hardware.",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=24.0,
        help="Target FPS for --auto-res governor (default: 24.0).",
    )
    parser.add_argument(
        "--no-radar",
        action="store_true",
        help="Hide the 2D virtual radar on startup (toggle with T).",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Disable multi-threaded async capture/inference pipeline for live webcam.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Attempt torch.compile optimization (mainly recommended on Linux CUDA).",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip initial GPU kernel warmup pass.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _resolve_user_paths(args)

    if args.list_models:
        print("Available presets:")
        for key, preset in MODEL_PRESETS.items():
            kind = "metric (m)" if preset.is_metric else "relative"
            print(f"  - {key:12s} [{kind}] {preset.model_id}")
            print(f"    {preset.description}")
        return 0

    if args.benchmark:
        run_benchmark(
            preset_or_model=args.model,
            device=args.device,
            precision=args.precision,
        )
        return 0

    if args.image is not None and args.video is not None:
        parser.error("Use either --image or --video, not both.")

    cal_store = CalibrationStore()
    camera_key = f"camera_{args.camera}" if args.image is None and args.video is None else None
    loaded = cal_store.load_calibrator(camera_key) if camera_key is not None else None

    if args.calibrate_samples is not None:
        calibrator = MetricCalibrator()
        calibrator.fit_from_samples(args.calibrate_samples)
        hfov = args.fov if args.fov is not None else (loaded[1] if loaded is not None else 65.0)
        target_key = camera_key or f"camera_{args.camera}"
        cal_store.save(target_key, calibrator.scale, hfov, calibrator=calibrator)
        print(
            f"Fitted '{calibrator.mode}' calibration for {target_key}: "
            f"scale={calibrator.scale:.4f}, shift={calibrator.shift:+.4f}m, "
            f"RMSE={calibrator.rmse_m * 100.0:.2f} cm, R2={calibrator.r2:.4f}"
        )
        if args.image is None and args.video is None:
            return 0
    elif loaded is not None:
        calibrator, saved_fov = loaded
        hfov = args.fov if args.fov is not None else saved_fov
    else:
        calibrator = MetricCalibrator()
        hfov = args.fov if args.fov is not None else 65.0

    if args.scale is not None:
        calibrator.user_scale = args.scale
    if args.shift is not None:
        calibrator.user_shift = args.shift

    if not (40.0 <= args.ipd <= 85.0):
        parser.error("--ipd must be between 40.0 and 85.0 mm.")

    has_manual_cal = (
        args.scale is not None
        or args.shift is not None
        or args.calibrate_samples is not None
        or loaded is not None
    )

    print(f"Loading model '{args.model}' (RGB camera only, no LiDAR)...")
    estimator = MonocularDepthEstimator(
        preset_or_model=args.model,
        device=args.device,
        precision=args.precision,
        inference_size=args.inference_size,
        calibrator=calibrator,
        temporal_alpha=args.smoothing,
        guided_filter=args.guided_filter,
        use_tta=args.tta,
        compile_model=args.compile,
        scale_stabilize=not args.no_scale_anchor,
        auto_resolution=args.auto_res,
        target_fps=args.target_fps,
        auto_scale=(not args.no_auto_scale and not has_manual_cal),
        hfov_deg=hfov,
        ipd_m=args.ipd / 1000.0,
    )
    if args.export_ply is not None and not estimator.is_metric:
        parser.error(RELATIVE_PLY_ERROR)
    print(f"Hardware: {estimator.profile.summary()}")
    if loaded is not None and args.scale is None and args.shift is None and args.calibrate_samples is None:
        print(
            f"Loaded calibration for {camera_key}: mode={calibrator.mode}, "
            f"scale=x{calibrator.scale:.3f}, shift={calibrator.shift:+.3f}m, FOV={hfov:.1f} deg"
        )
    elif estimator.auto_scale:
        print(
            f"Auto metric calibration: ON (Biometric IPD={args.ipd:.1f}mm, FOV={hfov:.1f} deg; "
            "X toggle, K save)"
        )

    if not args.no_warmup:
        warmup_ms = estimator.warmup((args.height, args.width))
        print(f"Warmup complete ({warmup_ms:.0f} ms) | AI resolution: {estimator.inference_size} px")

    if args.image is not None:
        run_image_mode(
            estimator,
            image_path=args.image,
            output_path=args.output,
            export_ply_path=args.export_ply,
            alert_distance=args.alert_distance,
            hfov_deg=hfov,
            show_radar=not args.no_radar,
            ignore_bottom_ratio=args.ignore_bottom,
            exclude_support_plane=args.filter_plane,
        )
        return 0

    run_capture_loop(
        estimator,
        camera_index=args.camera,
        video_path=args.video,
        output_path=args.output,
        width=args.width,
        height=args.height,
        alert_distance=args.alert_distance,
        hfov_deg=hfov,
        show_radar=not args.no_radar,
        use_async=not args.sync,
        ignore_bottom_ratio=args.ignore_bottom,
        exclude_support_plane=args.filter_plane,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
