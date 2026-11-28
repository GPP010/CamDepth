"""CLI entrypoint for the high-performance camera-only monocular depth detector."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional

from depth_detector.camera_app import run_capture_loop, run_image_mode
from depth_detector.estimator import MODEL_PRESETS, MonocularDepthEstimator, run_benchmark
from depth_detector.geometry import CalibrationStore
from depth_detector.math_core import MetricCalibrator


def _parse_calibration_samples(spec: str) -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise argparse.ArgumentTypeError(
                f"Formato inválido '{token}'. Usa 'medido:real' (ej. '0.62:0.50,1.85:1.50')."
            )
        raw_s, real_s = token.split(":", 1)
        pairs.append((float(raw_s), float(real_s)))
    if not pairs:
        raise argparse.ArgumentTypeError("Debes proporcionar al menos un par 'medido:real'.")
    return pairs


def _parse_inference_size(value: str) -> Optional[int]:
    if value.lower() == "auto":
        return None
    parsed = int(value)
    if parsed < 140 or parsed > 1024:
        raise argparse.ArgumentTypeError("inference-size debe estar entre 140 y 1024 (o 'auto').")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Detector de profundidad 3D en tiempo real usando solo cámara RGB (sin LiDAR), "
            "optimizado para CUDA, Apple Silicon MPS, Intel XPU y CPU."
        ),
    )
    parser.add_argument(
        "--model",
        default="indoor",
        help=(
            "Preset o ID de Hugging Face. Presets: "
            + ", ".join(MODEL_PRESETS.keys())
            + " (por defecto: indoor)"
        ),
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Muestra los presets de modelos disponibles y sale.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Ejecuta un benchmark de velocidad en tu hardware actual y sale.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Índice de la cámara web (por defecto: 0).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Procesar una imagen estática en lugar de la cámara en vivo.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Procesar un archivo de video en lugar de la cámara en vivo.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Solo con --image: guarda el resultado en esta ruta sin abrir ventana.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Ancho de captura de la cámara (por defecto: 640).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Alto de captura de la cámara (por defecto: 480).",
    )
    parser.add_argument(
        "--inference-size",
        type=_parse_inference_size,
        default=None,
        help="Resolución interna de inferencia (por defecto: auto según GPU/CPU).",
    )
    parser.add_argument(
        "--precision",
        choices=["auto", "fp16", "bf16", "fp32"],
        default="auto",
        help="Precisión numérica (por defecto: auto -> FP16 en MPS/CUDA, FP32 en CPU).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "mps", "xpu", "cpu"],
        default="auto",
        help="Dispositivo de cómputo (por defecto: auto).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Factor de calibración métrica 'a' en z = a*z_raw + b.",
    )
    parser.add_argument(
        "--shift",
        type=float,
        default=None,
        help="Offset de calibración métrica 'b' (metros) en z = a*z_raw + b.",
    )
    parser.add_argument(
        "--calibrate-samples",
        type=_parse_calibration_samples,
        default=None,
        help="Ajusta y guarda calibración Huber-IRLS a partir de pares 'medido:real' (ej. '0.62:0.50,1.85:1.50,3.10:2.50').",
    )
    parser.add_argument(
        "--fov",
        type=float,
        default=None,
        help="Campo de visión horizontal (grados) de la cámara para mediciones 3D/radar (defecto: 65).",
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=0.30,
        help="Suavizado temporal adaptativo (0 desactiva, 0.30 recomendado).",
    )
    parser.add_argument(
        "--alert-distance",
        type=float,
        default=0.8,
        help="Umbral en metros para la alerta de proximidad (tecla A).",
    )
    parser.add_argument(
        "--ignore-bottom",
        type=float,
        default=0.05,
        help="Fracción inferior del frame a ignorar si no se usa filtro de plano 3D.",
    )
    parser.add_argument(
        "--filter-plane",
        action="store_true",
        help="Activa al inicio el filtro de plano 3D RANSAC (ignora mesa/suelo preservando objetos encima).",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Activa Ultra-precisión TTA (ensamble con espejo horizontal, menor varianza).",
    )
    parser.add_argument(
        "--no-guided-filter",
        action="store_true",
        help="Desactiva el filtro guiado RGB de preservación de bordes.",
    )
    parser.add_argument(
        "--no-radar",
        action="store_true",
        help="Oculta el radar 2D virtual al iniciar (se puede activar con T).",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Desactiva el pipeline asíncrono multi-hilo para cámara en vivo.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Intenta compilar el modelo con torch.compile (recomendado sobre todo en CUDA Linux).",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Omite el precalentamiento inicial de kernels GPU.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        print("Presets disponibles:")
        for key, preset in MODEL_PRESETS.items():
            kind = "métrico (m)" if preset.is_metric else "relativo"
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
        parser.error("Usa --image o --video, no ambos a la vez.")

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
            f"Calibración '{calibrator.mode}' ajustada para {target_key}: "
            f"scale={calibrator.scale:.4f}, shift={calibrator.shift:+.4f}m, "
            f"RMSE={calibrator.rmse_m * 100.0:.2f} cm, R²={calibrator.r2:.4f}"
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
        calibrator.scale = args.scale
    if args.shift is not None:
        calibrator.shift = args.shift

    print(f"Cargando modelo '{args.model}' (solo cámara RGB, sin LiDAR)...")
    estimator = MonocularDepthEstimator(
        preset_or_model=args.model,
        device=args.device,
        precision=args.precision,
        inference_size=args.inference_size,
        calibrator=calibrator,
        temporal_alpha=args.smoothing,
        guided_filter=not args.no_guided_filter,
        use_tta=args.tta,
        compile_model=args.compile,
    )
    print(f"Hardware: {estimator.profile.summary()}")
    if loaded is not None and args.scale is None and args.shift is None and args.calibrate_samples is None:
        print(
            f"Calibración cargada para {camera_key}: mode={calibrator.mode}, "
            f"scale=x{calibrator.scale:.3f}, shift={calibrator.shift:+.3f}m, FOV={hfov:.1f}°"
        )

    if not args.no_warmup:
        warmup_ms = estimator.warmup((args.height, args.width))
        print(f"Warmup completado ({warmup_ms:.0f} ms) | Resolución IA: {estimator.inference_size} px")

    if args.image is not None:
        run_image_mode(
            estimator,
            image_path=args.image,
            output_path=args.output,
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
