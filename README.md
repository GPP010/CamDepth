# CamDepth — Monocular 3D Depth Detector (No LiDAR)

High-performance real-time 3D monocular depth estimation using **only a standard RGB camera** (webcam, image, or video) — no LiDAR or stereo sensor required.

Powered by **Depth Anything V2 Metric**, auto-tuned across **Apple Silicon (MPS FP16)**, **NVIDIA/AMD GPUs (CUDA BF16/FP16 + TF32)**, **Intel XPU**, and **CPU (x86_64 / ARM64)**.

## Performance Optimizations

- **Cross-architecture auto-tuning** ([runtime.py](depth_detector/runtime.py)): detects GPU/CPU hardware across **CUDA (NVIDIA/ROCm BF16/FP16 + TF32)**, **Apple Silicon MPS (FP16)**, **Intel XPU (BF16/FP16)**, and **CPU (x86_64 AVX / ARM64 NEON)**, detects **physical performance cores** (avoiding E-core & hyper-threading contention for ~12–20% faster CPU inference), and sets recommended inference resolutions (`518 px` CUDA, `392 px` MPS/XPU, `280 px` CPU).
- **ViT graph optimizations** ([runtime.py](depth_detector/runtime.py)): caches interpolated 2D DINOv2 positional encodings per resolution (eliminating redundant per-frame bicubic interpolation) and automatically upgrades `transformers 4.x` eager attention blocks to fused QKV + PyTorch SDPA.
- **Zero-PIL SIMD preprocessing & pinned buffer reuse** ([estimator.py](depth_detector/estimator.py)): OpenCV SIMD resize + single fused affine tensor normalization (`x * scale + bias`) + reusable pinned CUDA host staging buffers (no per-frame `cudaHostAlloc`).
- **Multi-threaded async pipeline + zero-waste UI caching** ([pipeline.py](depth_detector/pipeline.py), [app.py](depth_detector/app.py)): `LatestFrameGrabber` drains camera buffers with zero lag, `AsyncDepthWorker` runs depth inference asynchronously, and the UI loop skips redundant redraws between AI frames.
- **Adaptive resolution governor** (`L` or `--auto-res`): hysteresis-based FPS controller that automatically steps resolution (`224`–`518 px`) up or down to keep real-time FPS fluid on any hardware.
- **SIMD-accelerated post-processing & kernel warmup**: analytical 2-Sobel 3D surface normals (`~1.2 ms`), half-resolution optical bokeh, `convertScaleAbs` colormap/contour pipelines, and startup kernel warmup.

## Intelligent LiDAR-Free Precision Core ([math_core.py](depth_detector/math_core.py), [auto_scale.py](depth_detector/auto_scale.py))

- **Automatic Biometric IPD Metric Self-Calibration** (`X` / `--ipd` / `--no-auto-scale`): monocular depth networks trained on architectural indoor datasets (Hypersim @ 60° FOV) systematically overestimate close webcam distances (often reporting >1 m for a face at 45 cm). CamDepth runs OpenCV's lightweight 233 KB YuNet 5-point landmark detector (~0.3 ms/frame amortized) to recover real-world eye-plane distance from adult inter-pupillary distance (IPD = 63 mm ± 3 mm) with strict frontal yaw/roll/width validation, snapping metric scale instantly on lock and upgrading to a depth-stratified Huber-IRLS affine fit `(a, b)` as you move across depths. Press `K` once locked to persist calibration for any scene.
- **Motion-Compensated Stabilizer** (`B` toggles its scale lock, [stabilizer.py](depth_detector/stabilizer.py)): warps the previous depth along dense optical flow before averaging, so history stays valid while the camera pans or objects move. Removes global scale breathing while keeping the real depth change implied by image expansion when you walk forward.
- **Per-Pixel Monocular Depth Confidence Map** (`7` view mode): estimates `[0, 1]` reliability at every pixel by penalizing clipped specular glare, crushed shadows, and foreground/background depth-discontinuity halos ("flying pixels"), automatically weighting depth sampling, tracking, and 3D point cloud export.
- **Analytical 3D Surface Normals** (`6` view mode): exact pinhole-derivative normal vectors $\mathbf{n}(u,v)$ oriented toward the camera using only 2 Sobel passes on $Z$ ($\mathbf{n} \propto (f_x Z_u, f_y Z_v, -(Z + x_n f_x Z_u + y_n f_y Z_v))$).
- **RGB Guided Filter** (`F` or `--guided-filter`, off by default): aligns depth to image edges. Can help at low AI resolutions (`224` px); from `392` px it makes edges less accurate.
- **3D Constant-Velocity Kalman Filter (`[X, Y, Z, vx, vy, vz]`)**: tracks the nearest object in full 3D space with zero phase lag, lateral crossing speed, **Mahalanobis innovation gating** against 1-frame glitches, quadratic projective noise scaling ($\sigma_z \propto Z^2$), and live uncertainty (`± cm`).
- **Normal-Guided 3D RANSAC + SVD Plane Tracking** (`G` or `--filter-plane`): uses 3D surface normals (`|n_y| >= 0.55`) to pre-filter horizontal floor/desk points and warm-starts/smooths the plane temporally across frames to eliminate jitter while preserving objects resting on top.
- **Huber-IRLS Affine & Inverse-Depth Calibration** (`--calibrate-samples`): robustly fits $z_{\text{real}} = a z_{\text{raw}} + b$ or $z_{\text{real}} = \frac{z_{\text{raw}}}{\alpha + \beta z_{\text{raw}}}$ from known distances, reporting `RMSE` (cm) and $R^2$.
- **MAD + Confidence-Weighted Sampling & Jacobian Error Propagation**: rejects pixel outliers via $2.5\times\text{MAD}$ weighted by pixel confidence and propagates $\pm \sigma_D$ analytically on point-to-point 3D ruler segments.
- **Horizontal-Flip Test-Time Augmentation** (`U` or `--tta`): batches `[frame, flip(frame)]` to reduce ViT spatial variance.
- **Clean 3D Point Cloud Export** (`P` or `--export-ply`): exports binary colored `.ply` point clouds (ready for Blender, MeshLab, CloudCompare, Open3D) with automatic flying-pixel filtering. Point clouds and surface normals need a metric model; they are disabled with `relative`.

## Features

- **Ground-Aware 2D Virtual LiDAR Radar** (`T`): top-down range map with free-space corridor fill, distance rings (`1m`–`4m`), Left / Center / Right sector clearance, ground-plane exclusion (when `G` is active), multi-object blips, and 3D velocity arrow.
- **Point-to-Point 3D Ruler** (`D` + click): click 2+ points to measure approximate 3D Euclidean distance with confidence-weighted sampling and propagated `± cm` uncertainty.
- **Multi-Object & Nearest-Object 3D Tracker** (`N` / `G`): isolates the closest coherent object plus secondary obstacles, displays 3D range to the lens ($\sqrt{X^2+Y^2+Z^2}$), axial `Z`, approximate size (`cm`), bearing, approach/crossing speed (`m/s`), and time-to-collision (`TTC`).
- **Proximity Alert** (`A`): triggers when the Kalman-tracked nearest object enters `--alert-distance`.
- **7 View Modes** (`1`–`7`): Split (`RGB | Depth`), Depth Only, Blended Overlay, Topographic `0.5m` Contours, Real-Time 3D Bokeh, **3D Surface Normals**, and **Depth Confidence Map**.
- **Live & Adaptive AI Resolution Switching** (`+` / `-` or `L`): cycle `224`–`518 px` manually or let the adaptive FPS governor tune resolution automatically.
- **Persistent Camera Calibration** (`[` / `]` scale, `,` / `.` offset, `K` to save to `.depth_calibration.json`).
- **Snapshots, 3D Point Clouds & Video Recording**: `S` saves PNG + raw `.npy` depth matrix; `P` exports a colored 3D `.ply` cloud; `V` records MP4 video to `captures/`.

## Quick Start

```bash
./start.sh
```

`start.sh` automatically locates Python **3.10+**, creates `.venv`, installs `requirements.txt` on first run, and forwards any CLI flags to `main.py` (override interpreter via `PYTHON_BIN=/path/to/python3.12 ./start.sh`).

### Useful Commands

```bash
# Benchmark FPS and latency across resolutions on your hardware
./start.sh --benchmark

# List available model presets
./start.sh --list-models

# Fine-tune biometric auto-calibration for wide-angle webcams (e.g. 72 deg) or custom IPD (mm)
./start.sh --fov 72 --ipd 64

# Use higher-accuracy Base or Large metric models
./start.sh --model indoor-base
./start.sh --model outdoor-base --auto-res --target-fps 25

# Fit & save Huber-IRLS calibration from known distances ("measured:actual")
./start.sh --calibrate-samples "0.60:0.50,1.25:1.05,2.40:2.05"

# Maximum precision mode (TTA + 518 px + 3D RANSAC plane filter)
./start.sh --tta --inference-size 518 --filter-plane

# Process a static image (interactive, headless PNG, or 3D PLY point cloud export)
./start.sh --image photo.jpg
./start.sh --image photo.jpg --output result.png --export-ply scene.ply

# Process a video file interactively or export headlessly to MP4
./start.sh --video video.mp4
./start.sh --video video.mp4 --output depth_video.mp4
```

## Window Controls

| Key / Action | Function |
| --- | --- |
| **Left click** | Place measurement pin (2+ pins draw 3D ruler) |
| **Mouse move** | Live depth readout under cursor |
| **Right click** or `C` | Clear all pins |
| `1` – `7` | View mode: Split / Depth / Overlay / Contours 0.5m / 3D Bokeh / 3D Normals / Confidence |
| `T` | Toggle 2D Virtual LiDAR Radar |
| `N` | Toggle Nearest-Object Tracker & telemetry card |
| `G` | Toggle normal-guided 3D RANSAC desk/floor plane filter |
| `F` | Toggle RGB Guided Filter (off by default) |
| `U` | Toggle horizontal-flip TTA |
| `X` | Toggle automatic biometric IPD metric self-calibration |
| `B` | Toggle photometric scale-breathing lock |
| `L` | Toggle adaptive auto-resolution FPS governor |
| `D` | Toggle 3D ruler between pins |
| `A` | Toggle proximity alert (`--alert-distance`) |
| `+` / `-` | Increase / decrease AI inference resolution live |
| `M` | Cycle colormap (`TURBO`, `INFERNO`, `MAGMA`, `PLASMA`, `VIRIDIS`) |
| `[` / `]` / `,` / `.` / `R` / `K` | Adjust scale / offset / Reset / Save calibration |
| `Space` | Pause / resume |
| `S` | Save PNG snapshot + raw `.npy` depth array to `captures/` |
| `P` | Export colored 3D point cloud (`.ply`) to `captures/` |
| `V` | Start / stop MP4 video recording to `captures/` |
| `H` | Toggle help overlay |
| `Q` or `Esc` | Quit |

## macOS Camera Permissions

If opening camera `0` fails on macOS, enable Camera access for your terminal or IDE in **System Settings -> Privacy & Security -> Camera**.

## Tests

```bash
.venv/bin/pytest -v
```

## Accuracy Benchmark

```bash
.venv/bin/python -m benchmarks.synthetic_accuracy
```

Compares the raw network output, the 1.0 filters, and the current ones on synthetic scenes with exact depth. The network's errors are simulated, so confirm any tuning on real photos too: settings that win here can lose there.

## Project Structure

```text
.
├── depth_detector/
│   ├── __init__.py       # Public package exports
│   ├── app.py            # Input controller, capture loop, and static image runner
│   ├── auto_scale.py     # Automatic biometric IPD metric self-calibration (YuNet + Huber-IRLS)
│   ├── calibration.py    # JSON persistence for per-camera calibration
│   ├── config.py         # Model presets, colormaps, and UI constants
│   ├── effects.py        # 2D virtual LiDAR radar, contours, bokeh, normals, and confidence views
│   ├── estimator.py      # Depth Anything V2 inference, SIMD preprocessing, temporal lock, benchmark
│   ├── math_core.py      # Guided Filter, 3D Kalman, RANSAC 3D+SVD, normals, confidence, PLY export
│   ├── pipeline.py       # Zero-lag threaded frame grabber and async inference worker
│   ├── rendering.py      # HUD, telemetry cards, target brackets, and composite frame renderer
│   ├── runtime.py        # Cross-architecture hardware detection (CUDA / MPS / XPU / CPU)
│   ├── stabilizer.py     # Motion-compensated temporal stabilizer
│   └── tracker.py        # Nearest-object segmentation and Kalman-stabilized 3D tracker
├── benchmarks/           # Ground-truth accuracy benchmark of the post-processing filters
├── tests/                # Unit, math, and integration test suites
├── .github/workflows/    # GitHub Actions CI
├── main.py               # CLI entrypoint
├── start.sh              # Portable launcher script
├── pyproject.toml        # Package metadata and pytest configuration
├── requirements.txt      # Python dependencies
└── LICENSE               # MIT License
```

## License

Licensed under the [MIT License](LICENSE).
