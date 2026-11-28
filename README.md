# Monocular 3D Depth Detector (Camera-Only, No LiDAR)

High-performance real-time 3D monocular depth estimation using **only a standard RGB camera** (webcam, image, or video) — no LiDAR or stereo sensor required.

Powered by **Depth Anything V2 Metric**, auto-tuned across **Apple Silicon (MPS FP16)**, **NVIDIA/AMD GPUs (CUDA BF16/FP16 + TF32)**, **Intel XPU**, and **CPU (x86_64 / ARM64)**.

## Performance Optimizations

- **Cross-architecture auto-tuning** ([runtime.py](depth_detector/runtime.py)): detects GPU/CPU hardware, selects optimal precision (`FP16` / `BF16` / `FP32`), tunes CPU thread counts, and sets recommended inference resolution (`518 px` on CUDA, `392 px` on MPS, `280 px` on CPU).
- **Zero-PIL SIMD preprocessing** ([estimator.py](depth_detector/estimator.py)): OpenCV resize + direct device tensor normalization (~35–50% faster than standard `PIL` + `AutoImageProcessor` loops).
- **Multi-threaded async pipeline** ([pipeline.py](depth_detector/pipeline.py)): `LatestFrameGrabber` continuously drains camera buffers (zero lag) while `AsyncDepthWorker` runs depth inference asynchronously.
- **Motion-aware temporal stabilization**: suppresses static background flicker while snapping immediately on moving objects (zero ghosting).
- **Kernel warmup**: eliminates first-frame shader compilation stutter.

## Mathematical Precision Core ([math_core.py](depth_detector/math_core.py))

- **$O(N)$ RGB Guided Filter** (`F`, He et al.): aligns upsampled depth discontinuities to crisp RGB object edges (~31.5 FPS on Apple Silicon MPS with Guided Filter enabled).
- **Constant-Velocity Kalman Filter (`[z, v]`)**: tracks the nearest object with zero phase lag, **Mahalanobis innovation gating** against 1-frame glitches, quadratic projective noise scaling ($\sigma_z \propto Z^2$), and live uncertainty (`± cm`).
- **3D RANSAC + SVD Support-Plane Removal** (`G` or `--filter-plane`): fits the dominant desk/floor plane ($\mathbf{n}\cdot\mathbf{P}+d=0$) in 3D and excludes it while preserving objects resting on top.
- **Huber-IRLS Affine & Inverse-Depth Calibration** (`--calibrate-samples`): robustly fits $z_{\text{real}} = a z_{\text{raw}} + b$ or $z_{\text{real}} = \frac{z_{\text{raw}}}{\alpha + \beta z_{\text{raw}}}$ from known distances, reporting `RMSE` (cm) and $R^2$.
- **MAD + Gaussian Sampling & Jacobian Error Propagation**: rejects pixel outliers via $2.5\times\text{MAD}$ and propagates $\pm \sigma_D$ analytically on point-to-point 3D ruler segments.
- **Horizontal-Flip Test-Time Augmentation** (`U` or `--tta`): batches `[frame, flip(frame)]` to reduce ViT spatial variance.

## Features

- **2D Virtual LiDAR Radar** (`T`): top-down range map with distance rings (`1m`–`4m`) and Left / Center / Right sector clearance.
- **Point-to-Point 3D Ruler** (`D` + click): click 2+ points to measure approximate 3D Euclidean distance with propagated `± cm` uncertainty.
- **Nearest-Object Tracker** (`N` / `G`): isolates the closest coherent object, displays 3D range to the lens ($\sqrt{X^2+Y^2+Z^2}$), axial `Z`, approximate size (`cm`), horizontal bearing, approach speed (`m/s`), and time-to-collision (`TTC`).
- **Proximity Alert** (`A`): triggers when the Kalman-tracked nearest object enters `--alert-distance`.
- **5 View Modes** (`1`–`5`): Split (`RGB | Depth`), Depth Only, Blended Overlay, Topographic `0.5m` Contours, and Real-Time 3D Bokeh.
- **Live AI Resolution Switching** (`+` / `-`): cycle `224`–`518 px` without restarting.
- **Persistent Camera Calibration** (`[` / `]` scale, `,` / `.` offset, `K` to save to `.depth_calibration.json`).
- **Snapshots & Video Recording**: `S` saves PNG + raw `.npy` depth matrix; `V` records MP4 video to `captures/`.

## Quick Start

```bash
./start.sh
```

`start.sh` automatically creates `.venv` and installs `requirements.txt` on first run, then forwards any CLI flags to `main.py`.

### Useful Commands

```bash
# Benchmark FPS and latency across resolutions on your hardware
./start.sh --benchmark

# List available model presets
./start.sh --list-models

# Use outdoor metric model
./start.sh --model outdoor

# Fit & save Huber-IRLS calibration from known distances ("measured:actual")
./start.sh --calibrate-samples "0.60:0.50,1.25:1.05,2.40:2.05"

# Maximum precision mode (TTA + 518 px + 3D RANSAC plane filter)
./start.sh --tta --inference-size 518 --filter-plane

# Process a static image (interactive window or headless output)
./start.sh --image photo.jpg
./start.sh --image photo.jpg --output result.png

# Process a video file
./start.sh --video video.mp4
```

## Window Controls

| Key / Action | Function |
| --- | --- |
| **Left click** | Place measurement pin (2+ pins draw 3D ruler) |
| **Mouse move** | Live depth readout under cursor |
| **Right click** or `C` | Clear all pins |
| `1` – `5` | View mode: Split / Depth / Overlay / Contours 0.5m / 3D Bokeh |
| `T` | Toggle 2D Virtual LiDAR Radar |
| `N` | Toggle Nearest-Object Tracker & telemetry card |
| `G` | Toggle 3D RANSAC desk/floor plane filter |
| `F` | Toggle RGB edge-preserving Guided Filter |
| `U` | Toggle horizontal-flip TTA |
| `D` | Toggle 3D ruler between pins |
| `A` | Toggle proximity alert (`--alert-distance`) |
| `+` / `-` | Increase / decrease AI inference resolution live |
| `M` | Cycle colormap (`TURBO`, `INFERNO`, `MAGMA`, `PLASMA`, `VIRIDIS`) |
| `[` / `]` / `,` / `.` / `R` / `K` | Adjust scale / offset / Reset / Save calibration |
| `Space` | Pause / resume |
| `S` | Save PNG snapshot + raw `.npy` depth array to `captures/` |
| `V` | Start / stop MP4 video recording to `captures/` |
| `H` | Toggle help overlay |
| `Q` or `Esc` | Quit |

## macOS Camera Permissions

If opening camera `0` fails on macOS, enable Camera access for your terminal or IDE in **System Settings -> Privacy & Security -> Camera**.

## Tests

```bash
.venv/bin/pytest -v
```

## Project Structure

```text
.
├── depth_detector/
│   ├── __init__.py       # Public package exports
│   ├── app.py            # Input controller, capture loop, and static image runner
│   ├── calibration.py    # JSON persistence for per-camera calibration
│   ├── config.py         # Model presets, colormaps, and UI constants
│   ├── effects.py        # 2D virtual LiDAR radar, iso-depth contours, and 3D bokeh
│   ├── estimator.py      # Depth Anything V2 inference, SIMD preprocessing, and benchmark
│   ├── math_core.py      # Guided Filter, Kalman 1D, RANSAC 3D+SVD, Huber-IRLS, MAD, intrinsics
│   ├── pipeline.py       # Zero-lag threaded frame grabber and async inference worker
│   ├── rendering.py      # HUD, telemetry cards, target brackets, and composite frame renderer
│   ├── runtime.py        # Cross-architecture hardware detection (CUDA / MPS / XPU / CPU)
│   └── tracker.py        # Nearest-object segmentation and Kalman-stabilized 3D tracker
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
