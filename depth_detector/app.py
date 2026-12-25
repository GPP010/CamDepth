"""Interactive OpenCV application loop, input controller, and capture/image runners."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np

from depth_detector.calibration import CalibrationStore
from depth_detector.config import COLORMAPS, VIEW_MODES
from depth_detector.estimator import DepthResult, MonocularDepthEstimator
from depth_detector.math_core import CameraIntrinsics, export_point_cloud_ply
from depth_detector.pipeline import AsyncDepthWorker, LatestFrameGrabber
from depth_detector.rendering import ViewerState, render_composite_frame


RELATIVE_PLY_ERROR = "3D point cloud export needs a metric model (not 'relative')."


def map_display_to_image(
    display_x: int,
    display_y: int,
    frame_width: int,
    frame_height: int,
    view_mode: str,
) -> Optional[tuple[int, int]]:
    """Map a mouse coordinate inside the composite canvas back to `(img_x, img_y)`."""
    if display_y < 0 or display_y >= frame_height:
        return None

    if view_mode == "split":
        if 0 <= display_x < frame_width:
            return (display_x, display_y)
        if frame_width <= display_x < 2 * frame_width:
            return (display_x - frame_width, display_y)
        return None

    if 0 <= display_x < frame_width:
        return (display_x, display_y)
    return None


def _save_snapshot(
    canvas: np.ndarray,
    depth_map: Optional[np.ndarray] = None,
    output_dir: Path = Path("captures"),
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    img_path = output_dir / f"depth_{stamp}.png"
    cv2.imwrite(str(img_path), canvas)
    if depth_map is not None:
        np.save(str(output_dir / f"depth_{stamp}.npy"), depth_map)
    return img_path


def _save_point_cloud(
    frame_bgr: np.ndarray,
    result: DepthResult,
    hfov_deg: float,
    output_dir: Path = Path("captures"),
    output_path: Optional[Path] = None,
) -> tuple[Path, int]:
    if not result.is_metric:
        raise ValueError(RELATIVE_PLY_ERROR)
    if output_path is None:
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ply_path = output_dir / f"cloud_{stamp}.ply"
    else:
        ply_path = output_path
    h, w = result.depth_map.shape[:2]
    intr = CameraIntrinsics.from_hfov(w, h, hfov_deg)
    n_pts = export_point_cloud_ply(
        ply_path,
        frame_bgr,
        result.depth_map,
        intr,
        confidence_map=result.confidence_map,
    )
    return ply_path, n_pts


class _TimedRecorder:
    """Writes an MP4 that plays back in real time, however often the canvas is redrawn."""

    def __init__(self, writer: cv2.VideoWriter, size: tuple[int, int], fps: float, now: float) -> None:
        self._writer = writer
        self._size = size  # (height, width)
        self._fps = fps
        self._start = now
        self._written = 0

    def write(self, canvas: np.ndarray, now: float) -> None:
        """Repeat or skip `canvas` so the frame count matches the elapsed time."""
        missing = int((now - self._start) * self._fps) + 1 - self._written
        if missing <= 0:
            return
        if canvas.shape[:2] != self._size:
            canvas = cv2.resize(canvas, (self._size[1], self._size[0]))
        for _ in range(missing):
            self._writer.write(canvas)
        self._written += missing

    def release(self) -> None:
        self._writer.release()


def _open_video_writer(
    canvas_shape: tuple[int, int],
    now: float,
    fps: float = 24.0,
    output_dir: Path = Path("captures"),
) -> tuple[_TimedRecorder, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"depth_rec_{stamp}.mp4"
    h, w = canvas_shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    return _TimedRecorder(writer, canvas_shape, fps, now), out_path


def _handle_key(
    key: int,
    state: ViewerState,
    estimator: MonocularDepthEstimator,
    last_canvas: Optional[np.ndarray],
    last_depth: Optional[np.ndarray],
    now: float,
    camera_key: str,
    calibration_store: CalibrationStore,
) -> tuple[bool, Optional[str]]:
    """Process keyboard shortcuts. Returns `(keep_running, action_tag)`."""
    if key == -1:
        return True, None
    ch = key & 0xFF
    state.ui_version += 1
    if ch in (ord("q"), 27):
        return False, None
    if ord("1") <= ch <= ord("0") + len(VIEW_MODES):
        state.view_mode_idx = ch - ord("1")
    elif ch == ord("m"):
        state.colormap_idx = (state.colormap_idx + 1) % len(COLORMAPS)
    elif ch == ord("c"):
        state.pins.clear()
    elif ch == ord(" "):
        state.paused = not state.paused
        return True, "toggle_pause"
    elif ch == ord("a"):
        state.show_alert = not state.show_alert
    elif ch == ord("t"):
        state.show_radar = not state.show_radar
    elif ch == ord("n"):
        state.show_nearest = not state.show_nearest
        if state.show_nearest:
            state.nearest_tracker.reset()
    elif ch == ord("g"):
        state.exclude_support_plane = not state.exclude_support_plane
        state.status_message = (
            "3D RANSAC plane filter: ON"
            if state.exclude_support_plane
            else "3D RANSAC plane filter: OFF"
        )
        state.nearest_tracker.reset()
        state.status_until = now + 2.2
    elif ch == ord("f"):
        estimator.guided_filter = not estimator.guided_filter
        state.status_message = (
            "RGB Guided Filter: ON" if estimator.guided_filter else "RGB Guided Filter: OFF"
        )
        state.status_until = now + 2.2
    elif ch == ord("u"):
        estimator.use_tta = not estimator.use_tta
        state.status_message = (
            "Horizontal-flip TTA: ON" if estimator.use_tta else "Horizontal-flip TTA: OFF"
        )
        state.status_until = now + 2.2
    elif ch == ord("x"):
        if estimator.is_metric:
            estimator.auto_scale = not estimator.auto_scale
            if estimator.auto_scale:
                estimator.auto_anchor.reset()
                estimator.calibrator.reset()
                estimator.reset_temporal_state()
                state.nearest_tracker.reset()
                state.status_message = "Biometric Auto-Cal: ON (show face to lock)"
            else:
                state.status_message = (
                    f"Biometric Auto-Cal: OFF (locked x{estimator.calibration_scale:.2f})"
                )
        else:
            state.status_message = "Biometric Auto-Cal requires a metric model"
        state.status_until = now + 2.4
    elif ch == ord("b"):
        estimator.scale_stabilize = not estimator.scale_stabilize
        state.status_message = (
            "Scale-breathing lock: ON" if estimator.scale_stabilize else "Scale-breathing lock: OFF"
        )
        state.status_until = now + 2.2
    elif ch == ord("l"):
        estimator.auto_resolution = not estimator.auto_resolution
        state.status_message = (
            "Adaptive Auto-Res: ON" if estimator.auto_resolution else "Adaptive Auto-Res: OFF"
        )
        state.status_until = now + 2.2
    elif ch == ord("d"):
        state.show_ruler = not state.show_ruler
    elif ch == ord("h"):
        state.show_help = not state.show_help
    elif ch in (ord("+"), ord("=")):
        estimator.auto_resolution = False
        new_sz = estimator.step_inference_size(+1)
        state.status_message = f"AI Resolution: {new_sz}px"
        state.status_until = now + 2.0
    elif ch in (ord("-"), ord("_")):
        estimator.auto_resolution = False
        new_sz = estimator.step_inference_size(-1)
        state.status_message = f"AI Resolution: {new_sz}px"
        state.status_until = now + 2.0
    elif ch == ord("["):
        estimator.calibration_scale = max(0.10, round(estimator.calibration_scale - 0.05, 2))
        state.nearest_tracker.reset()
    elif ch == ord("]"):
        estimator.calibration_scale = min(5.0, round(estimator.calibration_scale + 0.05, 2))
        state.nearest_tracker.reset()
    elif ch == ord(","):
        estimator.calibration_shift = max(-1.5, round(estimator.calibration_shift - 0.02, 2))
        state.nearest_tracker.reset()
    elif ch == ord("."):
        estimator.calibration_shift = min(1.5, round(estimator.calibration_shift + 0.02, 2))
        state.nearest_tracker.reset()
    elif ch == ord("r"):
        estimator.calibrator.reset()
        estimator.auto_anchor.reset()
        estimator.reset_temporal_state()
        state.range_tracker.reset()
        state.nearest_tracker.reset()
        state.status_message = (
            "Calibration reset (re-locking auto-cal; X to disable)"
            if estimator.auto_scale
            else "Calibration reset (x1.00 +0.00m)"
        )
        state.status_until = now + 2.2
    elif ch == ord("k"):
        calibration_store.save(
            camera_key,
            estimator.calibration_scale,
            state.hfov_deg,
            calibrator=estimator.calibrator,
        )
        state.status_message = (
            f"Calibration saved (x{estimator.calibration_scale:.2f} {estimator.calibration_shift:+.2f}m)"
        )
        state.status_until = now + 2.5
    elif ch == ord("s") and last_canvas is not None:
        saved = _save_snapshot(last_canvas, last_depth)
        state.status_message = f"Saved: {saved.name} + .npy"
        state.status_until = now + 2.5
    elif ch == ord("p"):
        return True, "export_ply"
    elif ch == ord("v"):
        return True, "toggle_record"
    return True, None


def _attach_mouse_handler(
    window_name: str,
    state: ViewerState,
    frame_size_ref: list[tuple[int, int]],
) -> None:
    def on_mouse(event: int, x: int, y: int, _flags: int, _userdata: object) -> None:
        frame_w, frame_h = frame_size_ref[0]
        mapped = map_display_to_image(x, y, frame_w, frame_h, state.view_mode)
        if event == cv2.EVENT_MOUSEMOVE:
            if state.hover_pos != mapped:
                state.hover_pos = mapped
                state.ui_version += 1
        elif event == cv2.EVENT_LBUTTONDOWN and mapped is not None:
            state.pins.append(mapped)
            state.ui_version += 1
        elif event == cv2.EVENT_RBUTTONDOWN:
            state.pins.clear()
            state.ui_version += 1

    cv2.setMouseCallback(window_name, on_mouse)


def run_image_mode(
    estimator: MonocularDepthEstimator,
    image_path: Path,
    output_path: Optional[Path] = None,
    export_ply_path: Optional[Path] = None,
    alert_distance: float = 0.8,
    hfov_deg: float = 65.0,
    show_radar: bool = True,
    ignore_bottom_ratio: float = 0.05,
    exclude_support_plane: bool = False,
) -> None:
    """Run depth estimation on a static image (headless save, PLY export, or interactive window)."""
    frame_bgr = cv2.imread(str(image_path))
    if frame_bgr is None:
        raise FileNotFoundError(f"Could not open image: {image_path}")

    if output_path is None and export_ply_path is None and max(frame_bgr.shape[:2]) > 720:
        h, w = frame_bgr.shape[:2]
        scale = 720.0 / max(h, w)
        frame_bgr = cv2.resize(
            frame_bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    saved_cal = estimator.calibrator
    prev_auto_scale = estimator.auto_anchor.enabled
    estimator.calibrator = type(saved_cal)(scale=1.0, shift=0.0)
    estimator.auto_anchor.enabled = False
    try:
        raw_result = estimator.predict(frame_bgr)
    finally:
        estimator.calibrator = saved_cal
        estimator.auto_anchor.enabled = prev_auto_scale

    face_obs = None
    if prev_auto_scale and raw_result.is_metric:
        face_obs = estimator.auto_anchor.observe(
            frame_bgr,
            raw_result.depth_map,
            hfov_deg=hfov_deg,
            confidence_map=raw_result.confidence_map,
            force=True,
        )
        if estimator.auto_anchor.locked:
            estimator.calibrator.mode = "affine"
            estimator.calibrator.scale = estimator.auto_anchor.scale
            estimator.calibrator.shift = estimator.auto_anchor.shift

    calibrated_depth = (
        estimator.calibrator.apply(raw_result.depth_map)
        if raw_result.is_metric
        else raw_result.depth_map
    )
    result = DepthResult(
        depth_map=calibrated_depth,
        is_metric=raw_result.is_metric,
        min_value=float(np.min(calibrated_depth)),
        max_value=float(np.max(calibrated_depth)),
        inference_ms=raw_result.inference_ms,
        inference_size=raw_result.inference_size,
        confidence_map=raw_result.confidence_map,
        face_observation=face_obs,
        auto_scale_locked=bool(estimator.auto_anchor.enabled and estimator.auto_anchor.locked),
    )
    state = ViewerState(
        alert_threshold_m=alert_distance,
        hfov_deg=hfov_deg,
        show_radar=show_radar,
        ignore_bottom_ratio=ignore_bottom_ratio,
        exclude_support_plane=exclude_support_plane,
    )

    if export_ply_path is not None:
        ply_path, n_pts = _save_point_cloud(
            frame_bgr, result, hfov_deg=hfov_deg, output_path=export_ply_path
        )
        print(f"Exported 3D point cloud ({n_pts:,} points) to: {ply_path}")

    if output_path is not None:
        canvas = render_composite_frame(
            frame_bgr,
            result,
            state,
            fps=1000.0 / max(result.inference_ms, 1.0),
            device_badge=estimator.profile.badge,
            calibration_scale=estimator.calibration_scale,
            now=0.0,
            calibration_shift=estimator.calibration_shift,
            guided_filter=estimator.guided_filter,
            use_tta=estimator.use_tta,
            scale_stabilize=estimator.scale_stabilize,
            auto_resolution=estimator.auto_resolution,
            auto_scale=estimator.auto_scale,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), canvas)
        print(f"Saved output to: {output_path}")
        return
    if export_ply_path is not None:
        return

    window_name = "CamDepth (RGB Camera)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    frame_h, frame_w = frame_bgr.shape[:2]
    _attach_mouse_handler(window_name, state, [(frame_w, frame_h)])
    cal_store = CalibrationStore()

    while True:
        now = time.perf_counter()
        scaled_depth = (
            estimator.calibrator.apply(raw_result.depth_map)
            if raw_result.is_metric
            else raw_result.depth_map
        )
        scaled_result = DepthResult(
            depth_map=scaled_depth,
            is_metric=raw_result.is_metric,
            min_value=float(np.min(scaled_depth)),
            max_value=float(np.max(scaled_depth)),
            inference_ms=raw_result.inference_ms,
            inference_size=raw_result.inference_size,
            confidence_map=raw_result.confidence_map,
            face_observation=face_obs,
            auto_scale_locked=bool(estimator.auto_anchor.enabled and estimator.auto_anchor.locked),
        )
        canvas = render_composite_frame(
            frame_bgr,
            scaled_result,
            state,
            fps=1000.0 / max(raw_result.inference_ms, 1.0),
            device_badge=estimator.profile.badge,
            calibration_scale=estimator.calibration_scale,
            now=now,
            calibration_shift=estimator.calibration_shift,
            guided_filter=estimator.guided_filter,
            use_tta=estimator.use_tta,
            scale_stabilize=estimator.scale_stabilize,
            auto_resolution=estimator.auto_resolution,
            auto_scale=estimator.auto_scale,
        )
        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(25)
        keep, action = _handle_key(
            key, state, estimator, canvas, scaled_depth, now, "image", cal_store
        )
        if action == "export_ply" and not scaled_result.is_metric:
            state.status_message = RELATIVE_PLY_ERROR
            state.status_until = now + 2.8
            state.ui_version += 1
        elif action == "export_ply":
            ply_path, n_pts = _save_point_cloud(frame_bgr, scaled_result, hfov_deg=state.hfov_deg)
            state.status_message = f"PLY saved: {ply_path.name} ({n_pts // 1000}k pts)"
            state.status_until = now + 2.8
        if not keep or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


def run_capture_loop(
    estimator: MonocularDepthEstimator,
    camera_index: int = 0,
    video_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    width: int = 640,
    height: int = 480,
    alert_distance: float = 0.8,
    hfov_deg: float = 65.0,
    show_radar: bool = True,
    use_async: bool = True,
    ignore_bottom_ratio: float = 0.05,
    exclude_support_plane: bool = False,
) -> None:
    """Run live monocular depth detection on a webcam (async) or video file (sync/headless)."""
    source: int | str = str(video_path) if video_path is not None else camera_index
    cap = cv2.VideoCapture(source)

    if video_path is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        if video_path is not None:
            raise RuntimeError(f"Could not open video: {video_path}")
        raise RuntimeError(
            f"Could not open camera {camera_index}. "
            "On macOS, check System Settings -> Privacy & Security -> Camera "
            "for your terminal or IDE."
        )

    headless_video = video_path is not None and output_path is not None
    state = ViewerState(
        alert_threshold_m=alert_distance,
        hfov_deg=hfov_deg,
        show_radar=show_radar,
        ignore_bottom_ratio=ignore_bottom_ratio,
        exclude_support_plane=exclude_support_plane,
    )

    if headless_video:
        assert output_path is not None
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if not (5.0 <= src_fps <= 120.0):
            src_fps = 24.0
        writer: Optional[cv2.VideoWriter] = None
        frame_count = 0
        t0 = time.perf_counter()
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                result = estimator.predict(frame_bgr)
                now_sec = frame_count / src_fps
                canvas = render_composite_frame(
                    frame_bgr,
                    result,
                    state,
                    fps=1000.0 / max(result.inference_ms, 1.0),
                    device_badge=estimator.profile.badge,
                    calibration_scale=estimator.calibration_scale,
                    now=now_sec,
                    calibration_shift=estimator.calibration_shift,
                    guided_filter=estimator.guided_filter,
                    use_tta=estimator.use_tta,
                    scale_stabilize=estimator.scale_stabilize,
                    auto_resolution=estimator.auto_resolution,
                    auto_scale=estimator.auto_scale,
                )
                if writer is None:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(output_path), fourcc, src_fps, (canvas.shape[1], canvas.shape[0])
                    )
                writer.write(canvas)
                frame_count += 1
        finally:
            if writer is not None:
                writer.release()
            cap.release()
        if frame_count == 0:
            raise RuntimeError(f"Could not read frames from video: {video_path}")
        elapsed = max(time.perf_counter() - t0, 1e-6)
        print(
            f"Exported {frame_count} frames ({frame_count / elapsed:.1f} FPS) to: {output_path}"
        )
        return

    window_name = "CamDepth (RGB Camera)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    camera_key = f"camera_{camera_index}" if video_path is None else f"video_{video_path.name}"
    cal_store = CalibrationStore()
    frame_size_ref = [(width, height)]
    _attach_mouse_handler(window_name, state, frame_size_ref)

    last_frame: Optional[np.ndarray] = None
    last_result: Optional[DepthResult] = None
    last_canvas: Optional[np.ndarray] = None
    recorder: Optional[_TimedRecorder] = None

    async_enabled = use_async and video_path is None
    grabber: Optional[LatestFrameGrabber] = None
    worker: Optional[AsyncDepthWorker] = None
    sync_fps = 0.0
    prev_tick = time.perf_counter()
    last_render_key: Optional[tuple[int, int, bool]] = None
    rewound = False

    try:
        if async_enabled:
            grabber = LatestFrameGrabber(cap)
            worker = AsyncDepthWorker(grabber, estimator)
            grabber.start()
            worker.start()

        while True:
            result_id = 0
            if async_enabled:
                assert worker is not None and grabber is not None
                result_id, frame_bgr, result = worker.latest()
                if frame_bgr is not None and result is not None:
                    last_frame = frame_bgr
                    last_result = result
                    frame_size_ref[0] = (frame_bgr.shape[1], frame_bgr.shape[0])
                ai_fps = worker.fps
                cam_fps: Optional[float] = grabber.fps
            else:
                if not state.paused or last_frame is None:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        if video_path is not None:
                            if rewound or last_frame is None:
                                raise RuntimeError(f"Could not read frames from video: {video_path}")
                            rewound = True
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            estimator.reset_temporal_state()
                            continue
                        raise RuntimeError("Camera signal lost.")

                    rewound = False
                    last_frame = frame_bgr
                    frame_size_ref[0] = (frame_bgr.shape[1], frame_bgr.shape[0])
                    last_result = estimator.predict(frame_bgr)
                    result_id = id(last_result)

                    now_t = time.perf_counter()
                    inst = 1.0 / max(now_t - prev_tick, 1e-4)
                    prev_tick = now_t
                    sync_fps = inst if sync_fps == 0.0 else 0.85 * sync_fps + 0.15 * inst
                ai_fps = sync_fps
                cam_fps = None

            now_sec = time.perf_counter()
            if last_frame is not None and last_result is not None:
                status_visible = bool(state.status_message and now_sec < state.status_until)
                render_key = (result_id, state.ui_version, status_visible)
                if last_canvas is None or not async_enabled or render_key != last_render_key:
                    last_canvas = render_composite_frame(
                        last_frame,
                        last_result,
                        state,
                        fps=ai_fps,
                        device_badge=estimator.profile.badge,
                        calibration_scale=estimator.calibration_scale,
                        now=now_sec,
                        cam_fps=cam_fps,
                        calibration_shift=estimator.calibration_shift,
                        guided_filter=estimator.guided_filter,
                        use_tta=estimator.use_tta,
                        scale_stabilize=estimator.scale_stabilize,
                        auto_resolution=estimator.auto_resolution,
                        auto_scale=estimator.auto_scale,
                    )
                    last_render_key = render_key
                    cv2.imshow(window_name, last_canvas)

            # Outside the redraw branch: time passes even when nothing new is drawn.
            if recorder is not None and last_canvas is not None:
                recorder.write(last_canvas, time.perf_counter())

            key = cv2.waitKey(1 if not async_enabled else 8)
            keep, action = _handle_key(
                key,
                state,
                estimator,
                last_canvas,
                last_result.depth_map if last_result is not None else None,
                now_sec,
                camera_key,
                cal_store,
            )
            if action == "toggle_pause" and worker is not None:
                worker.set_paused(state.paused)
            elif action == "export_ply" and last_result is not None and not last_result.is_metric:
                state.status_message = RELATIVE_PLY_ERROR
                state.status_until = now_sec + 2.8
                state.ui_version += 1
            elif action == "export_ply" and last_frame is not None and last_result is not None:
                ply_path, n_pts = _save_point_cloud(last_frame, last_result, hfov_deg=state.hfov_deg)
                state.status_message = f"PLY saved: {ply_path.name} ({n_pts // 1000}k pts)"
                state.status_until = now_sec + 2.8
                state.ui_version += 1
            elif action == "toggle_record" and last_canvas is not None:
                if not state.recording:
                    recorder, rec_path = _open_video_writer(
                        (last_canvas.shape[0], last_canvas.shape[1]), now=time.perf_counter()
                    )
                    state.recording = True
                    state.status_message = f"Recording: {rec_path.name}"
                    state.status_until = now_sec + 2.5
                else:
                    if recorder is not None:
                        recorder.release()
                        recorder = None
                    state.recording = False
                    state.status_message = "Recording stopped"
                    state.status_until = now_sec + 2.5
                state.ui_version += 1

            if not keep or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if worker is not None:
            worker.stop()
        if grabber is not None:
            grabber.stop()
        if recorder is not None:
            recorder.release()
        cap.release()
        cv2.destroyAllWindows()
