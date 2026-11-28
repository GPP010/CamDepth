"""Interactive OpenCV application loop, input controller, and capture/image runners."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np

from depth_detector.calibration import CalibrationStore
from depth_detector.config import COLORMAPS
from depth_detector.estimator import DepthResult, MonocularDepthEstimator
from depth_detector.pipeline import AsyncDepthWorker, LatestFrameGrabber
from depth_detector.rendering import ViewerState, render_composite_frame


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


def _open_video_writer(
    canvas_shape: tuple[int, int],
    fps: float = 24.0,
    output_dir: Path = Path("captures"),
) -> tuple[cv2.VideoWriter, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"depth_rec_{stamp}.mp4"
    h, w = canvas_shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, max(10.0, min(30.0, fps)), (w, h))
    return writer, out_path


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
    if ch in (ord("q"), 27):
        return False, None
    if ch in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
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
    elif ch == ord("d"):
        state.show_ruler = not state.show_ruler
    elif ch == ord("h"):
        state.show_help = not state.show_help
    elif ch in (ord("+"), ord("=")):
        new_sz = estimator.step_inference_size(+1)
        state.status_message = f"AI Resolution: {new_sz}px"
        state.status_until = now + 2.0
    elif ch in (ord("-"), ord("_")):
        new_sz = estimator.step_inference_size(-1)
        state.status_message = f"AI Resolution: {new_sz}px"
        state.status_until = now + 2.0
    elif ch == ord("["):
        estimator.calibration_scale = max(0.2, round(estimator.calibration_scale - 0.05, 2))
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
        state.range_tracker.reset()
        state.nearest_tracker.reset()
        state.status_message = "Calibration reset (x1.00 +0.00m)"
        state.status_until = now + 2.0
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
            state.hover_pos = mapped
        elif event == cv2.EVENT_LBUTTONDOWN and mapped is not None:
            state.pins.append(mapped)
        elif event == cv2.EVENT_RBUTTONDOWN:
            state.pins.clear()

    cv2.setMouseCallback(window_name, on_mouse)


def run_image_mode(
    estimator: MonocularDepthEstimator,
    image_path: Path,
    output_path: Optional[Path] = None,
    alert_distance: float = 0.8,
    hfov_deg: float = 65.0,
    show_radar: bool = True,
    ignore_bottom_ratio: float = 0.05,
    exclude_support_plane: bool = False,
) -> None:
    """Run depth estimation on a static image (headless save or interactive window)."""
    frame_bgr = cv2.imread(str(image_path))
    if frame_bgr is None:
        raise FileNotFoundError(f"Could not open image: {image_path}")

    if output_path is None and max(frame_bgr.shape[:2]) > 720:
        h, w = frame_bgr.shape[:2]
        scale = 720.0 / max(h, w)
        frame_bgr = cv2.resize(
            frame_bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    saved_cal = estimator.calibrator
    estimator.calibrator = type(saved_cal)(scale=1.0, shift=0.0)
    try:
        raw_result = estimator.predict(frame_bgr)
    finally:
        estimator.calibrator = saved_cal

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
    )
    state = ViewerState(
        alert_threshold_m=alert_distance,
        hfov_deg=hfov_deg,
        show_radar=show_radar,
        ignore_bottom_ratio=ignore_bottom_ratio,
        exclude_support_plane=exclude_support_plane,
    )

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
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), canvas)
        print(f"Saved output to: {output_path}")
        return

    window_name = "Depth Detector (RGB Camera)"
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
        )
        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(25)
        keep, _ = _handle_key(
            key, state, estimator, canvas, scaled_depth, now, "image", cal_store
        )
        if not keep or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


def run_capture_loop(
    estimator: MonocularDepthEstimator,
    camera_index: int = 0,
    video_path: Optional[Path] = None,
    width: int = 640,
    height: int = 480,
    alert_distance: float = 0.8,
    hfov_deg: float = 65.0,
    show_radar: bool = True,
    use_async: bool = True,
    ignore_bottom_ratio: float = 0.05,
    exclude_support_plane: bool = False,
) -> None:
    """Run live monocular depth detection on a webcam (async) or video file (sync)."""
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

    window_name = "Depth Detector (RGB Camera)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    state = ViewerState(
        alert_threshold_m=alert_distance,
        hfov_deg=hfov_deg,
        show_radar=show_radar,
        ignore_bottom_ratio=ignore_bottom_ratio,
        exclude_support_plane=exclude_support_plane,
    )
    camera_key = f"camera_{camera_index}" if video_path is None else f"video_{video_path.name}"
    cal_store = CalibrationStore()
    frame_size_ref = [(width, height)]
    _attach_mouse_handler(window_name, state, frame_size_ref)

    last_frame: Optional[np.ndarray] = None
    last_result: Optional[DepthResult] = None
    last_canvas: Optional[np.ndarray] = None
    writer: Optional[cv2.VideoWriter] = None
    writer_size: Optional[tuple[int, int]] = None

    async_enabled = use_async and video_path is None
    grabber: Optional[LatestFrameGrabber] = None
    worker: Optional[AsyncDepthWorker] = None
    sync_fps = 0.0
    prev_tick = time.perf_counter()

    try:
        if async_enabled:
            grabber = LatestFrameGrabber(cap)
            worker = AsyncDepthWorker(grabber, estimator)
            grabber.start()
            worker.start()

        while True:
            if async_enabled:
                assert worker is not None and grabber is not None
                _, frame_bgr, result = worker.latest()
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
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            estimator.reset_temporal_state()
                            continue
                        raise RuntimeError("Camera signal lost.")

                    last_frame = frame_bgr
                    frame_size_ref[0] = (frame_bgr.shape[1], frame_bgr.shape[0])
                    last_result = estimator.predict(frame_bgr)

                    now_t = time.perf_counter()
                    inst = 1.0 / max(now_t - prev_tick, 1e-4)
                    prev_tick = now_t
                    sync_fps = inst if sync_fps == 0.0 else 0.85 * sync_fps + 0.15 * inst
                ai_fps = sync_fps
                cam_fps = None

            now_sec = time.perf_counter()
            if last_frame is not None and last_result is not None:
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
                )
                cv2.imshow(window_name, last_canvas)

                if state.recording and writer is not None:
                    ch, cw = last_canvas.shape[:2]
                    if writer_size == (ch, cw):
                        writer.write(last_canvas)
                    else:
                        assert writer_size is not None
                        writer.write(cv2.resize(last_canvas, (writer_size[1], writer_size[0])))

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
            elif action == "toggle_record" and last_canvas is not None:
                if not state.recording:
                    writer_size = (last_canvas.shape[0], last_canvas.shape[1])
                    writer, rec_path = _open_video_writer(writer_size, fps=max(ai_fps, 20.0))
                    state.recording = True
                    state.status_message = f"Recording: {rec_path.name}"
                    state.status_until = now_sec + 2.5
                else:
                    if writer is not None:
                        writer.release()
                        writer = None
                    state.recording = False
                    state.status_message = "Recording stopped"
                    state.status_until = now_sec + 2.5

            if not keep or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if worker is not None:
            worker.stop()
        if grabber is not None:
            grabber.stop()
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()
