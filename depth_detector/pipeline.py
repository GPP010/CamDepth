"""Threaded zero-latency webcam capture and asynchronous depth inference pipeline."""

from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np

from depth_detector.estimator import DepthResult, MonocularDepthEstimator


class LatestFrameGrabber:
    """Continuously drains camera frames in a background thread to eliminate buffer lag."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._new_frame = threading.Event()
        self._stop_event = threading.Event()
        self._frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._capture_fps: float = 0.0
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, name="camera-grabber", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        prev_t = time.perf_counter()
        failures = 0
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                failures += 1
                if failures > 40:
                    self._error = RuntimeError("Se perdió la señal de la cámara.")
                    self._new_frame.set()
                    break
                time.sleep(0.01)
                continue

            failures = 0
            now = time.perf_counter()
            dt = max(now - prev_t, 1e-4)
            prev_t = now
            inst_fps = 1.0 / dt

            with self._lock:
                self._frame = frame
                self._frame_id += 1
                self._capture_fps = (
                    inst_fps
                    if self._capture_fps == 0.0
                    else 0.85 * self._capture_fps + 0.15 * inst_fps
                )
            self._new_frame.set()

    def wait_for_frame(self, last_id: int, timeout: float = 0.1) -> tuple[int, Optional[np.ndarray]]:
        """Wait until a frame newer than `last_id` arrives or timeout expires."""
        self._new_frame.wait(timeout=timeout)
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._frame_id == last_id:
                self._new_frame.clear()
                return self._frame_id, None
            return self._frame_id, self._frame

    def latest(self) -> tuple[int, Optional[np.ndarray]]:
        with self._lock:
            if self._error is not None:
                raise self._error
            return self._frame_id, self._frame

    @property
    def fps(self) -> float:
        with self._lock:
            return self._capture_fps

    def stop(self) -> None:
        self._stop_event.set()
        self._new_frame.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


class AsyncDepthWorker:
    """Runs monocular depth inference asynchronously on the newest captured frame."""

    def __init__(
        self,
        grabber: LatestFrameGrabber,
        estimator: MonocularDepthEstimator,
    ) -> None:
        self._grabber = grabber
        self._estimator = estimator
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._paused = threading.Event()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_result: Optional[DepthResult] = None
        self._result_id: int = 0
        self._ai_fps: float = 0.0
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, name="depth-inference", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._paused.set()
        else:
            self._paused.clear()

    def _run(self) -> None:
        last_seen_id = 0
        prev_t = time.perf_counter()
        while not self._stop_event.is_set():
            if self._paused.is_set():
                time.sleep(0.02)
                continue

            try:
                frame_id, frame = self._grabber.wait_for_frame(last_seen_id, timeout=0.05)
                if frame is None:
                    continue
                last_seen_id = frame_id
                result = self._estimator.predict(frame)
            except BaseException as exc:
                with self._lock:
                    self._error = exc
                break

            now = time.perf_counter()
            dt = max(now - prev_t, 1e-4)
            prev_t = now
            inst_fps = 1.0 / dt

            with self._lock:
                self._latest_frame = frame
                self._latest_result = result
                self._result_id += 1
                self._ai_fps = (
                    inst_fps if self._ai_fps == 0.0 else 0.85 * self._ai_fps + 0.15 * inst_fps
                )

    def latest(self) -> tuple[int, Optional[np.ndarray], Optional[DepthResult]]:
        with self._lock:
            if self._error is not None:
                raise self._error
            return self._result_id, self._latest_frame, self._latest_result

    @property
    def fps(self) -> float:
        with self._lock:
            return self._ai_fps

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
