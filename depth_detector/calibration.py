"""JSON persistence for per-camera metric calibration and field-of-view settings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from depth_detector.math_core import MetricCalibrator


class CalibrationStore:
    """Persists per-camera affine/inverse metric calibration and FOV settings to JSON."""

    def __init__(self, path: Path = Path(".depth_calibration.json")) -> None:
        self.path = path

    def load(self, camera_key: str) -> Optional[dict[str, object]]:
        if not self.path.exists():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            entry = data.get(camera_key)
            if isinstance(entry, dict):
                return {
                    "scale": float(entry.get("scale", 1.0)),
                    "shift": float(entry.get("shift", 0.0)),
                    "mode": str(entry.get("mode", "affine")),
                    "gain": float(entry.get("gain", 1.0)),
                    "offset": float(entry.get("offset", 0.0)),
                    "samples": entry.get("samples", []),
                    "rmse_m": float(entry.get("rmse_m", 0.0)),
                    "fov": float(entry.get("fov", 65.0)),
                }
        except (OSError, ValueError, TypeError):
            return None
        return None

    def load_calibrator(self, camera_key: str) -> Optional[tuple[MetricCalibrator, float]]:
        entry = self.load(camera_key)
        if entry is None:
            return None
        return MetricCalibrator.from_dict(entry), float(entry["fov"])  # type: ignore[arg-type]

    def save(
        self,
        camera_key: str,
        scale: float,
        fov: float,
        calibrator: Optional[MetricCalibrator] = None,
    ) -> None:
        data: dict[str, dict[str, object]] = {}
        if self.path.exists():
            try:
                existing = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    data = existing
            except (OSError, ValueError):
                data = {}
        if calibrator is not None:
            payload = calibrator.to_dict()
            payload["fov"] = round(float(fov), 2)
        else:
            payload = {
                "scale": round(float(scale), 5),
                "shift": 0.0,
                "mode": "affine",
                "samples": [],
                "rmse_m": 0.0,
                "fov": round(float(fov), 2),
            }
        data[camera_key] = payload
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
