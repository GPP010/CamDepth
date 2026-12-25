"""Ground-truth benchmark of CamDepth's post-processing (no model download needed).

Renders moving synthetic scenes with exact depth, degrades that depth the way a monocular
network does (soft low-resolution edges, noise, frame-to-frame scale breathing), and scores
the filters that run after the network. It does NOT measure the accuracy of the network.

    python -m benchmarks.synthetic_accuracy
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import os
import time
from typing import Callable, Iterator

import cv2
import numpy as np

W, H = 640, 480
SCENARIOS = ("static", "object", "pan", "approach", "camouflage", "lighting")
# A pipeline takes (frame_bgr, compact_network_depth) and returns full-resolution depth.
Pipeline = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class Frame:
    bgr: np.ndarray
    truth: np.ndarray
    network: np.ndarray


def _texture(rng: np.random.Generator, size: tuple[int, int], base: np.ndarray, contrast: float) -> np.ndarray:
    h, w = size
    out = np.zeros((h, w), np.float32)
    for cells, weight in ((8, 0.5), (32, 0.3), (110, 0.2)):
        noise = rng.standard_normal((cells * h // w + 2, cells)).astype(np.float32)
        out += weight * cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(base[None, None, :] + contrast * out[..., None], 5, 250).astype(np.float32)


def render_sequence(scenario: str, seed: int, frames: int = 40, softness: float = 1.5) -> Iterator[Frame]:
    """Yield frames of a wall + floor + three objects, with exact depth."""
    rng = np.random.default_rng(seed)
    fx = (W * 0.5) / np.tan(np.radians(32.5))
    big = (H * 2, W * 2)
    wall_color = rng.uniform(70, 190, 3).astype(np.float32)
    wall = _texture(rng, big, wall_color, 22.0)
    floor = _texture(rng, big, rng.uniform(50, 200, 3).astype(np.float32), 28.0)
    objects = []
    for z in (0.9, 1.5, 2.2):
        color = wall_color + rng.uniform(-9, 9, 3) if scenario == "camouflage" else rng.uniform(20, 235, 3)
        objects.append(
            (z, rng.uniform(-0.45, 0.45) * z, rng.uniform(-0.15, 0.2) * z, rng.uniform(0.13, 0.24) * z,
             _texture(rng, big, color.astype(np.float32), 20.0), bool(rng.integers(2)))
        )
    bias = cv2.resize(rng.standard_normal((3, 4)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    phase = rng.uniform(0, 6.28)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    for t in range(frames):
        pan = 4.0 * t if scenario == "pan" else 0.0  # px/frame camera rotation
        cam_z = 0.012 * t if scenario == "approach" else 0.0  # ~0.3 m/s at 24 FPS
        xn, yn = (xx - W / 2 + pan - 90 * (scenario == "pan")) / fx, (yy - H / 2) / fx

        def shade(tex: np.ndarray, z: np.ndarray, x0: float, y0: float) -> np.ndarray:
            u = ((xn * z - x0) * 260 + W).astype(np.float32)
            v = ((yn * z - y0) * 260 + H).astype(np.float32)
            return cv2.remap(tex, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        depth = np.full((H, W), 3.6 - cam_z, np.float32)
        image = shade(wall, depth, 0.0, 0.0)
        floor_z = 0.75 / np.maximum(yn, 1e-3)
        on_floor = floor_z < depth
        tex_floor = cv2.remap(
            floor, ((xn * floor_z) * 260 + W).astype(np.float32),
            ((floor_z + cam_z) * 200).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
        )
        depth = np.where(on_floor, floor_z, depth)
        image = np.where(on_floor[..., None], tex_floor, image)
        for k, (z0, x0, y0, radius, tex, is_round) in sorted(enumerate(objects), key=lambda o: -o[1][0]):
            z = np.full_like(depth, z0 - cam_z)
            if scenario == "object" and k == 0:
                x0 = x0 + 0.018 * (t - frames / 2)
            dx, dy = xn * z - x0, yn * z - y0
            inside = (dx * dx + dy * dy < radius * radius) if is_round else (
                (np.abs(dx) < radius) & (np.abs(dy) < radius * 0.8)
            )
            hit = inside & (z < depth)
            depth = np.where(hit, z, depth)
            image = np.where(hit[..., None], shade(tex, z, x0, y0), image)

        exposure = 1.0 + (0.18 * np.sin(0.9 * t) if scenario == "lighting" else 0.0)
        noisy = image * exposure + rng.normal(0, 2.5, image.shape)
        bgr = np.clip(cv2.GaussianBlur(noisy, (3, 3), 0.6), 0, 255).astype(np.uint8)

        breathing = 1.0 + 0.035 * np.sin(0.55 * t + phase) + rng.normal(0, 0.012)
        net = cv2.resize(depth.astype(np.float32), (392, 294), interpolation=cv2.INTER_AREA)
        net = cv2.GaussianBlur(net, (0, 0), softness)
        grain = cv2.GaussianBlur(rng.standard_normal(net.shape).astype(np.float32), (0, 0), 3.0)
        net = net * (1.0 + 0.02 * cv2.resize(bias, (392, 294))) * (1.0 + 0.012 * grain / grain.std()) * breathing
        yield Frame(bgr, depth.astype(np.float32), net.astype(np.float32))


def _occlusion_band(truth: np.ndarray, radius: int = 7) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    step = (cv2.dilate(truth, kernel) - cv2.erode(truth, kernel)) > 0.12 * truth
    return cv2.dilate(step.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8)) > 0


def score(make_pipeline: Callable[[], Pipeline], seeds: tuple[int, ...], scenarios: tuple[str, ...] = SCENARIOS, softness: float = 1.5) -> dict[str, dict[str, float]]:
    """Return per-scenario errors in percent of true depth (lower is better), plus ms/frame."""
    table: dict[str, dict[str, float]] = {}
    for scenario in scenarios:
        rows, elapsed, count = [], 0.0, 0
        for seed in seeds:
            pipeline = make_pipeline()
            previous = None
            for index, frame in enumerate(render_sequence(scenario, seed, softness=softness)):
                start = time.perf_counter()
                out = pipeline(frame.bgr, frame.network)
                elapsed += time.perf_counter() - start
                count += 1
                rel = np.abs(out - frame.truth) / frame.truth
                band = _occlusion_band(frame.truth)
                scale = float(np.median(out / frame.truth))
                if index >= 8:
                    rows.append((
                        rel.mean(), rel[band].mean(), (rel[band] > 0.10).mean(), rel[~band].mean(),
                        abs(np.log(scale / previous)),
                    ))
                previous = scale
        mean = 100.0 * np.mean(rows, axis=0)
        table[scenario] = dict(zip(("all", "edge", "flying", "surface", "flicker"), map(float, mean)))
        table[scenario]["ms"] = 1000.0 * elapsed / count
    return table


def current_pipeline() -> Pipeline:
    """The filters `MonocularDepthEstimator.predict` applies after the network."""
    from depth_detector.stabilizer import MotionCompensatedStabilizer

    stabilizer = MotionCompensatedStabilizer()

    def run(bgr: np.ndarray, network: np.ndarray) -> np.ndarray:
        depth = np.maximum(cv2.resize(network, (W, H), interpolation=cv2.INTER_LINEAR), 0.02)
        depth, _ = stabilizer.update(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), depth, 0.30)
        return depth

    return run


def previous_pipeline() -> Pipeline:
    """CamDepth 1.0 filters: guided filter + in-place temporal average."""
    from depth_detector.estimator import smart_temporal_smooth
    from depth_detector.math_core import fast_guided_filter

    state: dict[str, object] = {"depth": None, "gray": None, "n": 0}

    def run(bgr: np.ndarray, network: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        depth = cv2.resize(network, (W, H), interpolation=cv2.INTER_LINEAR)
        depth = np.maximum(fast_guided_filter(gray, depth, radius=8, eps=1e-3), 0.02)
        small = gray[::6, ::6]
        depth, _ = smart_temporal_smooth(
            depth, state["depth"], 0.30, small, state["gray"], scale_stabilize=state["n"] >= 3,
        )
        state.update(depth=depth, gray=small, n=state["n"] + 1)
        return depth

    return run


def raw_pipeline() -> Pipeline:
    return lambda bgr, network: cv2.resize(network, (W, H), interpolation=cv2.INTER_LINEAR)


def print_table(name: str, table: dict[str, dict[str, float]]) -> None:
    print(f"\n{name}\n{'scenario':12s}" + "".join(f"{k:>9s}" for k in next(iter(table.values()))))
    for scenario, row in table.items():
        print(f"{scenario:12s}" + "".join(f"{v:9.2f}" for v in row.values()))
    mean = np.mean([list(r.values()) for r in table.values()], axis=0)
    print(f"{'MEAN':12s}" + "".join(f"{v:9.2f}" for v in mean))


PIPELINES = {"network": raw_pipeline, "previous": previous_pipeline, "current": current_pipeline}


def _job(task: tuple[str, str, float]) -> dict[str, dict[str, float]]:
    name, scenario, softness = task
    cv2.setNumThreads(1)
    return score(PIPELINES[name], (101, 102, 103), (scenario,), softness)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--softness", type=float, default=1.5, help="Edge blur of the simulated network (px).")
    softness = parser.parse_args().softness
    tasks = [(name, scenario, softness) for name in PIPELINES for scenario in SCENARIOS]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        results = list(pool.map(_job, tasks))
    for k, name in enumerate(PIPELINES):
        rows = results[k * len(SCENARIOS) : (k + 1) * len(SCENARIOS)]
        print_table(name, {key: value for row in rows for key, value in row.items()})


if __name__ == "__main__":
    main()
