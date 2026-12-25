"""Motion-compensated temporal stabilization of network depth."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class MotionCompensatedStabilizer:
    """Temporal filter that follows the image instead of averaging whatever sits at a pixel.

    The previous depth is warped along dense optical flow, so history stays valid while the
    camera pans or objects move. Global scale breathing is removed by comparing that history
    with the new frame, after accounting for the real depth change implied by image expansion:
    walking toward a wall is kept, a network that "breathes" is not.
    """

    def __init__(self, leak: float = 0.08) -> None:
        self.leak = float(leak)  # how fast the output returns to the network's own scale
        self._flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self._flow.setFinestScale(0)
        self.reset()

    def reset(self) -> None:
        self._depth: Optional[np.ndarray] = None
        self._gray: Optional[np.ndarray] = None
        self._log_gain = 0.0

    def update(
        self,
        gray: np.ndarray,
        depth: np.ndarray,
        alpha: float,
        stabilize_scale: bool = True,
        is_metric: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Return `(filtered_depth, scale_correction)`; `alpha` is the weight of the new frame."""
        h, w = depth.shape[:2]
        sw = 160
        sh = max(32, int(round(h * sw / w)))
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        prev_depth, prev_gray = self._depth, self._gray
        self._gray = small
        if prev_depth is None or prev_gray is None or prev_depth.shape != depth.shape or prev_gray.shape != small.shape:
            self._depth, self._log_gain = depth, 0.0
            return depth, 1.0

        # Exposure changes would otherwise read as motion.
        m0, s0 = cv2.meanStdDev(prev_gray)
        m1, s1 = cv2.meanStdDev(small)
        gain = float(np.clip(s1[0, 0] / max(s0[0, 0], 1.0), 0.6, 1.6)) if s1[0, 0] > 1.0 else 1.0
        matched = cv2.convertScaleAbs(prev_gray, alpha=gain, beta=float(m1[0, 0] - gain * m0[0, 0]))

        flow = self._flow.calc(small, matched, None)
        gx, gy = np.meshgrid(np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32))
        mx, my = gx + flow[..., 0], gy + flow[..., 1]
        warped_gray = cv2.remap(matched, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        residual = cv2.blur(cv2.absdiff(small, warped_gray), (3, 3)).astype(np.float32)
        inside = (mx >= 0) & (my >= 0) & (mx <= sw - 1) & (my <= sh - 1)
        mismatch = np.clip((residual - np.float32(7.0)) * np.float32(1.0 / 14.0), 0.0, 1.0)
        mismatch[~inside] = 1.0
        usable = mismatch < 0.2
        if float(np.mean(usable)) < 0.25:  # scene cut
            self._depth, self._log_gain = depth, 0.0
            return depth, 1.0

        full = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
        fx = full[..., 0] * np.float32(w / sw) + np.arange(w, dtype=np.float32)[None, :]
        fy = full[..., 1] * np.float32(h / sh) + np.arange(h, dtype=np.float32)[:, None]
        history = cv2.remap(prev_depth, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # Apparent size goes as 1/Z, so Z_now / Z_prev is the now->prev image scale
        # (and its inverse for relative models, which predict 1/Z).
        zoom = _similarity_scale(gx, gy, flow, usable)
        history *= np.float32(zoom if is_metric else 1.0 / zoom)

        correction = 1.0
        if stabilize_scale:
            size = (sw, sh)
            h_s = cv2.resize(history, size, interpolation=cv2.INTER_NEAREST)[usable]
            d_s = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)[usable]
            ok = (h_s > 0.05) & (d_s > 0.05)
            if int(np.sum(ok)) >= 200:
                log_ratio = float(np.median(np.log(h_s[ok] / d_s[ok])))
                # Real networks breathe by a few percent; a larger jump is a new scene.
                if abs(log_ratio - self._log_gain) < 0.25:
                    self._log_gain = float(np.clip((1.0 - self.leak) * log_ratio, -0.25, 0.25))
                else:
                    self._log_gain = 0.0
            correction = float(np.exp(self._log_gain))
            depth = depth * np.float32(correction)
        else:
            self._log_gain = 0.0

        change = np.abs(depth - history) / np.maximum(history, np.float32(0.25))
        change = cv2.blur(change, (3, 3))
        renew = np.clip((change - np.float32(0.04)) * np.float32(1.0 / 0.10), 0.0, 1.0)
        np.maximum(renew, cv2.resize(mismatch, (w, h), interpolation=cv2.INTER_LINEAR), out=renew)
        weight = np.float32(alpha) + np.float32(1.0 - alpha) * renew
        out = history + weight * (depth - history)
        self._depth = out
        return out, correction


def _similarity_scale(gx: np.ndarray, gy: np.ndarray, flow: np.ndarray, usable: np.ndarray) -> float:
    """Robust image scale `s` of the map `x -> s * x + t` described by a flow field."""
    pick = usable[::3, ::3]
    x, y = gx[::3, ::3][pick], gy[::3, ::3][pick]
    u, v = flow[::3, ::3, 0][pick], flow[::3, ::3, 1][pick]
    if x.size < 100:
        return 1.0
    weight = np.ones_like(x)
    s = 0.0
    for _ in range(4):
        total = float(weight.sum())
        mx, my = float((weight * x).sum()) / total, float((weight * y).sum()) / total
        mu, mv = float((weight * u).sum()) / total, float((weight * v).sum()) / total
        dx, dy = x - mx, y - my
        s = float((weight * (dx * (u - mu) + dy * (v - mv))).sum() / (weight * (dx * dx + dy * dy)).sum())
        err = np.hypot(u - mu - s * dx, v - mv - s * dy)
        cut = max(1.5 * float(np.median(err)), 0.03)
        weight = np.minimum(1.0, cut / np.maximum(err, 1e-6)).astype(np.float32)
    return float(np.clip(1.0 + s, 0.9, 1.1))
