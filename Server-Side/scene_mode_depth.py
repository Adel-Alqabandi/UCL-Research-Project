from __future__ import annotations
import time, math
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple
import numpy as np

class Scene(Enum):
    UNKNOWN = 0
    INDOOR = 1
    OUTDOOR = 2

@dataclass
class DepthSceneConfig:
    valid_min_m: float = 0.15
    valid_max_m: float = 50.0
    far_gate_m: float = 6.0
    far_frac_thr: float = 0.20
    smooth_seconds: float = 2.0
    min_switch_seconds: float = 3.0
    min_frames: int = 5

class DepthSceneDetector:
    def __init__(self, cfg: DepthSceneConfig):
        self.cfg = cfg
        self._ema_score: Optional[float] = None
        self._last_scene: Scene = Scene.UNKNOWN
        self._last_switch_t: float = 0.0
        self._frame_count: int = 0

    def _score_from_depth(self, depth_m: np.ndarray) -> Optional[float]:
        if depth_m is None or not isinstance(depth_m, np.ndarray):
            return None
        valid = np.isfinite(depth_m) & (depth_m > self.cfg.valid_min_m) & (depth_m < self.cfg.valid_max_m)
        if valid.sum() < 500:
            return None

        vals = depth_m[valid]
        far_frac = float((vals >= self.cfg.far_gate_m).mean())  # fraction => far_gate_m
        thr = max(1e-6, float(self.cfg.far_frac_thr))
        # If negative, then indoor. If positive then outdoor
        score = (far_frac - thr) / thr
        return float(np.clip(score, -1.0, 1.0))

    def update(self, depth_m: np.ndarray, now: Optional[float] = None, fps_hint: float = 15.0) -> Tuple[Scene, float]:
        self._frame_count += 1
        now = time.time() if now is None else now
        raw = self._score_from_depth(depth_m)
        if raw is None:
            return self._last_scene, 0.0
        alpha = 1.0 - math.exp(-1.0 / max(self.cfg.smooth_seconds * max(1.0, fps_hint), 1e-3))
        if self._ema_score is None:
            self._ema_score = raw
        else:
            self._ema_score = (1.0 - alpha) * self._ema_score + alpha * raw
        tentative = Scene.OUTDOOR if self._ema_score >= 0.0 else Scene.INDOOR
        # warmup
        if self._frame_count < self.cfg.min_frames:
            return self._last_scene or tentative, float(min(1.0, abs(self._ema_score)))
        if self._last_scene in (Scene.UNKNOWN, tentative):
            self._last_scene = tentative
            return self._last_scene, float(min(1.0, abs(self._ema_score)))
        # hysteresis
        if (now - self._last_switch_t) >= self.cfg.min_switch_seconds:
            self._last_scene = tentative
            self._last_switch_t = now
        return self._last_scene, float(min(1.0, abs(self._ema_score)))
