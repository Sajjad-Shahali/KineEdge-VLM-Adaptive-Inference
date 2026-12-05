"""Fixed-rate and motion-adaptive pose scheduling over an identical candidate stream."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SchedulerConfig:
    candidate_hz: float = 15.0
    active_hz: float = 15.0
    rest_hz: float = 4.0
    fixed_hz: float = 15.0
    pixel_delta: int = 12
    motion_fraction: float = 0.004
    hold_ms: int = 800
    reacquire_ms: int = 2000
    tolerance_ms: int = 9

    def as_dict(self):
        return asdict(self)


class MotionMeter:
    """Fraction of pixels changed between consecutive candidate frames (96x72 grey)."""

    def __init__(self, pixel_delta: int):
        self.pixel_delta, self.prev = pixel_delta, None

    def update(self, frame_bgr) -> float:
        small = cv2.cvtColor(cv2.resize(frame_bgr, (96, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        small = cv2.GaussianBlur(small, (3, 3), 0)
        score = 1.0 if self.prev is None else float(np.mean(cv2.absdiff(small, self.prev) > self.pixel_delta))
        self.prev = small
        return score


class Scheduler:
    def __init__(self, mode: str, cfg: SchedulerConfig = SchedulerConfig()):
        if mode not in ("fixed", "adaptive"):
            raise ValueError("scheduler must be fixed or adaptive")
        self.mode, self.cfg = mode, cfg
        self.last_pose_t = None
        self.motion_until = -1
        self.unreliable_since = None
        self.state = "active"
        self.transitions = 0

    def target_hz(self) -> float:
        if self.mode == "fixed":
            return self.cfg.fixed_hz
        return self.cfg.active_hz if self.state == "active" else self.cfg.rest_hz

    def decide(self, t: int, motion: float, tracking_ok: bool, rep_active: bool) -> bool:
        if self.mode == "adaptive":
            if motion >= self.cfg.motion_fraction:
                self.motion_until = t + self.cfg.hold_ms
            if tracking_ok:
                self.unreliable_since = None
            elif self.unreliable_since is None:
                self.unreliable_since = t
            reacquire = self.unreliable_since is not None and t - self.unreliable_since < self.cfg.reacquire_ms
            state = "active" if (t <= self.motion_until or rep_active or reacquire) else "rest"
            self.transitions += state != self.state
            self.state = state
        period = 1000.0 / self.target_hz()
        due = self.last_pose_t is None or t - self.last_pose_t >= period - self.cfg.tolerance_ms
        if due:
            self.last_pose_t = t  # at most one call per due period; missed periods are not replayed
        return due
