"""Projected 2D arm-to-torso angle with visibility gating. Not a clinical joint angle."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURE_VERSION = "arm_torso_2d_v1"
SIDES = {"left": {"shoulder": 11, "elbow": 13, "hip": 23}, "right": {"shoulder": 12, "elbow": 14, "hip": 24}}
MIN_VISIBILITY = 0.5
MARGIN = 0.02


@dataclass
class Observation:
    valid: bool
    angle: float | None
    reason: str


def angle_between(a, b) -> float | None:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if not (np.isfinite(na) and np.isfinite(nb)) or na < 1e-6 or nb < 1e-6:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))


def observe(landmarks, side: str, width: int, height: int) -> Observation:
    if side not in SIDES:
        raise ValueError("side must be left or right")
    if not landmarks:
        return Observation(False, None, "NO_PERSON")
    pts = {}
    for name, idx in SIDES[side].items():
        if idx >= len(landmarks):
            return Observation(False, None, "MISSING_JOINT")
        x, y, vis = landmarks[idx][:3]
        if not all(np.isfinite((x, y, vis))):
            return Observation(False, None, "NONFINITE")
        if not (-MARGIN <= x <= 1 + MARGIN and -MARGIN <= y <= 1 + MARGIN):
            return Observation(False, None, "OUT_OF_FRAME")
        if vis < MIN_VISIBILITY:
            return Observation(False, None, "LOW_VISIBILITY")
        pts[name] = np.array([x * width, y * height])
    angle = angle_between(pts["hip"] - pts["shoulder"], pts["elbow"] - pts["shoulder"])
    if angle is None:
        return Observation(False, None, "DEGENERATE")
    return Observation(True, angle, "OK")
