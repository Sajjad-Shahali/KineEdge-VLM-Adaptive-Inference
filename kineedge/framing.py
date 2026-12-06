"""Deterministic framing baseline: rules over pose output and image luminance."""
from __future__ import annotations

import cv2
import numpy as np

from .features import MARGIN, MIN_VISIBILITY, SIDES

CATEGORIES = ("person_outside_frame", "limb_cropped", "possible_obstruction",
              "insufficient_lighting", "no_obvious_issue", "unclear")
DARK_LUMA = 45
BODY = (11, 12, 23, 24, 25, 26, 27, 28)  # shoulders, hips, knees, ankles


def rule_baseline(frame_bgr, landmarks, side: str) -> str:
    if float(np.mean(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))) < DARK_LUMA:
        return "insufficient_lighting"
    if not landmarks:
        return "person_outside_frame"
    pts = [landmarks[i] for i in SIDES[side].values()]
    if any(not (-MARGIN <= p[0] <= 1 + MARGIN and -MARGIN <= p[1] <= 1 + MARGIN) for p in pts):
        return "limb_cropped"
    if any(p[2] < MIN_VISIBILITY for p in pts):
        return "possible_obstruction"
    return "no_obvious_issue"


def body_baseline(frame_bgr, landmarks) -> str:
    """Same rules for the full-body coach."""
    if float(np.mean(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))) < DARK_LUMA:
        return "insufficient_lighting"
    if not landmarks:
        return "person_outside_frame"
    pts = [landmarks[i] for i in BODY]
    if any(not (-MARGIN <= p[0] <= 1 + MARGIN and -MARGIN <= p[1] <= 1 + MARGIN) for p in pts):
        return "limb_cropped"
    if any(p[2] < MIN_VISIBILITY for p in pts):
        return "possible_obstruction"
    return "no_obvious_issue"
