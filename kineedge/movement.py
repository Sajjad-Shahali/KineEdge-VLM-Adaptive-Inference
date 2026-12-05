"""Repetition state machine and reference-relative trajectory comparison."""
from __future__ import annotations

import numpy as np

START_FRAC, HIGH_FRAC, FINISH_FRAC = 0.20, 0.50, 0.15
MAX_GAP_MS, MIN_REP_MS, MAX_REP_MS = 600, 300, 15000
N_RESAMPLE = 32


class RepDetector:
    def __init__(self, rest_deg: float, peak_deg: float):
        amp = peak_deg - rest_deg
        if amp <= 0:
            raise ValueError("peak must exceed rest")
        self.amp = amp
        self.start = rest_deg + START_FRAC * amp
        self.high = rest_deg + HIGH_FRAC * amp
        self.finish = rest_deg + FINISH_FRAC * amp
        self.reset()

    def reset(self):
        self.phase = "waiting"
        self.samples: list[tuple[int, float]] = []
        self.reached = False
        self.last_valid_t: int | None = None
        self._rest_sample = None

    @property
    def active(self) -> bool:
        return self.phase in ("raising", "returning")

    def _interrupt(self, t, reason):
        event = {"type": "interrupted", "start_ms": self.samples[0][0], "end_ms": t, "reason": reason}
        self.phase, self.samples, self.reached, self._rest_sample = "waiting", [], False, None
        return event

    def check_gap(self, t: int):
        if self.active and self.last_valid_t is not None and t - self.last_valid_t > MAX_GAP_MS:
            return self._interrupt(t, "TRACKING_GAP")
        if self.phase == "rest" and self.last_valid_t is not None and t - self.last_valid_t > MAX_GAP_MS:
            self.phase, self._rest_sample = "waiting", None
        return None

    def update(self, t: int, angle: float):
        """Feed one valid observation. Returns a 'rep' or 'interrupted' event, or None."""
        if self.last_valid_t is not None and t <= self.last_valid_t:
            return None
        gap = self.check_gap(t)
        self.last_valid_t = t
        if self.phase == "waiting":  # require rest before a new repetition
            if angle < self.start:
                self.phase, self._rest_sample = "rest", (t, angle)
            return gap
        if self.phase == "rest":
            if angle < self.start:
                self._rest_sample = (t, angle)
            else:
                self.samples = [self._rest_sample, (t, angle)]
                self.phase, self.reached = "raising", angle >= self.high
            return gap
        self.samples.append((t, angle))
        if angle >= self.high:
            self.reached = True
        peak = max(a for _, a in self.samples)
        self.phase = "returning" if self.reached and angle < peak - 0.1 * self.amp else "raising"
        duration = t - self.samples[0][0]
        if duration > MAX_REP_MS:
            return self._interrupt(t, "TOO_LONG")
        if angle <= self.finish:
            event = None
            if self.reached and duration >= MIN_REP_MS:
                event = {"type": "rep", "start_ms": self.samples[0][0], "end_ms": t, "samples": list(self.samples)}
            self.phase, self.samples, self.reached, self._rest_sample = "rest", [], False, (t, angle)
            return event
        return gap


def resample(times, angles, n: int = N_RESAMPLE) -> np.ndarray:
    t = np.asarray(times, float)
    return np.interp(np.linspace(t[0], t[-1], n), t, np.asarray(angles, float))


def compare(samples, reference: dict) -> dict:
    """Time-normalised mean absolute difference; peak, range and true duration reported separately."""
    times = [t for t, _ in samples]
    angles = [a for _, a in samples]
    if len(samples) < 5:
        return {"assessable": False, "reason": "TOO_FEW_SAMPLES", "method": "time_normalized_32pt_mae"}
    mine = resample(times, angles)
    ref = resample(reference["sample_times_ms"], reference["angle_deg"])
    peak = max(angles)
    return {
        "assessable": True, "reason": "OK", "method": "time_normalized_32pt_mae",
        "peak_deg": round(peak, 1),
        "peak_delta_deg": round(peak - reference["peak_deg"], 1),
        "range_delta_deg": round((peak - min(angles)) - (max(reference["angle_deg"]) - min(reference["angle_deg"])), 1),
        "shape_error_deg": round(float(np.mean(np.abs(mine - ref))), 1),
        "duration_ms": int(times[-1] - times[0]),
        "reference_duration_ms": int(reference["duration_ms"]),
        "samples": len(samples),
    }
