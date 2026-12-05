import json
import math

import numpy as np
import pytest

from kineedge import reference as refs
from kineedge.features import angle_between, observe
from kineedge.framing import rule_baseline
from kineedge.movement import RepDetector, compare
from kineedge.pipeline import Pipeline
from kineedge.scheduler import Scheduler
from kineedge.vlm import VLMWorker, check_loopback, parse_output

# Synthetic fixtures below test logic only; they are not evidence of model quality.


def landmarks(angle_deg, w=200, h=100, vis=0.9, side=(11, 13, 23)):
    pts = [(0.5, 0.5, vis)] * 33
    s, e, hp = side
    sx, sy, r = w / 2, h * 0.3, h * 0.3
    pts[s] = (sx / w, sy / h, vis)
    pts[hp] = (sx / w, (sy + r) / h, vis)
    a = math.radians(angle_deg)
    pts[e] = ((sx + r * math.sin(a)) / w, (sy + r * math.cos(a)) / h, vis)
    return pts


def trace(reps=1, peak=120, rest=15, step=66, rep_ms=1600, lead=800):
    t, out = 0, []
    for _ in range(lead // step):
        out.append((t, rest)); t += step
    for _ in range(reps):
        n = rep_ms // step
        for i in range(n):
            out.append((t, rest + (peak - rest) * math.sin(math.pi * i / (n - 1)))); t += step
        for _ in range(lead // step):
            out.append((t, rest)); t += step
    return out


@pytest.mark.parametrize("angle", [0, 30, 90, 150])
def test_angle_on_non_square_frame(angle):
    obs = observe(landmarks(angle), "left", 200, 100)
    assert obs.valid and obs.angle == pytest.approx(angle, abs=0.01)


def test_invalid_observations():
    assert observe(None, "left", 10, 10).reason == "NO_PERSON"
    assert observe(landmarks(90, vis=0.1), "left", 200, 100).reason == "LOW_VISIBILITY"
    bad = landmarks(90); bad[13] = (1.5, 0.5, 0.9)
    assert observe(bad, "left", 200, 100).reason == "OUT_OF_FRAME"
    assert angle_between(np.zeros(2), np.ones(2)) is None


def run(detector, samples):
    return [e for t, a in samples if (e := detector.update(t, a))]


def test_counts_repeated_and_rejects_partial_and_jitter():
    assert [e["type"] for e in run(RepDetector(15, 120), trace(reps=3))] == ["rep"] * 3
    assert run(RepDetector(15, 120), trace(reps=2, peak=50)) == []
    assert run(RepDetector(15, 120), [(i * 66, 15 + (i % 3)) for i in range(100)]) == []


def test_gap_interrupts_and_needs_rest():
    s = trace(reps=1)
    cut = [x for x in s if not 1200 <= x[0] <= 2100]
    assert [e["type"] for e in run(RepDetector(15, 120), cut)] == ["interrupted"]


def make_ref(side="left"):
    return refs.build_reference(trace(), side)


def test_reference_roundtrip_and_delete(tmp_path):
    ref = make_ref()
    refs.save(ref, tmp_path)
    assert refs.load(ref["reference_id"], tmp_path)["peak_deg"] == ref["peak_deg"]
    refs.delete(ref["reference_id"], tmp_path)
    assert refs.list_refs(tmp_path) == []
    with pytest.raises(ValueError):
        refs.load("../../etc/passwd", tmp_path)


@pytest.mark.parametrize("samples", [
    trace()[:5], [(i * 66, 15) for i in range(60)], [(t, None) for t, _ in trace()],
    [x for x in trace() if x[0] < 1500],
])
def test_reference_rejects_bad_demonstrations(samples):
    with pytest.raises(ValueError):
        refs.build_reference(samples, "left")


def test_compare_keeps_duration_separate():
    ref = make_ref()
    slow = run(RepDetector(ref["rest_deg"], ref["peak_deg"]), trace(rep_ms=3200))[0]
    out = compare(slow["samples"], ref)
    assert out["shape_error_deg"] < 10 and out["duration_ms"] > 1.5 * out["reference_duration_ms"]


class Backend:
    def __init__(self, fn):
        self.fn = fn

    def infer(self, frame, t):
        return self.fn(t)

    def close(self):
        pass


def frames(n, step=66):
    img = np.full((100, 200, 3), 120, np.uint8)
    for i in range(n):
        yield i * step, img


def test_adaptive_skips_static_scene_without_fabricating():
    p = Pipeline(Backend(lambda t: landmarks(15)), "teach", "left", "adaptive")
    out = [p.process(f, t) for t, f in frames(150)]
    assert p.counts["pose_calls"] < 60
    assert any(not r["pose_ran"] and not r["fresh"] for r in out)
    assert len(p.samples) == p.counts["pose_calls"]
    fixed = Pipeline(Backend(lambda t: landmarks(15)), "teach", "left", "fixed")
    for t, f in frames(150):
        fixed.process(f, t)
    assert fixed.counts["pose_calls"] == 150


def test_motion_wakes_scheduler():
    s = Scheduler("adaptive")
    for i in range(40):
        s.decide(i * 66, 0.0, True, False)
    assert s.state == "rest"
    assert s.decide(40 * 66, 0.5, True, False) or s.state == "active"
    assert s.state == "active"


def test_no_person_is_unassessable_and_stale_time_rejected():
    p = Pipeline(Backend(lambda t: None), "practice", "left", "fixed", make_ref())
    img = np.zeros((100, 200, 3), np.uint8)
    r = p.process(img, 100)
    assert r["tracking"] == "unassessable" and r["observed_angle_deg"] is None and r["rep_count"] == 0
    json.dumps(r, allow_nan=False)
    with pytest.raises(ValueError):
        p.process(img, 100)


def test_vlm_output_validation_and_loopback():
    assert parse_output('{"category":"limb_cropped","observation":"arm cut off"}')["category"] == "limb_cropped"
    for junk in ("", "hello", '{"category":"broken_arm"}', "{bad"):
        assert parse_output(junk)["category"] == "unclear"
    assert parse_output('{"category":"unclear","observation":"looks injured, pain"}')["observation"] == ""
    with pytest.raises(ValueError):
        check_loopback("https://api.example.com/v1")


def test_vlm_worker_bounded_and_failure_isolated():
    import time
    def boom(*a):
        time.sleep(0.1); raise OSError("down")
    w = VLMWorker(enabled=True, classify_fn=boom, find_fn=lambda b: "m", cooldown_s=5)
    img = np.zeros((10, 10, 3), np.uint8)
    assert w.request("a", img, "left", "x", 0)["status"] == "pending"
    assert w.request("a", img, "left", "x", 0)["status"] == "busy"
    time.sleep(0.4)
    assert w.get("a")["status"] == "error"
    assert w.request("a", img, "left", "x", 0)["status"] == "cooldown"


def test_rule_baseline():
    bright = np.full((100, 200, 3), 120, np.uint8)
    assert rule_baseline(bright * 0, None, "left") == "insufficient_lighting"
    assert rule_baseline(bright, None, "left") == "person_outside_frame"
    assert rule_baseline(bright, landmarks(40), "left") == "no_obvious_issue"
    assert rule_baseline(bright, landmarks(40, vis=0.2), "left") == "possible_obstruction"


def test_preview_reports_body_and_never_records():
    p = Pipeline(Backend(lambda t: landmarks(15)), "preview", "left", "fixed")
    for t, f in frames(10):
        r = p.process(f, t)
    assert r["required"] == {"shoulder": True, "elbow": True, "hip": True}
    assert p.samples == [] and r["rep_count"] == 0 and r["thresholds"] is None


def test_teach_auto_captures_only_after_return():
    angles = dict(trace())
    p = Pipeline(Backend(lambda t: landmarks(angles[t])), "teach", "left", "fixed")
    img = np.full((100, 200, 3), 120, np.uint8)
    flags = [(t, p.process(img, t)["captured"]) for t in sorted(angles)]
    first = next(t for t, c in flags if c)
    assert first > max(angles, key=angles.get)
    refs.build_reference(p.samples, "left")
