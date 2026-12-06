import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from kineedge import app as appmod
from kineedge import coach
from kineedge.framing import body_baseline
from kineedge.vlm import VLMWorker

# Synthetic fixtures below test logic only; they are not evidence of model quality.

TARGET = {"left arm": 150.0, "right arm": 150.0, "left elbow": 175.0, "right elbow": 175.0}


class NoPerson:
    calls = 0

    def infer(self, frame, t):
        NoPerson.calls += 1
        return None

    def close(self):
        pass


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(coach.time, "monotonic", lambda: now[0])
    return now


@pytest.fixture
def client(monkeypatch, tmp_path, clock):
    monkeypatch.setattr(coach, "STORE", tmp_path / "poses.json")  # never touch the user's saved poses
    monkeypatch.setattr(coach, "framing", VLMWorker(enabled=False))
    monkeypatch.setattr(coach, "S", coach.State())
    monkeypatch.setattr(coach, "PoseBackend", NoPerson)
    coach.S.poses = []
    NoPerson.calls = 0
    return TestClient(appmod.app)


JPG = cv2.imencode(".jpg", np.full((64, 64, 3), 100, np.uint8))[1].tobytes()


def send(client, clock, n, step=0.08):
    out = []
    for _ in range(n):
        clock[0] += step
        out.append(client.post("/api/coach/frame", content=JPG).json())
    return out


def test_still_scene_with_nothing_lost_rests(client, clock, monkeypatch):
    monkeypatch.setattr(coach, "visible", lambda target, now: True)
    last = send(client, clock, 40)[-1]
    assert last["scheduler"]["state"] == "rest" and last["pose_calls"] == NoPerson.calls < last["frames"]


def test_fixed_mode_runs_every_frame(client, clock):
    assert client.post("/api/coach/scheduler?mode=fixed").status_code == 200
    assert send(client, clock, 20)[-1]["pose_calls"] == 20
    assert client.post("/api/coach/scheduler?mode=nope").status_code == 400


def test_lost_tracking_explains_after_two_seconds(client, clock):
    coach.S.poses = [{"angles": TARGET, "image": np.zeros((384, 200, 3), np.uint8)}]
    replies = send(client, clock, 40)
    assert replies[0]["tracking"] == "lost" and replies[0]["context"] is None
    assert replies[-1]["context"]["source"] == "rules" and replies[-1]["reps"] == 0
    advice = client.post("/api/coach/advice").json()
    assert advice["source"] == "framing check" and "Step back" in advice["say"]


def test_body_rules():
    bright = np.full((40, 40, 3), 200, np.uint8)
    full = [(0.5, 0.5, 1.0)] * 33
    assert body_baseline(bright, full) == "no_obvious_issue"
    assert body_baseline(bright, None) == "person_outside_frame"
    assert body_baseline(bright, full[:27] + [(0.5, 1.4, 1.0)] * 6) == "limb_cropped"
    assert body_baseline(np.zeros((40, 40, 3), np.uint8), full) == "insufficient_lighting"
