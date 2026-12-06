import numpy as np
import pytest

from kineedge import rep

# Synthetic trajectories test logic only; they are not evidence of accuracy on real footage.


def rows(reps=5, period=3.0, amp=60.0, hz=15, noise=0.0, knee=175.0, offset=0.0, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(int(reps * period * hz) + 1):
        t = i / hz
        elbow = 100 + amp * (0.5 - 0.5 * np.cos(2 * np.pi * t / period)) + offset
        out.append((int(t * 1000), {"left elbow": elbow + rng.normal(0, noise), "right elbow": elbow + rng.normal(0, noise),
                                    "left knee": knee, "right knee": knee}))
    return out


def test_one_euro_smooths_noise_and_follows_motion():
    rng = np.random.default_rng(0)
    f = rep.OneEuro()
    still = [f(i * 66, 100 + rng.normal(0, 2)) for i in range(150)]
    assert np.std(still[30:]) < 1.2
    g = rep.OneEuro()
    ramp = [g(i * 66, 50.0 + 100 * i * 0.066) for i in range(60)]  # 100 degrees per second
    assert abs(ramp[-1] - (50 + 100 * 59 * 0.066)) < 12


def test_segment_counts_repetitions_from_either_end():
    r = rows()
    t = [x[0] for x in r]
    sig = np.array([x[1]["left elbow"] for x in r])
    assert len(rep.segment(t, sig)) == 5
    assert len(rep.segment(t, 260 - sig)) == 5                    # movement that rests at its high end
    assert rep.segment(t, np.full(len(t), 120.0)) == []             # no movement, no repetition


def test_reference_template_and_identical_attempt_scores_high():
    ref = rep.build_reference(rows())
    assert ref["rep_count"] == 5 and ref["joints"][ref["main"]] in ("left elbow", "right elbow")
    got = rep.analyse(rows(reps=3), ref)
    assert len(got) == 3 and min(g["score"] for g in got) >= 90 and not got[0]["cues"]


def test_shallow_and_stiff_attempts_score_lower_and_name_the_joint():
    ref = rep.build_reference(rows())
    shallow = rep.analyse(rows(reps=3, amp=30), ref)
    assert shallow and shallow[0]["score"] < 80
    assert any("elbow" in c for c in shallow[0]["cues"])
    bent = rep.analyse(rows(reps=3, knee=140), ref)
    assert any("knee" in c for c in bent[0]["cues"])
    assert rep.analyse(rows(reps=3, offset=15), ref)                  # camera or body offsets still find the repetitions
    assert rep.analyse(rows(reps=3, amp=5), ref) == []               # almost no movement is not a repetition


def test_tempo_is_reported_separately_from_shape():
    ref = rep.build_reference(rows())
    slow = rep.analyse(rows(reps=2, period=5.0), ref)
    assert slow and slow[0]["tempo_ratio"] > 1.35 and any("speed up" in c for c in slow[0]["cues"])
    assert slow[0]["score"] >= 85                                   # same shape, only slower


def test_no_movement_in_reference_is_refused():
    with pytest.raises(ValueError):
        rep.build_reference(rows(amp=3.0))


def test_dtw_identical_is_zero_and_band_respected():
    a = np.column_stack([np.sin(np.linspace(0, 6, rep.N))] * 2) * 30
    d, path = rep.dtw(a, a, np.array([20.0, 20.0]))
    assert d == pytest.approx(0.0) and path[0] == (0, 0) and path[-1] == (rep.N - 1, rep.N - 1)
    assert all(abs(i - j) <= rep.BAND for i, j in path)


def test_live_session_scores_each_finished_repetition():
    ref = rep.build_reference(rows())
    live = rep.Live(ref)
    done = [live.add(t, a, b"x") for t, a in rows(reps=2)]
    scored = [d for d in done if d]
    assert len(scored) == 2 and scored[0]["score"] >= 85 and scored[0]["thumb"] == b"x"


# ---- HTTP flow with a scripted pose model ----
import cv2
from fastapi.testclient import TestClient

from kineedge import app as appmod
from kineedge import coach
from kineedge.vlm import VLMWorker

JPG = cv2.imencode(".jpg", np.full((64, 64, 3), 100, np.uint8))[1].tobytes()


class Script:
    def __init__(self, data):
        self.data, self.i = data, -1

    def next(self):
        self.i += 1
        return dict(self.data[min(self.i, len(self.data) - 1)][1])


@pytest.fixture
def api(monkeypatch, tmp_path):
    now = [1000.0]
    monkeypatch.setattr(coach.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(coach, "STORE", tmp_path / "poses.json")
    monkeypatch.setattr(coach, "framing", VLMWorker(enabled=False))
    monkeypatch.setattr(coach, "S", coach.State())
    coach.S.poses = []
    monkeypatch.setattr(rep, "STORE", tmp_path / "rep.json")  # never touch the user's saved reference
    monkeypatch.setattr(rep, "R", rep.State())
    rep.R.ref = None

    def down(*a, **k):
        raise ConnectionError("model not used in tests")
    monkeypatch.setattr(vlm_mod(), "find_model", down)

    class Fake:
        def infer(self, frame, t):
            return []

    coach.S.backend = Fake()
    client = TestClient(appmod.app)
    client.post("/api/coach/scheduler?mode=fixed")  # identical test pictures show no motion

    def play(script, path, step=1 / 15):
        monkeypatch.setattr(coach, "measure", lambda lm, w, h: script.next())
        out = []
        for _ in range(len(script.data)):
            now[0] += step
            out.append(client.post(path.format(t=int((now[0] - 1000) * 1000)), content=JPG))
        return out
    return client, play


def vlm_mod():
    from kineedge import vlm
    return vlm


def test_reference_scan_then_attempt_video_through_http(api):
    client, play = api
    assert client.get("/api/rep/reference").json() == {"exists": False}
    assert client.post("/api/rep/start").status_code == 409
    assert client.post("/api/rep/scan/finish?kind=attempt").status_code == 409
    assert client.post("/api/rep/scan?kind=nope&t=0", content=JPG).status_code == 400
    assert play(Script(rows(reps=5.4)), "/api/rep/scan?kind=reference&t={t}")[-1].status_code == 200
    ref = client.post("/api/rep/scan/finish?kind=reference").json()
    assert ref["exists"] and ref["rep_count"] == 5 and rep.STORE.exists()
    play(Script(rows(reps=3.4, amp=40)), "/api/rep/scan?kind=attempt&t={t}")
    done = client.post("/api/rep/scan/finish?kind=attempt").json()
    assert len(done["reps"]) == 3 and done["average"] < 90 and done["reps"][0]["cues"]
    assert client.delete("/api/rep/reference").json() == {"exists": False} and not rep.STORE.exists()


def test_live_frames_count_and_score_repetitions(api):
    client, play = api
    play(Script(rows(reps=5.4)), "/api/rep/scan?kind=reference&t={t}")
    client.post("/api/rep/scan/finish?kind=reference")
    assert client.post("/api/rep/start").status_code == 200
    replies = [r.json() for r in play(Script(rows(reps=2.4)), "/api/rep/frame")]
    assert replies[-1]["rep_count"] == 2 and all(0 <= s <= 100 for s in replies[-1]["scores"])
    assert any(r["new_rep"] for r in replies) and "thumb" not in str(replies)
    advice = client.post("/api/rep/advice").json()
    assert advice["say"] and advice["source"].startswith("rules")


def test_spoken_sentence_must_match_the_measurement():
    cues = ["speed up a little (this rep took 1.2 s, the reference 0.8 s)", "straighten your left elbow in the second half (a little, 30 degrees)"]
    assert rep.agrees("Speed up a little.", cues) and not rep.agrees("Drive your right knee higher!", cues)
    assert rep.agrees("anything", [])
