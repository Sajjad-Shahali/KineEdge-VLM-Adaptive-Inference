"""Whole-repetition analysis: judge the path every joint takes during one repetition, not two end poses.

A reference video gives the repetitions of a correct movement. Their joint-angle paths (smoothed with a One Euro
filter, cut into repetitions with the same state machine as the single-arm prototype, resampled and combined by
the median) form a template. Each new repetition, live or from an uploaded video, is aligned to the template with
multi-joint dynamic time warping. The score, the joints and the phase that differ, and the tempo are plain
measurements. The local vision-language model only words them.
"""
from __future__ import annotations

import base64
import json
import math
import re
import threading
import time

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from . import coach, vlm
from .movement import RepDetector, resample

router = APIRouter(prefix="/api/rep")
STORE = coach.ROOT / "local_data" / "rep_reference.json"
N = 64                 # points per resampled repetition
CUE_FRACTION = 0.5      # a joint is named when it is off by half its tolerance on average in a phase
WORST = 3             # joints that decide each point's cost
BAND = 12              # Sakoe-Chiba band half-width (points)
MIN_RANGE = 20.0       # degrees the main joint must travel for a movement to count
MIN_VALID = 0.6        # a joint must be measurable in this share of reference frames
SCALE = 1.2            # score = 100 * exp(-mean deviation / SCALE): an engineering mapping, not calibrated
TEMPO_SLOW, TEMPO_FAST = 1.35, 0.7
MAX_SECONDS = 60
THUMB_H = 224


class OneEuro:
    """Casiez, Roussel, Vogel (CHI 2012): low-pass filter whose cut-off rises with speed, so slow jitter is
    removed while fast intended movement is not delayed."""

    def __init__(self, mincutoff: float = 1.5, beta: float = 0.02, dcutoff: float = 1.0):
        self.mincutoff, self.beta, self.dcutoff = mincutoff, beta, dcutoff
        self.t = self.x = self.dx = None

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff) / dt)

    def __call__(self, t_ms: float, x: float) -> float:
        if self.t is None or t_ms - self.t > 1500:  # first value, or tracking was lost for a while
            self.t, self.x, self.dx = t_ms, x, 0.0
            return x
        dt = max(1e-3, (t_ms - self.t) / 1000.0)
        dx = (x - self.x) / dt
        self.dx += self._alpha(dt, self.dcutoff) * (dx - self.dx)
        self.x += self._alpha(dt, self.mincutoff + self.beta * abs(self.dx)) * (x - self.x)
        self.t = t_ms
        return self.x


class Smoother:
    def __init__(self):
        self.f: dict[str, OneEuro] = {}

    def __call__(self, t_ms: int, angles: dict) -> dict:
        return {k: self.f.setdefault(k, OneEuro())(t_ms, v) for k, v in angles.items() if k != "lean"}


def to_matrix(rows, joints):
    """rows: [(t_ms, {joint: angle})] -> (times, matrix len(rows) x len(joints)); gaps are interpolated."""
    t = np.array([r[0] for r in rows], float)
    m = np.full((len(rows), len(joints)), np.nan)
    for i, (_, a) in enumerate(rows):
        for j, k in enumerate(joints):
            if k in a:
                m[i, j] = a[k]
    for j in range(len(joints)):
        ok = ~np.isnan(m[:, j])
        if ok.any():
            m[:, j] = np.interp(t, t[ok], m[ok, j])
    return t, m


def usable_joints(rows) -> list[str]:
    count = {}
    for _, a in rows:
        for k in a:
            count[k] = count.get(k, 0) + 1
    return [k for k in coach.JOINTS if count.get(k, 0) >= MIN_VALID * max(1, len(rows))]


def main_joint(m) -> int:
    """The joint that travels furthest: its angle defines where a repetition starts and ends."""
    return int(np.argmax(np.percentile(m, 95, axis=0) - np.percentile(m, 5, axis=0)))


def orientation(sig) -> int:
    """+1 if the movement rests at its low end, -1 if it rests at its high end (the end it spends most time near)."""
    lo, hi = np.percentile(sig, 5), np.percentile(sig, 95)
    return -1 if abs(np.median(sig) - hi) < abs(np.median(sig) - lo) else 1


def segment(times, sig, sign: int | None = None):
    """Cut a signal into repetitions with the rest-raise-return state machine. Returns [(start_ms, end_ms)]."""
    sign = orientation(sig) if sign is None else sign
    s = sign * np.asarray(sig, float)
    lo, hi = float(np.percentile(s, 5)), float(np.percentile(s, 95))
    if hi - lo < MIN_RANGE:
        return []
    det, reps = RepDetector(lo, hi), []
    for t, a in zip(times, s):
        ev = det.update(int(t), float(a))
        if ev and ev["type"] == "rep":
            reps.append((ev["start_ms"], ev["end_ms"]))
    return reps


def slice_rows(rows, start, end):
    return [r for r in rows if start <= r[0] <= end]


def build_reference(rows, thumbs=None):
    joints = usable_joints(rows)
    if len(joints) < 2 or len(rows) < 10:
        raise ValueError("I could not see enough of the body in this video.")
    times, m = to_matrix(rows, joints)
    p = main_joint(m)
    sign = orientation(m[:, p])
    cuts = segment(times, m[:, p], sign)
    if not cuts:
        raise ValueError("I found no repetition. Use a video that shows the movement at least once, front or side on.")
    stack, durations = [], []
    for a, b in cuts:
        t, mm = to_matrix(slice_rows(rows, a, b), joints)
        stack.append(np.column_stack([resample(t, mm[:, j]) for j in range(len(joints))]))
        durations.append(b - a)
    template = np.median(np.stack(stack), axis=0)
    prim = sign * template[:, p]
    image = None
    if thumbs:  # the picture nearest the extreme point of the first repetition
        a, b = cuts[0]
        t, mm = to_matrix(slice_rows(rows, a, b), joints)
        peak_t = t[int(np.argmax(sign * mm[:, p]))]
        image = min(thumbs, key=lambda x: abs(x[0] - peak_t))[1]
    return {"joints": joints, "main": p, "sign": sign, "template": template.round(2).tolist(),
            "duration_ms": int(np.median(durations)), "rep_count": len(cuts), "lo": float(prim.min()),
            "hi": float(prim.max()), "tol": [coach.JOINTS[k][3] for k in joints], "image": image}


def dtw(a, b, tol, band: int = BAND):
    """Multi-joint DTW. Cost is the RMS of the worst joints' differences in tolerance units, so joints that stay
    still cannot hide the ones that are wrong. Returns (mean cost, path)."""
    n = len(a)
    err = np.sort(((a[:, None, :] - b[None, :, :]) / tol) ** 2, axis=2)[:, :, ::-1]
    cost = np.sqrt(err[:, :, :min(WORST, a.shape[1])].mean(axis=2))
    D = np.full((n + 1, n + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(n, i + band) + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i = j = n
    path = [(i - 1, j - 1)]
    while (i, j) != (1, 1):
        step = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
        i, j = (i - 1, j - 1) if step == 0 else (i - 1, j) if step == 1 else (i, j - 1)
        path.append((i - 1, j - 1))
    path.reverse()
    return float(D[n, n] / len(path)), path


KEYS = ("arm", "elbow", "hip", "knee", "speed", "slow")


def agrees(text: str, cues: list[str]) -> bool:
    """The spoken sentence must be about the largest measured problem, not something the model made up."""
    if not cues:
        return True
    key = next((k for k in KEYS if k in cues[0].lower()), None)
    return key is None or key in text.lower()


PHASES = ("in the first half", "at the turning point", "in the second half")


def phase_of(i: int, peak: int) -> int:
    return 0 if i < peak - N // 8 else 2 if i > peak + N // 8 else 1


def score_rep(rows, ref, start, end):
    joints, tol = ref["joints"], np.array(ref["tol"], float)
    template = np.array(ref["template"], float)
    t, m = to_matrix(slice_rows(rows, start, end), joints)
    rep = np.column_stack([resample(t, m[:, j]) for j in range(len(joints))])
    d, path = dtw(template, rep, tol)
    peak = int(np.argmax(ref["sign"] * template[:, ref["main"]]))
    ti, rj = np.array(path).T
    dev = template[ti] - rep[rj]                       # positive: the reference goes further
    phase = np.array([phase_of(i, peak) for i in ti])
    cues = []
    for j, k in enumerate(joints):
        for ph in range(3):
            sel = phase == ph
            if sel.sum() < 3:
                continue
            mean = float(dev[sel, j].mean())
            if abs(mean) > CUE_FRACTION * tol[j]:
                text = coach.JOINTS[k][4] if mean > 0 else coach.JOINTS[k][5]
                size = "a little" if abs(mean) < tol[j] else "much"
                cues.append((abs(mean) / tol[j], f"{text} {PHASES[ph]} ({size}, {abs(mean):.0f} degrees)"))
    cues = [c for _, c in sorted(cues, reverse=True)][:3]
    seconds, ref_seconds = (end - start) / 1000, ref["duration_ms"] / 1000
    ratio = seconds / ref_seconds
    tempo = ("slow down a little" if ratio < TEMPO_FAST else "speed up a little" if ratio > TEMPO_SLOW else "")
    if tempo:
        cues.append(f"{tempo} (this rep took {seconds:.1f} s, the reference {ref_seconds:.1f} s)")
    per_frame = np.sqrt((((dev) / tol) ** 2).mean(axis=1))
    worst = int(rj[int(np.argmax(per_frame))])
    return {"score": int(round(100 * math.exp(-d / SCALE))), "distance": round(d, 2), "cues": cues,
            "duration_ms": int(end - start), "tempo_ratio": round(ratio, 2),
            "worst_ms": int(start + worst / (N - 1) * (end - start))}


def detector(ref) -> RepDetector:
    """Start a repetition at the reference's resting level; a shallower repetition than the reference still counts."""
    return RepDetector(ref["lo"], ref["lo"] + 0.6 * (ref["hi"] - ref["lo"]))


def analyse(rows, ref):
    """Every repetition found in an attempt, scored against the reference."""
    times, m = to_matrix(rows, ref["joints"])
    if not len(times):
        return []
    s = ref["sign"] * m[:, ref["main"]]
    lo, hi = float(np.percentile(s, 5)), float(np.percentile(s, 95))
    if hi - lo < max(MIN_RANGE, 0.3 * (ref["hi"] - ref["lo"])):  # not enough movement to call it a repetition
        return []
    det, found = RepDetector(lo, hi), []  # an uploaded video is segmented against its own range, like the reference
    for t, a in zip(times, s):
        ev = det.update(int(t), float(a))
        if ev and ev["type"] == "rep":
            found.append((ev["start_ms"], ev["end_ms"]))
    return [{"index": i + 1, "start_ms": a, "end_ms": b, **score_rep(rows, ref, a, b)} for i, (a, b) in enumerate(found)]


class Live:
    """One live session: smooth angles, follow the repetition state machine, score each finished repetition."""

    def __init__(self, ref):
        self.ref, self.det, self.smooth = ref, detector(ref), Smoother()
        self.rows, self.thumbs, self.reps, self.interrupted = [], [], [], 0

    def add(self, t_ms: int, angles: dict, thumb: bytes | None):
        row = self.smooth(t_ms, angles)
        self.rows = [r for r in self.rows if r[0] > t_ms - 20000] + [(t_ms, row)]
        if thumb is not None:
            self.thumbs = [x for x in self.thumbs if x[0] > t_ms - 20000] + [(t_ms, thumb)]
        k = self.ref["joints"][self.ref["main"]]
        ev = self.det.update(t_ms, self.ref["sign"] * row[k]) if k in row else self.det.check_gap(t_ms)
        if not ev:
            return None
        if ev["type"] == "interrupted":
            self.interrupted += 1
            return None
        rep = {"index": len(self.reps) + 1, "start_ms": ev["start_ms"], "end_ms": ev["end_ms"],
               **score_rep(self.rows, self.ref, ev["start_ms"], ev["end_ms"])}
        near = min(self.thumbs, key=lambda x: abs(x[0] - rep["worst_ms"]), default=None)
        rep["thumb"] = near[1] if near else None
        self.reps.append(rep)
        return rep


def _save(ref):
    STORE.parent.mkdir(exist_ok=True)
    STORE.write_text(json.dumps({**ref, "image": base64.b64encode(ref["image"]).decode() if ref.get("image") else None}))


def _load():
    try:
        ref = json.loads(STORE.read_text())
        ref["image"] = base64.b64decode(ref["image"]) if ref.get("image") else None
        return ref
    except (OSError, ValueError, KeyError):
        return None


class State:
    def __init__(self):
        self.ref = _load()
        self.scan = {"reference": [], "attempt": []}
        self.thumbs: list[tuple[int, bytes]] = []
        self.live: Live | None = None
        self.last_rep: dict | None = None
        self.lock = threading.Lock()


R = State()


def _thumb(img) -> bytes:
    k = THUMB_H / img.shape[0]
    small = cv2.resize(img, (int(img.shape[1] * k), THUMB_H), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def _data_url(b: bytes | None):
    return None if b is None else "data:image/jpeg;base64," + base64.b64encode(b).decode()


def _public_ref():
    r = R.ref
    if not r:
        return {"exists": False}
    return {"exists": True, "rep_count": r["rep_count"], "joints": r["joints"], "main": r["joints"][r["main"]],
            "duration_ms": r["duration_ms"], "image": _data_url(r.get("image"))}


def _public_rep(rep):
    return {k: v for k, v in rep.items() if k != "thumb"}


@router.get("/reference")
def reference():
    return _public_ref()


@router.delete("/reference")
def clear_reference():
    with R.lock:
        R.ref, R.live, R.last_rep = None, None, None
        STORE.unlink(missing_ok=True)
    return _public_ref()


@router.post("/scan")
async def scan(t: int, kind: str, request: Request):
    data = await request.body()
    if kind not in R.scan:
        raise HTTPException(400, "kind must be reference or attempt")
    if len(data) > 1_000_000:
        raise HTTPException(413, "frame too large")
    return await run_in_threadpool(_scan, t, kind, data)


def _scan(t: int, kind: str, data: bytes):
    coach._frame(data, force=True, rep={"watch": None})  # reading a video: every sampled frame matters
    with coach.S.lock, R.lock:
        if t == 0:
            R.scan[kind] = []
            if kind == "reference":
                R.thumbs = []
        rows = R.scan[kind]
        if coach.S.angles and len(rows) < MAX_SECONDS * 15 and (not rows or t > rows[-1][0]):
            rows.append((t, {k: v for k, v in coach.S.angles.items() if k != "lean"}))
            if kind == "reference" and len(rows) % 3 == 0:
                R.thumbs.append((t, _thumb(coach.S.frame)))
    return {"samples": len(R.scan[kind])}


def _smooth_rows(rows):
    sm = Smoother()
    return [(t, sm(t, a)) for t, a in rows]


@router.post("/scan/finish")
def scan_finish(kind: str):
    if kind not in R.scan:
        raise HTTPException(400, "kind must be reference or attempt")
    with R.lock:
        rows, R.scan[kind] = _smooth_rows(R.scan[kind]), []
        if kind == "reference":
            try:
                R.ref = build_reference(rows, R.thumbs)
            except ValueError as exc:
                raise HTTPException(409, str(exc))
            R.thumbs, R.live = [], None
            _save(R.ref)
            return _public_ref()
        if not R.ref:
            raise HTTPException(409, "load a reference video first")
        reps = analyse(rows, R.ref)
    if not reps:
        raise HTTPException(409, "I found no repetition in this video. Show the whole movement, from the same side as the reference.")
    return {"reps": reps, "best": max(r["score"] for r in reps), "average": round(sum(r["score"] for r in reps) / len(reps))}


@router.post("/start")
def start():
    if not R.ref:
        raise HTTPException(409, "load a reference video first")
    with R.lock:
        R.live, R.last_rep = Live(R.ref), None
    with coach.S.lock:
        coach.S.reset()
    return {"ok": True}


@router.post("/frame")
async def frame(request: Request):
    data = await request.body()
    if len(data) > 1_000_000:
        raise HTTPException(413, "frame too large")
    return await run_in_threadpool(_frame, data)


def _frame(data: bytes):
    if not R.live:
        raise HTTPException(409, "press Start first")
    watch = dict(zip(R.ref["joints"], np.mean(R.ref["template"], axis=0)))
    out = coach._frame(data, rep={"watch": watch, "active": R.live.det.active})  # mid-repetition: keep full rate
    rep, fresh = None, None
    if out["pose_ran"] and out["joints"]:
        with coach.S.lock:  # always take the coach lock before the rep lock, never the other way round
            fresh = (coach.S.t, dict(coach.S.angles), _thumb(coach.S.frame))
    with R.lock:
        if fresh:
            rep = R.live.add(*fresh)
        if rep:
            R.last_rep = rep
        out.update(rep_count=len(R.live.reps), new_rep=_public_rep(rep) if rep else None,
                   scores=[r["score"] for r in R.live.reps], phase=R.live.det.phase)
    return {k: out[k] for k in ("landmarks", "joints", "tracking", "context", "scheduler", "frames", "pose_calls",
                                "pose_ran", "rep_count", "new_rep", "scores", "phase")}


PROMPT = (
    "You are a friendly exercise coach speaking aloud. The LEFT picture is the reference movement at its turning point. "
    "The RIGHT picture is the person at the moment their repetition differed most from it.\n"
    "Measured result for the repetition just finished (trust this over your own guess): {sensor}\n"
    "{history}"
    "Reply with ONE short spoken sentence, at most 20 words, about how to make the next repetition match the reference. "
    "Say 'your left' or 'your right' exactly as the measurement does. Do not say numbers. Mention only what the measurement says. No medical advice. "
    "If the measurement says the repetition matches well, praise briefly."
)


@router.post("/advice")
def advice():
    rep = R.last_rep
    if not rep:
        raise HTTPException(409, "finish one repetition first")
    started = time.perf_counter()
    good = rep["score"] >= 85 and not rep["cues"]
    sensor = f"closeness to the reference {rep['score']} out of 100; " + ("; ".join(rep["cues"]) or "nothing to change")
    fallback = ("Good repetition. Keep that form." if good else
                rep["cues"][0].split(" (")[0].capitalize() + "." if rep["cues"] else "Close. Try again.")
    say, source = fallback, "rules"
    if coach.S.ok and coach.S.advice_lock.acquire(blocking=False):
        try:
            model = vlm.find_model()
            blank = np.zeros((THUMB_H, 8, 3), np.uint8)
            left = cv2.imdecode(np.frombuffer(R.ref["image"], np.uint8), 1) if R.ref.get("image") else blank
            right = cv2.imdecode(np.frombuffer(rep["thumb"], np.uint8), 1) if rep.get("thumb") else blank
            pair = np.hstack([left, np.zeros((THUMB_H, 12, 3), np.uint8), right]) if left.shape[0] == right.shape[0] else left
            history = f"You just said: \"{coach.S.said[-1]}\". Use different words.\n" if coach.S.said else ""
            body = vlm._http(vlm.check_loopback(vlm.BASE_URL) + "/chat/completions", {
                "model": model, "temperature": 0.4, "max_tokens": 60, "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": PROMPT.format(sensor=sensor, history=history)},
                    {"type": "image_url", "image_url": {"url": coach._url(pair)}}]}]}, 20.0)
            text = (body["choices"][0]["message"].get("content") or "").strip().strip('"').split("\n")[0][:200]
            if text and not vlm.BANNED.search(text) and not (rep["cues"] and coach.PRAISE.search(text)) and agrees(text, rep["cues"]):
                say, source = text, model
        except Exception as exc:
            source = f"rules (VLM unavailable: {type(exc).__name__})"
        finally:
            coach.S.advice_lock.release()
    coach.S.said = (coach.S.said + [say])[-5:]
    return {"say": say, "source": source, "sensor": sensor, "latency_ms": round((time.perf_counter() - started) * 1000)}
