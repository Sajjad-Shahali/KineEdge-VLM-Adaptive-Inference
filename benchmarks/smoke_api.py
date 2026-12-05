"""End-to-end check of the running server with real clip frames: teach, practice, no-person -> automatic VLM context."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2, httpx
from run import frames

B = "http://127.0.0.1:8000"
c = httpx.Client(base_url=B, timeout=30)
print("health", c.get("/api/health").json())


def session(**kw):
    return c.post("/api/session", json={"consent": True, "side": "left", **kw}).json()["session_id"]


def feed(sid, clip, start, end, every_ms=0):
    last = None
    for t, f in frames(clip, start, end):
        ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])
        r = c.post(f"/api/session/{sid}/frame", params={"t_ms": t}, content=jpg.tobytes())
        r.raise_for_status(); last = r.json()
    return last


sid = session(mode="teach", scheduler="fixed", label="smoke reference")
feed(sid, "local_data/clips/jj_long_ccby3.webm", 0, 2400)
done = c.post(f"/api/session/{sid}/finish").json()
print("teach saved:", done["saved"], done.get("reason"), done.get("reference", {}).get("reference_id"))
ref = done["reference"]["reference_id"]
sid = session(mode="practice", scheduler="adaptive", reference_id=ref)
t0 = time.time(); last = feed(sid, "local_data/clips/jj_sweat_ccby3.webm", 0, None)
print("practice reps", last["rep_count"], "last feedback:", last["feedback"]["text"], "pose calls", last["metrics"]["pose_calls"], f"{time.time()-t0:.1f}s")
ctx = c.post(f"/api/session/{sid}/context").json(); print("user-requested context ->", ctx["status"])
for _ in range(30):
    time.sleep(0.5); ctx = c.get(f"/api/session/{sid}/context").json()
    if ctx["status"] != "pending": break
print("context:", {k: ctx.get(k) for k in ("status", "category", "observation", "latency_ms", "trigger", "model", "error")})
print("summary reps:", c.post(f"/api/session/{sid}/finish").json()["summary"]["rep_count"])
time.sleep(10.5)  # cooldown for the automatic trigger
sid = session(mode="practice", scheduler="adaptive", reference_id=ref)
last = feed(sid, "local_data/clips/jj_slow_cc0.webm", 0, 6000)
print("no-person:", last["tracking"], last["feedback"]["text"], "angle", last["observed_angle_deg"], "reps", last["rep_count"])
for _ in range(30):
    if last["vlm"]["status"] not in ("pending",) : break
    time.sleep(0.5); last = c.get(f"/api/session/{sid}/context").json() and {"vlm": c.get(f"/api/session/{sid}/context").json()}
print("auto VLM:", {k: last["vlm"].get(k) for k in ("status", "category", "observation", "latency_ms", "trigger")})
c.post(f"/api/session/{sid}/stop")
print("delete reference:", c.delete(f"/api/references/{ref}").json())
