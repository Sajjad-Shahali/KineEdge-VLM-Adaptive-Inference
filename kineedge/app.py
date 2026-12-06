"""Loopback-only HTTP API and static pages."""
from __future__ import annotations

import json
import platform
import secrets
import threading
from collections import OrderedDict
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import coach, rep
from . import reference as refs
from .pipeline import Pipeline
from .pose import MODEL_NAME, ROOT, PoseBackend
from .vlm import VLMWorker

WEB = ROOT / "web"
RESULTS = ROOT / "benchmarks" / "results.json"
MAX_BODY = 1_000_000
MAX_SESSIONS = 4
AUTO_VLM_AFTER_MS = 2000
LOCAL = ("127.0.0.1", "localhost", "testserver")

app = FastAPI(title="KineEdge", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(LOCAL))
sessions: "OrderedDict[str, Session]" = OrderedDict()
vlm = VLMWorker()
backend_factory = PoseBackend
_pose_status: dict = {}


class Session:
    def __init__(self, pipeline: Pipeline, label: str, source_type: str, auto_context: bool):
        self.pipeline, self.label, self.source_type, self.auto_context = pipeline, label, source_type, auto_context
        self.lock = threading.Lock()
        self.keyframe = None
        self.auto_fired = False
        self.closed = False

    def close(self):
        with self.lock:
            self.closed, self.keyframe = True, None
            self.pipeline.backend.close()


def _drop(sid: str):
    s = sessions.pop(sid, None)
    if s:
        vlm.forget(sid)
        s.close()


def _get(sid: str) -> Session:
    s = sessions.get(sid)
    if not s:
        raise HTTPException(404, "unknown or finished session")
    return s


@app.middleware("http")
async def local_only(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD") and origin and urlparse(origin).hostname not in LOCAL:
        return JSONResponse({"detail": "cross-origin request refused"}, 403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
                                                   "style-src 'self' 'unsafe-inline'")
    return response


@app.get("/api/health")
def health():
    if not _pose_status.get("ready"):
        try:
            backend_factory().close()
            _pose_status.update(ready=True, error=None)
        except Exception as exc:
            _pose_status.update(ready=False, error=f"{type(exc).__name__}: {exc}"[:200])
    state = vlm.availability()
    return {"ok": True, "pose_ready": _pose_status["ready"], "pose_error": _pose_status.get("error"),
            "model": MODEL_NAME, "vlm_status": state["status"], "vlm_model": state["model"],
            "vlm_invocations": vlm.invocations,
            "device_summary": f"{platform.system()} {platform.release()} {platform.machine()}, pose on CPU"}


class SessionIn(BaseModel):
    mode: str
    side: str
    scheduler: str = "adaptive"
    reference_id: str | None = None
    consent: bool = False
    label: str = "arm raise"
    source_type: str = "personal_reference"
    auto_context: bool = True


@app.post("/api/session")
def create_session(body: SessionIn):
    if not body.consent:
        raise HTTPException(400, "consent is required before processing camera or replay frames")
    reference = None
    if body.mode == "practice":
        if not body.reference_id:
            raise HTTPException(400, "practice needs a reference_id")
        try:
            reference = refs.load(body.reference_id)
        except FileNotFoundError:
            raise HTTPException(404, "reference not found")
        except ValueError as exc:
            raise HTTPException(400, str(exc))
    try:
        backend = backend_factory()
    except Exception as exc:
        raise HTTPException(503, f"pose model unavailable: {exc}")
    try:
        pipeline = Pipeline(backend, body.mode, body.side, body.scheduler, reference)
    except ValueError as exc:
        backend.close()
        raise HTTPException(400, str(exc))
    while len(sessions) >= MAX_SESSIONS:
        _drop(next(iter(sessions)))
    sid = secrets.token_hex(12)
    sessions[sid] = Session(pipeline, body.label, body.source_type, body.auto_context)
    return {"session_id": sid}


def _process(s: Session, sid: str, data: bytes, t_ms: int) -> dict:
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or max(frame.shape[:2]) > 2048:
        raise HTTPException(400, "body must be a JPEG image up to 2048 px")
    if not s.lock.acquire(blocking=False):
        raise HTTPException(409, "a frame is already being processed")
    try:
        if s.closed:
            raise HTTPException(404, "unknown or finished session")
        try:
            result = s.pipeline.process(frame, t_ms)
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        s.keyframe = (frame, t_ms)
        if result["tracking"] == "usable":
            s.auto_fired = False
        elif s.auto_context and not s.auto_fired and result["unassessable_ms"] >= AUTO_VLM_AFTER_MS:
            status = vlm.request(sid, frame, s.pipeline.side, "auto_unreliable_tracking", t_ms)["status"]
            s.auto_fired = status in ("pending", "disabled")  # retry later if busy/cooling down
        return {"session_id": sid, **result, "vlm": vlm.get(sid)}
    finally:
        s.lock.release()


@app.post("/api/session/{sid}/frame")
async def frame(sid: str, t_ms: int, request: Request):
    s = _get(sid)
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BODY:
            raise HTTPException(413, "frame too large")
    return await run_in_threadpool(_process, s, sid, bytes(data), t_ms)


@app.post("/api/session/{sid}/finish")
def finish(sid: str):
    s = _get(sid)
    with s.lock:
        p = s.pipeline
        summary = p.summary()
        out = {"mode": p.mode, "summary": summary, "vlm": vlm.get(sid)}
        if p.mode == "teach":
            try:
                ref = refs.build_reference(p.samples, p.side, s.source_type, s.label)
                refs.save(ref)
                out.update(saved=True, reference=ref)
            except ValueError as exc:
                out.update(saved=False, reason=str(exc))
    _drop(sid)
    return out


@app.post("/api/session/{sid}/stop")
def stop(sid: str):
    _get(sid)
    _drop(sid)
    return {"stopped": True}


@app.post("/api/session/{sid}/context")
def context(sid: str):
    s = _get(sid)
    if s.keyframe is None:
        raise HTTPException(409, "no frame received yet")
    image, t = s.keyframe
    return vlm.request(sid, image, s.pipeline.side, "user_request", t)


@app.get("/api/session/{sid}/context")
def get_context(sid: str):
    _get(sid)
    return vlm.get(sid)


@app.get("/api/vlm/history")
def vlm_history():
    return {"invocations": vlm.invocations, "items": vlm.history}


@app.delete("/api/vlm/history")
def clear_vlm_history():
    vlm.history = []
    return {"cleared": True}


@app.get("/api/references")
def list_references():
    return {"references": refs.list_refs()}


@app.delete("/api/references/{reference_id}")
def delete_reference(reference_id: str):
    try:
        refs.delete(reference_id)
    except FileNotFoundError:
        raise HTTPException(404, "reference not found")
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"deleted": reference_id}


@app.get("/api/results")
def results():
    out = {"status": "not_measured"}
    if RESULTS.is_file():
        out = json.loads(RESULTS.read_text(encoding="utf-8"))
    return out


app.include_router(coach.router)
app.include_router(rep.router)


@app.get("/")
def coach_page():
    return FileResponse(WEB / "coach.html")


@app.get("/rep")
def rep_page():
    return FileResponse(WEB / "rep.html")


@app.get("/story")
def story():
    return FileResponse(WEB / "story.html")


app.mount("/static", StaticFiles(directory=WEB, check_dir=False), name="static")
