"""Optional loopback-only local VLM adapter (LM Studio / OpenAI-compatible). One bounded worker.

The model only describes possible framing problems. It never produces or overrides movement metrics.
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.request
from urllib.parse import urlparse

import cv2

from .framing import CATEGORIES

BASE_URL = os.environ.get("KINEEDGE_VLM_URL", "http://127.0.0.1:1234/v1")
MODEL_HINT = os.environ.get("KINEEDGE_VLM_MODEL", "qwen3.5-4b")
ENABLED = os.environ.get("KINEEDGE_VLM", "on") != "off"
COOLDOWN_S = 6.0
HISTORY = 8
MAX_SIDE = 512
EXPLANATIONS = {
    "person_outside_frame": "The person may be outside the camera frame.",
    "limb_cropped": "The selected arm or hip may be cut off by the frame edge.",
    "possible_obstruction": "Something may be blocking the view of the selected arm.",
    "insufficient_lighting": "The image may be too dark.",
    "no_obvious_issue": "No obvious visual issue found.",
    "unclear": "The visual cause is unclear.",
}
PROMPT = (
    "You check camera framing for a movement-tracking app. Needed in view: the person's {side} shoulder, "
    "{side} elbow and {side} hip (the person's own {side}). Look only at this image and pick exactly one category:\n"
    "person_outside_frame: no person, or almost none of the person, is visible\n"
    "limb_cropped: a person is visible but the needed arm, shoulder or hip is cut off by the image edge\n"
    "possible_obstruction: an object or other body part hides a needed joint\n"
    "insufficient_lighting: the image is too dark to see the person\n"
    "no_obvious_issue: all needed joints are clearly visible\n"
    "unclear: cannot decide\n"
    "Also describe in at most 15 words what is visibly in the image. No medical comments.\n"
    'Reply with JSON only: {{"category": "...", "observation": "..."}}'
)
BODY = "body"  # full-body coach, instead of one arm
BODY_EXPLANATIONS = {**EXPLANATIONS,  # spoken to the person, so second person
                     "person_outside_frame": "You may be outside the camera frame.",
                     "insufficient_lighting": "It may be too dark for me to see you.",
                     "unclear": "I cannot tell why I cannot see you.",
                     "limb_cropped": "Part of your body may be cut off by the frame edge.",
                     "possible_obstruction": "Something may be blocking the view of part of your body.",
                     "no_obvious_issue": "No obvious visual issue found. Try showing your whole body."}
BODY_PROMPT = (
    "You check camera framing for a full-body movement coach. Needed in view: the person's shoulders, hips, "
    "knees and ankles. Look only at this image and pick exactly one category:\n"
    "person_outside_frame: no person, or almost none of the person, is visible\n"
    "limb_cropped: a person is visible but part of the body is cut off by the image edge\n"
    "possible_obstruction: an object hides part of the body\n"
    "insufficient_lighting: the image is too dark to see the person\n"
    "no_obvious_issue: the whole body is clearly visible\n"
    "unclear: cannot decide\n"
    "Also describe in at most 15 words what is visibly in the image. No medical comments.\n"
    'Reply with JSON only: {"category": "...", "observation": "..."}'
)
SCHEMA = {"type": "json_schema", "json_schema": {"name": "framing", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["category", "observation"],
    "properties": {"category": {"type": "string", "enum": list(CATEGORIES)},
                   "observation": {"type": "string", "maxLength": 200}}}}}
BANNED = re.compile(r"\b(injur\w*|pain|diagnos\w*|therap\w*|posture|safe|unsafe)\b", re.I)


def check_loopback(url: str) -> str:
    if urlparse(url).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("VLM endpoint must be loopback")
    return url.rstrip("/")


_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http(url: str, payload=None, timeout: float = 60.0):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with _opener.open(req, timeout=timeout) as res:
        return json.load(res)


def find_model(base: str = BASE_URL) -> str | None:
    ids = [m["id"] for m in _http(check_loopback(base) + "/models", timeout=2.0).get("data", [])]
    return next((i for i in ids if MODEL_HINT.lower() in i.lower()), None)


def parse_output(text: str) -> dict:
    """Validate model output; anything unexpected becomes 'unclear'."""
    category, observation, valid = "unclear", "", False
    match = re.search(r"\{.*\}", text or "", re.S)
    if match:
        try:
            obj = json.loads(match.group(0))
            if obj.get("category") in CATEGORIES:
                category, valid = obj["category"], True
                observation = str(obj.get("observation", ""))[:160]
        except (ValueError, AttributeError):
            pass
    if BANNED.search(observation):
        observation = ""
    return {"category": category, "observation": observation, "valid_output": valid,
            "explanation": EXPLANATIONS[category]}


def classify(frame_bgr, side: str, model: str, base: str = BASE_URL, timeout: float = 60.0) -> dict:
    """One real image request. Raises on transport failure."""
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1:
        frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("could not encode keyframe")
    prompt = BODY_PROMPT if side == BODY else PROMPT.format(side=side)
    payload = {
        "model": model, "temperature": 0, "max_tokens": 160, "response_format": SCHEMA,
        "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()}},
        ]}],
    }
    cpu, started = time.process_time(), time.perf_counter()
    body = _http(check_loopback(base) + "/chat/completions", payload, timeout)
    latency = (time.perf_counter() - started) * 1000
    choice = body["choices"][0]
    out = parse_output(choice["message"].get("content") or "")
    usage = body.get("usage") or {}
    if side == BODY:
        out["explanation"] = BODY_EXPLANATIONS[out["category"]]
    out.update(model=body.get("model", model), latency_ms=round(latency, 1),
               prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
               client_cpu_ms=round((time.process_time() - cpu) * 1000, 1),
               finish_reason=choice.get("finish_reason"),
               raw_reply=(choice["message"].get("content") or "")[:600], prompt=prompt,
               image="data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode())
    return out


class VLMWorker:
    """At most one request in flight; extra requests are dropped; cooldown between requests."""

    def __init__(self, enabled: bool = ENABLED, base: str = BASE_URL, classify_fn=classify, find_fn=find_model,
                 cooldown_s: float = COOLDOWN_S):
        self.enabled, self.base = enabled, base
        self._classify, self._find = classify_fn, find_fn
        self.cooldown_s = cooldown_s
        self._lock = threading.Lock()
        self._busy = False
        self._last_start = -1e9
        self.results: dict[str, dict] = {}
        self.log: list[dict] = []
        self.history: list[dict] = []  # keyframes kept in memory only, so the user can see what was sent
        self.invocations = 0

    def availability(self) -> dict:
        if not self.enabled:
            return {"status": "disabled", "model": None}
        try:
            model = self._find(self.base)
        except Exception as exc:
            return {"status": "unavailable", "model": None, "error": type(exc).__name__}
        return {"status": "ready" if model else "unavailable", "model": model}

    def get(self, session_id: str) -> dict:
        if not self.enabled:
            return {"status": "disabled"}
        return self.results.get(session_id, {"status": "idle"})

    def forget(self, session_id: str):
        self.results.pop(session_id, None)

    def request(self, session_id: str, frame_bgr, side: str, trigger: str, t_ms: int) -> dict:
        if not self.enabled:
            return {"status": "disabled"}
        with self._lock:
            wait = self.cooldown_s - (time.monotonic() - self._last_start)
            if self._busy:
                return {"status": "busy"}
            if wait > 0:
                return {"status": "cooldown", "retry_in_s": round(wait, 1)}
            self._busy, self._last_start = True, time.monotonic()
            pending = {"status": "pending", "trigger": trigger, "t_ms": t_ms}
            self.results[session_id] = pending
        threading.Thread(target=self._run, args=(session_id, frame_bgr.copy(), side, pending), daemon=True).start()
        return pending

    def _run(self, session_id, frame, side, pending):
        try:
            model = self._find(self.base)
            if not model:
                raise RuntimeError("no matching local vision model is served")
            self.invocations += 1
            out = self._classify(frame, side, model, self.base)
            shown = {k: out.pop(k, None) for k in ("image", "prompt", "raw_reply")}
            result = {**pending, "status": "ok", **out}
            self.log = (self.log + [result])[-50:]
            self.history = [{**result, **shown, "n": self.invocations}, *self.history][:HISTORY]
        except Exception as exc:
            result = {**pending, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}
        finally:
            with self._lock:
                self._busy = False
        if self.results.get(session_id) is pending:  # discard results for reset sessions
            self.results[session_id] = result
