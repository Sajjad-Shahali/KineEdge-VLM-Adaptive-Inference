"""Framing-context task: local Qwen VLM vs deterministic rule baseline on the same labelled images.

Images are real frames from the public clips; edited ones (crop, darken, occlude) are DERIVED from real
frames and labelled as such. Labels are assigned by construction in a single machine-assisted pass.
"""
from __future__ import annotations
import json, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2, numpy as np
from kineedge import vlm
from kineedge.features import SIDES
from kineedge.framing import rule_baseline
from kineedge.pose import PoseBackend


def grab(clip, ms):
    c = cv2.VideoCapture(str(ROOT / "local_data/clips" / clip)); c.set(cv2.CAP_PROP_POS_MSEC, ms); ok, f = c.read(); c.release()
    assert ok; return f


def pose(img):
    b = PoseBackend(); out = b.infer(img, 1); b.close(); return out


def main():
    long_ = grab("jj_long_ccby3.webm", 1000)          # standing, arms down, full view
    sweat = grab("jj_sweat_ccby3.webm", 700)
    ants = grab("jj_slow_cc0.webm", 3000)
    h, w = long_.shape[:2]
    lm = pose(long_); sx = int(lm[SIDES["left"]["shoulder"]][0] * w); hy = int(lm[SIDES["left"]["hip"]][1] * h)
    ex = int(lm[SIDES["left"]["elbow"]][0] * w); sy = int(lm[SIDES["left"]["shoulder"]][1] * h)
    cropped = long_[:, :sx - 40]                      # person's left side (image right) cut off at the shoulder
    no_hip = long_[:hy - 60, :]                       # frame ends above the hip
    dark = (long_ * 0.05).astype(np.uint8)
    blocked = long_.copy(); cv2.rectangle(blocked, (sx - 10, sy - 60), (min(w, ex + 160), sy + 260), (40, 40, 40), -1)  # opaque box over left shoulder/elbow
    empty = long_[:, :330]                            # room edge, no person
    cases = [
        ("long_full", "real frame", "no_obvious_issue", long_), ("sweat_full", "real frame", "no_obvious_issue", sweat),
        ("ants_floor", "real frame, no person", "person_outside_frame", ants), ("long_empty_edge", "derived: crop without person", "person_outside_frame", empty),
        ("long_crop_side", "derived: crop cuts off left shoulder/arm", "limb_cropped", cropped), ("long_crop_hip", "derived: frame ends above hip", "limb_cropped", no_hip),
        ("long_dark", "derived: darkened to 5%", "insufficient_lighting", dark), ("long_blocked", "derived: opaque box over left shoulder/elbow", "possible_obstruction", blocked)]
    model = vlm.find_model(); rows = []
    for cid, origin, label, img in cases:
        base = rule_baseline(img, pose(img), "left"); out = vlm.classify(img, "left", model, timeout=90)
        rows.append({"id": cid, "origin": origin, "label": label, "baseline": base, "vlm": out["category"], "vlm_observation": out["observation"],
                     "latency_ms": out["latency_ms"], "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"]})
        print(cid, label, "| baseline", base, "| vlm", out["category"], "|", out["observation"], flush=True)
    ev = {"model": model, "quantization": "Q4_K_M (lmstudio-community/Qwen3.5-4B-GGUF, mmproj BF16)", "runtime": "LM Studio, loopback 127.0.0.1:1234, 4096-token context, full GPU offload",
          "n": len(rows), "vlm_correct": sum(r["vlm"] == r["label"] for r in rows), "baseline_correct": sum(r["baseline"] == r["label"] for r in rows),
          "latency_ms_median": round(statistics.median(r["latency_ms"] for r in rows), 1), "prompt_tokens": rows[0]["prompt_tokens"],
          "task": "camera framing / obstruction category from one keyframe", "labels": "single machine-assisted pass, by construction; 4 of 8 images are edits of real frames",
          "cases": rows}
    p = ROOT / "benchmarks/results.json"; d = json.loads(p.read_text()) if p.is_file() else {"schema_version": 1, "status": "partial", "runs": [], "comparisons": [], "limitations": []}
    d["vlm_eval"] = ev; p.write_text(json.dumps(d, indent=1, allow_nan=False)); print("VLM", ev["vlm_correct"], "/", ev["n"], "baseline", ev["baseline_correct"])


main()
