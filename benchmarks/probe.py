"""Calibration probe: contact sheet + per-frame left/right angle from the real model."""
import sys, cv2, numpy as np, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
out = sys.argv[2]
o = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path="local_data/models/pose_landmarker_lite.task"), running_mode=vision.RunningMode.VIDEO)
m = vision.PoseLandmarker.create_from_options(o)
c = cv2.VideoCapture(sys.argv[1]); fps = c.get(5); i = 0; tiles = []; rows = []
n = int(c.get(7)); print("fps", fps, "frames", n, c.get(3), c.get(4))
last = -1
while True:
    ok, f = c.read()
    if not ok: break
    t = int(round(i * 1000 / fps)); i += 1
    if t - last < 190: continue
    last = t
    r = m.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), t)
    h, w = f.shape[:2]; vals = []
    if r.pose_landmarks:
        L = r.pose_landmarks[0]
        for s, e, hp in ((11, 13, 23), (12, 14, 24)):
            P = lambda k: np.array([L[k].x * w, L[k].y * h])
            a, b = P(hp) - P(s), P(e) - P(s)
            ang = np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1)))
            vals.append("%.0f(v%.2f)" % (ang, min(L[k].visibility for k in (s, e, hp))))
    rows.append("%d %s" % (t, " ".join(vals)))
    th = cv2.resize(f, (240, int(240 * h / w))); cv2.putText(th, str(t), (5, 20), 0, .6, (0, 0, 255), 2); tiles.append(th)
print(" | ".join(rows))
step = max(1, len(tiles) // 24); tiles = tiles[::step][:24]
while len(tiles) % 6: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[k:k+6]) for k in range(0, len(tiles), 6)]))
