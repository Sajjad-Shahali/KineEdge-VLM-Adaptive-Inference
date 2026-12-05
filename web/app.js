const video = $("video"), overlay = $("overlay"), grab = document.createElement("canvas");
let source = null, stream = null, fileUrl = null, session = null, generation = 0, lastVlmKey = "", starting = null, audio = null;
const wait = ms => new Promise(r => setTimeout(r, ms));
function beep(freq = 880, ms = 120) {
  if (!$("sound").checked) return;
  audio = audio || new AudioContext(); const o = audio.createOscillator(), g = audio.createGain();
  o.frequency.value = freq; g.gain.value = 0.15; o.connect(g).connect(audio.destination); o.start(); o.stop(audio.currentTime + ms / 1000);
}

function showError(msg) { $("error").hidden = !msg; $("error").textContent = msg || ""; }
function step(n) { [1, 2, 3].forEach(i => $("s" + i).classList.toggle("on", i === n)); }
function buttons() {
  const ready = !!source && !busy(), ref = !!$("refs").value;
  $("teachBtn").disabled = !ready; $("pracBtn").disabled = !(ready && ref);
  $("teachEnd").disabled = !(session && session.mode === "teach");
  $("pracEnd").disabled = $("pauseBtn").disabled = !(session && session.mode === "practice");
  $("vlmBtn").disabled = !session; $("delBtn").disabled = !ref || busy(); $("offBtn").disabled = $("fullBtn").disabled = !source;
  $("side").disabled = $("sched").disabled = busy();
  $("why").textContent = $("pracBtn").disabled && !busy() ? "Practice needs: " + [!source && "a camera or video", !ref && "a saved reference for this arm (step 02)"].filter(Boolean).join(" and ") : "";
  $("next").textContent = !source ? "Tick consent, then enable the camera." : busy() ? (session && session.mode === "practice" ? "Practising. Raise past the blue line, then lower past the black line." : "Teaching. Arm down, hold, raise once, lower.") : !ref ? "Next: check your body is in view, then press Start reference." : "Next: press Start practice.";
}
const busy = () => !!starting || !!(session && session.mode !== "preview");
async function loadRefs(select) {
  const { references } = await api("/api/references");
  const side = $("side").value, box = $("refs");
  box.replaceChildren();
  const mine = references.filter(r => r.side === side);
  if (!mine.length) box.appendChild(new Option("No saved reference for this arm", ""));
  mine.forEach(r => box.appendChild(new Option(`${r.label} · peak ${Math.round(r.peak_deg)}° · ${(r.duration_ms / 1000).toFixed(1)} s · ${r.reference_id.slice(4, 10)}`, r.reference_id)));
  if (select) box.value = select;
  buttons();
}
function clearOverlay() { overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height); }
async function release() {
  starting = null; $("countdown").hidden = true; await abort();
  if (stream) stream.getTracks().forEach(t => t.stop());
  if (fileUrl) URL.revokeObjectURL(fileUrl);
  stream = fileUrl = source = null; video.pause(); video.removeAttribute("src"); video.srcObject = null; video.load();
  $("empty").hidden = false; $("badge").hidden = $("veil").hidden = $("say").hidden = $("hud").hidden = true; clearOverlay(); resetMeter(); $("joints").replaceChildren(); buttons();
}
function ready(kind, label) {
  source = kind; $("empty").hidden = true; $("badge").hidden = false; $("badge").textContent = label;
  $("stage").classList.toggle("mirror", kind === "camera"); $("stage").style.aspectRatio = video.videoWidth ? `${video.videoWidth} / ${video.videoHeight}` : ""; step(2); buttons();
  if (kind === "camera") preview();
}
function needConsent() { if ($("consent").checked) return false; showError("Tick the consent box first."); return true; }
$("camBtn").onclick = async () => {
  if (needConsent()) return;
  await release(); showError("");
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false });
    video.srcObject = stream; await video.play(); ready("camera", "LIVE CAMERA · mirrored preview");
  } catch (e) { showError("Camera unavailable (" + e.name + "). Allow camera access, close other camera apps, or choose a local video."); }
};
$("fileBtn").onclick = () => { if (!needConsent()) $("file").click(); };
$("file").onchange = async () => {
  const f = $("file").files[0]; if (!f) return;
  await release(); showError(""); fileUrl = URL.createObjectURL(f); video.src = fileUrl;
  video.onloadeddata = () => ready("replay", "REPLAY — not live");
  video.onerror = () => showError("This browser cannot decode that video.");
  $("file").value = "";
};
$("offBtn").onclick = release;
video.onseeked = () => { if (session && session.mode !== "preview" && source === "replay" && video.currentTime * 1000 + 50 < session.lastT) { abort(); showError("Video was rewound: session reset."); } };

async function open(mode) {
  const body = { mode, side: $("side").value, consent: true, source_type: "personal_reference",
    scheduler: mode === "practice" ? $("sched").value : "fixed", reference_id: mode === "practice" ? $("refs").value : null };
  const { session_id } = await api("/api/session", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return { id: session_id, mode, gen: ++generation, t0: performance.now(), lastT: -1, paused: false, reps: 0, done: false };
}
async function preview() {
  if (!source || session || !$("consent").checked) return;
  try { const s = await open("preview"); if (session || !source) return; session = s; buttons(); loop(s); } catch (e) { showError(e.message); }
}
async function start(mode) {
  if (needConsent() || busy()) return;
  showError(""); $("summary").hidden = true; beep(1, 1);
  const token = starting = {}; await abort(); buttons();
  if (source === "camera") {
    await preview();
    for (let n = 5; n > 0; n--) {
      if (starting !== token) return;
      $("countdown").hidden = false; $("countdown").textContent = n; beep(520, 90); await wait(1000);
    }
    $("countdown").hidden = true;
    if (starting !== token) return;
    await abort();
  }
  try {
    const s = await open(mode); if (starting !== token) return; session = s; starting = null; beep(1040, 250);
    $("count").textContent = "0"; $("hud").hidden = mode !== "practice"; resetMeter();
    $("teachMsg").textContent = mode === "teach" ? "Recording reference…" : "";
    step(mode === "teach" ? 2 : 3); $("pauseBtn").textContent = "Pause"; buttons();
    $("wrap").scrollIntoView({ block: "nearest" });
    if (source === "replay") { if (video.ended) video.currentTime = 0; video.playbackRate = 0.5; await video.play(); }
    loop(s);
  } catch (e) { starting = null; showError(e.message); buttons(); preview(); }
}
// Synchronous encode: canvas.toBlob is scheduled on idle time and can stall to about one frame per second.
function jpeg(canvas) {
  const raw = atob(canvas.toDataURL("image/jpeg", 0.8).split(",")[1]), bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return new Blob([bytes], { type: "image/jpeg" });
}
async function loop(s) {
  while (session === s) {
    const began = performance.now();
    if (!s.paused && video.videoWidth && !(source === "replay" && (video.paused || video.ended))) {
      const t = Math.round(source === "replay" ? video.currentTime * 1000 : performance.now() - s.t0);
      if (t > s.lastT) {
        s.lastT = t;
        const scale = Math.min(1, 640 / video.videoWidth);
        grab.width = Math.round(video.videoWidth * scale); grab.height = Math.round(video.videoHeight * scale);
        grab.getContext("2d").drawImage(video, 0, 0, grab.width, grab.height);
        const blob = jpeg(grab);
        try {
          const res = await api(`/api/session/${s.id}/frame?t_ms=${t}`, { method: "POST", body: blob, signal: AbortSignal.timeout(5000) });
          if (session === s && !s.paused) render(res, s);
        } catch (e) {
          if (session !== s) return;
          if (e.status !== 409) { showError("Frame failed: " + e.message); await abort(); return; }
        }
      }
    }
    await new Promise(r => setTimeout(r, Math.max(5, 1000 / 15 - (performance.now() - began))));
  }
}
const pct = a => Math.max(0, Math.min(100, a / 180 * 100)) + "%";
function mark(id, a) { $(id).hidden = a == null; if (a != null) $(id).style.left = pct(a); }
function resetMeter() { $("fill").style.width = 0; $("angle").textContent = "—"; ["markFinish", "markHigh", "markPeak"].forEach(i => mark(i, null)); $("legend").textContent = "Arm angle, 0 to 180 degrees"; }
function chips(r) {
  const box = $("joints"); box.replaceChildren();
  Object.entries(r.required).forEach(([k, ok]) => box.appendChild(el("span", `${ok ? "✓" : "✕ need"} ${$("side").value} ${k}`, ok ? "in" : "need")));
  Object.entries(r.body).forEach(([k, ok]) => box.appendChild(el("span", `${ok ? "✓" : "–"} ${k}`, ok ? "in" : "")));
}
function coach(r, s) {
  const armOk = Object.values(r.required).every(Boolean), full = Object.values(r.body).every(Boolean);
  if (r.tracking !== "usable") return "I cannot see your " + $("side").value + " shoulder, elbow and hip. Step back and face the camera.";
  if (s.mode === "preview") return full ? "Whole body in view. Ready." : "Arm is in view. Step further back if you want your whole body in frame.";
  if (s.mode === "teach") return r.captured ? "Captured." : "Arm down and still, then raise once and lower.";
  const t = r.thresholds;
  if (r.detector === "waiting") return "Lower your arm below the black line to begin.";
  if (r.detector === "rest") return r.rep_count ? r.feedback.text + " Raise again." : "Ready. Raise your arm.";
  if (!r.reached_high) return `Keep raising past the blue line (${Math.round(t.high)}°).`;
  return `Now lower below the black line (${Math.round(t.finish)}°).`;
}
function render(r, s) {
  const usable = r.tracking === "usable";
  $("tracking").textContent = usable ? "USABLE" : r.tracking === "waiting" ? "WAITING" : "CANNOT ASSESS";
  if (usable) { $("angle").textContent = Math.round(r.observed_angle_deg) + "°"; $("fill").style.width = pct(r.observed_angle_deg); }
  else { $("angle").textContent = "—"; $("fill").style.width = 0; }
  $("refPeak").textContent = r.reference_peak_deg == null ? "—" : Math.round(r.reference_peak_deg) + "°";
  if (r.thresholds) {
    mark("markFinish", r.thresholds.finish); mark("markHigh", r.thresholds.high); mark("markPeak", r.reference_peak_deg);
    $("legend").textContent = "Black: return line · Blue: counts as raised · Red: your reference peak";
  }
  chips(r);
  if (s.mode === "practice") {
    $("count").textContent = r.rep_count;
    if (r.rep_count > s.reps) { s.reps = r.rep_count; beep(1320, 180); }
  }
  const line = coach(r, s); $("say").hidden = false; $("say").textContent = line;
  $("feedback").textContent = s.mode === "preview" ? "Preview only: nothing is being recorded or counted." : r.feedback.text;
  $("veil").hidden = r.tracking !== "unassessable"; $("veil").textContent = "CANNOT ASSESS — " + r.feedback.text.replace("Cannot assess: ", "");
  $("strip").textContent = `${s.mode} · ${r.scheduler.mode} · ${r.scheduler.state} · frames ${r.metrics.frames_received} · pose calls ${r.metrics.pose_calls}`;
  draw(r.landmarks, s);
  renderVlm(r.vlm);
  if (s.mode === "teach" && r.captured && !s.done) { s.done = true; beep(1320, 350); finish(); }
}
const BONES = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[27,31],[28,32],[0,11],[0,12]];
function draw(points, s) {
  if (overlay.width !== video.videoWidth) { overlay.width = video.videoWidth; overlay.height = video.videoHeight; }
  const c = overlay.getContext("2d"); c.clearRect(0, 0, overlay.width, overlay.height);
  if (!points.length) return;
  const seen = i => points[i] && points[i][2] >= 0.5, at = i => [points[i][0] * overlay.width, points[i][1] * overlay.height];
  const w = Math.max(3, overlay.width / 260);
  const line = (a, b, color, width) => { if (!seen(a) || !seen(b)) return; c.strokeStyle = color; c.lineWidth = width; c.beginPath(); c.moveTo(...at(a)); c.lineTo(...at(b)); c.stroke(); };
  BONES.forEach(([a, b]) => line(a, b, "#fbfaf6", w));
  const [e, sh, h, wr] = $("side").value === "left" ? [13, 11, 23, 15] : [14, 12, 24, 16];
  line(sh, e, "#e4ff3a", w * 2.4); line(sh, h, "#e4ff3a", w * 2.4); line(e, wr, "#e4ff3a", w * 1.4);
  [...new Set(BONES.flat())].filter(seen).forEach(i => { c.fillStyle = [e, sh, h].includes(i) ? "#2430ff" : "#121110"; c.beginPath(); c.arc(...at(i), [e, sh, h].includes(i) ? w * 2.2 : w * 1.2, 0, 7); c.fill(); });
}
function renderVlm(v) {
  if (!v) return;
  const text = { disabled: "Local VLM disabled.", pending: "Qwen is looking at one keyframe…", busy: "A check is already running.", cooldown: `Cooling down, retry in ${v.retry_in_s} s.`, error: "Visual check failed: " + v.error }[v.status];
  if (v.status === "ok") $("vlmText").textContent = "Latest answer: " + v.explanation; else if (text) $("vlmText").textContent = text;
  const key = `${v.status}:${v.t_ms}:${v.latency_ms}`;
  if (v.status === "ok" && key !== lastVlmKey) { lastVlmKey = key; loadHistory(); }
}
async function loadHistory() {
  const { items, invocations } = await api("/api/vlm/history");
  $("vlmCount").textContent = `${invocations} real local requests since server start`;
  const box = $("vlmHistory"); box.replaceChildren();
  items.forEach(i => {
    const card = el("article", null, "shot"), img = el("img"), info = el("div");
    img.src = i.image; img.alt = "Exact keyframe sent to the model";
    info.append(el("h3", i.category.replaceAll("_", " ")), el("p", i.explanation));
    if (i.observation) info.append(el("p", "Model saw: " + i.observation));
    info.append(el("p", `#${i.n} · ${i.model} · ${Math.round(i.latency_ms)} ms · ${i.prompt_tokens} in / ${i.completion_tokens} out tokens · ${i.trigger === "user_request" ? "you asked" : "automatic: tracking unreliable"}`, "tag"));
    const raw = el("details"); raw.append(el("summary", "Prompt sent and raw reply"), el("pre", i.prompt), el("pre", i.raw_reply)); info.append(raw);
    card.append(img, info); box.append(card);
  });
}
$("vlmClear").onclick = async () => { await api("/api/vlm/history", { method: "DELETE" }); await loadHistory(); };
$("fullBtn").onclick = () => document.fullscreenElement ? document.exitFullscreen() : $("wrap").requestFullscreen();
$("vlmBtn").onclick = async () => {
  const s = session; if (!s) return;
  try {
    let v = await api(`/api/session/${s.id}/context`, { method: "POST" }); renderVlm(v);
    while (v.status === "pending" && session === s) { await wait(500); v = await api(`/api/session/${s.id}/context`); renderVlm(v); }
  } catch (e) { showError(e.message); }
};
async function abort() {
  const s = session; if (!s) return; session = null; generation++;
  clearOverlay(); $("veil").hidden = $("say").hidden = true; if (source === "replay") video.pause(); buttons();
  try { await api(`/api/session/${s.id}/stop`, { method: "POST" }); } catch (e) { /* already gone */ }
}
$("pauseBtn").onclick = () => {
  if (!session) return; session.paused = !session.paused; $("pauseBtn").textContent = session.paused ? "Resume" : "Pause";
  if (source === "replay") session.paused ? video.pause() : video.play();
  if (session.paused) { clearOverlay(); $("feedback").textContent = "Paused. A repetition cannot span the pause."; $("angle").textContent = "—"; }
};
async function finish() {
  const s = session; if (!s) return; session = null; generation++; if (source === "replay") video.pause();
  buttons(); clearOverlay(); $("veil").hidden = $("say").hidden = $("hud").hidden = true;
  try {
    let out;
    for (let i = 0; ; i++) { try { out = await api(`/api/session/${s.id}/finish`, { method: "POST" }); break; } catch (e) { if (i > 3) throw e; await new Promise(r => setTimeout(r, 200)); } }
    if (s.mode === "teach") {
      if (out.saved) { const r = out.reference; $("teachMsg").textContent = `Saved ${r.side} reference: peak ${Math.round(r.peak_deg)}°, rest ${Math.round(r.rest_deg)}°, ${(r.duration_ms / 1000).toFixed(1)} s.`; await loadRefs(r.reference_id); step(3); }
      else { $("teachMsg").textContent = "Not saved. " + out.reason; showError("Reference not saved. " + out.reason); }
    } else { summary(out.summary); $("summary").scrollIntoView({ behavior: "smooth", block: "nearest" }); }
  } catch (e) { showError(e.message); }
  buttons(); if (source === "camera") preview();
}
function summary(m) {
  const box = $("summaryBody"); box.replaceChildren(); $("summary").hidden = false;
  box.appendChild(el("p", `${m.rep_count} observed repetitions, ${m.assessable_reps} with comparison, ${m.interrupted.length} interrupted. Pose calls ${m.metrics.pose_calls} of ${m.metrics.frames_eligible} candidate frames. Usable coverage ${m.usable_frame_coverage == null ? "—" : Math.round(m.usable_frame_coverage * 100) + "%"}.`));
  if (m.reps.length) box.appendChild(table(["Rep", "Peak vs ref (°)", "Range vs ref (°)", "Mean trajectory diff (°)", "Duration / ref (s)"],
    m.reps.map(r => r.assessable ? [r.index, r.peak_delta_deg, r.range_delta_deg, r.shape_error_deg, `${(r.duration_ms / 1000).toFixed(1)} / ${(r.reference_duration_ms / 1000).toFixed(1)}`] : [r.index, r.reason, "—", "—", "—"])));
}
$("consent").onchange = () => { if (!$("consent").checked) release(); };
$("teachBtn").onclick = () => start("teach"); $("pracBtn").onclick = () => start("practice");
$("teachEnd").onclick = $("pracEnd").onclick = finish;
video.onended = () => { if (session) $("feedback").textContent = "Replay ended. Press finish."; };
$("delBtn").onclick = async () => { if (confirm("Delete this saved reference?")) { await api("/api/references/" + $("refs").value, { method: "DELETE" }); await loadRefs(); } };
$("side").onchange = () => loadRefs(); $("refs").onchange = buttons;
window.addEventListener("pagehide", () => { if (stream) stream.getTracks().forEach(t => t.stop()); });
(async () => {
  try {
    const h = await api("/api/health");
    $("health").textContent = h.pose_ready ? "Local pose ready" : "Pose model unavailable"; $("health").classList.add(h.pose_ready ? "ok" : "bad");
    $("vlmHealth").textContent = h.vlm_status === "ready" ? "VLM ready · " + h.vlm_model : "VLM " + h.vlm_status + " (degraded)"; $("vlmHealth").classList.add(h.vlm_status === "ready" ? "ok" : "bad");
    await loadRefs(); await loadHistory();
    renderEvidence($("evidence"), await api("/api/results"));
  } catch (e) { showError("Local server not reachable: " + e.message); $("health").textContent = "Offline server"; }
})();
