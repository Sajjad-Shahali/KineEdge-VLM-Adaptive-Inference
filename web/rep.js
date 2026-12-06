const video = $("video"), overlay = $("overlay"), grab = document.createElement("canvas");
let stream = null, live = false, busy = false, gen = 0, audio = null, thinking = false, hasRef = false;
const wait = ms => new Promise(r => setTimeout(r, ms));
const err = m => { $("error").hidden = !m; $("error").textContent = m || ""; };
function beep(f = 880, ms = 130) { audio = audio || new AudioContext(); const o = audio.createOscillator(), g = audio.createGain(); o.frequency.value = f; g.gain.value = 0.15; o.connect(g).connect(audio.destination); o.start(); o.stop(audio.currentTime + ms / 1000); }
function speak(text) {
  if (!$("voice").checked || !window.speechSynthesis) return;
  const u = new SpeechSynthesisUtterance(text), v = speechSynthesis.getVoices().filter(v => v.localService && v.lang.startsWith("en"));
  if (v.length) u.voice = v.find(x => /zira|aria|jenny/i.test(x.name)) || v[0];
  u.rate = 1.1; speechSynthesis.cancel(); speechSynthesis.speak(u);
}
function jpeg() {
  const k = Math.min(1, 640 / video.videoWidth); grab.width = video.videoWidth * k; grab.height = video.videoHeight * k;
  grab.getContext("2d").drawImage(video, 0, 0, grab.width, grab.height);
  const raw = atob(grab.toDataURL("image/jpeg", 0.8).split(",")[1]), b = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) b[i] = raw.charCodeAt(i);
  return new Blob([b], { type: "image/jpeg" });
}
function buttons() {
  $("goBtn").disabled = !hasRef || !stream || busy; $("attBtn").disabled = !hasRef || busy; $("refBtn").disabled = busy;
  $("goBtn").textContent = live ? "Stop" : "Start live reps"; $("hud").hidden = !live;
}
function showRef(r) {
  hasRef = r.exists;
  $("ref").textContent = r.exists ? `${r.rep_count} repetition${r.rep_count === 1 ? "" : "s"} found, about ${(r.duration_ms / 1000).toFixed(1)} s each. Main joint: ${r.main}. Joints tracked: ${r.joints.length}.` : "None yet.";
  $("refimg").hidden = !r.image; if (r.image) $("refimg").src = r.image;
  buttons();
}
function stopSource() { live = false; gen++; if (stream) stream.getTracks().forEach(t => t.stop()); stream = null; video.srcObject = null; video.removeAttribute("src"); }
async function useCamera() {
  stopSource(); err("");
  try { stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false }); video.srcObject = stream; await video.play();
    $("empty").hidden = true; $("stage").classList.add("mirror"); $("stage").style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`; buttons(); return true; }
  catch (e) { err("Camera unavailable (" + e.name + "). Open this page in Edge or Chrome and allow the camera."); buttons(); return false; }
}
$("camBtn").onclick = useCamera;
// Read a whole video at about 12 frames a second so the full path of each repetition is kept.
async function scanVideo(file, kind) {
  stopSource(); err(""); busy = true; buttons();
  video.src = URL.createObjectURL(file); video.loop = false; $("empty").hidden = true; $("stage").classList.remove("mirror");
  try {
    await new Promise((ok, bad) => { video.onloadeddata = ok; video.onerror = () => bad(new Error("This video cannot be read.")); });
    $("stage").style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
    if (!isFinite(video.duration)) throw new Error("This video has no known length.");
    const length = Math.min(video.duration, 60), step = 1 / 12;
    for (let t = 0; t < length; t += step) {
      await new Promise(r => { video.onseeked = r; video.currentTime = t + 0.001; });
      await api(`/api/rep/scan?kind=${kind}&t=${Math.round(t * 1000)}`, { method: "POST", body: jpeg() });
      $("coach").textContent = `Reading the video… ${Math.round(t / length * 100)}%`;
    }
    const r = await api(`/api/rep/scan/finish?kind=${kind}`, { method: "POST" });
    if (kind === "reference") {
      showRef(r); const line = `I found ${r.rep_count} repetition${r.rep_count === 1 ? "" : "s"}. Now start live reps, or load a video of yourself.`;
      $("coach").textContent = line; speak(line);
    } else report(r);
  } catch (e) { err(e.message); $("coach").textContent = e.message; speak(e.message); }
  finally { video.onseeked = video.onloadeddata = video.onerror = null; busy = false; buttons(); }
}
$("refBtn").onclick = () => $("refFile").click(); $("attBtn").onclick = () => $("attFile").click();
$("refFile").onchange = () => { const f = $("refFile").files[0]; $("refFile").value = ""; if (f) scanVideo(f, "reference"); };
$("attFile").onchange = () => { const f = $("attFile").files[0]; $("attFile").value = ""; if (f) scanVideo(f, "attempt"); };
function report(r) {
  $("report").hidden = false; const t = $("table"); t.replaceChildren();
  const head = el("tr"); ["Rep", "Closeness", "What to change"].forEach(h => head.append(el("th", h))); t.append(head);
  r.reps.forEach(x => { const row = el("tr"); row.append(el("td", String(x.index)), el("td", x.score + "%"), el("td", x.cues.length ? x.cues.join("; ") : "Matches the reference.")); t.append(row); });
  const worst = r.reps.reduce((a, b) => (b.score < a.score ? b : a));
  const line = `I found ${r.reps.length} repetitions. Average ${r.average} percent. ` + (worst.cues.length ? `Weakest was repetition ${worst.index}: ${worst.cues[0].split(" (")[0]}.` : "All close to the reference.");
  $("coach").textContent = line; speak(line); showRep(worst);
}
function showRep(x) {
  $("score").textContent = x.score + "%";
  $("cues").replaceChildren(...(x.cues.length ? x.cues : ["Matches the reference."]).map(c => el("li", c)));
}
function bars(scores) { $("bars").replaceChildren(...scores.slice(-24).map(s => { const i = el("i"); i.style.height = Math.max(4, s) + "%"; if (s < 70) i.className = "low"; i.title = s + "%"; return i; })); }
const BONES = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[27,31],[28,32],[0,11],[0,12]];
function draw(p) {
  overlay.width = video.videoWidth; overlay.height = video.videoHeight; const c = overlay.getContext("2d");
  if (!p.length) return; const w = Math.max(3, overlay.width / 220), at = i => [p[i][0] * overlay.width, p[i][1] * overlay.height];
  c.lineWidth = w; c.strokeStyle = "#e4ff3a";
  BONES.forEach(([a, b]) => { if (p[a][2] < 0.5 || p[b][2] < 0.5) return; c.beginPath(); c.moveTo(...at(a)); c.lineTo(...at(b)); c.stroke(); });
  c.fillStyle = "#2430ff"; [...new Set(BONES.flat())].forEach(i => { if (p[i][2] >= 0.5) { c.beginPath(); c.arc(...at(i), w * 1.5, 0, 7); c.fill(); } });
}
async function advise() {
  thinking = true;
  try { const a = await api("/api/rep/advice", { method: "POST" }); if (live) { $("coach").textContent = a.say; speak(a.say); $("meta").textContent = `${a.source} · ${a.latency_ms} ms · ${a.sensor}`; } }
  catch (e) { $("meta").textContent = e.message; }
  thinking = false;
}
$("goBtn").onclick = async () => {
  beep(1, 1);
  if (live) { live = false; gen++; speechSynthesis.cancel(); buttons(); return; }
  await api("/api/rep/start", { method: "POST" }); $("count").textContent = "0"; $("bars").replaceChildren(); speak("Ready. Do your first repetition."); $("coach").textContent = "Ready. Do your first repetition.";
  live = true; buttons(); loop(++gen);
};
$("clearBtn").onclick = async () => { showRef(await api("/api/rep/reference", { method: "DELETE" })); live = false; buttons(); };
async function loop(my) {
  while (live && my === gen) {
    const began = performance.now();
    if (video.videoWidth) {
      try {
        const r = await api("/api/rep/frame", { method: "POST", body: jpeg() });
        if (my !== gen) return;
        draw(r.landmarks); $("count").textContent = r.rep_count; bars(r.scores);
        $("sched").textContent = `${r.scheduler.state === "rest" ? "Resting" : "Active"} · up to ${r.scheduler.target_hz} Hz · pose ran on ${r.pose_calls} of ${r.frames} frames`;
        $("context").textContent = r.context ? r.context.explanation : "";
        if (r.new_rep) { showRep(r.new_rep); beep(r.new_rep.score >= 85 ? 1320 : 440, 250); if (!thinking) advise(); }
      } catch (e) { err(e.message); await wait(1000); }
    }
    await wait(Math.max(5, 80 - (performance.now() - began)));
  }
}
(async () => {
  try {
    const h = await api("/api/health"); $("health").textContent = h.vlm_status === "ready" ? "Pose + Qwen ready" : "VLM " + h.vlm_status; $("health").classList.add(h.vlm_status === "ready" ? "ok" : "bad");
    showRef(await api("/api/rep/reference")); speechSynthesis.getVoices(); buttons();
  } catch (e) { err(e.message); }
})();
