const video = $("video"), overlay = $("overlay"), grab = document.createElement("canvas");
let scanning = false, held = 0, heldAt = 0, live = false, coaching = false, poses = [], stream = null, audio = null, lastAdvice = 0, thinking = false, gen = 0;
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
function started(mirror) {
  live = true; $("empty").hidden = true; $("stage").classList.toggle("mirror", mirror);
  $("stage").style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`; buttons(); loop(++gen);
}
function stopSource() { scanning = false; live = false; gen++; coaching = false; if (stream) stream.getTracks().forEach(t => t.stop()); stream = null; video.srcObject = null; video.removeAttribute("src"); }
async function useCamera() {
  stopSource(); err("");
  try { stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false }); video.srcObject = stream; await video.play(); started(true); return true; }
  catch (e) { err("Camera unavailable (" + e.name + "). Open this page in Edge or Chrome and allow the camera."); buttons(); return false; }
}
$("camBtn").onclick = useCamera;
$("fileBtn").onclick = () => $("file").click();
$("file").onchange = () => {
  const f = $("file").files[0]; if (!f) return; stopSource(); err("");
  video.src = URL.createObjectURL(f); video.loop = true; video.onloadeddata = async () => { video.onloadeddata = null; started(false); await scanVideo(); }; $("file").value = "";
};
function buttons() {
  $("capBtn").disabled = $("nowBtn").disabled = !live || coaching || scanning; $("goBtn").disabled = !poses.length || scanning;
  $("goBtn").textContent = coaching ? "Stop coaching" : "Start coaching"; $("hud").hidden = !coaching;
}
function showPoses(step = 0) {
  if (coaching) showTarget(step); else $("target").hidden = true;
  const box = $("poses"); box.replaceChildren();
  if (!poses.length) box.textContent = "None yet.";
  poses.forEach((p, i) => { const f = el("figure", null, coaching && i === step ? "on" : ""), img = el("img"); img.src = p.image; img.alt = "Target pose " + (i + 1); const x = el("button", "Remove"); x.disabled = coaching; x.onclick = async () => { poses = (await api("/api/coach/poses/" + i, { method: "DELETE" })).poses; showPoses(); buttons(); };
    f.append(img, el("figcaption", `Pose ${i + 1}`), x); box.append(f); });
}
async function capture() {
  try { poses = (await api("/api/coach/capture", { method: "POST" })).poses; showPoses(); beep(1320, 300); speak(`Pose ${poses.length} saved.`); err(""); }
  catch (e) { err(e.message); speak(e.message); }
  buttons();
}
$("nowBtn").onclick = capture;
// Step through the whole video once and let the server keep the distinct held poses.
async function scanVideo() {
  const my = gen; scanning = true; video.pause(); buttons(); err("");
  try {
    if (!isFinite(video.duration)) throw new Error("This video has no known length. Use Capture now instead.");
    const length = Math.min(video.duration, 120), step = Math.max(0.2, length / 300);
    for (let t = 0; t < length; t += step) {
      await new Promise(r => { video.onseeked = r; video.currentTime = t + 0.001; });
      if (my !== gen) return;
      await api(`/api/coach/scan?t=${Math.round(t * 1000)}`, { method: "POST", body: jpeg() });
      $("coach").textContent = `Reading your video… ${Math.round(t / length * 100)}%`;
    }
    poses = (await api("/api/coach/scan/finish", { method: "POST" })).poses;
    const line = poses.length === 1 ? "I found one pose. Press start coaching and hold it." : `I found ${poses.length} poses. Remove any you do not want, then press start coaching.`;
    $("coach").textContent = line; speak(line);
  } catch (e) { err(e.message); $("coach").textContent = e.message; }
  finally { video.onseeked = null; if (my === gen) { scanning = false; showPoses(); video.play(); buttons(); } }
}
$("capBtn").onclick = async () => {
  beep(1, 1); $("capBtn").disabled = true; speak("Get into your pose.");
  for (let n = 5; n > 0; n--) { $("countdown").hidden = false; $("countdown").textContent = n; beep(520, 90); await wait(1000); }
  $("countdown").hidden = true; await capture();
};
$("clearBtn").onclick = async () => { poses = (await api("/api/coach/poses", { method: "DELETE" })).poses; coaching = false; showPoses(); buttons(); };
$("goBtn").onclick = async () => {
  beep(1, 1);
  if (coaching) { coaching = false; speechSynthesis.cancel(); showPoses(); buttons(); return; }
  // Coaching always judges the person at the camera, never a loaded video.
  if (!stream && !(await useCamera())) return;
  $("goBtn").disabled = true; speak("Your turn. Step back and copy the picture.");
  showTarget(0);
  for (let n = 5; n > 0; n--) { $("countdown").hidden = false; $("countdown").textContent = n; beep(520, 90); await wait(1000); }
  $("countdown").hidden = true;
  await api("/api/coach/restart", { method: "POST" }); $("count").textContent = "0"; coaching = true; held = heldAt = 0; lastAdvice = performance.now() - 2000;
  showPoses(0); buttons();
};
function showTarget(step) { const t = $("target"); t.hidden = !poses[step]; if (poses[step]) t.src = poses[step].image; }
$("schedMode").onchange = () => api("/api/coach/scheduler?mode=" + $("schedMode").value, { method: "POST" }).catch(e => err(e.message));
$("fullBtn").onclick = () => document.fullscreenElement ? document.exitFullscreen() : $("wrap").requestFullscreen();
async function advise() {
  thinking = true; $("meta").textContent = "Qwen is looking…";
  try {
    const a = await api("/api/coach/advice", { method: "POST" });
    if (coaching) { $("coach").textContent = a.say; speak(a.say); $("pair").src = a.image; $("pair").hidden = false; $("meta").textContent = `${a.source} · ${a.latency_ms} ms · sensor: ${a.sensor}`; }
  } catch (e) { $("meta").textContent = e.message; }
  thinking = false; lastAdvice = performance.now();
}
const BONES = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[27,31],[28,32],[0,11],[0,12]];
function draw(p, good) {
  overlay.width = video.videoWidth; overlay.height = video.videoHeight; const c = overlay.getContext("2d");
  if (!p.length) return; const w = Math.max(3, overlay.width / 220), at = i => [p[i][0] * overlay.width, p[i][1] * overlay.height];
  c.lineWidth = w; c.strokeStyle = good ? "#18b86a" : "#e4ff3a";
  BONES.forEach(([a, b]) => { if (p[a][2] < 0.5 || p[b][2] < 0.5) return; c.beginPath(); c.moveTo(...at(a)); c.lineTo(...at(b)); c.stroke(); });
  c.fillStyle = "#2430ff"; [...new Set(BONES.flat())].forEach(i => { if (p[i][2] >= 0.5) { c.beginPath(); c.arc(...at(i), w * 1.5, 0, 7); c.fill(); } });
}
async function loop(my) {
  while (live && my === gen) {
    const began = performance.now();
    if (video.videoWidth && !scanning) {
      try {
        const r = await api("/api/coach/frame", { method: "POST", body: jpeg() });
        if (my !== gen) return;
        draw(r.landmarks, r.matched);
        $("sched").textContent = `${r.scheduler.state === "rest" ? "Resting" : "Active"} · up to ${r.scheduler.target_hz} Hz · pose ran on ${r.pose_calls} of ${r.frames} frames`;
        $("contextPanel").hidden = !r.context;
        if (r.context) { $("context").textContent = r.context.explanation + (r.context.observation ? " " + r.context.observation : ""); $("contextMeta").textContent = r.context.source ? r.context.source + (r.context.latency_ms ? ` · ${Math.round(r.context.latency_ms)} ms` : "") : ""; }
        $("score").textContent = r.closeness == null ? "—" : r.closeness + "%"; $("fill").style.width = (r.closeness || 0) + "%";
        const list = r.cues.length ? r.cues : [r.matched ? "Matching. Hold it." : poses.length ? "—" : `I see ${r.joints} of 9 body angles.`];
        $("cues").replaceChildren(...list.map(t => el("li", t)));
        $("say").hidden = !coaching;
        if (coaching) {
          $("say").textContent = r.matched ? "HOLD " + "●".repeat(Math.ceil(r.hold * 5)) : (r.cues[0] || "").split(" (")[0].toUpperCase();
          $("count").textContent = r.reps;
          // A single pose is a stretch: also show how long it has been held.
          const now = performance.now(); if (r.matched && heldAt) held += now - heldAt; heldAt = r.matched ? now : 0;
          if (poses.length === 1 && held) $("say").textContent += ` · held ${(held / 1000).toFixed(0)} s`;
          if (r.reached) { beep(1320, 300); speak(poses.length > 1 && r.step ? "Good. Next pose." : `Great. ${r.reps} done.`); showPoses(r.step); lastAdvice = performance.now(); }
          else if (!thinking && !speechSynthesis.speaking && performance.now() - lastAdvice > 3500) advise();
        }
      } catch (e) { err(e.message); await wait(1000); }
    }
    await wait(Math.max(5, 80 - (performance.now() - began)));
  }
}
(async () => {
  try {
    const h = await api("/api/health"); $("health").textContent = h.vlm_status === "ready" ? "Pose + Qwen ready" : "VLM " + h.vlm_status; $("health").classList.add(h.vlm_status === "ready" ? "ok" : "bad");
    await api("/api/coach/scheduler?mode=" + $("schedMode").value, { method: "POST" });
    poses = (await api("/api/coach/poses")).poses; showPoses(); buttons();
    speechSynthesis.getVoices();
  } catch (e) { err(e.message); }
})();
