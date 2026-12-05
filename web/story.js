const sections = [...document.querySelectorAll("section")];
function sync() {
  const max = document.documentElement.scrollHeight - innerHeight;
  $("bar").style.transform = `scaleX(${max > 0 ? scrollY / max : 0})`;
  let cur = 0; sections.forEach((s, i) => { if (s.getBoundingClientRect().top < innerHeight * 0.5) cur = i; });
  $("chap").textContent = sections[cur].dataset.ch;
  $("prev").href = "#" + sections[Math.max(0, cur - 1)].id; $("next").href = "#" + sections[Math.min(sections.length - 1, cur + 1)].id;
}
addEventListener("scroll", sync, { passive: true }); addEventListener("resize", sync); sync();
addEventListener("keydown", e => {
  if (e.target.closest("a,button,input,select")) return;
  const i = sections.findIndex(s => s.getBoundingClientRect().top > -10 && s.getBoundingClientRect().top < innerHeight * 0.5);
  if (e.key === "ArrowRight" || e.key === "PageDown") sections[Math.min(sections.length - 1, Math.max(i, 0) + 1)].scrollIntoView();
  if (e.key === "ArrowLeft" || e.key === "PageUp") sections[Math.max(0, Math.max(i, 0) - 1)].scrollIntoView();
});
function fig(parent, value, label) { const d = el("div", null, "fig"); d.append(el("b", value == null ? "Not measured" : String(value)), el("small", label)); parent.append(d); }
(async () => {
  let health = null, res = null;
  try { health = await api("/api/health"); } catch (e) { /* shown below */ }
  try { res = await api("/api/results"); } catch (e) { /* shown below */ }
  const vlmOk = res && res.vlm_eval && res.vlm_eval.cases;
  $("vlmState").textContent = health ? (health.vlm_status === "ready" ? `${health.vlm_model} serving locally` : `status: ${health.vlm_status}`) : "server not reachable";
  $("vlmClose").textContent = vlmOk ? `Local VLM: ${res.vlm_eval.model} via ${res.vlm_eval.runtime}, ${res.vlm_eval.n} labelled framing images evaluated.` : "Local VLM: no evaluation recorded.";
  const box = $("evidence"); box.replaceChildren();
  if (!res || res.status === "not_measured") { box.textContent = "Benchmark not measured."; $("failText").textContent = "No failure-case measurement is available yet."; return; }
  box.append(el("p", `Pose: ${res.model.name}, on ${res.device.cpu}. ${res.device.note}`, "note"));
  const figs = el("div", null, "figs"); box.append(figs);
  const total = c => res.comparisons.find(x => x.input_id === c);
  const long = total("long_after_reference"), ants = total("ants_no_person");
  fig(figs, long ? `${long.rep_count_fixed}/${long.expected_reps}` : null, "reps found, fixed · long clip");
  fig(figs, long ? `${long.rep_count_adaptive}/${long.expected_reps}` : null, "reps found, adaptive · long clip");
  fig(figs, ants ? ants.pose_calls_reduction_pct + "%" : null, "fewer pose calls · no-person clip");
  fig(figs, long ? long.pose_calls_reduction_pct + "%" : null, "fewer pose calls · continuous reps");
  renderEvidence(box, res);
  const v = res.vlm_eval; const vbox = el("div"); box.append(el("p", "Framing check: local VLM against a deterministic rule baseline on the same labelled images.", "note"), vbox); renderVlmEval(vbox, v);
  const c = res.vlm_contention;
  if (c && c.pose_latency_p95_ms_vlm_active != null) box.append(el("p", `Pose latency p95 with VLM idle ${c.pose_latency_p95_ms_idle} ms, with VLM requests back to back ${c.pose_latency_p95_ms_vlm_active} ms (n=1 run each; reps ${c.reps_vlm_active}/${c.expected_reps}). VLM median ${c.vlm_latency_ms_median} ms over ${c.vlm_requests_during_run} requests, GPU memory peak ${c.gpu_mem_mib_max} MiB (whole GPU).`, "note"));
  const ant = res.summary.filter(s => s.input_id === "ants_no_person");
  $("failText").textContent = ant.length ? `Tested on a clip with no person in view: ${ant.map(s => `${s.mode} found ${s.reps} repetitions and usable coverage ${s.usable_coverage}`).join("; ")}. Expected 0 and no assessment.` : "No failure-case measurement is available yet.";
})();
