const $ = id => document.getElementById(id);
function el(tag, text, cls) { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; }
function table(head, rows) {
  const t = el("table"), h = t.insertRow();
  head.forEach(x => h.appendChild(el("th", x)));
  rows.forEach(r => { const tr = t.insertRow(); r.forEach(x => tr.appendChild(el("td", x == null ? "Not measured" : String(x)))); });
  return t;
}
async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(typeof body.detail === "string" ? body.detail : "Request failed (" + r.status + ")"), { status: r.status });
  return body;
}
function renderEvidence(box, d) {
  box.replaceChildren();
  if (!d || d.status === "not_measured") { box.textContent = "Benchmark not run. No numbers to show."; return; }
  box.appendChild(el("p", `Status: ${d.status}. Measured on ${d.device ? d.device.cpu : "unknown device"}. Pose on CPU.`));
  box.appendChild(table(["Clip", "Mode", "Pose calls", "Process CPU s", "Reps found / hand count", "Usable coverage", "Pose p95 ms"],
    (d.summary || []).map(s => [s.input_id, s.mode, s.pose_calls, s.process_cpu_s, `${s.reps} / ${s.expected_reps == null ? "not annotated" : s.expected_reps}`, s.usable_coverage, s.latency_p95_ms])));
  (d.limitations || []).forEach(l => box.appendChild(el("p", "• " + l)));
}
function renderVlmEval(box, v) {
  box.replaceChildren();
  if (!v || !v.cases) { box.textContent = "VLM evaluation not measured."; return; }
  box.appendChild(el("p", `${v.model} — ${v.n} labelled images. VLM matched ${v.vlm_correct}/${v.n}; rule baseline matched ${v.baseline_correct}/${v.n}. Median VLM latency ${v.latency_ms_median} ms.`));
  box.appendChild(table(["Image", "Origin", "Hand label", "Rule baseline", "VLM", "VLM ms"],
    v.cases.map(c => [c.id, c.origin, c.label, c.baseline, c.vlm, c.latency_ms])));
}
