(() => {
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const state = { view: "streams", selected: null, creating: true, sessions: [], media: [], renders: [], config: null, hist: {}, hls: null, playerKey: "", lastErr: "" };

// ---------------------------------------------------------------- api
const getKey = () => localStorage.getItem("vl_key") || "";
function promptKey() {
  const k = window.prompt("This server requires an API key:", getKey());
  if (k !== null) { localStorage.setItem("vl_key", k.trim()); location.reload(); }
}
function fmtErr(d) {
  if (!d) return "Request failed";
  if (typeof d === "string") return d;
  if (Array.isArray(d)) return d.map((e) => `${(e.loc || []).slice(1).join(".")}: ${e.msg}`).join("; ");
  return JSON.stringify(d);
}
async function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  if (getKey()) headers.Authorization = "Bearer " + getKey();
  let body = opts.body;
  if (opts.json !== undefined) { headers["Content-Type"] = "application/json"; body = JSON.stringify(opts.json); }
  const r = await fetch(path, { method: opts.method || "GET", headers, body });
  if (r.status === 401) { promptKey(); throw new Error("API key required"); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(fmtErr(data.detail) || r.statusText);
  return data;
}
function toast(msg, err = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast" + (err ? " err" : ""); t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), err ? 7000 : 3500);
}
const run = (fn) => async (...a) => { try { await fn(...a); } catch (e) { toast(e.message, true); } };

// ---------------------------------------------------------------- helpers
function tally(s) {
  const h = (s.stats || {}).health;
  if (s.status === "running" && h === "healthy") return { cls: "live", label: "On air" };
  if (s.status === "running") return { cls: "warn", label: h ? h.replace(/_/g, " ") : "Running" };
  if (["starting", "restarting"].includes(s.status)) return { cls: "warn", label: s.status };
  if (s.status === "failed") return { cls: "", label: "Failed" };
  return { cls: "", label: s.status === "ended" ? "Ended" : "Off air" };
}
function uptime(s) {
  const u = (s.stats || {}).uptime_s; if (u == null || s.status !== "running") return "--:--:--";
  const t = Math.floor(u); return [t / 3600, (t / 60) % 60, t % 60].map((v) => String(Math.floor(v)).padStart(2, "0")).join(":");
}
const num = (v, d = 0) => (typeof v === "number" ? v.toFixed(d) : "-");
function spark(canvas, data, color, floor, ceil) {
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const c = canvas.getContext("2d"); c.scale(dpr, dpr); c.clearRect(0, 0, w, h);
  if (data.length < 2) return;
  const lo = floor ?? Math.min(...data), hi = Math.max(ceil ?? Math.max(...data), lo + 1e-6);
  c.strokeStyle = color; c.lineWidth = 1.6; c.beginPath();
  data.forEach((v, i) => { const x = (i / (data.length - 1)) * w, y = h - 3 - ((v - lo) / (hi - lo)) * (h - 6); i ? c.lineTo(x, y) : c.moveTo(x, y); });
  c.stroke();
}
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

// ---------------------------------------------------------------- rail
function renderRail() {
  const ul = $("#channel-list"); ul.innerHTML = "";
  $("#channel-empty").hidden = state.sessions.length > 0;
  for (const s of state.sessions) {
    const t = tally(s), li = document.createElement("li");
    li.className = "channel" + (state.selected === s.id && !state.creating ? " is-selected" : "");
    li.tabIndex = 0; li.dataset.id = s.id;
    li.innerHTML = `<span class="lamp ${t.cls}"></span><span><b>${esc(s.name)}</b><small>${esc(t.label)}</small></span><small>${uptime(s)}</small>`;
    ul.appendChild(li);
  }
}
$("#channel-list").addEventListener("click", (e) => { const li = e.target.closest(".channel"); if (li) select(li.dataset.id); });
$("#channel-list").addEventListener("keydown", (e) => { if (e.key === "Enter") { const li = e.target.closest(".channel"); if (li) select(li.dataset.id); } });
$("#new-btn").onclick = () => { state.view = "streams"; state.creating = true; state.selected = null; setTabs(); renderStage(true); renderRail(); };
function select(id) { state.view = "streams"; state.selected = id; state.creating = false; setTabs(); renderStage(true); renderRail(); }
function setTabs() { document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("is-active", b.dataset.view === state.view)); }
document.querySelectorAll(".tab").forEach((b) => (b.onclick = () => { state.view = b.dataset.view; setTabs(); renderStage(true); }));

// ---------------------------------------------------------------- stage
function renderStage(force) {
  destroyPlayer();
  if (state.view === "library") return renderLibrary();
  if (state.creating || !state.sessions.find((s) => s.id === state.selected)) return renderForm();
  renderSession();
}

// ---- session view
function renderSession() {
  const s = state.sessions.find((x) => x.id === state.selected);
  $("#stage").innerHTML = `
    <div class="head"><div><h1>${esc(s.name)}</h1><span class="muted" id="sv-sub"></span></div>
      <div class="actions"><button class="ghost" id="sv-toggle"></button><button class="danger" id="sv-remove">Remove</button></div></div>
    <div class="deck">
      <div class="monitor" id="sv-mon"><div class="bar"><span id="sv-tally"></span><span id="sv-time"></span></div>
        <div class="screen" id="sv-screen"></div></div>
      <div>
        <div class="grid" id="sv-stats"></div>
        <div class="alerts" id="sv-alerts"></div>
        <div class="charts">
          <div class="chart"><span>Output fps</span><canvas class="spark" id="c-fps"></canvas></div>
          <div class="chart"><span>Reframe time p95 (ms)</span><canvas class="spark" id="c-proc"></canvas></div>
          <div class="chart"><span>Glass latency (ms)</span><canvas class="spark" id="c-lat"></canvas></div>
        </div>
        <h3>Playback</h3><div id="sv-urls"></div>
        <details><summary>Logs</summary><pre class="log" id="sv-log">Loading...</pre></details>
      </div></div>`;
  $("#sv-toggle").onclick = run(async () => {
    const cur = state.sessions.find((x) => x.id === state.selected);
    await api(`/api/sessions/${cur.id}/${cur.desired === "running" && !["ended", "failed", "stopped"].includes(cur.status) ? "stop" : "start"}`, { method: "POST" }); await refresh();
  });
  $("#sv-remove").onclick = run(async () => {
    if (!confirm("Remove this stream? Playback will stop.")) return;
    await api(`/api/sessions/${state.selected}`, { method: "DELETE" });
    state.selected = null; state.creating = true; await refresh(); renderStage(true);
  });
  updateSession();
}
function destroyPlayer() { if (state.hls) { state.hls.destroy(); state.hls = null; } state.playerKey = ""; }
function attachPlayer(s) {
  const host = $("#sv-screen"); if (!host) return;
  const active = ["running", "restarting", "starting"].includes(s.status);
  const pb = s.playback || {};
  const key = active ? s.id + (pb.hls || "") + (pb.iframe || "") : "";
  if (key === state.playerKey) return;
  destroyPlayer(); state.playerKey = key;
  if (!active) { host.innerHTML = `<div class="empty">Stream is not running.</div>`; return; }
  if (pb.iframe) { host.innerHTML = `<iframe src="${esc(pb.iframe)}" allow="autoplay; fullscreen" title="Cloudflare player"></iframe>`; return; }
  if (!pb.hls) { host.innerHTML = `<div class="empty">Pushed to your RTMP destination.<br>No preview URL is available for this sink.</div>`; return; }
  host.innerHTML = `<video muted autoplay playsinline controls></video>`;
  const v = $("video", host);
  if (window.Hls && Hls.isSupported()) {
    const h = new Hls({ liveSyncDurationCount: 2, liveMaxLatencyDurationCount: 5, manifestLoadingMaxRetry: 60, manifestLoadingRetryDelay: 1000, levelLoadingMaxRetry: 60 });
    state.hls = h; h.loadSource(pb.hls); h.attachMedia(v);
    h.on(Hls.Events.ERROR, (_, d) => { if (d.fatal) { setTimeout(() => { state.playerKey = ""; attachPlayer(s); }, 2000); } });
  } else v.src = pb.hls;
}
function updateSession() {
  const s = state.sessions.find((x) => x.id === state.selected); if (!s || !$("#sv-mon")) return;
  const st = s.stats || {}, t = tally(s);
  $("#sv-mon").className = "monitor " + t.cls;
  $("#sv-tally").textContent = t.label;
  $("#sv-time").textContent = uptime(s);
  $("#sv-sub").textContent = `${s.status}${s.restarts ? ` · ${s.restarts} worker restarts` : ""}${st.active_source ? ` · source: ${st.active_source}` : ""}`;
  const running = s.desired === "running" && !["ended", "failed", "stopped"].includes(s.status);
  $("#sv-toggle").textContent = running ? "Stop stream" : "Start stream";
  const tgt = st.fps || 30, cell = (label, val, cls = "") => `<div class="stat ${cls}"><span>${label}</span><b>${val}</b></div>`;
  $("#sv-stats").innerHTML =
    cell("Health", esc((st.health || "-").replace(/_/g, " ")), st.health === "healthy" ? "" : st.health ? "warn" : "") +
    cell("Output fps", `${num(st.fps_out, 1)} / ${tgt}`, st.fps_out < tgt * 0.9 ? "bad" : "") +
    cell("Ingest fps", num(st.fps_in, 1)) + cell("Latency", `${num(st.latency_ms)} ms`) +
    cell("Reframe p95", `${num(st.p95_process_ms)} ms`, st.p95_process_ms > 80 ? "warn" : "") +
    cell("Repeated frames", st.frames_repeated ?? "-") + cell("Dropped (late/in/proc)", `${st.frames_dropped_late ?? 0}/${st.frames_dropped_input ?? 0}/${st.frames_dropped_processing ?? 0}`) +
    cell("Source stalls", st.source_stalls ?? 0, st.source_stalls ? "warn" : "") + cell("Ingest restarts", st.ingest_restarts ?? 0) +
    cell("Encoder restarts", st.output_restarts ?? 0, st.output_restarts ? "warn" : "") + cell("Failovers", st.failovers ?? 0) +
    cell("CPU / RAM", `${num(st.cpu_percent)}% / ${num(st.rss_mb)} MB`);
  const active = (st.alerts || []).map((a) => `<div class="alert ${["failover"].includes(a) ? "warn" : ""}"><b>${esc(a.replace(/_/g, " "))}</b></div>`);
  if (s.error) active.push(`<div class="alert">${esc(s.error)}</div>`);
  $("#sv-alerts").innerHTML = active.join("");
  const h = state.hist[s.id] || { fps: [], proc: [], lat: [] };
  spark($("#c-fps"), h.fps, css("--ok"), 0, tgt + 5); spark($("#c-proc"), h.proc, css("--amber"), 0); spark($("#c-lat"), h.lat, css("--slate"), 0);
  const pb = s.playback || {}, urls = [["HLS", pb.hls], ["Embed (iframe)", pb.iframe], ["DASH", pb.dash]].filter((u) => u[1]);
  $("#sv-urls").innerHTML = urls.length ? urls.map(([l, u]) => `<div class="urlrow"><input type="text" readonly value="${esc(new URL(u, location.href).href)}" aria-label="${l} URL"><button class="ghost" data-copy="${esc(new URL(u, location.href).href)}">Copy ${l}</button></div>`).join("") : `<p class="muted">No public playback URL for this destination.</p>`;
  attachPlayer(s);
}
$("#stage").addEventListener("click", (e) => { const b = e.target.closest("[data-copy]"); if (b) { navigator.clipboard.writeText(b.dataset.copy).then(() => toast("Copied")); } });
document.addEventListener("toggle", async (e) => {
  if (e.target.tagName === "DETAILS" && e.target.open && $("#sv-log") && state.selected) {
    const d = await api(`/api/sessions/${state.selected}?logs=true`).catch(() => null); if (d) $("#sv-log").textContent = (d.logs || []).join("\n") || "(no log lines yet)";
  }
}, true);

// ---- form
function renderForm() {
  const cfg = state.config || { sinks: ["hls_local"], target_widths: [360, 540, 720, 1080], max_upload_mb: 2048 };
  const mediaOpts = state.media.filter((m) => m.kind !== undefined).map((m) => `<option value="${esc(m.id)}">${esc(m.filename)} (${m.kind})</option>`).join("");
  const sinks = { hls_local: "Local preview (HLS served by this app)", cloudflare: "Cloudflare Stream", rtmp: "Any RTMP/RTMPS server" };
  $("#stage").innerHTML = `
  <div class="head"><h1>New stream</h1><span class="muted">Turn a wide feed into a vertical live stream.</span></div>
  <form class="setup" id="setup" autocomplete="off">
    <fieldset><legend>Source</legend>
      <div class="row"><label>Source type<select id="f-stype"><option value="test_pattern">Test pattern (no setup needed)</option><option value="url">Live URL (RTMP, SRT, HLS, RTSP)</option><option value="media">File from library</option></select></label>
        <label>Stream name<input type="text" id="f-name" value="Match night" maxlength="80"></label></div>
      <div class="row" id="f-url-row" hidden><label>Primary URL<input type="text" id="f-url" placeholder="srt://encoder.example.com:9000?mode=caller"></label>
        <label>Backup URL (optional)<input type="text" id="f-url2" placeholder="rtmp://backup.example.com/live/key"></label></div>
      <div class="row" id="f-media-row" hidden><label>Library file<select id="f-media">${mediaOpts || "<option value=''>No files yet</option>"}</select></label>
        <label>Upload a new file<input type="file" id="f-upload" accept="video/*,.mkv,.ts,.mxf"></label></div>
      <div class="row" id="f-loop-row" hidden><label class="check"><input type="checkbox" id="f-loop" checked>Loop the file</label></div>
      <p class="hint" id="f-up-note"></p></fieldset>
    <fieldset><legend>Destination</legend>
      <div class="row"><label>Send to<select id="f-sink">${(cfg.sinks || []).map((k) => `<option value="${k}">${sinks[k] || k}</option>`).join("")}</select></label>
        <label id="f-chan-wrap" hidden>Cloudflare channel name<input type="text" id="f-chan" placeholder="same as stream name"></label></div>
      <div class="row" id="f-rtmp-row" hidden><label>RTMP(S) URL<input type="text" id="f-rtmp" placeholder="rtmps://live.example.com:443/app"></label>
        <label>Stream key<input type="password" id="f-key"></label></div>
      <p class="hint">Credentials for Cloudflare live on the server (environment variables); they are never entered or stored in the browser.</p></fieldset>
    <fieldset><legend>Framing</legend>
      <div class="row"><label>Output size<select id="f-w">${(cfg.target_widths || [540]).map((w) => `<option value="${w}" ${w === 540 ? "selected" : ""}>${w} x ${Math.round((w * 16) / 9 / 2) * 2}</option>`).join("")}</select></label>
        <label>Content<select id="f-profile"><option value="auto">Sports - auto detect</option><option value="soccer">Soccer</option><option value="basketball">Basketball</option><option value="cricket">Cricket</option></select></label>
        <label>Mode<select id="f-mode"><option value="sports">Follow the action (ball + motion)</option><option value="single">Follow the action (motion only)</option><option value="panel">News panel (faces)</option><option value="passthrough">Fill frame only (already vertical)</option></select></label></div>
      <div class="row"><label class="check"><input type="checkbox" id="f-overlay" checked>Keep scoreboard / lower-third bars</label>
        <label class="check"><input type="checkbox" id="f-bottom" checked>Keep the bottom bar</label></div></fieldset>
    <fieldset><legend>Timing and quality</legend>
      <div class="row"><label><span>Playout delay: <b id="f-delay-v">0.4</b> s</span><input type="range" id="f-delay" min="0" max="2" step="0.1" value="0.4"></label>
        <label>Bitrate (kbps)<input type="number" id="f-br" value="3500" min="500" max="12000" step="100"></label>
        <label>Frame rate<select id="f-fps"><option value="">30 (default)</option><option>25</option><option>30</option><option>50</option><option>60</option></select></label></div>
      <p class="hint">A small delay lets the tracker settle and keeps picture and sound locked. Use 0.2 to 0.5 s for sport, more for talk shows.</p>
      <div class="row"><label class="check"><input type="checkbox" id="f-loud">Even out loudness</label>
        <label>Stop automatically after (minutes, 0 = never)<input type="number" id="f-max" value="0" min="0" max="10080"></label></div>
      <details><summary>Camera tuning</summary><div class="row">
        <label>Smoothness<input type="number" id="f-smooth" value="0.975" min="0.9" max="0.995" step="0.005"></label>
        <label>Analysis stride<input type="number" id="f-stride" value="6" min="1" max="10"></label>
        <label>Deadzone<input type="number" id="f-dead" value="0.05" min="0.02" max="0.1" step="0.01"></label>
        <label>Max pan<input type="number" id="f-pan" value="0.012" min="0.005" max="0.03" step="0.001"></label></div></details></fieldset>
    <div><button class="primary" id="f-go" type="submit">Go live</button></div>
  </form>`;
  const sync = () => {
    const st = $("#f-stype").value, sk = $("#f-sink").value;
    $("#f-url-row").hidden = st !== "url"; $("#f-media-row").hidden = st !== "media"; $("#f-loop-row").hidden = st !== "media";
    $("#f-chan-wrap").hidden = sk !== "cloudflare"; $("#f-rtmp-row").hidden = sk !== "rtmp";
  };
  ["f-stype", "f-sink"].forEach((id) => ($("#" + id).onchange = sync)); sync();
  $("#f-delay").oninput = (e) => ($("#f-delay-v").textContent = e.target.value);
  $("#f-upload").onchange = run(async (e) => {
    const f = e.target.files[0]; if (!f) return;
    $("#f-up-note").textContent = "Uploading 0%...";
    const meta = await uploadFile(f, (p) => ($("#f-up-note").textContent = `Uploading ${p}%...`));
    await loadMedia(); renderForm(); $("#f-stype").value = "media"; sync(); $("#f-media").value = meta.id; $("#f-up-note").textContent = `Uploaded ${meta.filename}.`;
  });
  $("#setup").onsubmit = run(async (e) => { e.preventDefault(); await goLive(); });
}
async function goLive() {
  const v = (id) => $("#" + id).value, ck = (id) => $("#" + id).checked, st = v("f-stype"), sk = v("f-sink"), mode = v("f-mode");
  const sources = [];
  if (st === "test_pattern") sources.push({ kind: "test_pattern" });
  else if (st === "url") { if (!v("f-url").trim()) throw new Error("Enter a source URL"); sources.push({ kind: "url", url: v("f-url").trim() }); if (v("f-url2").trim()) sources.push({ kind: "url", url: v("f-url2").trim() }); }
  else { if (!v("f-media")) throw new Error("Choose or upload a file first"); sources.push({ kind: "media", id: v("f-media") }); }
  const sink = { type: sk }; if (sk === "cloudflare" && v("f-chan").trim()) sink.channel = v("f-chan").trim();
  if (sk === "rtmp") { sink.url = v("f-rtmp").trim(); if (v("f-key")) sink.stream_key = v("f-key"); }
  const body = { name: v("f-name").trim() || "stream", sources, sink, loop: ck("f-loop"),
    reframe: { target_width: +v("f-w"), sport_profile: v("f-profile"), ball_tracking: mode === "sports", panel_mode: mode === "panel", passthrough: mode === "passthrough",
      overlay_composite: ck("f-overlay"), preserve_bottom_overlay: ck("f-bottom"), smooth_strength: +v("f-smooth"), analysis_stride: +v("f-stride"), deadzone_ratio: +v("f-dead"), max_pan_ratio: +v("f-pan") },
    delay_seconds: +v("f-delay"), bitrate_kbps: +v("f-br"), output_fps: v("f-fps") ? +v("f-fps") : null, normalize_loudness: ck("f-loud"), max_runtime_seconds: Math.round(+v("f-max") * 60) };
  $("#f-go").disabled = true;
  try { const s = await api("/api/sessions", { method: "POST", json: body }); await refresh(); select(s.id); toast("Stream starting"); }
  finally { const b = $("#f-go"); if (b) b.disabled = false; }
}
function uploadFile(file, onprogress) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest(); x.open("POST", "/api/uploads?filename=" + encodeURIComponent(file.name));
    if (getKey()) x.setRequestHeader("Authorization", "Bearer " + getKey());
    x.upload.onprogress = (e) => e.lengthComputable && onprogress(Math.round((e.loaded / e.total) * 100));
    x.onload = () => { let d = {}; try { d = JSON.parse(x.responseText); } catch (_) {} x.status < 300 ? resolve(d) : reject(new Error(fmtErr(d.detail) || "Upload failed")); };
    x.onerror = () => reject(new Error("Upload failed")); x.send(file);
  });
}

// ---- library
function renderLibrary() {
  const rows = state.media.map((m) => `<tr><td>${esc(m.filename)}</td><td>${esc(m.kind)}</td><td>${m.probe ? `${m.probe.width}x${m.probe.height} @ ${num(m.probe.fps, 1)}` : "-"}</td><td>${num((m.size || 0) / 1048576, 1)} MB</td>
    <td>${m.kind === "master" ? `<a href="#" data-dl="${esc(m.id)}">Download</a> · ` : `<a href="#" data-render="${esc(m.id)}">Make vertical master</a> · `}<a href="#" data-del="${esc(m.id)}">Delete</a></td></tr>`).join("");
  const jobs = state.renders.filter((r) => ["starting", "running"].includes(r.status)).map((r) => `<tr><td colspan="5">Rendering <progress max="1" value="${r.progress}"></progress> ${Math.round(r.progress * 100)}% <span class="muted">${num((r.stats || {}).fps, 1)} fps</span></td></tr>`).join("");
  const failed = state.renders.filter((r) => r.status === "failed").slice(0, 2).map((r) => `<div class="alert">${esc(r.error || "Render failed")}</div>`).join("");
  $("#stage").innerHTML = `<div class="head"><h1>Library</h1><div class="actions"><label class="ghost" style="cursor:pointer">Upload video<input type="file" id="lib-up" hidden accept="video/*,.mkv,.ts,.mxf"></label></div></div>
    <p class="muted">Uploads are kept for a limited time, then removed automatically. A vertical master is a finished 9:16 file you can stream later as a loop.</p>${failed}
    <table><thead><tr><th>File</th><th>Type</th><th>Video</th><th>Size</th><th>Actions</th></tr></thead><tbody>${jobs}${rows || `<tr><td colspan="5" class="muted">Nothing here yet. Upload a video to start.</td></tr>`}</tbody></table>`;
  $("#lib-up").onchange = run(async (e) => { const f = e.target.files[0]; if (!f) return; toast("Uploading..."); await uploadFile(f, () => {}); await loadMedia(); renderLibrary(); toast("Uploaded"); });
}
$("#stage").addEventListener("click", run(async (e) => {
  const a = e.target.closest("[data-render],[data-del],[data-dl]"); if (!a) return; e.preventDefault();
  if (a.dataset.render) { await api("/api/renders", { method: "POST", json: { source: { kind: "media", id: a.dataset.render }, reframe: { target_width: 540 } } }); toast("Render started"); await refresh(); }
  if (a.dataset.del) { if (confirm("Delete this file?")) { await api("/api/media/" + a.dataset.del, { method: "DELETE" }); await loadMedia(); renderLibrary(); } }
  if (a.dataset.dl) {
    const r = await fetch(`/api/media/${a.dataset.dl}/download`, { headers: getKey() ? { Authorization: "Bearer " + getKey() } : {} }); if (!r.ok) throw new Error("Download failed");
    const url = URL.createObjectURL(await r.blob()), l = document.createElement("a"); l.href = url; l.download = "vertical.mp4"; l.click(); URL.revokeObjectURL(url);
  }
}));

// ---------------------------------------------------------------- polling
async function loadMedia() { state.media = await api("/api/media"); }
async function refresh() {
  try {
    state.sessions = await api("/api/sessions");
    state.renders = await api("/api/renders");
    if (state.view === "library") await loadMedia();
    for (const s of state.sessions) {
      const st = s.stats || {}, h = (state.hist[s.id] ||= { fps: [], proc: [], lat: [] });
      if (s.status === "running" && st.fps_out != null) { h.fps.push(st.fps_out); h.proc.push(st.p95_process_ms || 0); h.lat.push(st.latency_ms || 0); for (const k in h) if (h[k].length > 120) h[k].shift(); }
    }
    $("#server-note").textContent = ""; state.lastErr = "";
  } catch (e) { $("#server-note").textContent = "Server unreachable"; return; }
  renderRail();
  if (state.view === "library") { if (state.renders.some((r) => ["starting", "running"].includes(r.status)) || !$("#lib-up")) renderLibrary(); }
  else if (!state.creating && state.sessions.find((s) => s.id === state.selected)) { if ($("#sv-mon")) updateSession(); else renderSession(); }
  else if (!state.creating) { state.creating = true; renderForm(); }
}
(async () => {
  try { state.config = await api("/api/config"); $("#key-btn").hidden = !state.config.auth_required; } catch (_) {}
  $("#key-btn").onclick = promptKey;
  try { await loadMedia(); } catch (_) {}
  await refresh();
  if (state.sessions.length && state.creating) select(state.sessions[0].id); else renderStage(true);
  setInterval(refresh, 1500);
})();
})();
