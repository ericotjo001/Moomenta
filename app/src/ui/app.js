// Moomenta web UI. Talks only to the local Moomenta program (same address).
"use strict";
const $ = (id) => document.getElementById(id);
let S = null, since = 0, searchMode = "ask";

async function api(path, body) {
  const r = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "X-Moomenta": "1", "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const j = await r.json().catch(() => ({ error: "bad reply" }));
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}
function toast(msg) {
  const t = $("toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), 3500);
}
async function act(path, body, okMsg) {
  try { const r = await api(path, body); if (okMsg) toast(okMsg); poll(); return r; }
  catch (e) { toast(e.message); return null; }
}
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
function human(b) {
  if (b == null) return "–";
  const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0;
  while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return (i ? b.toFixed(1) : b) + " " + u[i];
}
function big(n) {
  if (n == null) return "–";
  if (n >= 1e12) return (n / 1e12).toFixed(2) + " trillion";
  if (n >= 1e9) return (n / 1e9).toFixed(2) + " billion";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + " million";
  return n.toLocaleString();
}
const validName = (n) => /^[A-Za-z0-9_-]{1,24}$/.test(n);

// ---------- navigation ----------
let tab = "chat";
function show(t) {
  tab = t;
  document.querySelectorAll("#nav button").forEach((b) => b.classList.toggle("active", b.dataset.tab === t));
  render();
}
document.querySelectorAll("#nav button").forEach((b) => (b.onclick = () => show(b.dataset.tab)));

// ---------- state polling ----------
async function poll() {
  try {
    const s = await api("/api/state?since=" + since);
    S = s;
    for (const [i, line] of s.logs) { if (i <= since) continue; addLog(line); since = i; } // two polls can overlap
    render();
  } catch (e) { $("busyText").textContent = "Disconnected"; }
}
function addLog(line) {
  const box = $("log"), stick = box.scrollTop + box.clientHeight >= box.scrollHeight - 30;
  const d = el("div", /error|failed|cannot|not reach/i.test(line) ? "err" : "", line);
  box.appendChild(d);
  while (box.childElementCount > 800) box.firstChild.remove();
  if (stick) box.scrollTop = box.scrollHeight;
}
$("clearLog").onclick = () => ($("log").innerHTML = "");

function render() {
  if (!S) return;
  const m = S.model, busy = S.busy;
  $("ver").textContent = `${S.app.version} · ${S.app.label}`;
  document.title = m ? `Moomenta — ${m.name}` : "Moomenta";
  $("busyPill").classList.toggle("busy", !!busy);
  $("busyText").textContent = busy ? busy[0].toUpperCase() + busy.slice(1) + "…" : "Idle";
  $("stopBtn").hidden = !busy || busy === "loading model" || busy === "opening environment";

  // model selector
  const sel = $("modelSel"), want = ["", ...S.models].join("|");
  if (sel.dataset.k !== want) {
    sel.innerHTML = ""; sel.dataset.k = want;
    sel.appendChild(new Option(S.models.length ? "Load a model…" : "No models yet", ""));
    S.models.forEach((n) => sel.appendChild(new Option(n, n)));
  }
  sel.value = m && S.models.includes(m.name) ? m.name : "";
  sel.disabled = !!busy;

  // size pickers (filled once)
  document.querySelectorAll(".sizeSel").forEach((sel) => {
    if (sel.options.length) return;
    S.sizes.forEach((z) => sel.appendChild(new Option(z.label, z.key)));
    sel.value = "medium";
  });
  $("resetBtn").disabled = !!busy;
  renderProgress();

  // welcome (first run, no models at all) vs tabs
  const noModel = !m && !busy, firstRun = noModel && !S.models.length;
  $("welcome").hidden = !firstRun;
  document.querySelectorAll("main > section.tab:not(#welcome)").forEach((s) => (s.hidden = firstRun || s.id !== "tab-" + tab));
  if (firstRun) renderWelcome();
  // one job at a time, but the model stays usable while it runs (chat, search, builds)
  document.querySelectorAll("#trainBuildBtn,#learnBtn,#teachBtn,#seedBtn,#drillBtn,#practBtn,#quizBtn,#envUse,#defaultEnvBtn,#welcomeCreate")
    .forEach((b) => (b.disabled = !!busy));
  const ready = !!m && busy !== "loading model" && busy !== "resetting";
  $("chatSend").disabled = $("chatIn").disabled = $("newChat").disabled = !ready;
  const cur = m ? m.name : "";
  if (render.model !== cur) { render.model = cur; $("msgs").innerHTML = '<div class="empty" id="chatEmpty"></div>'; }
  const empty = $("chatEmpty");
  if (empty) empty.textContent = ready ? "Say hello. Moomenta answers with its own model only and remembers this conversation (about 800 words) — New conversation starts over."
    : busy === "loading model" ? "Opening the model…" : "Choose a model";
  $("chatIn").placeholder = ready ? (busy ? `Type a message… (it keeps ${busy} meanwhile)` : "Type a message…") : "Choose a model first";
  const r = S.resume;
  $("resumeBar").hidden = !r || !m;
  if (r && m) $("resumeText").textContent = r.total
    ? `Unfinished: ${r.label}, ${r.done} of ${r.total} rounds done (saved). Pick up where it stopped?`
    : `It was ${r.label} when Moomenta closed. Continue?`;

  if (tab === "blobs") Blobs.init();
  if (tab === "env") renderEnv();
  if (tab === "teach") renderTeach();
  if (tab === "status") renderStatus();
  if (tab === "settings") fillSettings();
}

function renderWelcome() {
  const n = $("welcomeName").value.trim();
  $("welcomeEnv").textContent = `ws/${n || "<name>"}-env`;
  const list = $("welcomeList");
  if (list.dataset.k === S.models.join("|")) return;
  list.dataset.k = S.models.join("|"); list.innerHTML = "";
  if (!S.models.length) return;
  list.appendChild(el("h2", "", "Or open one you made before"));
  const l = el("div", "list"); list.appendChild(l);
  S.models.forEach((name) => {
    const it = el("div", "item click"); it.append(el("b", "", name), el("small", "", "open →"));
    it.onclick = () => act("/api/model", { name, new: false }, "Loading " + name + "…");
    l.appendChild(it);
  });
}
$("welcomeName").oninput = () => S && renderWelcome();
$("welcomeCreate").onclick = () => createModel($("welcomeName").value.trim(), $("welcomeSize").value);
$("welcomeName").onkeydown = (e) => e.key === "Enter" && createModel($("welcomeName").value.trim(), $("welcomeSize").value);

function createModel(name, size) {
  if (!validName(name)) return toast("Use 1–24 letters, digits, - or _");
  act("/api/model", { name, new: true, size }, `Creating ${name} with environment ws/${name}-env…`);
}
$("newModelBtn").onclick = () => { $("newName").value = ""; $("newDlg").showModal(); };
$("newDlg").addEventListener("close", () => { if ($("newDlg").returnValue === "ok") createModel($("newName").value.trim(), $("newSize").value); });
$("modelSel").onchange = (e) => { const n = e.target.value; if (n) act("/api/model", { name: n, new: false }, "Loading " + n + "…"); };
$("stopBtn").onclick = () => act("/api/stop", {}, "Stopping after the current step…");
$("resumeBtn").onclick = () => act("/api/resume", {}, "Resuming…");
$("resumeForget").onclick = () => act("/api/forget_resume", {});

function dur(s) {
  if (s == null || !isFinite(s)) return "";
  if (s < 60) return Math.max(1, Math.round(s)) + " s";
  if (s < 3600) return Math.round(s / 60) + " min";
  return (s / 3600).toFixed(1) + " h";
}
function renderProgress() {
  const p = S.progress, busy = S.busy, box = $("prog");
  box.hidden = !busy || !p;
  if (box.hidden) return;
  box.classList.toggle("open", !p.total);
  if (p.total) {
    $("progFill").style.width = (p.fraction * 100).toFixed(1) + "%";
    const unit = busy === "learning" ? "steps" : "rounds";
    $("progText").textContent = `${Math.floor(p.done)} / ${p.total} ${unit} · ${Math.round(p.fraction * 100)}%` + (p.eta != null ? ` · ~${dur(p.eta)} left` : "");
  } else {
    $("progFill").style.width = "";
    $("progText").textContent = `${Math.floor(p.done).toLocaleString()} steps · ${dur(p.elapsed)}`;
  }
}

// ---------- chat ----------
$("chatForm").onsubmit = async (e) => {
  e.preventDefault();
  const text = $("chatIn").value.trim();
  if (!text) return;
  const box = $("msgs"); box.querySelector(".empty")?.remove();
  box.appendChild(el("div", "msg me", text));
  $("chatIn").value = "";
  const bot = el("div", "msg bot", "…"); box.appendChild(bot); box.scrollTop = box.scrollHeight;
  try {
    const r = await api("/api/chat", { text });
    bot.textContent = r.reply || "(no words yet — it needs to learn first)";
    bot.appendChild(el("span", "meta", `${Math.round(r.wps)} words/s`));
  } catch (err) { bot.textContent = err.message; bot.classList.add("meta"); }
  box.scrollTop = box.scrollHeight;
};

$("newChat").onclick = async () => {
  if (await act("/api/newchat", {})) $("msgs").innerHTML = '<div class="empty" id="chatEmpty">New conversation. Moomenta remembers what you say here (about the last 800 words).</div>';
};

// ---------- environment ----------
function kv(box, pairs) {
  box.innerHTML = "";
  for (const [k, v] of pairs) box.append(el("span", "", k), el("span", "", v));
}
function renderEnv() {
  const m = S.model; if (!m) return;
  const e = m.env;
  kv($("envInfo"), e ? [
    ["Name", e.name], ["Folder", e.path + (e.exists ? "" : "  (missing — waiting for it)")],
    ["Files tracked", `${e.files.toLocaleString()} of ${e.seen.toLocaleString()} seen`], ["Scans", e.scans],
  ] : [["Environment", "none yet"]]);
  const k = JSON.stringify(S.envs);
  if ($("envList").dataset.k !== k) {
    $("envList").dataset.k = k; $("envList").innerHTML = "";
    S.envs.forEach(({ name, path }) => {
      const it = el("div", "item click"); it.append(el("b", "", name), el("small", "", path));
      it.onclick = () => act("/api/env", { path }, "Opening " + name + "…");
      $("envList").appendChild(it);
    });
  }
  const sb = $("surprise"); sb.innerHTML = "";
  if (!e || !e.surprising.length) sb.appendChild(el("div", "hint", "Nothing yet — press Start learning."));
  else e.surprising.forEach((f) => {
    const it = el("div", "item"); it.append(el("span", "", f.file), el("small", "", `surprise ${f.surprise.toFixed(3)} · ${f.visits} visits`));
    sb.appendChild(it);
  });
}
$("learnBtn").onclick = () => act("/api/job", { kind: "learn" }, "Learning — press Stop when you like");
$("openEnvBtn").onclick = () => act("/api/folder", { which: "env" });
$("openWsBtn").onclick = () => act("/api/folder", { which: "ws" });
$("defaultEnvBtn").onclick = () => act("/api/env", { path: "" }, "Using the default environment");
$("envUse").onclick = () => { const p = $("envPath").value.trim(); if (p) act("/api/env", { path: p }, "Opening…"); };

// ---------- teacher ----------
function renderTeach() {
  const t = S.teacher;
  $("tRound").textContent = t.round; $("tLevel").textContent = `${t.level}/8`;
  $("tScore").textContent = t.round ? t.score.toFixed(1) : "–";
  $("tBar").style.width = Math.min(100, ((t.level - 1) / 8 + t.score / 80) * 100) + "%";
  $("tWeak").textContent = t.weaknesses ? "Working on: " + t.weaknesses : "";
  if (document.activeElement !== $("olModel")) $("olModel").value = S.settings.ollama_model;
  if (document.activeElement !== $("olUrl")) $("olUrl").value = S.settings.ollama_url;
}
$("seedBtn").onclick = () => act("/api/job", { kind: "seed", n: +$("seedN").value || 6 }, "Fast start running — you can chat meanwhile");
$("teachBtn").onclick = async () => {
  const s = S.settings;
  if ($("olModel").value !== s.ollama_model || $("olUrl").value !== s.ollama_url)
    await act("/api/settings", { ollama_model: $("olModel").value, ollama_url: $("olUrl").value });
  act("/api/job", { kind: "teach", n: +$("teachN").value || 10 }, "Teaching started");
};

// ---------- reasoning ----------
$("drillBtn").onclick = () => act("/api/job", { kind: "drills", n: +$("drillN").value || 5 }, "Drills started");
$("practBtn").onclick = () => act("/api/job", { kind: "practice", n: +$("practN").value || 5 }, "Self-practice started");
$("quizBtn").onclick = () => act("/api/job", { kind: "quiz" }, "Quiz running — see Activity");

// ---------- search ----------
document.querySelectorAll("#searchMode button").forEach((b) => (b.onclick = () => {
  searchMode = b.dataset.mode;
  document.querySelectorAll("#searchMode button").forEach((x) => x.classList.toggle("active", x === b));
  $("searchIn").placeholder = searchMode === "ask" ? "Words to find, e.g. weather tomorrow" : "A path, e.g. notes/todo.md";
}));
$("searchForm").onsubmit = async (e) => {
  e.preventDefault();
  const text = $("searchIn").value.trim(); if (!text) return;
  const r = await act("/api/search", { text, mode: searchMode }); if (!r) return;
  const box = $("results"); box.innerHTML = "";
  if (!r.results.length) box.appendChild(el("div", "hint", "Nothing remembered yet — let it learn first."));
  r.results.forEach((x) => {
    const d = el("div", "result");
    d.append(el("div", "p", `${x.score.toFixed(2)} · ${x.file} @${x.offset}`), el("div", "", x.preview));
    box.appendChild(d);
  });
};

// ---------- status ----------
function renderStatus() {
  const m = S.model; if (!m || !m.memory) return;
  const mem = m.memory, c = m.core;
  $("memUse").style.width = (100 * mem.using / mem.total).toFixed(1) + "%";
  $("memCache").style.width = (100 * Math.max(0, mem.budget - mem.using) / mem.total).toFixed(1) + "%";
  $("memText").textContent = `Using ${human(mem.using)} of a ${human(mem.budget)} budget (≤ ${Math.round(mem.fraction * 100)}% of available, never more than half of ${human(mem.total)}). Available now: ${human(mem.avail)}. Re-measured every few seconds.`;
  const cards = [
    [big(c.params), "parameters (all columns)"], [big(c.active), "active per word (one column)"], [human(c.disk), "tables on disk"],
    [human(c.cache), `row cache · ${Math.round(c.hit_rate * 100)}% hits`], [big(c.words), "words learned"],
    [c.vocab.toLocaleString(), "vocabulary (largest column)"], [m.steps.toLocaleString(), "folder steps"],
    [m.loss == null ? "–" : m.loss.toFixed(3), "last loss"], [m.memories.toLocaleString(), "file memories"], [m.threads, "CPU threads"],
  ];
  const cx = m.cortex;
  if (cx) {
    const tot = cx.learned + cx.skipped;
    const st = [[`${cx.columns.length} / ${cx.max}`, "columns"], [tot ? Math.round(100 * cx.skipped / tot) + "%" : "–", "learning skipped (already known)"],
      [cx.questions ? (cx.woken / cx.questions).toFixed(1) : "–", "columns awake per question"], [cx.k, "may vote per question"]];
    $("cxStats").innerHTML = "";
    st.forEach(([v, l]) => { const d = el("div", "stat"); d.append(el("b", "", v), el("span", "", l)); $("cxStats").appendChild(d); });
    const most = Math.max(1, ...cx.columns.map((c) => c.words));
    $("cxCols").innerHTML = "";
    cx.columns.forEach((c) => {
      const d = el("div", "col");
      d.append(el("b", "", `Column ${c.id + 1}`), el("div", "lbl", c.label ? `“${c.label}”` : "(not used yet)"),
        el("small", "", `${big(c.words)} words · ${c.blocks} blocks · loss ${c.loss == null ? "–" : c.loss.toFixed(2)}`));
      const f = el("div", "fill"); f.style.width = (100 * c.words / most) + "%"; d.appendChild(f);
      $("cxCols").appendChild(d);
    });
  }
  const box = $("statCards"); box.innerHTML = "";
  cards.forEach(([v, l]) => { const d = el("div", "card"); d.append(el("b", "", v), el("span", "", l)); box.appendChild(d); });
}

// ---------- settings ----------
const SET = { sMem: "memory_fraction", sPower: "power", sCols: "columns", sThreads: "threads", sLessons: "lessons", sTarget: "target" };
function fillSettings() {
  for (const [id, k] of Object.entries(SET)) if (document.activeElement !== $(id) && !$(id).dataset.dirty) $(id).value = S.settings[k];
}
Object.keys(SET).forEach((id) => ($(id).oninput = () => ($(id).dataset.dirty = "1")));
$("saveSettings").onclick = async () => {
  const body = {};
  for (const [id, k] of Object.entries(SET)) body[k] = $(id).value;
  body.memory_fraction = String(Math.min(0.5, Math.max(0.05, +body.memory_fraction || 0.5)));
  if (await act("/api/settings", body, "Settings saved")) Object.keys(SET).forEach((id) => delete $(id).dataset.dirty);
};
$("resetBtn").onclick = () => { $("resetIn").value = ""; $("resetDlg").showModal(); };
$("resetDlg").addEventListener("close", async () => {
  if ($("resetDlg").returnValue !== "ok") return;
  if ($("resetIn").value.trim() !== "DELETE") return toast("Not deleted — type DELETE to confirm");
  if (await act("/api/reset", { confirm: "DELETE" }, "Deleting everything…")) { show("chat"); }
});
$("saveBtn").onclick = () => act("/api/save", {}, "Saved");
$("openModelsBtn").onclick = () => act("/api/folder", { which: "models" });
$("quitBtn").onclick = async () => {
  if (!confirm("Save and quit Moomenta?")) return;
  if (await act("/api/quit", {})) { clearInterval(timer); document.body.innerHTML = '<div class="card hero" style="margin:40px auto;max-width:520px"><h1>Moomenta closed</h1><p>Your model was saved. You can close this tab.</p></div>'; }
};

// ---------- Blob Builders ----------
const NUMW = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
const BLOB = ["#4c6bf2", "#f58c33", "#40bf73"];
const Blobs = {
  ready: false, build: null, shown: 0, t0: 0, blobs: [],
  init() {
    if (this.ready || !S) return;
    this.ready = true;
    const sh = $("gShape");
    S.shapes.forEach((x, i) => sh.appendChild(new Option(x.name, i)));
    for (const id of ["gX", "gZ"]) NUMW.forEach((w, i) => $(id).appendChild(new Option(w, i)));
    $("gX").value = 3; $("gZ").value = 3;
    const sync = () => {
      const x = S.shapes[+sh.value], keep = $("gSize").value;
      $("gSize").innerHTML = ""; x.sizes.forEach((n) => $("gSize").appendChild(new Option(NUMW[n], n)));
      if (x.sizes.includes(+keep)) $("gSize").value = keep;
      $("goalIn").value = `Build a ${x.name} of ${NUMW[+$("gSize").value]} at ${NUMW[+$("gX").value]} ${NUMW[+$("gZ").value]}.`;
    };
    sh.onchange = $("gSize").onchange = $("gX").onchange = $("gZ").onchange = sync;
    sync();
    this.blobs = BLOB.map((c, i) => ({ x: 1 + i * 3.2, z: 8.6, y: 0, tx: 1 + i * 3.2, tz: 8.6, ty: 0, color: c, phase: i * 2 }));
    requestAnimationFrame(this.frame.bind(this));
  },
  // isometric projection: grid → canvas pixels
  P(x, y, z) { const W = 70, H = 35, Hy = 44; return [760 + (x - z) * W, 240 + (x + z) * H - y * Hy]; },
  face(pts, fill, stroke) {
    const c = this.ctx; c.beginPath(); pts.forEach(([a, b], i) => (i ? c.lineTo(a, b) : c.moveTo(a, b))); c.closePath();
    if (fill) { c.fillStyle = fill; c.fill(); }
    if (stroke) { c.strokeStyle = stroke; c.stroke(); }
  },
  shade(hex, k) {
    const n = parseInt(hex.slice(1), 16), f = (v) => Math.max(0, Math.min(255, Math.round(v * k)));
    return `rgb(${f(n >> 16)},${f((n >> 8) & 255)},${f(n & 255)})`;
  },
  cube([x, y, z], color, ghost) {
    const p = (a, b, c) => this.P(x + a, y + b, z + c), c = this.ctx;
    const top = [p(0, 1, 0), p(1, 1, 0), p(1, 1, 1), p(0, 1, 1)], left = [p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)], right = [p(1, 0, 0), p(1, 0, 1), p(1, 1, 1), p(1, 1, 0)];
    if (ghost) { c.setLineDash([5, 5]); c.lineWidth = 1.5; [top, left, right].forEach((f) => this.face(f, "rgba(120,130,160,.10)", "rgba(120,130,160,.55)")); c.setLineDash([]); return; }
    c.lineWidth = 1;
    this.face(top, this.shade(color, 1.15), "rgba(0,0,0,.18)");
    this.face(left, this.shade(color, 0.85), "rgba(0,0,0,.18)");
    this.face(right, this.shade(color, 0.65), "rgba(0,0,0,.18)");
  },
  blob(b, now) {
    const c = this.ctx, bob = Math.abs(Math.sin(now / 180 + b.phase)) * 6;
    const [sx, sy] = this.P(b.x + 0.5, b.y, b.z + 0.5), r = 28;
    c.fillStyle = "rgba(0,0,0,.15)"; c.beginPath(); c.ellipse(sx, sy, r * 0.9, r * 0.35, 0, 0, 7); c.fill();
    const cy = sy - r - bob, squash = 1 + bob / 60;
    c.fillStyle = b.color; c.beginPath(); c.ellipse(sx, cy, r * squash, r / squash, 0, 0, 7); c.fill();
    c.fillStyle = "rgba(255,255,255,.25)"; c.beginPath(); c.ellipse(sx - 7, cy - 9, 7, 4, -0.5, 0, 7); c.fill();
    const [lx, ly] = this.P(b.tx + 0.5, b.ty, b.tz + 0.5), d = Math.hypot(lx - sx, ly - sy) || 1;
    const look = [((lx - sx) / d) * 2.5, ((ly - sy) / d) * 2.5];
    for (const ex of [-7, 7]) {
      c.fillStyle = "#fff"; c.beginPath(); c.ellipse(sx + ex, cy - 3, 5.5, 6.5, 0, 0, 7); c.fill();
      c.fillStyle = "#1b1f2a"; c.beginPath(); c.arc(sx + ex + look[0], cy - 2 + look[1], 2.8, 0, 7); c.fill();
    }
  },
  frame(now) {
    requestAnimationFrame(this.frame.bind(this));
    if (tab !== "blobs") return;
    const cv = $("world"); this.ctx = cv.getContext("2d"); const c = this.ctx;
    c.save(); c.scale(cv.width / 1520, cv.height / 1000); c.clearRect(0, 0, 1520, 1000);
    for (let x = 0; x < 10; x++) for (let z = 0; z < 10; z++) {
      const p = (a, b) => this.P(x + a, 0, z + b);
      this.face([p(0, 0), p(1, 0), p(1, 1), p(0, 1)], (x + z) % 2 ? "rgba(120,140,190,.10)" : "rgba(120,140,190,.18)", "rgba(120,140,190,.25)");
    }
    const B = this.build, per = 520;
    if (B) {
      const k = Math.min(B.cubes.length, Math.floor((now - this.t0) / per));
      if (k > this.shown) this.shown = k;
      const items = B.cubes.slice(0, this.shown).map((q, i) => ({ q, color: BLOB[i % 3] }));
      if ($("showTarget").checked && B.target) {
        const have = new Set(B.cubes.slice(0, this.shown).map(String));
        B.target.filter((q) => !have.has(String(q))).forEach((q) => items.push({ q, ghost: true }));
      }
      items.sort((a, b) => a.q[0] + a.q[2] - (b.q[0] + b.q[2]) || a.q[1] - b.q[1]);
      items.forEach((it) => this.cube(it.q, it.color, it.ghost));
      // the blob whose turn it is goes to the next cube; the others wait nearby
      const next = B.cubes[this.shown];
      this.blobs.forEach((b, i) => {
        if (next && i === this.shown % 3) { b.tx = next[0]; b.tz = next[2]; b.ty = next[1]; }
        else if (!next) { b.tx = B.start[0] - 1.4 + i * 1.4; b.tz = Math.min(9.5, B.start[1] + 3.2); b.ty = 0; }
      });
    }
    this.blobs.forEach((b) => { b.x += (b.tx - b.x) * 0.12; b.z += (b.tz - b.z) * 0.12; b.y += (b.ty - b.y) * 0.12; });
    [...this.blobs].sort((a, b) => a.x + a.z - (b.x + b.z)).forEach((b) => this.blob(b, now));
    c.restore();
  },
  play(r) {
    this.build = r; this.shown = 0; this.t0 = performance.now() + 300;
    const bs = $("bScore"); bs.hidden = r.score == null;
    if (r.score != null) { bs.textContent = `${Math.round(r.score * 100)}% match`; bs.classList.toggle("good", r.score > 0.999); }
    $("bReply").hidden = false; $("bReply").textContent = r.reply || "(no answer — teach the blobs first)";
  },
};
$("buildBtn").onclick = async () => {
  const goal = $("goalIn").value.trim(); if (!goal) return;
  const r = await act("/api/build", { goal }); if (r) Blobs.play(r);
};
$("goalIn").onkeydown = (e) => e.key === "Enter" && $("buildBtn").click();
$("replayBtn").onclick = () => Blobs.build && Blobs.play(Blobs.build);
$("exportBtn").onclick = async () => { const r = await act("/api/export", {}); if (r) toast("Saved " + r.path); };
$("openExports").onclick = () => act("/api/folder", { which: "exports" });
$("trainBuildBtn").onclick = () => act("/api/job", { kind: "build", n: +$("buildN").value || 15 }, "Teaching the blobs — progress in Activity");

poll();
const timer = setInterval(poll, 1000);
