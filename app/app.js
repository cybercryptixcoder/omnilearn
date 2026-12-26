/* omnilearn app: the page. The engine runs in a worker (see host.js, core.js, engine.js). */
{
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = v => v > .995 && v < 1 ? ">99%" : Math.round(v * 100) + "%";
const pctw = v => v > .995 && v < 1 ? "over 99%" : Math.round(v * 100) + "%";
const sleep = ms => new Promise(r => setTimeout(r, ms));
const DATA_FILE = "app_data.js", DATA_BYTES = 9390873;
const PACK_COLORS = ["#E5482B", "#C98B1E", "#128C8C", "#8E2A3E", "#2457C9", "#6EB7E6", "#F4B400", "#3FAE5A", "#8A5A3B",
  "#B9CF3C", "#3D3F9E", "#CF3F8A", "#F27E2A", "#EFA9A0", "#5B6B82", "#2F6E4E", "#8E6BD1", "#22B5C9"];
const OWN_COLORS = ["#E0457B", "#1F9E89", "#B5651D", "#5B8DEF", "#9C6ADE", "#D9A21B", "#4C9A2A"];
const OPENING = [0, 4, 6];
const LOG_KEY = "omnilearn.session.v2";

let DATA, host, PACKS = [], S = null, EH = [], examChain = Promise.resolve(), examPending = 0;
const lessonColor = new Map(), labelLesson = new Map(), forgotten = new Set(), ownDrawings = new Map();
let jobs = [], running = false, current = null, mode = "draw", quizItem = null, lastSee = null, insideOpen = null;
const tally = { n: 0, omni: 0, plain: 0, replay: 0 };
let log = [];

/* ---------- colours ---------- */
function onColor(hex) {
  const n = parseInt(hex.slice(1), 16), r = (n >> 16) / 255, g = (n >> 8 & 255) / 255, b = (n & 255) / 255;
  const L = x => x <= .03928 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4;
  return .2126 * L(r) + .7152 * L(g) + .0722 * L(b) > .36 ? "#151515" : "#ffffff";
}
function colorOf(lesson) {
  if (!lessonColor.has(lesson)) { const used = [...lessonColor.values()]; lessonColor.set(lesson, OWN_COLORS.find(c => !used.includes(c)) || OWN_COLORS[lessonColor.size % OWN_COLORS.length]); }
  return lessonColor.get(lesson);
}
const inkColor = () => getComputedStyle(document.body).color;
let probe; function cssColor(v) { if (!probe) { probe = document.createElement("i"); probe.style.display = "none"; document.body.appendChild(probe); } probe.style.color = `var(${v})`; return getComputedStyle(probe).color; }

/* ---------- data ---------- */
async function loadData() {
  const res = await fetch(DATA_FILE); if (!res.ok) throw new Error("data file " + res.status);
  const total = +res.headers.get("content-length") || DATA_BYTES, rd = res.body && res.body.getReader();
  let text;
  if (rd) {
    const parts = []; let got = 0;
    for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length;
      $("lfill").style.width = Math.min(100, got / total * 100) + "%"; $("ltext").textContent = `Loading the networks and 90 kinds of real doodle: ${(got / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`; }
    const all = new Uint8Array(got); let o = 0; for (const p of parts) { all.set(p, o); o += p.length; }
    text = new TextDecoder().decode(all);
  } else text = await res.text();
  return JSON.parse(text.slice(text.indexOf("{"), text.lastIndexOf("}") + 1));
}
const b64 = s => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; };
let QI, TI;
function img4(bytes, k) { const im = new Float32Array(784), o = k * 392; for (let i = 0; i < 392; i++) { const v = bytes[o + i]; im[2 * i] = (v >> 4) / 15; im[2 * i + 1] = (v & 15) / 15; } return im; }
const quizImg = (cat, k) => img4(QI, cat * DATA.quiz + k);
const thumbImg = (cat, k) => img4(TI, cat * DATA.thumbs + k);

/* ---------- doodle rendering: 28x28 -> smooth ink ---------- */
const dcache = new Map();
function doodleCanvas(img, size, ink, lo = .38) {
  const s = document.createElement("canvas"); s.width = s.height = 28;
  const g = s.getContext("2d"), id = g.createImageData(28, 28);
  for (let i = 0; i < 784; i++) id.data[i * 4 + 3] = Math.round(Math.min(1, img[i]) * 255);
  g.putImageData(id, 0, 0);
  const mid = document.createElement("canvas"); mid.width = mid.height = 112; const m = mid.getContext("2d");
  m.imageSmoothingEnabled = true; m.imageSmoothingQuality = "high"; m.drawImage(s, 0, 0, 112, 112);
  const o = document.createElement("canvas"); o.width = o.height = size; const q = o.getContext("2d");
  q.imageSmoothingEnabled = true; q.imageSmoothingQuality = "high"; q.drawImage(mid, 0, 0, size, size);
  const d = q.getImageData(0, 0, size, size), n = parseInt(ink.slice(1), 16), R = n >> 16, G = n >> 8 & 255, B = n & 255;
  for (let i = 0; i < d.data.length; i += 4) { let a = d.data[i + 3] / 255; a = Math.max(0, Math.min(1, (a - lo) / .22)); d.data[i] = R; d.data[i + 1] = G; d.data[i + 2] = B; d.data[i + 3] = a * 255; }
  q.putImageData(d, 0, 0); return o;
}
function doodleURL(key, img, size, ink) {
  const k = key + "|" + size + "|" + ink; if (dcache.has(k)) return dcache.get(k);
  const u = doodleCanvas(img, size, ink).toDataURL(); dcache.set(k, u); return u;
}
function hexInk() { const c = inkColor().match(/\d+/g); return c ? "#" + c.slice(0, 3).map(x => (+x).toString(16).padStart(2, "0")).join("") : "#151515"; }

/* ---------- drawing pad ---------- */
function Pad(cv, opt = {}) {
  const ctx = cv.getContext("2d"); let strokes = [], cur = null, image = null, raf = 0, W = 0, H = 0;
  function size() { const r = cv.getBoundingClientRect(), d = Math.min(2, devicePixelRatio || 1); W = r.width; H = r.height;
    if (!W) return; cv.width = Math.round(W * d); cv.height = Math.round(H * d); ctx.setTransform(d, 0, 0, d, 0, 0); draw(); }
  function path(s) {
    const p = s.map(([x, y]) => [x / 1000 * W, y / 1000 * H]);
    ctx.beginPath(); ctx.moveTo(p[0][0], p[0][1]);
    if (p.length < 3) { for (const q of p) ctx.lineTo(q[0] + .01, q[1]); }
    else { for (let i = 1; i < p.length - 1; i++) { const mx = (p[i][0] + p[i + 1][0]) / 2, my = (p[i][1] + p[i + 1][1]) / 2; ctx.quadraticCurveTo(p[i][0], p[i][1], mx, my); }
      ctx.lineTo(p[p.length - 1][0], p[p.length - 1][1]); }
    ctx.stroke();
  }
  function draw() {
    ctx.clearRect(0, 0, W, H);
    if (image) ctx.drawImage(image, W * .14, H * .14, W * .72, H * .72);
    ctx.strokeStyle = inkColor(); ctx.lineWidth = Math.max(4, W * .03); ctx.lineCap = ctx.lineJoin = "round";
    for (const s of strokes) path(s);
  }
  const later = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; draw(); }); };
  function pos(e) { const r = cv.getBoundingClientRect(); return [Math.round((e.clientX - r.left) / r.width * 10000) / 10, Math.round((e.clientY - r.top) / r.height * 10000) / 10]; }
  cv.addEventListener("pointerdown", e => {
    if (e.button > 0) return; e.preventDefault(); cv.setPointerCapture(e.pointerId);
    if (image) { image = null; opt.onImageCleared && opt.onImageCleared(); }
    cur = [pos(e)]; strokes.push(cur); later(); opt.onChange && opt.onChange("start");
  });
  cv.addEventListener("pointermove", e => {
    if (!cur) return; const evs = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];
    for (const ev of evs.length ? evs : [e]) { const p = pos(ev), q = cur[cur.length - 1]; if (Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]) > 2) cur.push(p); }
    later(); opt.onChange && opt.onChange("move");
  });
  const end = () => { if (!cur) return; cur = null; later(); opt.onChange && opt.onChange("end"); };
  cv.addEventListener("pointerup", end); cv.addEventListener("pointercancel", end); cv.addEventListener("lostpointercapture", end);
  new ResizeObserver(size).observe(cv);
  return {
    get strokes() { return strokes; }, get hasImage() { return !!image; },
    clear() { strokes = []; cur = null; image = null; draw(); },
    undo() { strokes.pop(); cur = null; draw(); },
    setImage(c) { strokes = []; image = c; draw(); },
    redraw: draw, size
  };
}

/* ---------- host ---------- */
const call = (cmd, ...a) => host.teacher.call(cmd, ...a);
const exam = (cmd, ...a) => host.examiner.call(cmd, ...a);
// the examiner repeats each change (unless it is the same worker) and then measures the quiz for the charts
function examine(op, args, after) {
  examPending++; renderMeasuring();
  examChain = examChain.then(async () => {
    try { if (!host.shared && op) await exam(op, ...args); const m = after === "restore" ? { history: await exam("restoreHistory", args.at(-1)).then(s => s.history), entry: null } : after === "light" ? null : await exam("measure");
      if (m) { EH = m.history.filter(h => !h.light); onMeasured(m.entry); } }
    catch (e) { console.error("examiner:", e); }
    examPending--; renderMeasuring();
  });
}
function onMeasured(entry) {
  renderShelf(); renderMemory(); renderVersions(); if (insideOpen) renderInside(insideOpen); save();
  if (entry && examPending <= 1 && entry.overall.n && (entry.kind === "pack" || entry.kind === "forget"))
    toast(`After ${entry.kind === "forget" ? "forgetting " + entry.labels[0] : entry.lesson}: every lesson so far ${pct(entry.overall.omni)}, network with saved drawings ${pct(entry.overall.replay || 0)}, ordinary network ${pct(entry.overall.plain)}.`, colorOf(entry.lesson || ""));
}
function renderMeasuring() { const el = $("measuring"); if (el) el.hidden = !examPending, el.textContent = examPending ? `Measuring the quiz for the newest version${examPending > 1 ? `s (${examPending} to go)` : ""}…` : ""; }

/* ---------- live seeing ---------- */
let seeDirty = false, seeBusy = false, lastSeeAt = 0, lastInteract = 0, seeMs = 0, penDown = false, thinkT = 0;
// how long the base takes on this device: when it is slow, a drawing is only looked at when the pen lifts
const slowBase = () => seeMs > 60;
function thinking(on) { clearTimeout(thinkT); if (on) thinkT = setTimeout(() => $("ans").classList.add("thinking"), 120); else $("ans").classList.remove("thinking"); }
function requestSee() { seeDirty = true; pump(); }
async function pump() {
  if (seeBusy || !seeDirty) return;
  if (penDown && slowBase() && mode !== "quiz") return; // wait for the pen to lift
  const wait = 70 - (performance.now() - lastSeeAt); if (wait > 0) { setTimeout(pump, wait); return; }
  seeDirty = false; seeBusy = true;
  try {
    let r; const qi = mode === "quiz" ? quizItem : null, ver = S ? S.version : 0;
    if (qi) { lastSeeAt = performance.now(); r = await call("seeQuiz", qi.pi, qi.j, qi.k); r.img = qi.img; }
    else if (pad.strokes.length) { lastSeeAt = performance.now(); thinking(true); r = await call("seeStrokes", pad.strokes.map(s => s.slice())); const d = performance.now() - lastSeeAt; seeMs = seeMs ? seeMs * .7 + d * .3 : d; }
    else r = { empty: true, blank: true };
    r.qi = qi;
    // drop a stale answer: the quiz doodle changed, or the drawing was cleared, while this one was being worked out
    const stale = (mode === "quiz" ? quizItem : null) !== qi || (!qi && !r.empty && !pad.strokes.length);
    if (!stale) { lastSee = r; renderTrace(r); } else seeDirty = true;
  } catch (e) { console.error(e); }
  thinking(false); seeBusy = false; if (seeDirty) pump();
}

/* ---------- state ---------- */
function applyState(st, entry) {
  S = st;
  for (const l of S.lessons) { colorOf(l.name); for (const lb of l.labels) labelLesson.set(lb, l.name); }
  renderHeader(entry); renderShelf(); flashSummaries(entry); renderMemory(); renderVersions(); if (insideOpen) renderInside(insideOpen);
  requestSee(); if (entry) save();
}
function save() { try { localStorage.setItem(LOG_KEY, JSON.stringify({ log, tally, colors: [...lessonColor], history: EH })); } catch (e) { } }

/* ---------- header ---------- */
function renderHeader(entry) {
  const st = S.stats, ls = S.lessons;
  $("ticks").innerHTML = ls.map((l, i) => `<i style="--c:${colorOf(l.name)}" title="${esc(l.name)}"></i>`).join("");
  $("vnum").textContent = "v" + S.version;
  $("vinfo").innerHTML = ls.length
    ? `${ls.length} lesson${ls.length > 1 ? "s" : ""}, ${st.classes} things known<br>${bigNum(S.kept.total)} numbers kept, no drawings`
    : "Nothing learned yet<br>Teach a lesson to start";
}

/* ---------- memory picture ---------- */
function bigNum(n) { return n >= 1e6 ? (n / 1e6).toFixed(1) + " million" : n >= 1e4 ? Math.round(n / 1e3) + " thousand" : n.toLocaleString(); }
function flashSummaries(entry) {
  const k = S.stats.classes;
  $("sumNote").textContent = k ? `${k} summaries, the average and spread of each thing's drawings. ${S.stats.drawingsSeen.toLocaleString()} drawings seen, none kept.` : "One per thing it knows. Empty until the first lesson.";
  const nl = S.lessons.length; $("expNote").textContent = nl ? `${nl} expert${nl > 1 ? "s" : ""}, one per lesson, each frozen once learned.` : "One per lesson, frozen once learned.";
  if (entry && !entry.light) for (const id of ["vSum", "vExperts"]) { const box = $(id).closest(".stage"); box.style.setProperty("--c", colorOf(entry.lesson || "")); box.classList.remove("flash"); void box.offsetWidth; box.classList.add("flash"); }
}

/* ---------- trace ---------- */
function drawBase(r) {
  const cv = $("vBase"), w = cv.clientWidth || 160, h = Math.round(w / 2), d = 2; cv.width = w * d; cv.height = h * d;
  const g = cv.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h); const ink = inkColor();
  const cw = w / 16, ch = h / 8;
  for (let i = 0; i < 128; i++) { const v = r && r.base ? r.base[i] : 0; const a = r && r.base ? 1 / (1 + Math.exp(-1.6 * v)) : .08;
    g.globalAlpha = .08 + a * .92; g.fillStyle = ink; g.fillRect((i % 16) * cw + .5, ((i / 16) | 0) * ch + .5, cw - 1.5, ch - 1.5); }
  g.globalAlpha = 1;
}
function drawSummaries(r) { // one cell per thing, in its lesson's colour; lit by how strongly this drawing matches it
  const cv = $("vSum"), w = cv.clientWidth || 200, h = Math.round(w * .4), d = 2; cv.width = w * d; cv.height = h * d;
  const g = cv.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
  const cls = S ? S.classes : []; if (!cls.length) { g.fillStyle = cssColor("--well"); g.fillRect(0, 0, w, h); return; }
  const byLabel = r && r.predict ? new Map(r.predict.map(x => [x.label, x.p])) : null, top = r && r.predict ? r.predict[0].label : null;
  const cols = Math.max(5, Math.ceil(Math.sqrt(cls.length * w / h))), rows = Math.ceil(cls.length / cols), cw = w / cols, ch = Math.min(h / rows, cw);
  cls.forEach((c, i) => {
    const x = (i % cols) * cw, y = ((i / cols) | 0) * ch, p = byLabel ? byLabel.get(c.label) || 0 : null;
    g.globalAlpha = p == null ? .55 : .12 + Math.min(1, Math.sqrt(p)) * .88; g.fillStyle = colorOf(c.lesson); g.fillRect(x + .5, y + .5, cw - 1.5, ch - 1.5);
    if (c.label === top) { g.globalAlpha = 1; g.strokeStyle = inkColor(); g.lineWidth = 2; g.strokeRect(x + 1, y + 1, cw - 3, ch - 3); }
  });
  g.globalAlpha = 1;
}
function drawExperts(r) { // one block per lesson; lit by the share of belief on that lesson
  const cv = $("vExperts"), w = cv.clientWidth || 160, h = Math.round(w / 2), d = 2; cv.width = w * d; cv.height = h * d;
  const g = cv.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
  const ls = S ? S.lessons : []; if (!ls.length) return;
  const lp = r && r.lessons ? new Map(r.lessons.map(x => [x.lesson, x.p])) : null;
  const cols = Math.min(ls.length, Math.max(3, Math.ceil(Math.sqrt(ls.length * 2)))), rows = Math.ceil(ls.length / cols), cw = w / cols, ch = h / rows;
  ls.forEach((l, i) => { const p = lp ? lp.get(l.name) || 0 : null, x = (i % cols) * cw, y = ((i / cols) | 0) * ch;
    g.globalAlpha = p == null ? .55 : .12 + Math.min(1, Math.sqrt(p)) * .88; g.fillStyle = colorOf(l.name); g.fillRect(x + 1, y + 1, cw - 3, ch - 3);
    g.globalAlpha = 1; const s = Math.min(cw, ch) * .28; if (s >= 6) { g.fillStyle = onColor(colorOf(l.name)); g.globalAlpha = p == null ? .7 : .35 + Math.min(1, Math.sqrt(p)) * .65;
      const lx = x + cw / 2 - s / 2, ly = y + ch / 2 - s * .35; g.fillRect(lx, ly + s * .45, s, s * .6); g.lineWidth = Math.max(1.2, s * .13); g.strokeStyle = g.fillStyle; g.beginPath(); g.arc(lx + s / 2, ly + s * .45, s * .3, Math.PI, 0); g.stroke(); } });
  g.globalAlpha = 1;
}
function renderTrace(r) {
  const rr = r && !r.empty ? r : null; drawBase(rr); drawSummaries(rr); drawExperts(rr);
  const rows = $("rows"), ans = $("ans"), plain = $("plain");
  const seen = $("seen").getContext("2d"), im = seen.createImageData(28, 28);
  for (let i = 0; i < 784; i++) { const v = 255 - Math.round(Math.min(1, (r && r.img ? r.img[i] : 0)) * 255); im.data.set([v, v, v, 255], i * 4); }
  seen.putImageData(im, 0, 0);
  if (!S || !S.lessons.length) {
    rows.dataset.keys = ""; rows.innerHTML = `<div class="rempty">Nothing learned yet. Teach a lesson from the shelf below and this fills in.</div>`;
    setAnswer(null); return;
  }
  if (!r || r.empty) {
 rows.dataset.keys = ""; rows.innerHTML = S.lessons.map(l => `<div class="row" style="--c:${colorOf(l.name)};--on:${onColor(colorOf(l.name))}"><div class="track"><div class="fill" style="width:0"></div></div><div class="pct">–</div><div class="drawer"><span class="lname">${esc(l.name)}</span><span class="verdict"></span></div></div>`).join("");
    setAnswer(null); return;
  }
  const lp = new Map(r.lessons.map(x => [x.lesson, x.p])), top = r.predict[0], win = top.lesson;
  const narrow = innerWidth < 640, maxRows = narrow ? 5 : 7;
  let shown = S.lessons;
  let others = [];
  if (S.lessons.length > maxRows) {
    const keep = new Set([...S.lessons].sort((a, b) => (lp.get(b.name) || 0) - (lp.get(a.name) || 0)).slice(0, maxRows - 1).map(l => l.name));
    keep.add(win); shown = S.lessons.filter(l => keep.has(l.name)); others = S.lessons.filter(l => !keep.has(l.name));
  }
  const byLabel = new Map(r.predict.map(x => [x.label, x.p]));
  // update rows in place when the same lessons are shown, so the bars glide as you draw
  const keys = shown.map(l => l.name).concat(others.length ? ["__others"] : []);
  if (rows.dataset.keys !== JSON.stringify(keys)) {
    rows.innerHTML = keys.map(k => { const c = k === "__others" ? "var(--ink3)" : colorOf(k);
      return `<div class="row ${k === "__others" ? "other" : ""}" style="--c:${c};--on:${k === "__others" ? "#fff" : onColor(c)}"><div class="track"><div class="fill" style="width:0"></div></div><div class="pct"></div><div class="drawer"><span class="lname">${k === "__others" ? "" : esc(k)}</span><span class="verdict"></span><div class="cats"></div></div></div>`; }).join("");
    rows.dataset.keys = JSON.stringify(keys);
  }
  const els = rows.children;
  shown.forEach((l, i) => {
    const el = els[i], p = lp.get(l.name) || 0, on = l.name === win;
    el.classList.toggle("on", on);
    el.querySelector(".fill").style.width = Math.max(.5, p * 100) + "%";
    el.querySelector(".pct").textContent = pct(p);
    el.querySelector(".verdict").textContent = on ? "" : p >= .15 ? "close second" : p < .02 ? "not this one" : "";
    const cats = el.querySelector(".cats");
    if (on) {
      const cs = l.labels.map(lb => [lb, byLabel.get(lb) || 0]).sort((a, b) => b[1] - a[1]), sig = cs.map(x => x[0]).join("|");
      if (cats.dataset.sig !== sig) { cats.innerHTML = cs.map(([lb], k) => `<div class="cat ${k ? "" : "top"}"><span class="n">${esc(lb)}</span><span class="b"><i></i></span><span class="v"></span></div>`).join(""); cats.dataset.sig = sig; }
      cs.forEach(([, v], k) => { const c = cats.children[k]; c.querySelector("i").style.width = Math.min(100, v * 100) + "%"; c.querySelector(".v").textContent = pct(v); });
    } else if (cats.dataset.sig) { cats.innerHTML = ""; cats.dataset.sig = ""; }
  });
  if (others.length) { const el = els[shown.length], p = others.reduce((s, l) => s + (lp.get(l.name) || 0), 0);
    el.querySelector(".fill").style.width = p * 100 + "%"; el.querySelector(".pct").textContent = pct(p); el.querySelector(".lname").textContent = `${others.length} other lessons`; }
  setAnswer(r);
}
function setAnswer(r) {
  const ans = $("ans"), w = $("ansWord"), why = $("ansWhy"), pl = $("plain"), rb = $("replayBox");
  pl.classList.remove("wrong", "right"); rb.classList.remove("wrong", "right");
  if (!r || r.empty) {
    ans.classList.add("idle"); ans.style.removeProperty("--c"); ans.style.removeProperty("--on");
    w.textContent = S && S.lessons.length ? "…" : "nothing yet"; w.className = "word";
    why.textContent = S && S.lessons.length ? "Draw something, or press Quiz me." : "It hasn't been taught anything.";
    $("plainWord").textContent = "…"; $("plainWhy").textContent = PLAIN_WHY;
    $("replayWord").textContent = "…"; $("replayWhy").textContent = REPLAY_WHY;
    $("fb").hidden = true; $("alt").hidden = true; return;
  }
  const top = r.predict[0], c = colorOf(top.lesson);
  const alt = $("alt"); if (r.memory) { alt.hidden = false; alt.innerHTML = `For comparison, the closed-form memory says <b>${esc(r.memory.label)}</b>.`; } else alt.hidden = true;
  ans.classList.remove("idle"); ans.style.setProperty("--c", c); ans.style.setProperty("--on", onColor(c));
  if (w.textContent !== top.label) { w.textContent = top.label; ans.classList.remove("pop"); void ans.offsetWidth; ans.classList.add("pop"); }
  w.className = "word"; requestAnimationFrame(() => { fit(w, innerWidth < 640 ? 54 : 66, 22); fit($("plainWord"), 30, 16); fit($("replayWord"), 30, 16); });
  const p0 = r.plain[0], r0 = (r.replay || [])[0];
  $("plainWord").textContent = p0 ? p0.label : "…"; $("replayWord").textContent = r0 ? r0.label : "…";
  if (r.qi && r.qi === quizItem) {
    const okO = top.label === quizItem.label, okP = !!(p0 && p0.label === quizItem.label), okR = !!(r0 && r0.label === quizItem.label);
    why.textContent = `${okO ? "Right." : "Not quite."} It was ${a(quizItem.label)}, a held-out drawing from ${quizItem.lesson}. ${cap(pctw(top.p))} sure.`;
    pl.classList.add(okP ? "right" : "wrong");
    $("plainWhy").textContent = okP ? "Right this time." : `Wrong. It was ${a(quizItem.label)}.`;
    rb.classList.add(okR ? "right" : "wrong"); $("replayWhy").textContent = okR ? "Right this time." : `Wrong. It was ${a(quizItem.label)}.`;
    if (!quizItem.scored) { quizItem.scored = true; tally.n++; tally.omni += okO; tally.plain += okP; tally.replay += okR; renderScore(); save(); }
    $("fb").hidden = true;
  } else {
    why.textContent = `${cap(pctw(top.p))} sure. From the lesson ${top.lesson}.`;
    $("plainWhy").textContent = p0 && p0.label === top.label ? "Agrees with omnilearn." : PLAIN_WHY;
    $("replayWhy").textContent = r0 && r0.label === top.label ? "Agrees with omnilearn." : REPLAY_WHY;
    $("fb").hidden = !pad.strokes.length;
  }
}
const PLAIN_WHY = "Retrained on each new lesson, keeps nothing.", REPLAY_WHY = "Keeps 93 saved drawings of each thing and practises on them.";
function fit(el, max, min) { el.style.fontSize = max + "px"; let s = max; while (s > min && el.scrollWidth > el.clientWidth + 1) { s -= 2; el.style.fontSize = s + "px"; } }
const cap = s => s[0].toUpperCase() + s.slice(1);
const a = w => (/^[aeiou]/i.test(w) ? "an " : "a ") + w;
function renderScore() {
  const s = $("score"); if (!tally.n) { s.hidden = true; return; }
  s.hidden = false; s.innerHTML = `<div>Quiz so far</div><b>omnilearn ${tally.omni} of ${tally.n}</b><div>With saved drawings ${tally.replay || 0} of ${tally.n}</div><div>Ordinary network ${tally.plain} of ${tally.n}</div>`;
}

/* ---------- quiz ---------- */
function quizMe() {
  if (!S.lessons.length) { toast("Teach a lesson first, then it can be quizzed."); return; }
  const packsTaught = S.lessons.map(l => PACKS.find(p => p.name === l.name)).filter(Boolean);
  if (!packsTaught.length) { toast("Quizzes use the built-in lessons. Teach one from the shelf."); return; }
  const p = packsTaught[Math.floor(Math.random() * packsTaught.length)];
  const live = p.labels.map((lb, j) => [lb, j]).filter(([lb]) => !forgotten.has(lb));
  if (!live.length) return;
  const [label, j] = live[Math.floor(Math.random() * live.length)], k = Math.floor(Math.random() * DATA.quiz);
  const img = quizImg(p.ids[j], k);
  quizItem = { pi: p.index, j, k, label, lesson: p.name, img: Array.from(img), scored: false }; mode = "quiz";
  pad.setImage(doodleCanvas(img, 560, hexInk(), .5));
  $("padEmpty").hidden = true; $("padNote").textContent = "A held-out drawing it has never seen";
  $("quizme").textContent = "Next quiz doodle"; requestSee();
}
function leaveQuiz() { if (mode !== "quiz") return; mode = "draw"; quizItem = null; $("padNote").textContent = ""; $("quizme").textContent = "Quiz me"; }

/* ---------- shelf ---------- */
function lessonAcc(name) {
  for (let i = EH.length - 1; i >= 0; i--) { const r = EH[i].lessons.find(x => x.lesson === name); if (r) return r; }
  return null;
}
const lockSvg = `<svg class="lock" viewBox="0 0 12 14" aria-hidden="true"><rect x="1" y="6" width="10" height="8"/><path d="M3.2 6V4.2a2.8 2.8 0 0 1 5.6 0V6" fill="none"/></svg>`;
function renderShelf() {
  const taught = new Map(S.lessons.map(l => [l.name, l])), queued = new Set(jobs.map(j => j.name));
  const tiles = PACKS.map(p => tile(p.name, p.labels, colorOf(p.name), taught.get(p.name), p, queued));
  for (const l of S.lessons) if (!PACKS.find(p => p.name === l.name)) tiles.push(tile(l.name, l.labels, colorOf(l.name), l, null, queued));
  tiles.push(`<div class="tile own"><div class="tn">Make your own lesson</div><div class="tl">Name up to five things and draw each a few times. It learns them next to everything else.</div><button class="btn go" type="button" data-own>Start drawing</button></div>`);
  $("shelf").innerHTML = tiles.join("");
  const n = S.lessons.length, left = PACKS.filter(p => !taught.has(p.name)).length;
  $("shelfSub").textContent = n ? `${n} taught, ${left} still on the shelf. Each lesson is learned once and then kept. Press a taught lesson to look inside.` : "Each lesson is five kinds of doodle. Teach them in any order.";
  $("teachRest").disabled = !left || running && jobs.length >= left;
}
function tile(name, labels, c, taughtL, pack, queued) {
  const idx = pack ? pack.index + 1 : "";
  const isCur = current && current.name === name;
  if (isCur) return `<div class="tile learning" data-name="${esc(name)}" style="--c:${c}"><div class="tn">${esc(name)}</div><div class="tl">Learning now. ${current.kind === "custom" ? "Your drawings are" : "150 drawings of each thing are"} summarised, then thrown away.</div><div class="tab"></div></div>`;
  if (!taughtL) {
    const q = queued.has(name);
    return `<div class="tile ${q ? "queued" : ""}" data-name="${esc(name)}" style="--c:${c}"><div class="tn">${esc(name)}</div><span class="tno">${idx}</span><div class="tl">${labels.map(esc).join(", ")}</div>${q ? `<div class="tl">Waiting its turn</div><div class="tab"></div>` : `<button class="btn go" type="button" data-teach="${pack ? pack.index : ""}" aria-label="Teach ${esc(name)}">Teach</button>`}</div>`;
  }
  const on = onColor(c), r = lessonAcc(name), first = taughtL.labels[0];
  let dd = "";
  if (pack) { const ci = pack.ids[pack.labels.indexOf(first)]; if (ci != null) dd = doodleURL("t" + ci, thumbImg(ci, 0), 124, on); }
  else { const d = ownDrawings.get(first); if (d) dd = doodleURL("o" + first, d, 124, on); }
  const acc = r ? `<div class="acc">${pct(r.omni)}</div><div class="accl">on its quiz now. Saved drawings: ${pct(r.replay || 0)}. Ordinary: ${pct(r.plain)}</div>`
    : pack ? `<div class="accl" style="margin-top:auto">Learned. Measuring its quiz…</div>`
    : `<div class="accl" style="margin-top:auto">Your own drawings have no quiz set. Draw one on the pad to test it.</div>`;
  return `<div class="tile taught" style="--c:${c};--on:${on}"><button class="open" type="button" data-open="${esc(name)}" aria-label="Look inside ${esc(name)}"></button><div class="tn">${esc(name)}</div><span class="tno">${idx}</span>${dd ? `<img class="doodle" src="${dd}" alt="">` : ""}<span class="frz">${lockSvg}kept since v${taughtL.taughtAt}</span>${acc}</div>`;
}
function renderInside(name) {
  const box = $("inside"), l = S.lessons.find(x => x.name === name), p = PACKS.find(x => x.name === name);
  const labels = p ? p.labels : l ? l.labels : [];
  if (!l && !(p && p.labels.some(lb => forgotten.has(lb)))) { box.hidden = true; insideOpen = null; return; }
  const c = colorOf(name); box.style.setProperty("--c", c); box.hidden = false; insideOpen = name;
  const ink = hexInk();
  box.innerHTML = `<div class="ih"><div><h3><i></i>${esc(name)}</h3><p class="sub">${p ? "Learned from 150 drawings of each thing. The drawings were thrown away; four of them are shown." : "Learned from your drawings and gentle variations of them."} You can make it forget one thing exactly: its summary is deleted and nothing else moves.</p></div><button class="btn" type="button" data-close>Close</button></div>
  <div class="things5">${labels.map((lb, j) => {
    const gone = forgotten.has(lb) || !(l && l.labels.includes(lb));
    let th = "";
    if (p) th = [0, 1, 2, 3].map(k => `<img src="${doodleURL("t" + p.ids[j] + "k" + k, thumbImg(p.ids[j], k), 68, ink)}" alt="">`).join("");
    else { const d = ownDrawings.get(lb); if (d) th = `<img src="${doodleURL("o" + lb, d, 68, ink)}" alt="">`; }
    return `<div class="thing ${gone ? "gone" : ""}"><div class="th">${th}</div><div class="nm">${esc(lb)}</div>${gone ? `<div class="tl">Forgotten</div>` : `<button class="btn" type="button" data-forget="${esc(lb)}">Forget ${esc(lb)}</button>`}</div>`;
  }).join("")}</div>`;
}

/* ---------- memory charts ---------- */
function renderMemory() {
  const H = EH, last = H[H.length - 1];
  const figs = [];
  if (last && last.overall.n) {
    const firstL = H.find(h => h.kind === "pack");
    const fl = firstL ? last.lessons.find(x => x.lesson === firstL.lesson) : null;
    figs.push([pct(last.overall.omni), `omnilearn on every lesson so far`, "var(--ink)"]);
    figs.push([pct(last.overall.replay || 0), `network with saved drawings, about as many stored numbers`, "var(--ink2)"]);
    figs.push([pct(last.overall.plain), `ordinary network on the same quiz`, "var(--ink3)"]);
    if (fl && H.length > 1) figs.push([pct(fl.omni), `on the first lesson, ${fl.lesson}, today. Saved drawings ${pct(fl.replay || 0)}, ordinary ${pct(fl.plain)}`, colorOf(fl.lesson)]);
  }
  if (S.stats.classes) { const st = S.stats, per = v => Math.round(v / st.classes).toLocaleString();
    if (st.omniNumbers != null && st.replayNumbers != null) figs.push([per(st.omniNumbers), `numbers kept per thing by omnilearn, in place of drawings. The network with saved drawings keeps ${per(st.replayNumbers)}: ${st.replayK} saved drawings per thing`, "var(--ink)"]);
    figs.push(["0", `drawings kept by omnilearn, out of ${st.drawingsSeen.toLocaleString()} seen`, "var(--ink)"]); }
  $("figs").innerHTML = figs.map(([b, s, c, w]) => `<div class="fig ${w || ""}" style="--c:${c}"><b>${esc(b)}</b><span>${esc(s)}</span></div>`).join("");
  drawChart(); renderMaps();
}
function drawChart() {
  const svg = $("chart"), H = EH.filter(h => h.overall.n);
  const W = svg.clientWidth || 600, Ht = 320, l = 42, r = 96, t = 14, b = 30;
  if (!H.length) { svg.innerHTML = `<text x="${l}" y="${Ht / 2}">Teach a lesson to start the chart.</text>`; return; }
  const n = H.length, X = i => l + (W - l - r) * (n === 1 ? .5 : i / (n - 1)), Y = v => t + (Ht - t - b) * (1 - v);
  let s = [0, .25, .5, .75, 1].map(v => `<line x1="${l}" x2="${W - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)" stroke-width="1"/><text x="${l - 8}" y="${Y(v) + 4}" text-anchor="end">${v * 100}%</text>`).join("");
  const step = Math.max(1, Math.ceil(n / Math.max(2, Math.floor((W - l - r) / 46))));
  s += H.map((h, i) => i % step === 0 || i === n - 1 ? `<text x="${X(i)}" y="${Ht - 8}" text-anchor="middle">v${h.v}</text>` : "").join("");
  const po = H.map((h, i) => `${X(i)},${Y(h.overall.omni)}`).join(" "), pp = H.map((h, i) => `${X(i)},${Y(h.overall.plain)}`).join(" ");
  s += `<polygon points="${po} ${H.map((h, i) => `${X(n - 1 - i)},${Y(H[n - 1 - i].overall.plain)}`).join(" ")}" fill="var(--ink)" opacity=".07"/>`;
  s += `<polyline points="${pp}" fill="none" stroke="var(--ink3)" stroke-width="2.5" stroke-dasharray="6 5" stroke-linejoin="round"/>`;
  s += H.map((h, i) => `<circle cx="${X(i)}" cy="${Y(h.overall.plain)}" r="3.5" fill="var(--paper)" stroke="var(--ink3)" stroke-width="2"/>`).join("");
  const HR = H.map((h, i) => [h, i]).filter(([h]) => h.overall.replay != null);
  if (HR.length) { s += `<polyline points="${HR.map(([h, i]) => `${X(i)},${Y(h.overall.replay)}`).join(" ")}" fill="none" stroke="var(--ink2)" stroke-width="2.5" stroke-linejoin="round"/>`;
    s += HR.map(([h, i]) => `<circle cx="${X(i)}" cy="${Y(h.overall.replay)}" r="3.5" fill="var(--ink2)"/>`).join(""); }
  s += `<polyline points="${po}" fill="none" stroke="var(--ink)" stroke-width="3.5" stroke-linejoin="round"/>`;
  s += H.map((h, i) => `<rect x="${X(i) - 6}" y="${Y(h.overall.omni) - 6}" width="12" height="12" fill="${colorOf(h.lesson || "")}" stroke="var(--ink)" stroke-width="1.5"><title>v${h.v}: ${esc(h.lesson || "")}, ${pct(h.overall.omni)}</title></rect>`).join("");
  const L = H[n - 1];
  let yo = Y(L.overall.omni), yr = Y(L.overall.replay || 0), yp = Y(L.overall.plain); if (yr - yo < 20) yr = yo + 20; if (yp - yr < 20) yp = yr + 20;
  if (L.overall.replay != null) s += `<text x="${X(n - 1) + 12}" y="${yr + 5}" style="fill:var(--ink2);font-size:13px">saved ${pct(L.overall.replay)}</text>`;
  s += `<text x="${X(n - 1) + 12}" y="${yo + 5}" style="font-weight:700;fill:var(--ink);font-size:14px">omnilearn ${pct(L.overall.omni)}</text>`;
  s += `<text x="${X(n - 1) + 12}" y="${yp + 5}" style="fill:var(--ink3);font-size:13px">ordinary ${pct(L.overall.plain)}</text>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${Ht}`); svg.innerHTML = s;
}
let mapRival = "replay";
function renderMaps() {
  const H = EH.filter(h => h.lessons.length), order = [];
  for (const h of H) for (const x of h.lessons) if (!order.includes(x.lesson)) order.push(x.lesson);
  if (!H.length) { $("hmOmni").innerHTML = $("hmPlain").innerHTML = `<div class="empty">Fills in as you teach.</div>`; return; }
  const cols = H.length, showNum = cols <= 10 && innerWidth > 900;
  for (const [id, key] of [["hmOmni", "omni"], ["hmPlain", mapRival]]) {
    $(id).innerHTML = order.map(ln => {
      const c = colorOf(ln);
      return `<div class="hr" style="grid-template-columns:repeat(${cols},minmax(0,${cols < 8 ? 48 : 60}px))">${H.map(h => { const x = h.lessons.find(y => y.lesson === ln);
        if (!x || x[key] == null) return `<div class="hc"></div>`; const v = x[key];
        return `<div class="hc f" style="--c:${c};--a:${v.toFixed(3)};--txt:${v > .55 ? onColor(c) : "var(--ink)"}" title="${esc(ln)} after v${h.v}: ${pct(v)}">${showNum ? Math.round(v * 100) : ""}</div>`; }).join("")}</div>`;
    }).join("");
  }
}

/* ---------- the long tests (run elsewhere, loaded from results.json) ---------- */
let LR = null, LG = "lookalike";
const LSER = [["final", "omnilearn", "main", "omnilearn"], ["ridge", "closed-form memory", "dot", "closed-form"], ["replay_same_memory", "same memory spent on saved drawings", "sparse", "same memory"], ["old", "old system, 20 saved drawings each", "dash", "old system"],
  ["saved_only", "trained on 20 saved drawings each", "dash2", "saved only"], ["plain_saved", "ordinary network practising on 20 saved each", "dash3", "ordinary + saved"], ["plain", "ordinary network", "thin", "ordinary"]];
function skGap(p) { const d = Math.abs(p.ceiling.acc - p.final.acc); return d < 0.05 ? "the same as" : d <= 1 ? "within a point of" : `${d.toFixed(1)} points from`; }
const f1 = v => esc(Number(v).toFixed(1));
function ceil60() { const a = LR.proof2_ceiling.acc; return typeof a === "object" ? a[60] : a; }
async function loadLong() {
  try { const r = await fetch("results.json"); if (!r.ok) return; LR = await r.json(); } catch (e) { return; }
  $("long").hidden = false; renderLong();
}
function renderLong() {
  if (!LR) return;
  const g = LR.proof2[LG], c = LR.proof2_ceiling, f = g.final.acc, at = k => f[k], c60 = ceil60(), rs = g.replay_same_memory;
  $("gLook").classList.toggle("on", LG === "lookalike"); $("gRand").classList.toggle("on", LG === "random");
  $("gLook").setAttribute("aria-pressed", LG === "lookalike"); $("gRand").setAttribute("aria-pressed", LG === "random");
  const gap = (c60 - f[60]).toFixed(1);
  const vm = LG === "lookalike" && LR.note && LR.note.match(/over (\d+) runs: ([\d.]+)/), fv60 = vm ? +vm[2] : f[60], hard = (c.note || "").match(/reached ([\d.]+)/), cHi = hard ? +hard[1] : null;
  const lo = (c60 - fv60).toFixed(1), hi = cHi ? (cHi - fv60).toFixed(1) : null;
  $("longLead").innerHTML = `After 60 lessons it gets <b>${f1(fv60)}%</b>${vm ? ` (average of ${esc(vm[1])} runs)` : ""} with no drawings kept. That is ` +
    (hi ? `${esc(lo)} to ${esc(hi)} points under one network retrained on every drawing at once on the same base (${f1(c60)}% to ${f1(cHi)}%, depending on how hard that network is trained)` : `${esc(lo)} points under one network retrained on every drawing at once on the same base (${f1(c60)}%)`) +
    `, which keeps every drawing and breaks the rules.` + (rs ? ` A network given the same memory for saved drawings gets ${f1(rs.acc[60])}%, and the old system got ${f1(g.old.acc[60])}%.` : ` The old system got ${f1(g.old.acc[60])}%.`);
  $("longNote").textContent = LG === "lookalike" ? "Look-alike lessons put doodles that look alike in the same lesson, which is the harder case for telling lessons apart." : "Random lessons put five random kinds of doodle together.";
  drawLong();
  const p = LR.proof3, rows = [["final", "main"], ["ceiling", "ceil"], ["old", ""], ["plain_saved", ""], ["plain", ""]].filter(([k]) => p[k]);
  $("skLead").innerHTML = `Handwritten digits, then clothing photos, then doodles, then spoken digits. After all four it gets <b>${f1(p.final.acc)}%</b>, ${skGap(p)} retraining one network on all four at once (${f1(p.ceiling.acc)}%), with no examples kept. The ordinary network ends at ${f1(p.plain.acc)}%.`;
  $("skBars").innerHTML = `<div class="bt">After all four skills</div>` + rows.map(([k, cls]) => `<div class="bar ${cls}"><span>${esc(p[k].label)}</span><span class="t"><i style="width:${+p[k].acc}%"></i></span><span class="v">${f1(p[k].acc)}%</span></div>`).join("");
  $("skPer").innerHTML = `<div class="bt">Each skill: omnilearn (solid) and retraining on everything (striped)</div>` + p.skills.map((s, i) => `<div class="pairrow"><span>${esc(s)}</span><div class="two"><div><span class="t"><i style="width:${+p.final.per_skill[i]}%"></i></span><span>${f1(p.final.per_skill[i])}%</span></div><div class="c"><span class="t"><i style="width:${+p.ceiling.per_skill[i]}%"></i></span><span>${f1(p.ceiling.per_skill[i])}%</span></div></div></div>`).join("");
  $("longFoot").textContent = LR.note && /5 seeds|five seeds/i.test(LR.note) ? LR.note : "Held-out drawings. The curves are one run each (seed 0). The points at lessons 30 and 60 for retraining and the same-memory network are averages over several runs, and omnilearn's lesson-60 score in the text is the average of 6 runs. Omnilearn, retraining, the same-memory network and the closed-form memory all use the newest base.";
}
function drawLong() {
  const svg = $("longChart"), W = svg.clientWidth || 800, sm = W < 600, H = 360, l = 40, r = sm ? 124 : Math.min(300, W * .36), t = 14, b = 30;
  const g = LR.proof2[LG], xs = Object.keys(g.final.acc).map(Number), X = v => l + (W - l - r) * (v - 1) / 59, Y = v => t + (H - t - b) * (1 - v / 100);
  let s = [0, 25, 50, 75, 100].map(v => `<line x1="${l}" x2="${W - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/><text x="${l - 8}" y="${Y(v) + 4}" text-anchor="end">${v}%</text>`).join("");
  s += [1, 10, 20, 30, 40, 50, 60].map(v => `<text x="${X(v)}" y="${H - 8}" text-anchor="middle">${v === 1 && !sm ? "lesson 1" : v}</text>`).join("");
  const sty = { main: 'stroke="var(--ink)" stroke-width="4"', dot: 'stroke="var(--ink2)" stroke-width="2" stroke-dasharray="2 4" stroke-linecap="round"', dash: 'stroke="var(--ink2)" stroke-width="2.2" stroke-dasharray="8 5"',
    dash2: 'stroke="var(--ink3)" stroke-width="2" stroke-dasharray="3 3"', sparse: 'stroke="var(--ink2)" stroke-width="2.5"', solid2: 'stroke="var(--ink)" stroke-width="1.6" opacity=".55"', dash3: 'stroke="var(--ink3)" stroke-width="2" stroke-dasharray="10 3 2 3"', thin: 'stroke="var(--ink3)" stroke-width="1.6"' };
  const labs = [];
  for (const [k, name, st, short] of LSER) { const ser = g[k]; if (!ser) continue;
    const kx = Object.keys(ser.acc).map(Number).sort((p, q) => p - q);
    s += `<polyline points="${kx.map(x => `${X(x)},${Y(ser.acc[x])}`).join(" ")}" fill="none" ${sty[st]} stroke-linejoin="round"/>`;
    if (st === "sparse") s += kx.map(x => `<circle cx="${X(x)}" cy="${Y(ser.acc[x])}" r="4.5" fill="var(--paper)" stroke="var(--ink2)" stroke-width="2.5"/>`).join("");
    labs.push({ y: Y(ser.acc[60]), text: `${sm ? short : name} ${f1(ser.acc[60])}%`, main: st === "main" }); }
  const ca = LR.proof2_ceiling.acc, cpts = (typeof ca === "object" ? Object.keys(ca).map(Number) : [60]).sort((p, q) => p - q), cv = x => typeof ca === "object" ? ca[x] : ca;
  if (cpts.length > 1) s += `<polyline points="${cpts.map(x => `${X(x)},${Y(cv(x))}`).join(" ")}" fill="none" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="1 5" stroke-linecap="round"/>`;
  s += cpts.map(x => `<line x1="${X(x) - 9}" x2="${X(x) + 9}" y1="${Y(cv(x))}" y2="${Y(cv(x))}" stroke="var(--ink)" stroke-width="3"/>`).join("");
  labs.push({ y: Y(cv(60)), text: `${sm ? "retrain all" : "retraining on everything"} ${f1(cv(60))}%`, main: false });
  labs.sort((a, b) => a.y - b.y); for (let i = 1; i < labs.length; i++) if (labs[i].y - labs[i - 1].y < 16) labs[i].y = labs[i - 1].y + 16;
  s += labs.map(o => `<text class="lab ${o.main ? "main" : ""}" x="${X(60) + 12}" y="${o.y + 4}">${esc(o.text)}</text>`).join("");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = s;
}

/* ---------- versions ---------- */
function renderVersions() {
  const byV = new Map(EH.map(h => [h.v, h])), H = S.history.map(h => byV.get(h.v) || h);
  if (!H.length) { $("vers").innerHTML = `<div class="vempty">Version 0: the frozen base and expansion, nothing learned yet.</div>`; return; }
  $("vers").innerHTML = H.map((h, i) => {
    const c = colorOf(h.lesson || ""), lb = (h.labels || []).join(", ");
    let t, d;
    if (h.kind === "pack") { t = `Taught ${h.lesson}`; d = `${h.drawings.toLocaleString()} drawings seen, then thrown away. Took ${(h.ms / 1000).toFixed(1)} s.`; }
    else if (h.kind === "custom") { t = `Taught your lesson ${h.lesson}`; d = `${h.drawings} of your drawings of ${lb}, plus variations. Took ${(h.ms / 1000).toFixed(1)} s.`; }
    else if (h.kind === "correct") { t = h.isNew ? `Learned something new: ${lb}` : `Learned from your drawing: ${lb}`; d = `One drawing plus seven gentle variations. Took ${(h.ms / 1000).toFixed(1)} s.`; }
    else { t = `Forgot ${lb} exactly`; d = `Its summary was deleted. Nothing else moved.`; }
    const sc = h.overall.n ? `All lessons ${pct(h.overall.omni)}. Saved drawings ${pct(h.overall.replay || 0)}. Ordinary ${pct(h.overall.plain)}.` : h.light && h.kind !== "correct" && h.kind !== "custom" ? "Measuring its quiz…" : "";
    return `<div class="ver ${h.kind === "forget" ? "forget" : ""}" style="--c:${c}"><div class="vn">v${h.v}${i === H.length - 1 ? `<span class="now">now</span>` : ""}</div><div class="vt">${esc(t)}</div><div class="vd">${esc(d)}</div><div class="vs">${esc(sc)}</div></div>`;
  }).join("");
  const v = $("vers"); requestAnimationFrame(() => v.scrollTo({ left: v.scrollWidth, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }));
}

/* ---------- jobs ---------- */
function enqueue(job, quiet) { jobs.push(job); renderShelf(); run(); }
async function run() {
  if (running) return; running = true;
  while (jobs.length) {
    if (jobs[0].background) while (performance.now() - lastInteract < 1500) await sleep(120); // let a person's drawing be answered first
    const j = jobs.shift(); current = j; renderShelf();
    if (!j.quiet) toast(j.kind === "pack" ? `Learning ${j.name}…` : j.kind === "custom" ? `Learning your lesson ${j.name}…` : j.kind === "forget" ? `Forgetting ${j.label}…` : `Learning from your drawing…`, j.color);
    busyMemory(j); flyIn(j);
    await sleep(30);
    try {
      let res;
      const op = { pack: "teachPack", custom: "teachCustom", correct: "correct", forget: "forget" }[j.kind];
      const args = j.kind === "pack" ? [j.index] : j.kind === "custom" ? [j.name, j.items] : j.kind === "correct" ? [j.label, j.lesson, j.strokes, j.isNew] : j.kind === "forget" ? [j.label] : [];
      if (op) { res = await call(op, ...args, true); examine(op, [...args, true], j.replay ? "light" : "measure"); }
      else if (j.kind === "restore") { res = { state: await call("restoreHistory", j.history), entry: null }; examine(null, [j.history], "restore"); }
      if (j.kind === "forget" && res.ok) forgotten.add(j.label);
      if (j.kind === "pack") for (const lb of PACKS[j.index].labels) forgotten.delete(lb);
      if (!j.replay && !j.noLog) { log.push(j.logItem); }
      current = null; busyMemory(null);
      if (j.replay && jobs.length && jobs[0].replay) { S = res.state; for (const l of S.lessons) { colorOf(l.name); for (const lb of l.labels) labelLesson.set(lb, l.name); } renderHeader(); renderShelf(); $("vinfo").innerHTML = `Picking up where you left off<br>${jobs.length} change${jobs.length > 1 ? "s" : ""} to go`; continue; }
      applyState(res.state, res.entry);
      if (!j.quiet && res.entry) toast(doneText(j, res.entry), colorOf(res.entry.lesson || ""));
      if (j.kind === "restore") save();
      if (j.after) j.after(res);
    } catch (e) { console.error(e); current = null; busyMemory(null); toast("That didn't work: " + e.message); renderShelf(); }
  }
  running = false; current = null; renderShelf();
}
function doneText(j, e) {
  const s = (e.ms / 1000).toFixed(1);
  if (j.kind === "pack") return `Learned ${j.name} in ${s} s. Measuring its quiz now.`;
  if (j.kind === "custom") return `Learned your lesson ${j.name} in ${s} s. Draw one of them to test it.`;
  if (j.kind === "forget") return `Forgot ${j.label}. Everything else is untouched.`;
  return `Learned it in ${s} s. Look at the answer now.`;
}
function teachPack(i, opt = {}) { const p = PACKS[i]; if (!p || jobs.find(j => j.name === p.name) || (current && current.name === p.name) || S.lessons.find(l => l.name === p.name && l.labels.length === p.labels.length)) return;
  enqueue({ kind: "pack", index: i, name: p.name, color: colorOf(p.name), logItem: { t: "pack", i }, ...opt }); }

/* ---------- learning motion ---------- */
function busyMemory(j) {
  const st = $("vSum").closest(".stage");
  if (!j) { st.classList.remove("busy"); return; }
  st.style.setProperty("--c", j.color || colorOf(j.name)); st.classList.add("busy");
  $("sumNote").textContent = j.kind === "forget" ? `Deleting the summary of ${j.label}…` : `Summarising ${j.kind === "correct" ? "your drawing" : j.name}…`;
}
function flyIn(j) {
  if (j.quiet || matchMedia("(prefers-reduced-motion: reduce)").matches || j.kind === "forget") return;
  const target = $("vSum").getBoundingClientRect(); if (!target.width) return;
  let srcs = [];
  if (j.kind === "pack") { const p = PACKS[j.index], c = onColor(colorOf(p.name)) === "#ffffff" ? colorOf(p.name) : "#151515";
    p.ids.forEach((ci, k) => { for (let t = 0; t < 3; t++) srcs.push(doodleURL("t" + ci + "k" + t, thumbImg(ci, t), 68, colorOf(p.name))); }); }
  else if (j.kind === "custom") j.items.forEach(it => it.drawings.forEach(d => { const im = OmniEngine.rasterize(d); if (im) srcs.push(doodleCanvas(im, 68, colorOf(j.name)).toDataURL()); }));
  else if (j.kind === "correct") { const im = OmniEngine.rasterize(j.strokes); if (im) srcs = Array(6).fill(doodleCanvas(im, 68, colorOf(j.lesson)).toDataURL()); }
  const tileEl = [...document.querySelectorAll(".tile[data-name]")].find(t => t.dataset.name === j.name);
  const from = j.kind === "correct" ? $("pad").getBoundingClientRect() : tileEl ? tileEl.getBoundingClientRect() : { left: innerWidth / 2, top: innerHeight, width: 0, height: 0 };
  srcs.slice(0, 18).forEach((src, i) => {
    const im = new Image(); im.src = src; im.className = "fly"; im.alt = "";
    const x0 = from.left + from.width * (.2 + .6 * Math.random()) - 24, y0 = from.top + from.height * (.2 + .6 * Math.random()) - 24;
    const x1 = target.left + target.width * (.1 + .3 * Math.random()) - 24, y1 = target.top + target.height * (.2 + .6 * Math.random()) - 24;
    im.style.left = x0 + "px"; im.style.top = y0 + "px"; document.body.appendChild(im);
    const an = im.animate([{ transform: "translate(0,0) scale(.6) rotate(0deg)", opacity: 0 }, { opacity: 1, offset: .18 },
      { transform: `translate(${(x1 - x0) * .5}px,${(y1 - y0) * .5 - 60}px) scale(1) rotate(${(Math.random() - .5) * 30}deg)`, opacity: 1, offset: .55 },
      { transform: `translate(${x1 - x0}px,${y1 - y0}px) scale(.25)`, opacity: 0 }], { duration: 1100, delay: i * 55, easing: "cubic-bezier(.45,0,.2,1)", fill: "both" });
    an.onfinish = () => im.remove();
  });
}

/* ---------- toast ---------- */
let tt = 0;
function toast(msg, c) { const t = $("toast"); t.textContent = msg; t.style.setProperty("--c", c || "var(--ink)"); t.classList.add("show"); clearTimeout(tt); tt = setTimeout(() => t.classList.remove("show"), 3200); }

/* ---------- correction picker ---------- */
function openPick() {
  if (!pad.strokes.length) return;
  $("pick").hidden = false; $("pickQ").value = ""; $("pickNew").value = ""; listPick(); setTimeout(() => $("pickQ").focus(), 30);
}
function listPick() {
  const q = $("pickQ").value.trim().toLowerCase();
  const items = S.classes.filter(c => !q || c.label.toLowerCase().includes(q));
  $("pickList").innerHTML = items.map(c => { const col = colorOf(c.lesson); return `<button class="chip" type="button" style="--c:${col};--on:${onColor(col)}" data-label="${esc(c.label)}" data-lesson="${esc(c.lesson)}">${esc(c.label)}</button>`; }).join("") || `<span class="sub">Nothing it knows matches. Teach it as something new below.</span>`;
}
function correct(label, lesson, isNew) {
  $("pick").hidden = true; const strokes = pad.strokes.map(s => s.slice());
  if (isNew) { colorOf(lesson); const img = OmniEngine.rasterize(strokes); if (img) ownDrawings.set(label, img); }
  enqueue({ kind: "correct", name: lesson, label, lesson, strokes, isNew, color: colorOf(lesson), logItem: { t: "correct", label, lesson, strokes, isNew } });
}

/* ---------- make your own lesson ---------- */
let opad = null, things = [], sel = 0;
function openOwn() {
  $("own").hidden = false;
  if (!things.length) things = [0, 1, 2].map(() => ({ name: "", drawings: [] }));
  if (!opad) opad = Pad($("opad"), { onChange: () => { } });
  setTimeout(() => { opad.size(); renderThings(); $("ownName").focus(); }, 20);
}
function renderThings() {
  const ink = hexInk();
  $("things").innerHTML = things.map((t, i) => `<div class="trow ${i === sel ? "sel" : ""}"><button class="pick" type="button" data-sel="${i}">${i === sel ? "Drawing" : "Draw"}</button><input type="text" maxlength="24" id="tname${i}" data-name="${i}" value="${esc(t.name)}" placeholder="Thing ${i + 1}, for example ${["smiley", "star", "heart", "arrow", "spiral"][i]}" aria-label="Name of thing ${i + 1}"><span class="cnt">${t.drawings.length} drawing${t.drawings.length === 1 ? "" : "s"}</span><div class="dr">${t.drawings.map((d, k) => { const im = OmniEngine.rasterize(d); return `<button type="button" data-rm="${i}:${k}" aria-label="Remove this drawing"><img src="${im ? doodleCanvas(im, 80, ink).toDataURL() : ""}" alt=""></button>`; }).join("")}</div></div>`).join("")
    + (things.length < 5 ? `<button class="btn" type="button" id="addThing">Add another thing</button>` : "");
  ownStatus();
}
function ownStatus() {
  const ready = things.filter(t => t.name.trim() && t.drawings.length), known = new Set(S.classes.map(c => c.label));
  const clash = ready.find(t => known.has(t.name.trim()));
  const dup = new Set(ready.map(t => t.name.trim())).size !== ready.length;
  $("ownGo").disabled = !ready.length || !!clash || dup;
  $("ownStatus").textContent = clash ? `It already knows “${clash.name.trim()}”. Pick another name.` : dup ? "Two things have the same name." :
    ready.length ? `${ready.length} thing${ready.length > 1 ? "s" : ""} ready. ${ready.some(t => t.drawings.length < 3) ? "Three drawings each works best." : "Looks good."}` : "Name a thing and add a drawing of it.";
  const t = things[sel]; $("ohint").textContent = t ? (t.name.trim() ? `Drawing “${t.name.trim()}”. Add each drawing, then draw the next.` : `Name thing ${sel + 1} on the right, then draw it here.`) : "";
}
function addDrawing() {
  if (!opad.strokes.length) { toast("Draw something first."); return; }
  const t = things[sel]; t.drawings.push(opad.strokes.map(s => s.slice())); opad.clear();
  if (t.drawings.length >= 3) { const nx = things.findIndex(x => x.drawings.length < 3); if (nx >= 0) sel = nx; }
  renderThings();
}
function teachOwn() {
  const ready = things.filter(t => t.name.trim() && t.drawings.length);
  let name = $("ownName").value.trim() || "My drawings"; const base = name; let k = 2;
  while (S.lessons.find(l => l.name === name) || PACKS.find(p => p.name === name) || jobs.find(j => j.name === name)) name = `${base} ${k++}`;
  const items = ready.map(t => ({ label: t.name.trim(), drawings: t.drawings }));
  for (const it of items) { const im = OmniEngine.rasterize(it.drawings[0]); if (im) ownDrawings.set(it.label, im); }
  colorOf(name); $("own").hidden = true; things = []; sel = 0; opad.clear();
  enqueue({ kind: "custom", name, items, color: colorOf(name), logItem: { t: "custom", name, items } });
  document.getElementById("machine").scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ---------- events ---------- */
let pad;
function bind() {
  pad = Pad($("pad"), {
    onImageCleared: () => leaveQuiz(),
    onChange: k => { lastInteract = performance.now(); penDown = k !== "end"; if (k === "start") { leaveQuiz(); $("padEmpty").hidden = true; } requestSee(); }
  });
  $("undo").onclick = () => { if (mode === "quiz") { pad.clear(); leaveQuiz(); } else pad.undo(); $("padEmpty").hidden = !!pad.strokes.length; requestSee(); };
  $("clear").onclick = () => { pad.clear(); leaveQuiz(); $("padEmpty").hidden = false; requestSee(); };
  $("quizme").onclick = () => { lastInteract = performance.now(); quizMe(); };
  $("fbYes").onclick = () => { toast("Good. Nothing new to learn from that one."); $("fb").hidden = true; };
  $("fbNo").onclick = openPick;
  $("pickX").onclick = () => { $("pick").hidden = true; };
  $("pickQ").oninput = listPick;
  $("pickList").onclick = e => { const b = e.target.closest("[data-label]"); if (b) correct(b.dataset.label, b.dataset.lesson, false); };
  const goNew = () => { const v = $("pickNew").value.trim(); if (!v) { $("pickNew").focus(); return; }
    const ex = S.classes.find(c => c.label.toLowerCase() === v.toLowerCase()); ex ? correct(ex.label, ex.lesson, false) : correct(v, "Your drawings", true); };
  $("pickNewGo").onclick = goNew; $("pickNew").onkeydown = e => { if (e.key === "Enter") goNew(); };
  $("shelf").onclick = e => {
    const t = e.target.closest("[data-teach]"); if (t && t.dataset.teach !== "") return teachPack(+t.dataset.teach);
    const o = e.target.closest("[data-open]"); if (o) { const n = o.dataset.open; if (insideOpen === n) { $("inside").hidden = true; insideOpen = null; } else { renderInside(n); $("inside").scrollIntoView({ behavior: "smooth", block: "nearest" }); } return; }
    if (e.target.closest("[data-own]")) openOwn();
  };
  $("inside").onclick = e => {
    if (e.target.closest("[data-close]")) { $("inside").hidden = true; insideOpen = null; return; }
    const f = e.target.closest("[data-forget]"); if (f) { const lb = f.dataset.forget; f.disabled = true;
      enqueue({ kind: "forget", name: "forget:" + lb, label: lb, color: colorOf(labelLesson.get(lb) || ""), logItem: { t: "forget", label: lb } }); }
  };
  $("gLook").onclick = () => { LG = "lookalike"; renderLong(); }; $("gRand").onclick = () => { LG = "random"; renderLong(); };
  const setMap = k => { mapRival = k; $("mapReplay").classList.toggle("on", k === "replay"); $("mapPlain").classList.toggle("on", k === "plain");
    $("mapReplay").setAttribute("aria-pressed", k === "replay"); $("mapPlain").setAttribute("aria-pressed", k === "plain");
    $("hmRivalName").textContent = k === "replay" ? "Network with saved drawings, same quiz" : "Ordinary network, same quiz"; renderMaps(); };
  $("mapReplay").onclick = () => setMap("replay"); $("mapPlain").onclick = () => setMap("plain");
  $("teachRest").onclick = () => { for (const p of PACKS) if (!S.lessons.find(l => l.name === p.name)) teachPack(p.index, { quiet: false, background: true }); };
  $("makeOwn").onclick = openOwn;
  $("ownX").onclick = () => { $("own").hidden = true; };
  $("oclear").onclick = () => opad.clear(); $("oadd").onclick = addDrawing; $("ownGo").onclick = teachOwn;
  $("things").onclick = e => {
    const s = e.target.closest("[data-sel]"); if (s) { sel = +s.dataset.sel; renderThings(); return; }
    const r = e.target.closest("[data-rm]"); if (r) { const [i, k] = r.dataset.rm.split(":").map(Number); things[i].drawings.splice(k, 1); renderThings(); return; }
    if (e.target.id === "addThing") { things.push({ name: "", drawings: [] }); sel = things.length - 1; renderThings(); }
  };
  $("things").oninput = e => { const i = e.target.dataset.name; if (i != null) { things[+i].name = e.target.value; ownStatus(); } };
  $("things").addEventListener("focusin", e => { const i = e.target.dataset.name; if (i != null && +i !== sel) { sel = +i; document.querySelectorAll(".trow").forEach((r, k) => { r.classList.toggle("sel", k === sel); r.querySelector(".pick").textContent = k === sel ? "Drawing" : "Draw"; }); ownStatus(); } });
  let armed = 0;
  $("resetBtn").onclick = async () => {
    const b = $("resetBtn");
    if (!armed) { armed = setTimeout(() => { armed = 0; b.textContent = "Start over"; }, 4000); b.textContent = "Yes, forget everything"; return; }
    clearTimeout(armed); armed = 0; b.textContent = "Start over"; jobs = [];
    const st = await call("reset"); if (!host.shared) await exam("reset"); EH = []; log = []; tally.n = tally.omni = tally.plain = tally.replay = 0; forgotten.clear(); renderScore(); save();
    S = null; applyState(st, null); pad.clear(); leaveQuiz(); $("padEmpty").hidden = false; $("inside").hidden = true; insideOpen = null;
    toast("Started over. It knows nothing now.");
  };
  for (const id of ["pick", "own"]) $(id).addEventListener("click", e => { if (e.target.id === id) $(id).hidden = true; });
  addEventListener("keydown", e => { if (e.key === "Escape") { $("pick").hidden = true; $("own").hidden = true; } });
  let rz = 0; new ResizeObserver(() => { cancelAnimationFrame(rz); rz = requestAnimationFrame(() => { if (!S) return; drawChart(); if (LR) drawLong(); renderTrace(lastSee); }); }).observe(document.body);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { dcache.clear(); if (S) applyState(S, null); pad.redraw(); });
}

/* ---------- boot ---------- */
function openingLessons() {
  toast("Teaching its first three lessons, live in your browser.");
  OPENING.forEach((i, n) => teachPack(i, { quiet: true, background: n > 0, after: n ? null : () => { if (!pad.strokes.length && mode === "draw") quizMe(); } }));
}
async function boot() {
  try {
    DATA = await loadData();
    QI = b64(DATA.quizI); TI = b64(DATA.thumbI);
    PACKS = DATA.packs.map(([name, ids], i) => ({ name, ids, labels: ids.map(k => DATA.cats[k]), index: i }));
    PACKS.forEach((p, i) => lessonColor.set(p.name, PACK_COLORS[i % PACK_COLORS.length]));
    $("ltext").textContent = "Starting the networks";
    host = await OmniHost.start(DATA, { noWorker: /noworker/.test(location.search) });
    window.__omni = { host, get EH() { return EH; }, get examPending() { return examPending; }, get S() { return S; }, get jobs() { return jobs; }, get running() { return running; }, get lastSee() { return lastSee; }, get mode() { return mode; }, tally };
    $("loading").hidden = true; $("app").hidden = false;
    bind(); loadLong();
    applyState(await call("state"), null);
    let saved = null; try { saved = JSON.parse(localStorage.getItem(LOG_KEY) || "null"); } catch (e) { }
    if (saved && saved.log && saved.log.length) {
      for (const [k, v] of saved.colors || []) if (!PACKS.find(p => p.name === k)) lessonColor.set(k, v);
      const n = saved.log.length, lastV = saved.history && saved.history.length ? saved.history[saved.history.length - 1].v : n;
      $("resumeText").textContent = `Last time you got to version ${lastV}, with ${n} change${n > 1 ? "s" : ""}. Picking up replays them here, which takes about ${Math.max(2, Math.round(n * 2))} seconds.`;
      $("resume").hidden = false;
      const choice = await new Promise(res => { $("resumeYes").onclick = () => res(true); $("resumeNo").onclick = () => res(false); });
      $("resume").hidden = true;
      if (choice) {
        Object.assign(tally, saved.tally || {}); renderScore(); log = saved.log.slice();
        toast(`Replaying ${n} change${n > 1 ? "s" : ""}. You can draw while it catches up.`);
        for (const it of saved.log) {
          if (it.t === "pack") enqueue({ kind: "pack", index: it.i, name: PACKS[it.i].name, color: colorOf(PACKS[it.i].name), replay: true, quiet: true, background: true });
          else if (it.t === "custom") { for (const x of it.items) { const im = OmniEngine.rasterize(x.drawings[0]); if (im) ownDrawings.set(x.label, im); } enqueue({ kind: "custom", name: it.name, items: it.items, replay: true, quiet: true, background: true }); }
          else if (it.t === "correct") { if (it.isNew) { const im = OmniEngine.rasterize(it.strokes); if (im) ownDrawings.set(it.label, im); } enqueue({ kind: "correct", name: it.lesson, label: it.label, lesson: it.lesson, strokes: it.strokes, isNew: it.isNew, replay: true, quiet: true, background: true }); }
          else if (it.t === "forget") { forgotten.add(it.label); enqueue({ kind: "forget", name: "forget:" + it.label, label: it.label, replay: true, quiet: true, background: true }); }
        }
        enqueue({ kind: "restore", name: "restore", history: saved.history || [], replay: false, quiet: true, noLog: true });
      } else { log = []; save(); openingLessons(); }
    } else {
      openingLessons();
    }
    let opened = false;
    const wait = setInterval(() => {
      if (!opened && S.lessons.length) { opened = true; toast(jobs.length || running ? "Ready to try. It keeps learning its first lessons in the background." : "Ready. Draw something, press Quiz me, or teach another lesson."); window.__omni.readyAt = performance.now(); }
      if (opened && !running && !jobs.length) clearInterval(wait);
    }, 100);
  } catch (e) {
    console.error(e); $("ltext").textContent = "Something went wrong while loading: " + e.message + ". Reload the page to try again.";
  }
}
boot();
}
