/* omnilearn app core: wraps the engine (engine.js, owned by the integrator) with what the app needs on top.
 * Runs inside a Web Worker (built as a blob by host.js) or, if workers are unavailable, on the page itself (host.js).
 * Everything here is real: no numbers are made up.
 *   - a picture of the learned memory: block sums of the 1024x1024 summary matrix G at 32x32, which equal
 *     sum over drawings of (block sums of h)(block sums of h)^T, so they are tracked exactly alongside the engine
 *   - per-category slot pictures (block sums of each category's feature sum)
 *   - the quiz history after every change, for the charts
 *   - the drawings a person taught (strokes), kept so their own lessons can be forgotten exactly
 */
(function (root) {
  "use strict";
  const VB = 32; // memory picture is VB x VB blocks
  function makeCore(OE) {
    let E = null, D = 0, BS = 0;
    let gpic = null, delta = null, slots = new Map(), history = [], custom = new Map(), version = 0, events = [];
    function blocks(h) { const s = new Float64Array(VB); for (let j = 0; j < D; j++) s[(j / BS) | 0] += h[j]; return s; }
    function track(label, feats, w) { // mirror of the engine's update, at block resolution
      let slot = slots.get(label); if (!slot) { slot = new Float64Array(VB); slots.set(label, slot); }
      for (const f of feats) { const s = blocks(E.expand(f));
        for (let a = 0; a < VB; a++) { slot[a] += w * s[a]; const sa = w * s[a]; for (let b = 0; b < VB; b++) { gpic[a * VB + b] += sa * s[b]; delta[a * VB + b] += sa * s[b]; } } }
    }
    function memPicture() {
      // show structure, not size: correlation between blocks, contrast-stretched; plus where the last change wrote
      const N = VB * VB, c = new Float64Array(N), g = new Float32Array(N), d = new Float32Array(N);
      for (let a = 0; a < VB; a++) for (let b = 0; b < VB; b++) { const den = Math.sqrt(gpic[a * VB + a] * gpic[b * VB + b]); c[a * VB + b] = den > 0 ? gpic[a * VB + b] / den : 0; }
      const off = []; for (let a = 0; a < VB; a++) for (let b = 0; b < VB; b++) if (a !== b && c[a * VB + b] > 0) off.push(c[a * VB + b]);
      off.sort((x, y) => x - y);
      if (off.length) { const lo = off[Math.floor(off.length * .03)], hi = off[Math.floor(off.length * .97)];
        for (let i = 0; i < N; i++) g[i] = c[i] <= 0 ? 0 : Math.max(0, Math.min(1, (c[i] - lo) / Math.max(1e-9, hi - lo))); }
      let dm = 0; for (const v of delta) dm = Math.max(dm, Math.abs(v));
      if (dm > 0) for (let i = 0; i < N; i++) d[i] = Math.abs(delta[i]) / dm;
      const sl = {}; for (const [k, v] of slots) { let mx = 0; for (const x of v) mx = Math.max(mx, Math.abs(x)); sl[k] = Array.from(v, x => mx ? x / mx : 0); }
      return { g, d, slots: sl };
    }
    function snapshot(kind, info, light) {
      version++;
      if (light) { const entry = { v: version, kind, ...info, t: Date.now(), overall: { omni: 0, plain: 0, n: 0 }, lessons: [], stats: E.stats(), light: true }; history.push(entry); return entry; }
      const q = E.quiz(), merged = new Map();
      for (const r of q.lessons) { const m = merged.get(r.lesson) || { lesson: r.lesson, omni: 0, plain: 0, n: 0 };
        m.omni += r.omni * r.n; m.plain += r.plain * r.n; m.n += r.n; merged.set(r.lesson, m); }
      const lessons = [...merged.values()].map(m => ({ lesson: m.lesson, omni: m.omni / m.n, plain: m.plain / m.n, n: m.n }));
      const st = E.stats();
      const entry = { v: version, kind, ...info, t: Date.now(), overall: q.overall, lessons, stats: st };
      history.push(entry); return entry;
    }
    function state() {
      const ls = new Map();
      for (const l of E.lessons()) { const x = ls.get(l.name) || { name: l.name, labels: [], source: l.source, taughtAt: l.taughtAt, examples: 0 };
        for (const lb of l.labels) if (!x.labels.includes(lb)) x.labels.push(lb); x.examples += l.examples; ls.set(l.name, x); }
      return { version, lessons: [...ls.values()], classes: E.classes().map(c => ({ label: c.label, lesson: c.lesson, n: c.n, source: c.source })),
        stats: E.stats(), history, memory: memPicture(), D, lambda: E.lambda };
    }
    function see(f) {
      if (!E.classes().length) return { empty: true };
      const h = E.expand(f);
      const idx = []; for (let j = 0; j < D; j++) if (h[j] > 0) idx.push(j);
      let hm = 0; for (const v of h) if (v > hm) hm = v;
      return { predict: E.predict(f, 1000), lessons: E.lessonScores(f), plain: E.plainPredict(f, 3),
        base: Array.from(f), expanded: Array.from(h), active: idx.length, hmax: hm };
    }
    const api = {
      async load(data, opt) {
        E = await OE.load(data, opt || {}); D = E.D; BS = D / VB; gpic = new Float64Array(VB * VB); delta = new Float64Array(VB * VB);
        return { D, packs: E.packs.map(p => ({ name: p.name, labels: p.labels })) };
      },
      async teachPack(i, light) { delta.fill(0);
        const p = E.packs[i], t0 = Date.now();
        const l = await E.teachPack(i);
        p.labels.forEach((lb, j) => track(lb, p.teachFeats[j], 150 / p.teachFeats[j].length));
        return { entry: snapshot("pack", { lesson: p.name, labels: p.labels.slice(), drawings: l.examples, ms: Date.now() - t0, parts: l.ms }, light), state: state() };
      },
      // items: [{label, drawings: [strokes, ...]}]; each drawing also adds gentle variations
      async teachCustom(name, items, light) { delta.fill(0);
        const t0 = Date.now(), rec = [];
        const its = items.map(it => { const fs = []; for (const s of it.drawings) for (const v of E.drawingFeatures(s, true)) fs.push(v.f); rec.push({ label: it.label, feats: fs }); return { label: it.label, feats: fs }; });
        const l = await E.teach(name, its, { source: "custom" });
        for (const r of rec) { track(r.label, r.feats, 150 / r.feats.length); custom.set(r.label, { feats: r.feats, w: 150 / r.feats.length }); }
        return { entry: snapshot("custom", { lesson: name, labels: items.map(i => i.label), drawings: items.reduce((a, i) => a + i.drawings.length, 0), ms: Date.now() - t0, parts: l.ms }, light), state: state() };
      },
      // one drawing corrected by the person: added to that category with a modest weight
      async correct(label, lesson, strokes, isNew, light) { delta.fill(0);
        const t0 = Date.now(), fs = E.drawingFeatures(strokes, true).map(v => v.f), weight = isNew ? 1 : 0.25;
        const l = await E.teach(lesson, [{ label, feats: fs }], { source: isNew ? "custom" : "correction", weight, plainSteps: 60 });
        track(label, fs, 150 / fs.length * weight);
        if (isNew) custom.set(label, { feats: fs, w: 150 / fs.length });
        return { entry: snapshot("correct", { lesson, labels: [label], drawings: 1, isNew, ms: Date.now() - t0, parts: l.ms }, light), state: state() };
      },
      async forget(label, light) { delta.fill(0);
        const t0 = Date.now(); let ok = false, lesson = null;
        const cls = E.classes().find(c => c.label === label); if (cls) lesson = cls.lesson;
        const p = E.packs.find(p => p.labels.includes(label));
        if (p) { ok = E.forgetPackLabel(label); if (ok) track(label, p.teachFeats[p.labels.indexOf(label)], -150 / p.teachFeats[0].length); }
        else if (custom.has(label)) { const c = custom.get(label); ok = E.forget(label, c.feats); if (ok) track(label, c.feats, -c.w); custom.delete(label); }
        if (ok) slots.delete(label);
        return { ok, entry: ok ? snapshot("forget", { lesson, labels: [label], ms: Date.now() - t0 }, light) : null, state: state() };
      },
      seeStrokes(strokes) { const img = E.rasterize(strokes); if (!img) return { empty: true }; const r = see(E.features(img)); r.img = Array.from(img); return r; },
      seeQuiz(pi, j, k) { return see(E.packs[pi].quizFeats[j][k]); },
      quizFull() { return E.quiz(); },
      restoreHistory(h) { if (Array.isArray(h) && h.length && h[h.length - 1].v === version) history = h; return state(); },
      state() { return state(); },
      reset() { E.reset(); gpic.fill(0); delta.fill(0); slots.clear(); custom.clear(); history = []; version = 0; return state(); }
    };
    return api;
  }
  root.OmniCore = { makeCore };
})(typeof self !== "undefined" ? self : globalThis);
