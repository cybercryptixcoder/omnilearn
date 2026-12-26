/* omnilearn app core: wraps the engine (engine.js, owned by the integrator) with what the app needs on top.
 * Runs inside a Web Worker (built as a blob by host.js) or, if workers are unavailable, on the page itself.
 * Everything here is real: no numbers are made up.
 *   - the quiz history after every change, for the charts (both the answering head and the closed-form memory)
 *   - teaching from a person's drawings (own lessons, one-drawing corrections) and exact forgetting of them
 *   - what is kept: numbers stored by the per-thing summaries and the per-lesson experts
 */
(function (root) {
  "use strict";
  const FIX = "~fix~"; // corrections of a known thing are taught under a private lesson name, so they never replace that lesson's expert
  function makeCore(OE) {
    let E = null, history = [], custom = new Map(), version = 0;
    const visible = name => !String(name).startsWith(FIX);
    function kept() {
      const g = E.gaussStoredNumbers ? E.gaussStoredNumbers() : 0, ls = new Map();
      for (const l of E.lessons()) if (visible(l.name)) { const s = ls.get(l.name) || new Set(); l.labels.forEach(x => s.add(x)); ls.set(l.name, s); }
      let ex = 0; for (const s of ls.values()) if (s.size > 1) ex += 128 * 128 + 128 + 128 * s.size + s.size; // one small frozen network per lesson
      return { summaries: g, experts: ex, total: g + ex };
    }
    function quizEntry() {
      const q = E.quiz(), merged = new Map();
      for (const r of q.lessons) { if (!visible(r.lesson)) continue;
        const m = merged.get(r.lesson) || { lesson: r.lesson, omni: 0, plain: 0, replay: 0, ridge: 0, n: 0 };
        m.omni += r.omni * r.n; m.plain += r.plain * r.n; m.replay += (r.replay || 0) * r.n; m.ridge += (r.ridge || 0) * r.n; m.n += r.n; merged.set(r.lesson, m); }
      const lessons = [...merged.values()].map(m => ({ lesson: m.lesson, omni: m.omni / m.n, plain: m.plain / m.n, replay: m.replay / m.n, ridge: m.ridge / m.n, n: m.n }));
      const n = lessons.reduce((a, l) => a + l.n, 0), avg = k => n ? lessons.reduce((a, l) => a + l[k] * l.n, 0) / n : 0;
      return { overall: { omni: avg("omni"), plain: avg("plain"), replay: avg("replay"), ridge: avg("ridge"), n }, lessons };
    }
    function snapshot(kind, info, light) {
      version++;
      const entry = { v: version, kind, ...info, t: Date.now(), stats: E.stats(), kept: kept(),
        ...(light ? { overall: { omni: 0, plain: 0, replay: 0, n: 0 }, lessons: [], light: true } : quizEntry()) };
      history.push(entry); return entry;
    }
    function state() {
      const ls = new Map();
      for (const l of E.lessons()) { if (!visible(l.name)) continue;
        const x = ls.get(l.name) || { name: l.name, labels: [], source: l.source, taughtAt: l.taughtAt, examples: 0 };
        for (const lb of l.labels) if (!x.labels.includes(lb)) x.labels.push(lb); x.examples += l.examples; ls.set(l.name, x); }
      return { version, lessons: [...ls.values()], classes: E.classes().map(c => ({ label: c.label, lesson: c.lesson, n: c.n, source: c.source })),
        stats: E.stats(), history, kept: kept(), head: E.head ? E.head() : "ridge" };
    }
    function see(f) {
      if (!E.classes().length) return { empty: true };
      const r = { predict: E.predict(f, 1000), lessons: E.lessonScores(f), plain: E.plainPredict(f, 3), replay: E.replayPredict ? E.replayPredict(f, 3) : [], base: Array.from(f) };
      try { const m = E.predict(f, 1, "ridge")[0]; if (m) r.memory = m; } catch (e) { }
      return r;
    }
    const api = {
      async load(data, opt) { E = await OE.load(data, { quizBoth: true, ...(opt || {}) }); return { D: E.D, packs: E.packs.map(p => ({ name: p.name, labels: p.labels })) }; },
      async teachPack(i, light) {
        const p = E.packs[i], t0 = Date.now(), l = await E.teachPack(i);
        return { entry: snapshot("pack", { lesson: p.name, labels: p.labels.slice(), drawings: l.examples, ms: Date.now() - t0, parts: l.ms }, light), state: state() };
      },
      // items: [{label, drawings: [strokes, ...]}]; each drawing also adds gentle variations
      async teachCustom(name, items, light) {
        const t0 = Date.now();
        const its = items.map(it => { const fs = []; for (const s of it.drawings) for (const v of E.drawingFeatures(s, true)) fs.push(v.f); return { label: it.label, feats: fs }; });
        const l = await E.teach(name, its, { source: "custom" });
        for (const r of its) custom.set(r.label, { feats: r.feats });
        return { entry: snapshot("custom", { lesson: name, labels: items.map(i => i.label), drawings: items.reduce((a, i) => a + i.drawings.length, 0), ms: Date.now() - t0, parts: l.ms }, light), state: state() };
      },
      // one drawing corrected by the person: added to that thing's summary (a new thing gets its own)
      async correct(label, lesson, strokes, isNew, light) {
        const t0 = Date.now(), fs = E.drawingFeatures(strokes, true).map(v => v.f);
        const known = E.classes().some(c => c.label === label);
        const l = await E.teach(known ? FIX + label : lesson, [{ label, feats: fs }], { source: isNew ? "custom" : "correction", weight: isNew ? 1 : 0.25, plainSteps: 60 });
        if (!known) custom.set(label, { feats: fs });
        else if (custom.has(label)) custom.get(label).feats.push(...fs);
        return { entry: snapshot("correct", { lesson, labels: [label], drawings: 1, isNew, ms: Date.now() - t0, parts: l.ms }, light), state: state() };
      },
      async forget(label, light) {
        const t0 = Date.now(); let ok = false, lesson = null;
        const cls = E.classes().find(c => c.label === label); if (cls) lesson = cls.lesson;
        if (E.packs.some(p => p.labels.includes(label))) ok = E.forgetPackLabel(label);
        else if (custom.has(label)) { ok = E.forget(label, custom.get(label).feats); custom.delete(label); }
        return { ok, entry: ok ? snapshot("forget", { lesson, labels: [label], ms: Date.now() - t0 }, light) : null, state: state() };
      },
      seeStrokes(strokes) { const img = E.rasterize(strokes); if (!img) return { empty: true }; const r = see(E.features(img)); r.img = Array.from(img); return r; },
      seeQuiz(pi, j, k) { return see(E.packs[pi].quizFeats[j][k]); },
      state() { return state(); },
      // run the quiz for the newest version (done by a second worker, so the one that answers drawings stays free)
      measure() { const last = history[history.length - 1]; if (!last) return { entry: null, history }; if (last.light) { Object.assign(last, quizEntry()); delete last.light; } return { entry: last, history }; },
      restoreHistory(h) { if (Array.isArray(h) && h.length && h[h.length - 1].v === version) history = h; return state(); },
      reset() { E.reset(); custom.clear(); history = []; version = 0; return state(); }
    };
    return api;
  }
  root.OmniCore = { makeCore };
})(typeof self !== "undefined" ? self : globalThis);
