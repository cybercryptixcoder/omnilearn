/* Talks to the app core. Prefers a Web Worker (smooth drawing while it learns); falls back to the page. */
(function (root) {
  "use strict";
  function inline() {
    const core = root.OmniCore.makeCore(root.OmniEngine);
    return { mode: "page", call: (cmd, ...args) => new Promise((res, rej) => setTimeout(async () => { try { res(await core[cmd](...args)); } catch (e) { rej(e); } }, 0)) };
  }
  async function workerSource() {
    // one blob with the engine, the core and the message loop: works in sandboxed frames where a worker can't load files
    const parts = await Promise.all(["engine.js", "core.js"].map(f => fetch(f).then(r => { if (!r.ok) throw new Error(f + " " + r.status); return r.text(); })));
    const loop = `const core = OmniCore.makeCore(self.OmniEngine);
self.onmessage = async e => { const { id, cmd, args } = e.data;
  try { const result = await core[cmd](...(args || [])); self.postMessage({ id, ok: true, result }); }
  catch (err) { self.postMessage({ id, ok: false, error: String(err && (err.stack || err.message) || err) }); } };`;
    return URL.createObjectURL(new Blob(["self.window = self;\n", parts[0], "\n", parts[1], "\n", loop], { type: "text/javascript" }));
  }
  function worker(src) {
    const w = new Worker(src); let n = 0; const wait = new Map();
    w.onerror = e => { e.preventDefault && e.preventDefault(); for (const p of wait.values()) p.rej(new Error("worker failed: " + (e.message || "error"))); wait.clear(); };
    w.onmessage = e => { const { id, ok, result, error } = e.data, p = wait.get(id); if (!p) return; wait.delete(id); ok ? p.res(result) : p.rej(new Error(error)); };
    const call = (cmd, ...args) => new Promise((res, rej) => { const id = ++n; wait.set(id, { res, rej }); w.postMessage({ id, cmd, args }); });
    return { mode: "worker", call, w };
  }
  // Two workers when possible: a teacher that learns and answers drawings, and an examiner that repeats every change
  // and runs the quiz for the charts. The quiz grows with every lesson, so keeping it off the teacher keeps answers quick.
  async function start(data, opt) {
    const timeout = p => Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error("worker timeout")), 25000))]);
    if (typeof Worker !== "undefined" && !opt.noWorker) {
      try {
        const src = await workerSource(), t = worker(src);
        let x = null; try { x = worker(src); } catch (e) { }
        const [info] = await timeout(Promise.all([t.call("load", data, opt.engine || {}), x ? x.call("load", data, opt.engine || {}).catch(() => (x = null)) : null]));
        return { mode: x ? "two workers" : "worker", teacher: t, examiner: x || t, shared: !x, info };
      } catch (e) { console.warn("worker unavailable, running on the page:", e.message); }
    }
    const h = inline(); const info = await h.call("load", data, opt.engine || {});
    return { mode: "page", teacher: h, examiner: h, shared: true, info };
  }
  root.OmniHost = { start };
})(window);
