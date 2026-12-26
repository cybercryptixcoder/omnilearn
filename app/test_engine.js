globalThis.window = globalThis; globalThis.atob = s => Buffer.from(s, "base64").toString("binary");
require(process.env.DATA || "./app_data.js"); const OE = require("./engine.js");
(async () => {
  const t0 = Date.now(); const E = await OE.load(window.OMNI_DATA); console.log("load ms", Date.now() - t0);
  // base check vs python
  const fs = require("fs");
  const p = E.packs[0]; let t = Date.now(); const f = E.features(p.quizImages[0][0]); console.log("base ms", Date.now() - t);
  let d = 0; for (let i = 0; i < 128; i++) d = Math.max(d, Math.abs(f[i] - p.quizFeats[0][0][i])); console.log("max |js-py| feature diff (py stored f16)", d.toFixed(3));
  for (let i = 0; i < E.packs.length; i++) {
    const l = await E.teachPack(i); const q = E.quiz();
    console.log(i + 1, l.name.padEnd(16), "ms", JSON.stringify(Object.fromEntries(Object.entries(l.ms).map(([k, v]) => [k, Math.round(v)]))),
      "omni", (q.overall.omni * 100).toFixed(1), "plain", (q.overall.plain * 100).toFixed(1), "first lesson omni", (q.lessons[0].omni * 100).toFixed(0), "plain", (q.lessons[0].plain * 100).toFixed(0));
  }
  console.log(E.stats());
  t = Date.now(); for (let i = 0; i < 20; i++) E.predict(p.quizFeats[1][i]); console.log("predict ms", (Date.now() - t) / 20);
})();
