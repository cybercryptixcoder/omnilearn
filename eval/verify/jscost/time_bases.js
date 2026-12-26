// Per-drawing cost of each exported base in the app's own graph runner (copy of integrator/engine.js with
// makeGraphBase exported). Also checks the JS features against PyTorch's stored check features.
globalThis.window = globalThis; globalThis.atob = s => Buffer.from(s, "base64").toString("binary");
const fs = require("fs"), E = require("./engine_timing_copy.js");
const dir = "/mnt/project-files/omnilearn-night/base/export/";
const toF32 = u8 => new Float32Array(u8.buffer, u8.byteOffset, u8.byteLength / 4);
for (const name of process.argv.slice(2)) {
  const d = JSON.parse(fs.readFileSync(dir + name));
  const base = E.makeGraphBase(d, toF32(E.B64(d.mean)), toF32(E.B64(d.std)));
  const img = E.B64(d.check.img); const n = d.check.feat.length; let worst = 0;
  const px = k => { const p = new Float32Array(784); for (let i = 0; i < 784; i++) p[i] = img[k * 784 + i] / 255; return p; };
  for (let k = 0; k < n; k++) { const f = base(px(k)); for (let i = 0; i < d.dim; i++) worst = Math.max(worst, Math.abs(f[i] - d.check.feat[k][i])); }
  for (let w = 0; w < 5; w++) base(px(0));                      // warm-up
  const R = 40, t0 = process.hrtime.bigint(); for (let r = 0; r < R; r++) base(px(r % n));
  const ms = Number(process.hrtime.bigint() - t0) / 1e6 / R;
  console.log(JSON.stringify({ base: name, dim: d.dim, max_abs_diff_vs_pytorch: +worst.toFixed(4), ms_per_drawing: +ms.toFixed(1) }));
}
