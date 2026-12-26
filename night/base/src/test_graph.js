// Checks a graph-format base (export_res.py) with a copy of integrator/engine.js makeGraphBase.
const fs = require("fs");
const B64 = s => Uint8Array.from(Buffer.from(s, "base64"));
function f16(u8) { const h = new Uint16Array(u8.buffer, u8.byteOffset, u8.byteLength / 2), o = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) { const x = h[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 31, m = x & 1023;
    o[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15); } return o; }
const f32 = u8 => new Float32Array(u8.slice().buffer);
  function makeGraphBase(B, mean, std) {
    const W = {}; for (const k in B.w) W[k] = { d: f16(B64(B.w[k].d)), s: B.w[k].shape };
    function conv(t, op) {
      const w = W[op.w + ".w"], b = W[op.w + ".b"].d, [co, ci, K] = w.s, wd = w.d, { C, H } = t, s = op.s, p = op.p;
      const Ho = Math.floor((H + 2 * p - K) / s) + 1, HH = H * H, HoHo = Ho * Ho, x = t.d, y = new Float32Array(co * HoHo);
      for (let o = 0; o < co; o++) {
        const yo = o * HoHo; y.fill(b[o], yo, yo + HoHo);
        for (let c = 0; c < ci; c++) {
          const xc = c * HH, wb = (o * ci + c) * K * K;
          for (let ky = 0; ky < K; ky++) for (let kx = 0; kx < K; kx++) {
            const wv = wd[wb + ky * K + kx]; if (wv === 0) continue;
            for (let i = 0; i < Ho; i++) {
              const yi = i * s + ky - p; if (yi < 0 || yi >= H) continue;
              const xr = xc + yi * H, yr = yo + i * Ho;
              if (s === 1) { const j0 = Math.max(0, p - kx), j1 = Math.min(Ho, H + p - kx), off = kx - p; for (let j = j0; j < j1; j++) y[yr + j] += wv * x[xr + j + off]; }
              else for (let j = 0; j < Ho; j++) { const xj = j * s + kx - p; if (xj >= 0 && xj < H) y[yr + j] += wv * x[xr + xj]; }
            }
          }
        }
      }
      return { C: co, H: Ho, d: y };
    }
    return function features(px) {
      const T = { x: { C: 1, H: 28, d: px } };
      for (const op of B.ops) {
        if (op.op === "conv") T[op.out] = conv(T[op.in], op);
        else if (op.op === "relu") { const t = T[op.in], d = new Float32Array(t.d.length); for (let i = 0; i < d.length; i++) d[i] = t.d[i] > 0 ? t.d[i] : 0; T[op.out] = { C: t.C, H: t.H, d }; }
        else if (op.op === "add") { const a = T[op.a], b = T[op.b], d = new Float32Array(a.d.length); for (let i = 0; i < d.length; i++) d[i] = a.d[i] + b.d[i]; T[op.out] = { C: a.C, H: a.H, d }; }
        else if (op.op === "maxpool2") { const t = T[op.in], H = t.H, h = H >> 1, d = new Float32Array(t.C * h * h);
          for (let c = 0; c < t.C; c++) for (let i = 0; i < h; i++) for (let j = 0; j < h; j++) { const q = c * H * H + 2 * i * H + 2 * j; d[c * h * h + i * h + j] = Math.max(t.d[q], t.d[q + 1], t.d[q + H], t.d[q + H + 1]); }
          T[op.out] = { C: t.C, H: h, d }; }
        else if (op.op === "gap") { const t = T[op.in], HH = t.H * t.H, f = new Float32Array(t.C);
          for (let c = 0; c < t.C; c++) { let s = 0; for (let i = 0; i < HH; i++) s += t.d[c * HH + i]; f[c] = s / HH; } T[op.out] = { f }; }
        else if (op.op === "gmp") { const t = T[op.in], HH = t.H * t.H, f = new Float32Array(t.C);
          for (let c = 0; c < t.C; c++) { let s = -Infinity; for (let i = 0; i < HH; i++) if (t.d[c * HH + i] > s) s = t.d[c * HH + i]; f[c] = s; } T[op.out] = { f }; }
        else if (op.op === "cat") { const parts = op.ins.map(k => T[k].f), f = new Float32Array(parts.reduce((a, p) => a + p.length, 0)); let o = 0; for (const p of parts) { f.set(p, o); o += p.length; } T[op.out] = { f }; }
        else if (op.op === "out") { const f = T[op.in].f, g = new Float32Array(f.length); for (let c = 0; c < f.length; c++) g[c] = (f[c] - mean[c]) / std[c]; return g; }
      }
      throw new Error("base graph has no output");
    };
  }
const d = JSON.parse(fs.readFileSync(process.argv[2]));
const base = makeGraphBase(d, f32(B64(d.mean)), f32(B64(d.std)));
const img = B64(d.check.img); let worst = 0; const t0 = Date.now();
for (let n = 0; n < 3; n++) { const px = new Float32Array(784); for (let i = 0; i < 784; i++) px[i] = img[n * 784 + i] / 255;
  const f = base(px); for (let i = 0; i < f.length; i++) worst = Math.max(worst, Math.abs(f[i] - d.check.feat[n][i])); }
console.log(JSON.stringify({ base: d.name, dim: d.dim, max_abs_diff: worst, ms_per_drawing: (Date.now() - t0) / 3 }));
