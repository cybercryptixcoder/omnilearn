// Browser/node read-out for the omnilearn base (v1 layout): 640 numbers = mean and max of the last three conv layers.
// Usage: const R = MultiReadout(json); const f = R.features(px784 /* Float32Array in [0,1] */);  // Float32Array(640)
(function (root) {
  function B64(s) { if (typeof Buffer !== "undefined") { const b = Buffer.from(s, "base64"); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); }
    const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u.buffer; }
  function f16(buf) { const h = new Uint16Array(buf), o = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) { const x = h[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 31, m = x & 1023;
      o[i] = e === 0 ? s * m * 5.960464477539063e-8 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * Math.pow(2, e - 15); } return o; }
  function MultiReadout(J) {
    const W = {}; for (const k in J.w) W[k] = { d: f16(B64(J.w[k].d)), s: J.w[k].shape };
    const mean = new Float32Array(B64(J.mean)), std = new Float32Array(B64(J.std));
    function conv(x, H, name) {   // 3x3, pad 1, stride 1, then ReLU
      const w = W[name + ".weight"].d, b = W[name + ".bias"].d, [co, ci] = W[name + ".weight"].s, HH = H * H, y = new Float32Array(co * HH);
      for (let o = 0; o < co; o++) { const yo = o * HH; y.fill(b[o], yo, yo + HH);
        for (let c = 0; c < ci; c++) { const xc = c * HH, wb = (o * ci + c) * 9;
          for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) { const wv = w[wb + ky * 3 + kx]; if (wv === 0) continue;
            const i0 = Math.max(0, 1 - ky), i1 = Math.min(H, H + 1 - ky), j0 = Math.max(0, 1 - kx), j1 = Math.min(H, H + 1 - kx);
            for (let i = i0; i < i1; i++) { const xr = xc + (i + ky - 1) * H + kx - 1, yr = yo + i * H; for (let j = j0; j < j1; j++) y[yr + j] += wv * x[xr + j]; } } } }
      for (let i = 0; i < y.length; i++) if (y[i] < 0) y[i] = 0; return y; }
    function pool(x, C, H) { const h = H >> 1, y = new Float32Array(C * h * h);
      for (let c = 0; c < C; c++) for (let i = 0; i < h; i++) for (let j = 0; j < h; j++) { const q = c * H * H + 2 * i * H + 2 * j;
        y[c * h * h + i * h + j] = Math.max(x[q], x[q + 1], x[q + H], x[q + H + 1]); } return y; }
    function meanMax(x, C, H, out, off) { const HH = H * H;
      for (let c = 0; c < C; c++) { let s = 0, m = -Infinity; for (let i = 0; i < HH; i++) { const v = x[c * HH + i]; s += v; if (v > m) m = v; }
        out[off + c] = s / HH; out[off + C + c] = m; } return off + 2 * C; }
    function features(px) {
      const h1 = conv(px, 28, "c1"), p1 = pool(h1, 32, 28), h2 = conv(p1, 14, "c2"), p2 = pool(h2, 64, 14);
      const h3 = conv(p2, 7, "c3"), h4 = conv(h3, 7, "c4"), f = new Float32Array(640);
      let o = meanMax(h4, 128, 7, f, 0); o = meanMax(h3, 128, 7, f, o); meanMax(h2, 64, 14, f, o);
      for (let i = 0; i < 640; i++) f[i] = (f[i] - mean[i]) / std[i]; return f; }
    return { features, dim: 640 };
  }
  if (typeof module !== "undefined") module.exports = { MultiReadout }; else root.MultiReadout = MultiReadout;
})(this);
