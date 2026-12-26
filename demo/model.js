// Small neural-network code for the demo: the frozen doodle base, and tiny
// trainable networks (experts, router, plain model) with the Adam optimiser.
const B64 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
function f16(u8) { // float16 bytes -> Float32Array
  const h = new Uint16Array(u8.buffer, u8.byteOffset, u8.byteLength / 2), o = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const x = h[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 31, m = x & 1023;
    o[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return o;
}
function f32(u8) { return new Float32Array(u8.slice().buffer); }

// ---- frozen base: 4 conv layers -> 128 numbers ----
function makeBase(W, mean, std) {
  const L = ["c1", "c2", "c3", "c4"].map(k => ({ w: f16(B64(W[k + ".weight"].d)), b: f16(B64(W[k + ".bias"].d)), s: W[k + ".weight"].shape }));
  function conv(x, H, l) { // x: Cin*H*H, 3x3, pad 1, relu
    const [co, ci] = l.s, y = new Float32Array(co * H * H);
    for (let o = 0; o < co; o++) {
      const yo = o * H * H; y.fill(l.b[o], yo, yo + H * H);
      for (let c = 0; c < ci; c++) {
        const xc = c * H * H, wb = (o * ci + c) * 9;
        for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
          const w = l.w[wb + ky * 3 + kx]; if (!w) continue;
          for (let i = 0; i < H; i++) {
            const yi = i + ky - 1; if (yi < 0 || yi >= H) continue;
            const xr = xc + yi * H, yr = yo + i * H;
            for (let j = 0; j < H; j++) { const xj = j + kx - 1; if (xj >= 0 && xj < H) y[yr + j] += w * x[xr + xj]; }
          }
        }
      }
    }
    for (let i = 0; i < y.length; i++) if (y[i] < 0) y[i] = 0;
    return y;
  }
  function pool(x, C, H) {
    const h = H / 2, y = new Float32Array(C * h * h);
    for (let c = 0; c < C; c++) for (let i = 0; i < h; i++) for (let j = 0; j < h; j++) {
      const b = c * H * H + 2 * i * H + 2 * j;
      y[c * h * h + i * h + j] = Math.max(x[b], x[b + 1], x[b + H], x[b + H + 1]);
    }
    return y;
  }
  return function features(px) { // px: Float32Array(784) in [0,1] -> normalised 128 features
    let x = pool(conv(px, 28, L[0]), 32, 28);
    x = pool(conv(x, 14, L[1]), 64, 14);
    x = conv(conv(x, 7, L[2]), 7, L[3]);
    const f = new Float32Array(128);
    for (let c = 0; c < 128; c++) { let s = 0; for (let i = 0; i < 49; i++) s += x[c * 49 + i]; f[c] = (s / 49 - mean[c]) / std[c]; }
    return f;
  };
}

// ---- tiny MLP: 128 -> hidden (relu) -> out, trained with Adam ----
function rngFrom(seed) { let s = seed >>> 0 || 1; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
function MLP(nin, nh, nout, seed = 1) {
  const r = rngFrom(seed), g = () => { let u = 0; for (let i = 0; i < 6; i++) u += r(); return (u - 3) / Math.sqrt(0.5); };
  const P = { W1: new Float32Array(nin * nh).map(() => g() * Math.sqrt(2 / nin) * 0.5), b1: new Float32Array(nh),
              W2: new Float32Array(nh * nout).map(() => g() * Math.sqrt(1 / nh) * 0.5), b2: new Float32Array(nout) };
  const M = {}, V = {}; for (const k in P) { M[k] = new Float32Array(P[k].length); V[k] = new Float32Array(P[k].length); }
  let t = 0;
  function forward(x) {
    const h = new Float32Array(nh);
    for (let j = 0; j < nh; j++) { let s = P.b1[j]; for (let i = 0; i < nin; i++) s += x[i] * P.W1[i * nh + j]; h[j] = s > 0 ? s : 0; }
    const o = new Float32Array(nout);
    for (let k = 0; k < nout; k++) { let s = P.b2[k]; for (let j = 0; j < nh; j++) s += h[j] * P.W2[j * nout + k]; o[k] = s; }
    return { h, o };
  }
  function probs(x) { const o = forward(x).o, m = Math.max(...o), e = o.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); }
  // X: array of Float32Array, Y: array of class ints; fixed number of steps of minibatch Adam
  function train(X, Y, steps, bs = 32, lr = 3e-3, wd = 1e-4) {
    const G = {}; for (const k in P) G[k] = new Float32Array(P[k].length);
    for (let st = 0; st < steps; st++) {
      for (const k in G) G[k].fill(0);
      for (let n = 0; n < bs; n++) {
        const i = Math.floor(r() * X.length), x = X[i], { h, o } = forward(x);
        const m = Math.max(...o), e = o.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
        const d = e.map(v => v / s); d[Y[i]] -= 1;
        const dh = new Float32Array(nh);
        for (let j = 0; j < nh; j++) { if (h[j] <= 0) continue; let a = 0;
          for (let k = 0; k < nout; k++) { G.W2[j * nout + k] += h[j] * d[k]; a += d[k] * P.W2[j * nout + k]; } dh[j] = a; }
        for (let k = 0; k < nout; k++) G.b2[k] += d[k];
        for (let j = 0; j < nh; j++) { if (!dh[j]) continue; G.b1[j] += dh[j]; for (let i = 0; i < nin; i++) G.W1[i * nh + j] += x[i] * dh[j]; }
      }
      t++;
      for (const k in P) { const p = P[k], g = G[k], mm = M[k], vv = V[k];
        for (let i = 0; i < p.length; i++) { const gi = g[i] / bs + wd * p[i];
          mm[i] = 0.9 * mm[i] + 0.1 * gi; vv[i] = 0.999 * vv[i] + 0.001 * gi * gi;
          p[i] -= lr * (mm[i] / (1 - 0.9 ** t)) / (Math.sqrt(vv[i] / (1 - 0.999 ** t)) + 1e-8); } }
    }
  }
  return { forward, probs, train, P, nout };
}
if (typeof module !== "undefined") module.exports = { B64, f16, f32, makeBase, MLP };
