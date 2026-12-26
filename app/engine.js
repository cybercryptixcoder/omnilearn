/* omnilearn engine: continual learning that cannot forget, running entirely in the browser.
 *
 *  drawing (28x28) -> frozen base network -> 128 numbers -> fixed random expansion (D numbers, ReLU)
 *                  -> analytic memory: G = sum of h h^T (D x D) and one sum of h per category
 *                  -> readout W = (G + lambda I)^-1 C, recomputed exactly after every lesson
 *
 *  No drawing is kept by the learner. Every lesson updates G and C, then re-solves. The result is exactly what
 *  training the readout on every drawing ever taught, all at once, would give, so old lessons are never overwritten.
 *  Cost per lesson is fixed (it depends on D and the lesson's size, never on how many lessons came before).
 *  Known family of methods: analytic / closed-form continual learning (ACIL 2022, RanPAC 2023).
 *
 *  Also included: `plain`, an ordinary small network trained the usual way (gradient steps on the newest lesson),
 *  to show forgetting side by side.
 */
(function (root) {
  "use strict";
  // ---------- decoding helpers ----------
  const B64 = s => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; };
  function f16(u8) {
    const h = new Uint16Array(u8.buffer, u8.byteOffset, u8.byteLength >> 1), o = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const x = h[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 31, m = x & 1023;
      o[i] = e === 0 ? s * m * 5.960464477539063e-8 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * Math.pow(2, e - 15);
    }
    return o;
  }
  const f32 = u8 => new Float32Array(u8.slice().buffer);
  function unpack4(u8, n) { // 4-bit packed 28x28 images -> array of Float32Array(784) in [0,1]
    const out = [];
    for (let k = 0; k < n; k++) {
      const im = new Float32Array(784), o = k * 392;
      for (let i = 0; i < 392; i++) { const v = u8[o + i]; im[2 * i] = (v >> 4) * 17 / 255; im[2 * i + 1] = (v & 15) * 17 / 255; }
      out.push(im);
    }
    return out;
  }
  function rng(seed) { let s = seed >>> 0 || 1; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); }
  function gauss(r) { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); }
  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

  // ---------- frozen base, graph form (any conv k/stride/pad, folded BatchNorm, residual add, relu, 2x2 max pool, mean) ----------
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

  // ---------- frozen base: generic conv runner (3x3 conv pad 1 + ReLU, 2x2 max pool, global mean) ----------
  function makeBase(B, mean, std) {
    const W = {};
    for (const k in B.w) W[k] = f16(B64(B.w[k].d));
    const layers = B.spec.map(([op, name]) => op === "conv"
      ? { op, w: W[name + ".weight"], b: W[name + ".bias"], co: B.w[name + ".weight"].shape[0], ci: B.w[name + ".weight"].shape[1] } : { op });
    function conv(x, H, l) {
      const { co, ci, w, b } = l, HH = H * H, y = new Float32Array(co * HH);
      for (let o = 0; o < co; o++) {
        const yo = o * HH; y.fill(b[o], yo, yo + HH);
        for (let c = 0; c < ci; c++) {
          const xc = c * HH, wb = (o * ci + c) * 9;
          for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
            const wv = w[wb + ky * 3 + kx]; if (wv === 0) continue;
            const i0 = Math.max(0, 1 - ky), i1 = Math.min(H, H + 1 - ky), j0 = Math.max(0, 1 - kx), j1 = Math.min(H, H + 1 - kx);
            for (let i = i0; i < i1; i++) {
              const xr = xc + (i + ky - 1) * H + kx - 1, yr = yo + i * H;
              for (let j = j0; j < j1; j++) y[yr + j] += wv * x[xr + j];
            }
          }
        }
      }
      for (let i = 0; i < y.length; i++) if (y[i] < 0) y[i] = 0;
      return y;
    }
    function pool(x, C, H) {
      const h = H >> 1, y = new Float32Array(C * h * h);
      for (let c = 0; c < C; c++) for (let i = 0; i < h; i++) for (let j = 0; j < h; j++) {
        const b = c * H * H + 2 * i * H + 2 * j;
        y[c * h * h + i * h + j] = Math.max(x[b], x[b + 1], x[b + H], x[b + H + 1]);
      }
      return y;
    }
    return function features(px) {
      let x = px, C = 1, H = 28;
      for (const l of layers) {
        if (l.op === "conv") { x = conv(x, H, l); C = l.co; }
        else if (l.op === "pool") { x = pool(x, C, H); H >>= 1; }
        else if (l.op === "gap") {
          const f = new Float32Array(C), HH = H * H;
          for (let c = 0; c < C; c++) { let s = 0; for (let i = 0; i < HH; i++) s += x[c * HH + i]; f[c] = (s / HH - mean[c]) / std[c]; }
          return f;
        }
      }
      throw new Error("base spec has no gap");
    };
  }

  // ---------- user drawing -> Quick, Draw! style 28x28 ----------
  // strokes: [[ [x,y], [x,y], ... ], ...] in any coordinates. Quick, Draw! bitmaps are centred, the longer side
  // spans about 25 of 28 pixels, strokes are about 2 pixels wide and anti-aliased.
  function rasterize(strokes, opt = {}) {
    const S = 112, scale4 = S / 28, pts = strokes.flat();
    if (!pts.length) return null;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const [x, y] of pts) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    const w = Math.max(x1 - x0, 1e-6), h = Math.max(y1 - y0, 1e-6), span = (opt.span || 23.5) * scale4;
    const k = span / Math.max(w, h), rot = opt.rot || 0, sc = opt.scale || 1, dx = (opt.dx || 0) * scale4, dy = (opt.dy || 0) * scale4;
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, cr = Math.cos(rot), sr = Math.sin(rot);
    const map = ([x, y]) => { const u = (x - cx) * k * sc, v = (y - cy) * k * sc; return [S / 2 + u * cr - v * sr + dx, S / 2 + u * sr + v * cr + dy]; };
    const lw = (opt.width || 1.7) * scale4, r = lw / 2, img = new Float32Array(S * S);
    function seg(ax, ay, bx, by) { // distance-field line with soft edge
      const minx = Math.max(0, Math.floor(Math.min(ax, bx) - r - 1)), maxx = Math.min(S - 1, Math.ceil(Math.max(ax, bx) + r + 1));
      const miny = Math.max(0, Math.floor(Math.min(ay, by) - r - 1)), maxy = Math.min(S - 1, Math.ceil(Math.max(ay, by) + r + 1));
      const vx = bx - ax, vy = by - ay, L2 = vx * vx + vy * vy || 1e-9;
      for (let yy = miny; yy <= maxy; yy++) for (let xx = minx; xx <= maxx; xx++) {
        const px = xx + 0.5, py = yy + 0.5; let t = ((px - ax) * vx + (py - ay) * vy) / L2; t = t < 0 ? 0 : t > 1 ? 1 : t;
        const ex = ax + t * vx - px, ey = ay + t * vy - py, d = Math.sqrt(ex * ex + ey * ey);
        const a = Math.min(1, Math.max(0, r + 0.5 - d)); if (a > img[yy * S + xx]) img[yy * S + xx] = a;
      }
    }
    for (const s of strokes) {
      const m = s.map(map);
      if (m.length === 1) seg(m[0][0], m[0][1], m[0][0] + 0.01, m[0][1]);
      for (let i = 1; i < m.length; i++) seg(m[i - 1][0], m[i - 1][1], m[i][0], m[i][1]);
    }
    const out = new Float32Array(784);
    for (let i = 0; i < 28; i++) for (let j = 0; j < 28; j++) {
      let s = 0; for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) s += img[(i * 4 + a) * S + j * 4 + b];
      out[i * 28 + j] = Math.min(1, s / 16 * 1.15);
    }
    return out;
  }
  // a few gentle variations of one drawing (shift, size, tilt), used when a person teaches from few drawings
  const JITTER = [{}, { rot: 0.12 }, { rot: -0.12 }, { scale: 0.88 }, { dx: 1.5, dy: -1 }, { dx: -1.5, dy: 1 }, { rot: 0.07, scale: 0.93, dy: 1.2 }, { width: 2.1 }];

  // ---------- dense linear algebra (Float64, row-major) ----------
  function cholesky(A, n) { // in place lower factor; returns false if not positive definite
    for (let j = 0; j < n; j++) {
      const rj = j * n; let d = A[rj + j];
      for (let k = 0; k < j; k++) d -= A[rj + k] * A[rj + k];
      if (d <= 0) return false; d = Math.sqrt(d); A[rj + j] = d; const inv = 1 / d;
      for (let i = j + 1; i < n; i++) {
        const ri = i * n; let s = A[ri + j];
        for (let k = 0; k < j; k++) s -= A[ri + k] * A[rj + k];
        A[ri + j] = s * inv;
      }
    }
    return true;
  }
  function cholSolve(L, n, b) { // solve (L L^T) x = b
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) { let s = b[i]; const ri = i * n; for (let k = 0; k < i; k++) s -= L[ri + k] * y[k]; y[i] = s / L[ri + i]; }
    for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k * n + i] * y[k]; y[i] = s / L[i * n + i]; }
    return y;
  }

  // ---------- ordinary network for comparison (128 -> 128 -> classes, SGD on newest lesson only) ----------
  function PlainNet(nin, nh, maxOut, seed) {
    const r = rng(seed), W1 = new Float32Array(nin * nh).map(() => gauss(r) * Math.sqrt(2 / nin)), b1 = new Float32Array(nh);
    const W2 = new Float32Array(nh * maxOut).map(() => gauss(r) * Math.sqrt(1 / nh)), b2 = new Float32Array(maxOut);
    const P = [W1, b1, W2, b2], M = P.map(p => new Float32Array(p.length)), V = P.map(p => new Float32Array(p.length));
    let t = 0, nout = 0;
    function fwd(x) {
      const h = new Float32Array(nh);
      for (let j = 0; j < nh; j++) h[j] = b1[j];
      for (let i = 0; i < nin; i++) { const xi = x[i]; if (!xi) continue; const o = i * nh; for (let j = 0; j < nh; j++) h[j] += xi * W1[o + j]; }
      for (let j = 0; j < nh; j++) if (h[j] < 0) h[j] = 0;
      const o = new Float32Array(nout);
      for (let k = 0; k < nout; k++) o[k] = b2[k];
      for (let j = 0; j < nh; j++) { const hj = h[j]; if (!hj) continue; const r0 = j * maxOut; for (let k = 0; k < nout; k++) o[k] += hj * W2[r0 + k]; }
      return { h, o };
    }
    function softmax(o) { let m = -Infinity; for (const v of o) if (v > m) m = v; const e = o.map(v => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); }
    return {
      grow(n) { nout = Math.max(nout, n); },
      probs(x) { return softmax(fwd(x).o); },
      train(X, Y, steps = 150, bs = 32, lr = 2e-3, X2 = null, Y2 = null) {
        const G = P.map(p => new Float32Array(p.length)), [g1, gb1, g2, gb2] = G;
        for (let st = 0; st < steps; st++) {
          for (const g of G) g.fill(0);
          for (let n = 0; n < bs; n++) {
            const useSaved = X2 && X2.length && (n & 1), i = Math.floor(r() * (useSaved ? X2.length : X.length)), x = useSaved ? X2[i] : X[i], yv = useSaved ? Y2[i] : Y[i], { h, o } = fwd(x), d = softmax(o); d[yv] -= 1;
            const dh = new Float32Array(nh);
            for (let j = 0; j < nh; j++) { if (h[j] <= 0) continue; let a = 0; const r0 = j * maxOut;
              for (let k = 0; k < nout; k++) { g2[r0 + k] += h[j] * d[k]; a += d[k] * W2[r0 + k]; } dh[j] = a; }
            for (let k = 0; k < nout; k++) gb2[k] += d[k];
            for (let i2 = 0; i2 < nin; i2++) { const xi = x[i2]; if (!xi) continue; const o2 = i2 * nh; for (let j = 0; j < nh; j++) if (dh[j]) g1[o2 + j] += xi * dh[j]; }
            for (let j = 0; j < nh; j++) gb1[j] += dh[j];
          }
          t++;
          for (let q = 0; q < 4; q++) { const p = P[q], g = G[q], m = M[q], v = V[q];
            for (let i = 0; i < p.length; i++) { const gi = g[i] / bs; if (gi === 0 && m[i] === 0) continue;
              m[i] = 0.9 * m[i] + 0.1 * gi; v[i] = 0.999 * v[i] + 0.001 * gi * gi;
              p[i] -= lr * (m[i] / (1 - Math.pow(0.9, t))) / (Math.sqrt(v[i] / (1 - Math.pow(0.999, t))) + 1e-8); } }
        }
      }
    };
  }

  // ---------- per-category Gaussians in square-root space (mechanisms stream, js/gauss_head.js, unchanged) ----------
  function GaussHead(opt) {
    const d = opt.dim || 128, P = opt.power || 0.5, ALPHA = opt.alpha == null ? 0.2 : opt.alpha, N0 = opt.n0 || 50;
    const mean = opt.mean, std = opt.std;
    const cats = new Map();                  // label -> {n, s: Float64Array(d), ss: Float64Array(d*d)}
    let poolSS = new Float64Array(d * d), poolN = 0, dirty = true, fac = null;

    function tr(f) {                         // normalised feature -> sqrt-space vector
      const y = new Float64Array(d);
      for (let i = 0; i < d; i++) { const r = f[i] * (std ? std[i] : 1) + (mean ? mean[i] : 0); y[i] = Math.pow(r > 0 ? r : 0, P); }
      return y;
    }
    function scatterOf(c) {                  // within-category scatter sum (x-mu)(x-mu)^T
      const mu = c.s.map(v => v / c.n), S = new Float64Array(d * d);
      for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) S[i * d + j] = c.ss[i * d + j] - c.n * mu[i] * mu[j];
      return S;
    }
    function teach(label, feats) {
      let c = cats.get(label);
      if (c) { const S = scatterOf(c); for (let k = 0; k < S.length; k++) poolSS[k] -= S[k]; poolN -= c.n - 1; }
      else { c = { n: 0, s: new Float64Array(d), ss: new Float64Array(d * d) }; cats.set(label, c); }
      for (const f of feats) {
        const y = tr(f); c.n++;
        for (let i = 0; i < d; i++) { c.s[i] += y[i]; const yi = y[i], r = i * d; for (let j = 0; j < d; j++) c.ss[r + j] += yi * y[j]; }
      }
      const S = scatterOf(c); for (let k = 0; k < S.length; k++) poolSS[k] += S[k]; poolN += c.n - 1; dirty = true;
    }
    function forget(label) {
      const c = cats.get(label); if (!c) return false;
      const S = scatterOf(c); for (let k = 0; k < S.length; k++) poolSS[k] -= S[k]; poolN -= c.n - 1;
      cats.delete(label); dirty = true; return true;
    }
    function chol(A) {                       // in place lower factor; adds jitter if needed
      for (let tries = 0; tries < 6; tries++) {
        const L = Float64Array.from(A); let ok = true;
        if (tries) for (let i = 0; i < d; i++) L[i * d + i] += 1e-6 * Math.pow(10, tries);
        for (let j = 0; j < d && ok; j++) {
          let s = L[j * d + j]; for (let k = 0; k < j; k++) s -= L[j * d + k] * L[j * d + k];
          if (s <= 0) { ok = false; break; } const v = Math.sqrt(s); L[j * d + j] = v;
          for (let i = j + 1; i < d; i++) { let t = L[i * d + j]; for (let k = 0; k < j; k++) t -= L[i * d + k] * L[j * d + k]; L[i * d + j] = t / v; }
        }
        if (ok) { for (let i = 0; i < d; i++) for (let j = i + 1; j < d; j++) L[i * d + j] = 0; return L; }
      }
      throw new Error("covariance not positive definite");
    }
    function refactor() {
      const pooled = new Float64Array(d * d), pn = Math.max(poolN, 1);
      for (let k = 0; k < pooled.length; k++) pooled[k] = poolSS[k] / pn;
      fac = [];
      for (const [label, c] of cats) {
        const mu = c.s.map(v => v / c.n), S = scatterOf(c), nc = Math.max(c.n - 1, 1);
        const a = Math.max(ALPHA, N0 / (N0 + c.n));        // few drawings -> lean on the pooled shape
        const C = new Float64Array(d * d);
        for (let k = 0; k < C.length; k++) C[k] = (1 - a) * S[k] / nc + a * pooled[k];
        for (let i = 0; i < d; i++) C[i * d + i] += 1e-5;
        const L = chol(C); let ld = 0; for (let i = 0; i < d; i++) ld += Math.log(L[i * d + i]);
        fac.push({ label, mu, L, ld });
      }
      dirty = false;
    }
    function logLik(f) {
      if (dirty) refactor();
      const y = tr(f), out = [], z = new Float64Array(d);
      for (const { label, mu, L, ld } of fac) {
        let q = 0;
        for (let i = 0; i < d; i++) { let t = y[i] - mu[i]; for (let k = 0; k < i; k++) t -= L[i * d + k] * z[k]; z[i] = t / L[i * d + i]; q += z[i] * z[i]; }
        out.push([label, -0.5 * q - ld]);
      }
      return out;
    }
    function logProbs(f) {
      const ll = logLik(f); let m = -Infinity; for (const [, v] of ll) if (v > m) m = v;
      let z = 0; for (const [, v] of ll) z += Math.exp(v - m); const lz = m + Math.log(z);
      return new Map(ll.map(([l, v]) => [l, v - lz]));
    }
    return { teach, forget, logLik, logProbs, size: () => cats.size,
             storedNumbers: () => cats.size * (d + d * (d + 1) / 2 + 1) + d * (d + 1) / 2 };
  }

  // ---------- the engine ----------
  async function load(data, opt = {}) {
    const Dm = opt.D || 1024, MODE = opt.mode || "ridge", LAMBDA = opt.lambda || (MODE === "lda" ? 1 : (K => 300 / Math.sqrt(K))), REF_N = opt.refN || 150, TEMP = opt.temp || 18;
    const mean = f32(B64(data.mean)), std = f32(B64(data.std)), dim = data.dim || 128;
    let HEAD = opt.head || "gauss"; const RIDGE = opt.ridge === true || HEAD === "ridge"; // the closed-form ridge memory is an optional comparison, off by default (not part of omnilearn)
    const GTEMP = opt.gaussTemp || 0.3, GW = opt.gaussWeight == null ? 0.5 : opt.gaussWeight, EW = opt.expertWeight == null ? 2 : opt.expertWeight;
    let gh = GaussHead({ dim, mean, std }); const experts = new Map(); // lesson name -> {net, labels}
    const baseFeatures = data.base.ops ? makeGraphBase(data.base, mean, std) : makeBase(data.base, mean, std);
    const nc = data.cats.length;
    const teachF = f16(B64(data.teachF)), quizF = f16(B64(data.quizF));
    const quizImgs = unpack4(B64(data.quizI), nc * data.quiz), thumbImgs = unpack4(B64(data.thumbI), nc * data.thumbs);
    const slice = (A, i) => A.subarray(i * dim, (i + 1) * dim);
    // fixed random expansion 128 -> D (seeded, so it never needs to be shipped)
    const r = rng(12345), P = new Float32Array(dim * Dm);
    for (let i = 0; i < P.length; i++) P[i] = gauss(r) / Math.sqrt(dim);
    function expand(f) {
      const h = new Float64Array(Dm);
      for (let i = 0; i < dim; i++) { const fi = f[i]; if (!fi) continue; const o = i * Dm; for (let j = 0; j < Dm; j++) h[j] += fi * P[o + j]; }
      for (let j = 0; j < Dm; j++) if (h[j] < 0) h[j] = 0;
      return h;
    }
    // memory: upper triangle of G, plus per-category sums. Nothing else about past drawings is kept.
    const G = RIDGE ? new Float64Array(Dm * Dm) : null;
    let classes = [], lessons = [], W = null, bias = null, updates = 0, drawingsSeen = 0, plainSlots = 0; // W: Dm x K (row-major by j then k)
    let plain = PlainNet(dim, 128, 512, 7);
    // fair rival: an ordinary network that keeps SAVED drawings (REPLAY_K per category, the same stored numbers as
    // omnilearn's summaries + experts) and practises on them alongside every new lesson
    const REPLAY_K = opt.replayK || 93; let replay = PlainNet(dim, 128, 512, 11), saved = []; const rr = rng(99);
    const listeners = [];
    function emit(ev) { for (const f of listeners) try { f(ev); } catch (e) { } }

    function addToMemory(H, w, sign = 1) { // H: array of Float64Array(Dm); G += sign*w*sum h h^T (upper triangle)
      if (!G) return; const n = H.length, s = sign * w;
      for (let a = 0; a < n; a++) {
        const h = H[a], nz = []; for (let j = 0; j < Dm; j++) if (h[j] !== 0) nz.push(j);
        const m = nz.length, vals = new Float64Array(m); for (let q = 0; q < m; q++) vals[q] = h[nz[q]] * s;
        for (let p = 0; p < m; p++) { const row = nz[p] * Dm, hp = h[nz[p]]; for (let q = p; q < m; q++) G[row + nz[q]] += hp * vals[q]; }
      }
    }
    function solve() {
      const K = classes.length; if (!K || !RIDGE) { W = null; return; }
      const A = new Float64Array(Dm * Dm), lam = typeof LAMBDA === "function" ? LAMBDA(K) : LAMBDA;
      for (let i = 0; i < Dm; i++) { const ri = i * Dm; for (let j = i; j < Dm; j++) { const v = G[ri + j]; A[ri + j] = v; A[j * Dm + i] = v; } A[ri + i] += lam; }
      W = new Float32Array(Dm * K); bias = new Float32Array(K);
      if (MODE === "lda") { // shared within-category scatter: Sw = G - sum_c S_c S_c^T / n_c, then Gaussian classifier with equal priors
        for (const c of classes) { const s = c.sum, inv = 1 / c.wn;
          for (let i = 0; i < Dm; i++) { const si = s[i] * inv; if (!si) continue; const ri = i * Dm; for (let j = 0; j < Dm; j++) A[ri + j] -= si * s[j]; } }
        if (!cholesky(A, Dm)) throw new Error("scatter matrix not positive definite");
        for (let k = 0; k < K; k++) { const c = classes[k], mu = c.sum.map(v => v / c.wn), x = cholSolve(A, Dm, mu); let q = 0;
          for (let j = 0; j < Dm; j++) { W[j * K + k] = x[j]; q += x[j] * mu[j]; } bias[k] = -0.5 * q; }
        return;
      }
      if (!cholesky(A, Dm)) throw new Error("memory matrix not positive definite");
      for (let k = 0; k < K; k++) { const x = cholSolve(A, Dm, classes[k].sum); for (let j = 0; j < Dm; j++) W[j * K + k] = x[j]; }
    }
    function scores(f) {
      const K = classes.length, h = expand(f), s = Float64Array.from(bias);
      for (let j = 0; j < Dm; j++) { const hj = h[j]; if (!hj) continue; const o = j * K; for (let k = 0; k < K; k++) s[k] += hj * W[o + k]; }
      return s;
    }
    function softmax(s, T) { let m = -Infinity; for (const v of s) if (v > m) m = v; const e = Array.from(s, v => Math.exp((v - m) * T)); const z = e.reduce((a, b) => a + b, 0); return e.map(v => v / z); }

    // items: [{label, feats: [Float32Array(dim)...], images?: [Float32Array(784)...], source}]
    async function teach(lessonName, items, o = {}) {
      const t0 = now(); const lesson = { name: lessonName, labels: [], taughtAt: updates + 1, examples: 0, source: o.source || "custom" };
      const plainX = [], plainY = [];
      for (const it of items) {
        let c = classes.find(c => c.label === it.label);
        if (!c) { c = { label: it.label, lesson: lessonName, sum: RIDGE ? new Float64Array(Dm) : null, n: 0, wn: 0, w: 0, source: lesson.source, images: [], pi: plainSlots++ }; classes.push(c); }
        const nf = it.feats.length, w = REF_N / Math.max(nf, 1) * (o.weight || 1); // every category counts the same
        if (RIDGE) { const H = it.feats.map(expand); addToMemory(H, w); for (const h of H) for (let j = 0; j < Dm; j++) c.sum[j] += w * h[j]; }
        c.n += nf; c.wn += w * nf; c.w = w; if (it.images) c.images.push(...it.images.slice(0, 8));
        lesson.labels.push(it.label); lesson.examples += nf; drawingsSeen += nf;
        for (const f of it.feats) { plainX.push(f); plainY.push(c.pi); }
        if (o.yield) await new Promise(r => setTimeout(r, 0));
      }
      for (const it of items) gh.teach(it.label, it.feats);
      { // this lesson's expert: a small network that tells the lesson's categories apart, trained once, then frozen
        const labs = lesson.labels, X = [], Y = [];
        items.forEach((it, j) => { for (const f of it.feats) { X.push(f); Y.push(j); } });
        const prev = experts.get(lessonName);
        if (labs.length > 1) { const net = PlainNet(dim, 128, labs.length, 101 + updates); net.grow(labs.length); net.train(X, Y, o.expertSteps || 200); experts.set(lessonName, { net, labels: labs.slice() }); }
        else if (!prev) experts.set(lessonName, { net: null, labels: labs.slice() });
        // a one-thing call (for example a correction) never replaces an existing lesson's expert; its summary was updated above
      }
      const t1 = now(); solve(); const t2 = now();
      plain.grow(plainSlots); plain.train(plainX, plainY, o.plainSteps || 150);
      replay.grow(plainSlots); replay.train(plainX, plainY, o.plainSteps || 150, 32, 2e-3, saved.map(s => s.f), saved.map(s => s.y));
      { const byY = new Map(); plainX.forEach((f, i) => { if (!byY.has(plainY[i])) byY.set(plainY[i], []); byY.get(plainY[i]).push(f); });
        for (const [y, fs] of byY) { const idx = fs.map((_, i) => i).sort(() => rr() - 0.5).slice(0, REPLAY_K); for (const i of idx) saved.push({ f: fs[i], y }); } }
      updates++; lessons.push(lesson); lesson.ms = { memory: t1 - t0, solve: t2 - t1, plain: now() - t2 };
      emit({ type: "teach", lesson }); return lesson;
    }
    function gaussScores(f) { // 0.5 * log p(category | Gaussians) + 2 * log p(category | its lesson's expert)
      const lp = gh.logProbs(f), s = new Float64Array(classes.length), cache = new Map();
      classes.forEach((c, k) => {
        let pe = 0; const ex = experts.get(c.lesson);
        if (ex && ex.net) { let pr = cache.get(c.lesson); if (!pr) { pr = ex.net.probs(f); cache.set(c.lesson, pr); } const j = ex.labels.indexOf(c.label); pe = Math.log(Math.max(pr[j], 1e-12)); }
        s[k] = GW * (lp.get(c.label) ?? -1e9) + EW * pe;
      });
      return s;
    }
    function headProbs(f, head = HEAD) { return head === "gauss" ? softmax(gaussScores(f), GTEMP) : softmax(scores(f), TEMP); }
    function predict(f, top = 5, head = HEAD) {
      if (!classes.length || (head !== "gauss" && !W)) return [];
      const p = headProbs(f, head);
      return p.map((v, k) => ({ label: classes[k].label, lesson: classes[k].lesson, p: v, k })).sort((a, b) => b.p - a.p).slice(0, top);
    }
    function lessonScores(f, head = HEAD) {
      if (!classes.length || (head !== "gauss" && !W)) return [];
      const p = headProbs(f, head), m = new Map();
      p.forEach((v, k) => m.set(classes[k].lesson, (m.get(classes[k].lesson) || 0) + v));
      return [...m].map(([lesson, p]) => ({ lesson, p })).sort((a, b) => b.p - a.p);
    }
    function replayPredict(f, top = 5) {
      if (!classes.length) return [];
      const p = replay.probs(f);
      return classes.map((c, k) => ({ label: c.label, lesson: c.lesson, p: p[c.pi], k })).sort((a, b) => b.p - a.p).slice(0, top);
    }
    function plainPredict(f, top = 5) {
      if (!classes.length) return [];
      const p = plain.probs(f);
      return classes.map((c, k) => ({ label: c.label, lesson: c.lesson, p: p[c.pi], k })).sort((a, b) => b.p - a.p).slice(0, top);
    }
    // exact unlearning: subtract that category's contribution (needs its drawings again; the app re-reads them)
    function forget(label, feats) {
      const ci = classes.findIndex(c => c.label === label); if (ci < 0) return false;
      const c = classes[ci]; if (RIDGE) addToMemory(feats.map(expand), c.w, -1);
      gh.forget(label); saved = saved.filter(x => x.y !== c.pi); classes.splice(ci, 1); for (const l of lessons) l.labels = l.labels.filter(x => x !== label);
      lessons = lessons.filter(l => l.labels.length); solve(); updates++; emit({ type: "forget", label }); return true;
    }
    // built-in packs
    const packs = data.packs.map(([name, ids], pi) => ({
      name, index: pi, labels: ids.map(i => data.cats[i]), ids,
      teachFeats: ids.map(i => Array.from({ length: data.teach }, (_, j) => slice(teachF, i * data.teach + j))),
      quizFeats: ids.map(i => Array.from({ length: data.quiz }, (_, j) => slice(quizF, i * data.quiz + j))),
      quizImages: ids.map(i => quizImgs.slice(i * data.quiz, (i + 1) * data.quiz)),
      thumbs: ids.map(i => thumbImgs.slice(i * data.thumbs, (i + 1) * data.thumbs))
    }));
    function teachPack(pi, o = {}) {
      const p = packs[pi];
      return teach(p.name, p.labels.map((label, j) => ({ label, feats: p.teachFeats[j], images: p.thumbs[j] })), { ...o, source: "pack" });
    }
    function forgetPackLabel(label) {
      for (const p of packs) { const j = p.labels.indexOf(label); if (j >= 0) return forget(label, p.teachFeats[j]); }
      return false;
    }
    // quiz: held-out drawings of every taught pack category; per-lesson accuracy for both systems
    function quiz() {
      const res = { overall: { omni: 0, plain: 0, n: 0 }, lessons: [] };
      for (const l of lessons) {
        const row = { lesson: l.name, omni: 0, plain: 0, n: 0 };
        for (const label of l.labels) {
          const ci = classes.findIndex(c => c.label === label);
          let feats = null;
          for (const p of packs) { const j = p.labels.indexOf(label); if (j >= 0) feats = p.quizFeats[j]; }
          if (!feats) { const c = classes[ci]; if (c.quiz) feats = c.quiz; else continue; }
          for (const f of feats) {
            row.n++; if (predict(f, 1)[0].k === ci) row.omni++; if (opt.quizBoth && RIDGE) { row.ridge = (row.ridge || 0) + (predict(f, 1, "ridge")[0].k === ci ? 1 : 0); }
            const pp = plain.probs(f); let b = 0; for (let k = 1; k < pp.length; k++) if (pp[k] > pp[b]) b = k; if (b === classes[ci].pi) row.plain++;
            const rp = replay.probs(f); let b2 = 0; for (let k = 1; k < rp.length; k++) if (rp[k] > rp[b2]) b2 = k; if (b2 === classes[ci].pi) row.replay = (row.replay || 0) + 1;
          }
        }
        if (row.n) { res.overall.omni += row.omni; res.overall.plain += row.plain; res.overall.n += row.n; res.overall.replay = (res.overall.replay || 0) + (row.replay || 0); row.replay = (row.replay || 0) / row.n; row.omni /= row.n; row.plain /= row.n; if (row.ridge != null) { res.overall.ridge = (res.overall.ridge || 0) + row.ridge; row.ridge /= row.n; } res.lessons.push(row); }
      }
      if (res.overall.n) { res.overall.omni /= res.overall.n; res.overall.plain /= res.overall.n; res.overall.replay /= res.overall.n; if (res.overall.ridge != null) res.overall.ridge /= res.overall.n; }
      return res;
    }
    // feature extraction for a person's drawing, with gentle variations when teaching from few drawings
    // how many gentle variations to add when teaching from your own drawings: fewer on a slower base, so it stays quick
    let nJitter = 8;
    { const probe = new Float32Array(784); probe[400] = 1; baseFeatures(probe); const t = now(); baseFeatures(probe); const ms = now() - t; nJitter = ms < 60 ? 8 : ms < 130 ? 4 : 3; }
    function drawingFeatures(strokes, variations = false) {
      const opts = variations ? JITTER.slice(0, nJitter) : [{}];
      return opts.map(o => { const img = rasterize(strokes, o); return { img, f: baseFeatures(img) }; });
    }
    function reset() { if (G) G.fill(0); gh = GaussHead({ dim, mean, std }); experts.clear(); plainSlots = 0; plain = PlainNet(dim, 128, 512, 7); replay = PlainNet(dim, 128, 512, 11); saved = []; classes = []; lessons = []; W = null; updates = 0; drawingsSeen = 0; emit({ type: "reset" }); }
    return {
      dim, D: Dm, lambda: LAMBDA, packs, rasterize, features: baseFeatures, drawingFeatures, expand,
      jitterCount: () => nJitter, head: () => HEAD, setHead: h => { if (h === "gauss" || RIDGE) HEAD = h; }, ridgeHeld: RIDGE, gaussStoredNumbers: () => gh.storedNumbers(),
      teach, teachPack, predict, lessonScores, replayPredict, replayKept: () => saved.length, replayK: REPLAY_K, plainPredict, quiz, forget, forgetPackLabel, reset,
      on: f => listeners.push(f),
      lessons: () => lessons.slice(), classes: () => classes.map(c => ({ label: c.label, lesson: c.lesson, n: c.n, source: c.source, images: c.images })),
      stats: () => { const expertNums = [...experts.values()].reduce((t, e) => t + (e.net ? dim * 128 + 128 + 128 * e.labels.length + e.labels.length : 0), 0);
        const omniNumbers = gh.storedNumbers() + expertNums;
        return { classes: classes.length,
        omniNumbers, omniDrawingsWorth: omniNumbers * 4 / 784, replayKeptDrawings: saved.length, replayNumbers: saved.length * dim, replayK: REPLAY_K, lessons: lessons.length, updates, drawingsSeen, drawingsKept: 0,
        ridgeBytes: RIDGE ? (Dm * (Dm + 1) / 2 + Dm * classes.length) * 8 : 0, memoryBytes: omniNumbers * 4, D: Dm }; }
    };
  }
  const API = { load, rasterize, unpack4 };
  if (typeof module !== "undefined") module.exports = API; else root.OmniEngine = API;
})(typeof window !== "undefined" ? window : globalThis);
