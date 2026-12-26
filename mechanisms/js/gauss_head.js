/* gauss_head.js — drop-in "which category explains this drawing best" head for the omnilearn app.
 *
 * Mechanism (measured in mechanisms/FINDINGS.md): one Gaussian per category, fitted in a square-root space of the
 * frozen base output (raw base numbers are >= 0 and skewed; their square roots are close to Gaussian). Each category
 * keeps its mean and spread; spreads are shrunk toward the spread pooled over every category seen (so a category
 * taught from 5 drawings still gets a sensible shape). Teaching = add a few sums. Forgetting = subtract them, exactly.
 * No drawings are kept. Order of lessons does not matter.
 *
 * Usage:
 *   const H = GaussHead({ dim: 128, mean: normMean, std: normStd });   // mean/std: the base's feature normalisation
 *   H.teach("cat", arrayOfFeatureVectors);    // normalised base features, as the app already computes them
 *   H.forget("cat");
 *   const logp = H.logProbs(f);               // Map label -> log probability (softmax over log-likelihoods)
 *   // Fusion with the app's experts (best measured setting): score_c = 0.5 * logp_gauss(c) + 2 * log p_expert(c | its lesson)
 *
 * Cost: teach O(n * dim^2) per category; first prediction after a change refactors every category (dim^3 each,
 * ~1 ms at dim 128); each prediction O(K * dim^2).
 */
(function (root) {
  function GaussHead(opt) {
    const d = opt.dim || 128, P = opt.power || 0.5, ALPHA = opt.alpha == null ? 0.2 : opt.alpha, N0 = opt.n0 == null ? 200 : opt.n0;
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
    function logProbsAvg(featsList) {      // average log probabilities over varied copies of one drawing
      const acc = new Map();
      for (const f of featsList) for (const [l, v] of logProbs(f)) acc.set(l, (acc.get(l) || 0) + v / featsList.length);
      return acc;
    }
    // score_c = wg*logP_gauss(c) + we*logP_expert(c | its lesson) + wl*log P_gauss(lesson of c)
    // (validation choice: wg 0.5, we 2, wl 0.5). lessonOf: Map label -> lesson name; expertLogP: Map label -> log prob
    function fuse(gaussLogP, expertLogP, lessonOf, wg = 0.5, we = 2, wl = 0.5) {
      const les = new Map();
      for (const [l, v] of gaussLogP) { const k = lessonOf.get(l); les.set(k, les.has(k) ? Math.max(les.get(k), v) + Math.log1p(Math.exp(-Math.abs(les.get(k) - v))) : v); }
      const out = new Map();
      for (const [l, v] of gaussLogP) out.set(l, wg * v + we * (expertLogP && expertLogP.has(l) ? expertLogP.get(l) : 0) + wl * les.get(lessonOf.get(l)));
      return out;
    }
    return { teach, forget, logLik, logProbs, logProbsAvg, fuse, size: () => cats.size,
             storedNumbers: () => cats.size * (d + d * (d + 1) / 2 + 1) + d * (d + 1) / 2 };
  }
  if (typeof module !== "undefined") module.exports = { GaussHead }; else root.GaussHead = GaussHead;
})(typeof self !== "undefined" ? self : this);
