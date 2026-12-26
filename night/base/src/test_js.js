// Checks an exported base in the browser code (demo/model.js makeBase) against PyTorch's features.
const fs = require("fs"), { B64, f32, makeBase } = require(process.argv[3] || "/home/user/w/demo/model.js");
const d = JSON.parse(fs.readFileSync(process.argv[2]));
const base = makeBase(d.w, f32(B64(d.mean)), f32(B64(d.std)));
const img = B64(d.check.img); let worst = 0; const t0 = Date.now();
for (let n = 0; n < 3; n++) {
  const px = new Float32Array(784); for (let i = 0; i < 784; i++) px[i] = img[n * 784 + i] / 255;
  const f = base(px); for (let i = 0; i < 128; i++) worst = Math.max(worst, Math.abs(f[i] - d.check.feat[n][i]));
}
console.log(JSON.stringify({ base: d.name, max_abs_diff: worst, ms_per_drawing: (Date.now() - t0) / 3 }));
