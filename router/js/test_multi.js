const fs = require("fs"), { MultiReadout } = require("./multi_readout.js");
const J = JSON.parse(fs.readFileSync(process.argv[2])), R = MultiReadout(J);
const buf = (s) => { const b = Buffer.from(s, "base64"); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const img = buf(J.check.img), exp = buf(J.check.feats); let md = 0, t0 = Date.now();
for (let k = 0; k < 4; k++) { const f = R.features(img.subarray(k * 784, (k + 1) * 784)); for (let i = 0; i < 640; i++) md = Math.max(md, Math.abs(f[i] - exp[k * 640 + i])); }
console.log("max diff vs PyTorch", md.toExponential(2), "ms per drawing", (Date.now() - t0) / 4);
