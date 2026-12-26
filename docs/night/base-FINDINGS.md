# Base stream: findings (live, updated as runs finish)

All numbers: real runs, seed 0, CPU. "rf60" = shared/bench.py with shared/analytic_rf.py (D=2048, 0 saved drawings),
accuracy after lesson 60 (look-alike = random at lesson 60, same 300 categories). NCM = 300-way nearest class mean on
the 300 lesson categories, means from 20 drawings each (cosine on normalised features). Route = nearest class mean (k=20)
lands in the right lesson. Every base below is trained ONLY on the 45 base categories (or on made-up drawings).
Validation split (eval/omnibench.py --split val, rows 1100-1199, seeds 0-2, both groupings, lesson 60): v1 48.4%,
projector base (v1_d30k_mlp) 52.6%; seed 0, both groupings: v1_mlp_2m 54.1%, res_mlp 57.7%, res_mlp_3m 58.6%, res_big_3m 59.1%. So the gains hold off the test rows.

Full system (analytic head) at lessons 10 / 30 / 60, test rows, look-alike | random:
- v1: 72.5 / 60.3 / 48.1 | 72.8 / 57.2 / 48.1
- v1_mlp_2m: 77.0 / 66.2 / 53.8 | 76.8 / 62.5 / 53.8
- res_mlp: 78.9 / 69.0 / 57.6 | 79.3 / 65.9 / 57.6
- res_mlp_3m: 79.3 / 69.9 / 58.4 | 79.7 / 66.6 / 58.4
- res_big_3m: 79.8 / 70.3 / 59.1 | 80.4 / 67.2 / 59.1  (old 'retrain one big MLP on everything' ceiling on v1: 50.4)

| Base (all 240k weights, v1 layout unless noted) | NCM k=20 | Route look-alike | Route random | rf60 |
|---|---|---|---|---|
| v1 (current, 4k drawings/cat, 6 epochs) | 32.4% | 41.9% | 33.5% | 48.1% |
| v1, 30k drawings/cat, stronger augmentation + flips, 1M drawings seen | 28.2% | 37.9% | 29.3% | 47.8% |
| **same + MLP projector head during training (dropped after)** | **36.7%** | **45.8%** | **37.7%** | **52.2%** |
| v1 read out as 2x2 regions (512 numbers) | 32.0% | 41.7% | 33.1% | 46.3% (look-alike) |
| trained ONLY on 20,000 made-up doodle categories, no real drawing | 19.7% | 28.8% | 20.9% | 33.6% |
| real 45 categories + made-up categories (no projector) | 28.7% | 38.7% | 29.8% | 44.4% |
| v1 + projector, trained twice as long (2M drawings seen) | 38.7% | 47.6% | 39.6% | **53.8%** |
| v1 + projector, + instance discrimination on real drawings | 30.8% | 40.3% | 31.8% | 46.0% |
| v1 + projector, + made-up categories | 31.7% | 41.2% | 32.8% | 47.7% |
| **residual net (776k weights, 65M multiply-adds) + projector, 1.5M drawings seen** | **42.5%** | **51.2%** | **43.4%** | **57.6%** |
| **same residual net, 3M drawings seen (`res_mlp_3m`)** | **44.1%** | **52.5%** | **45.0%** | **58.4%** |
| bigger residual net (1.2M weights, 97M multiply-adds, 160 numbers), 3M seen (`res_big_3m`) | 44.8% | 53.0% | 45.6% | 59.1% |
| v1 and the projector base side by side (256 numbers, 2x compute) | 38.0% | 47.2% | 39.0% | 53.6% (look-alike) |

**Best overall: `res_mlp_3m`** (same network and files pattern as `res_mlp`, trained twice as long; `*_res_mlp_3m*`,
node check max diff 0.0029). Previous: **`res_mlp`** (residual base, `lib.py` class ResBase(widths=(32,64,128), blocks=(1,1,2), dim=128); files `weights/res_mlp.pt`,
`weights/base_res_mlp_state.pt`, `weights/feat_norm_res_mlp.pt`, `feats/res_mlp.pt`, browser graph `export/base_res_mlp.json`
in integrator/export_graph.py format (node check with engine.js makeGraphBase: max diff 0.0024 after float16 + BN folding,
~160 ms per drawing in node while training ran alongside). 2 MB of weights.

**Best drop-in with v1's exact layout and cost: `v1_mlp_2m`** (same files pattern as below, `*_v1_mlp_2m*`; node check max diff 6e-6, ~51 ms per drawing).

Also available: `weights/v1_d30k_mlp.pt` (dict cfg/state/norm), `weights/base_v1_d30k_mlp_state.pt` (same keys as
omnilearn src/common.py Base: c1-c4), `weights/feat_norm_v1_d30k_mlp.pt` {mean,std}, `feats/v1_d30k_mlp.pt`
(normalised {cat:(1500,128)} float16 for bench --feats), `export/base_v1_d30k_mlp.json` (demo/model.js makeBase format,
float16; node check vs PyTorch: max diff 6e-6, ~48 ms per drawing). Drop-in replacement for base v1: same layout and cost.

Why the projector works: the 45-way classifier squeezes features toward only what separates those 45 categories
("collapse"); a 2-layer projector between features and classifier absorbs that, so the features keep more general
shape information (known result: Wang et al. 2022, "Revisiting the transferability of supervised pretraining: an MLP
projector is all you need?"). Made-up categories, a bet of mine, did not help so far.

## Where it stands (13:30 UTC)

- Analytic head at lesson 60: v1 48.1% -> projector v1 53.8% -> residual 57.6% -> residual 2x longer 58.4% -> bigger residual 59.1%.
  Validation split agrees within 0.4 points for every one of them.
- The last two steps are small (+0.8, +0.7) for 2x training time and 1.5x browser cost: with only 45 base categories to learn
  from, a bigger or longer-trained base is levelling off. The big jump came from the throwaway projector head and the
  residual network, not from size.
- Recommendation for the app: `res_mlp_3m` (same cost as the res_mlp the app already uses, +0.8). `res_big_3m` is there
  if ~230 ms per drawing in plain JS is acceptable (graph JSON `export/base_res_big_3m.json`, dim 160, node max diff 0.0028).
- What did not help: more drawings per base category alone, a 2x2 layout read-out, 20,000 procedurally generated doodle
  categories (alone 33.6%, mixed in 44-48%), instance discrimination on real drawings (46.0%).
- Known methods, not inventions: MLP projector for transfer (Wang et al. 2022), residual CNN. The made-up-category
  generator (`src/synth.py`) is my own and is the one honest negative result here.

## With the app's learner (statfuse defaults: per-category Gaussians + lesson experts, no drawings kept)

Shared bench, seed 0, test rows. Ceiling = eval/baselines/big.py recipe (1024-wide MLP retrained on everything, 21,093 steps).

| Base | L10 | L30 | L60 look-alike | L60 random | Retrain-all ceiling L60 |
|---|---|---|---|---|---|
| res_mlp (app today) | 79.7 | 72.2 | 63.4 | 62.9 | 64.5 |
| res_big_3m | 80.6 | 73.8 | 65.4 | 64.8 | 66.0 |

So the bigger base adds about 2 points through the app's learner (more than through the analytic head), and the learner
stays 0.6 under its own ceiling. Single seed; not yet rerun by the eval stream.
