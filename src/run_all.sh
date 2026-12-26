#!/bin/bash
# Runs the proof-2 grid: random vs look-alike groups x 5, 20, 100 saved drawings per category.
cd "$(dirname "$0")"
run() { THREADS=2 python3 long_run.py --groups $1 --k $2 --seed 0 > ../results/long_run_$1_k$2_seed0.log 2>&1; }
(run random 20; run random 5; run random 100) &
(run lookalike 20; run lookalike 5; run lookalike 100) &
wait
