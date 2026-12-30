#!/bin/bash
# Fig. 2 (report Fig. B1): residual RL vs pure RL, mu = 0.012, sigma = 0.05, 10 seeds x 500k steps.
# 20 runs; about 10 h with 20 parallel workers on a 32-core CPU.
cd "$(dirname "$0")/.."
OUT=results_insert/fig2v2
for m in residual rl; do for s in 0 1 2 3 4 5 6 7 8 9; do
  echo "$OUT ${m}_s$s --mode $m --rot 0.0 --mu 0.012 --sigma 0.05 --seed $s --steps 500000 --eval_every 25000 --eval_n 20 --n 50 --lam 0.05 --burn_in 20000 --beta 0.3"
done; done | xargs -P ${WORKERS:-20} -L 1 scripts/_train_one.sh
