#!/bin/bash
# Fig. 4c rerun with beta = 0.3 (report Sec. VI-C, E0): mu = 0 ... 0.2, sigma = 0.05, 3 seeds x 150k steps.
cd "$(dirname "$0")/.."
OUT=results_insert/fig4c_v2
for mu in 0.0 0.05 0.1 0.15 0.2; do for s in 0 1 2; do
  echo "$OUT mu${mu}_s$s --mode residual --rot 0.0 --mu $mu --sigma 0.05 --seed $s --steps 150000 --eval_every 25000 --eval_n 20 --n 50 --lam 0.05 --burn_in 20000 --beta 0.3"
done; done | xargs -P ${WORKERS:-15} -L 1 scripts/_train_one.sh
