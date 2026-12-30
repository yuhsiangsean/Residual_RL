#!/bin/bash
# E0 training-stability diagnosis (report Sec. IV-C 1 E0 / VI-C):
#   stage B : burn-in 0 vs 20k, r = 0 ... 0.3, 3 seeds x 300k steps  (shows actor saturation / hovering)
#   stage B2: beta = 0.1 vs 1.0,  r = 0.2, 0.3, 3 seeds x 150k steps
cd "$(dirname "$0")/.."
{
for b in 0 20000; do for r in 0.0 0.1 0.2 0.3; do for s in 0 1 2; do
  echo "results_insert/stageB/burnin$b b${b}_r${r}_s$s --mode residual --rot $r --seed $s --steps 300000 --eval_every 25000 --n 50 --lam 0.05 --burn_in $b"
done; done; done
for be in 0.1 1.0; do for r in 0.2 0.3; do for s in 0 1 2; do
  echo "results_insert/stageB2/beta$be beta${be}_r${r}_s$s --mode residual --rot $r --seed $s --steps 150000 --eval_every 25000 --n 50 --lam 0.05 --burn_in 20000 --beta $be"
done; done; done
} | xargs -P ${WORKERS:-24} -L 1 scripts/_train_one.sh
