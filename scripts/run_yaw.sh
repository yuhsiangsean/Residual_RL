#!/bin/bash
# Fig. 4a extension (report Sec. V-B 4): z rotation r = 0.6 rad, extra z hinge on the standing blocks,
# z-angle penalty w = 0.5; beta = 0.3 vs beta = 0, 3 seeds x 150k steps.
cd "$(dirname "$0")/.."
for be in 0.3 0.0; do
  OUT=results_insert/yaw_r0.6; [ "$be" = "0.0" ] && OUT=results_insert/yaw_r0.6_beta0
  for s in 0 1 2; do
    echo "$OUT residual_s$s --mode residual --rot 0.6 --rot_axis z --yaw_joint --yaw_w 0.5 --seed $s --steps 150000 --eval_every 25000 --eval_n 20 --n 50 --lam 0.05 --burn_in 20000 --beta $be"
  done
done | xargs -P ${WORKERS:-6} -L 1 scripts/_train_one.sh
