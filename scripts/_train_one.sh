#!/bin/bash
# Train one run with residual_rl_insert.py. Used by the run_*.sh scripts.
# usage: _train_one.sh OUT_DIR LOG_NAME [extra args for residual_rl_insert.py --exp train ...]
cd "$(dirname "$0")/.."
out=$1; log=$2; shift 2
mkdir -p "$out/logs"
MUJOCO_GL=${MUJOCO_GL:-egl} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ${PYTHON:-python} residual_rl_insert.py --exp train --out "$out" "$@" > "$out/logs/$log.log" 2>&1
echo "done $log rc=$?"
