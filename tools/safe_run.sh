#!/usr/bin/env bash
# Run a heavy job so that it cannot take the desktop down with it.
#
#   tools/safe_run.sh python train_measurer.py ...
#
# * hard RAM cap with swap disabled for the job: past the cap the kernel kills
#   *this job*, instead of the whole machine thrashing into swap until it
#   freezes (what happened on 2026-11-12 00:35, two rendering jobs at once)
# * pinned to a subset of cores and BLAS/OMP thread pools capped, so the GUI
#   always keeps free cores
# * lowest CPU and IO priority
#
# Override with SAFE_MEM (default 6G), SAFE_CORES (default 0-11),
# SAFE_THREADS (default 6).
set -euo pipefail
MEM=${SAFE_MEM:-6G}
CORES=${SAFE_CORES:-0-11}
THREADS=${SAFE_THREADS:-6}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
       OPENBLAS_NUM_THREADS=$THREADS NUMEXPR_NUM_THREADS=$THREADS
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYTHONUNBUFFERED=1
exec systemd-run --user --scope --quiet \
    -p MemoryMax="$MEM" -p MemorySwapMax=0 \
    -- taskset -c "$CORES" nice -n 15 ionice -c 3 "$@"
