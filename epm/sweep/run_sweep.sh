#!/bin/bash
# University of Florida
# Author: Bohdan Purtell
# Course: EEL4930, Intro to HPC / GPU Computing, Lab 3
# Module: "run_sweep.sh"
# extra credit sweep: block shape x points per thread (CX) for the final kernel,
# 5 timed runs each at the benchmark size, after a check against the cpu reference
#
# AI-ASSISTED: written with an AI coding assistant to streamline the sweep.
# Verified by running it on a HiPerGator L4 node; raw output is sweep/sweep.log.
#
# usage (from epm/, inside an L4 allocation):  bash sweep/run_sweep.sh
set -u
cd "$(dirname "$0")/.."
module purge
module load cuda/13.0.2
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

ITERS=${ITERS:-20}
REPEATS=${REPEATS:-5}
BENCH="2045 2047 4000 7"
CHECK="257 129 1003 2"                  # ragged size checked against the cpu reference
BASELINE_MS=${BASELINE_MS:-44.7}        # only used to label SPEEDUP lines
BLOCKS="16x8 16x16 32x8 32x16"          # BX x BY
CXS="1 2 4 8 16 32"

BIN=sweep/bin; mkdir -p "$BIN"
LOG=sweep/sweep.log
CSV=sweep/results.csv
exec > >(tee "$LOG") 2>&1

echo "== Sweep environment"; date; hostname
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
nvcc --version | tail -1
echo "iters=$ITERS repeats=$REPEATS bench=($BENCH)"
echo "BX,BY,CX,threads,run,per_iter_ms" > "$CSV"
status=0

for blk in $BLOCKS; do
  BX=${blk%x*} BY=${blk#*x}
  for CX in $CXS; do
    tag="bx${BX}_by${BY}_cx${CX}"; exe="$BIN/epm_$tag"
    echo; echo "== $tag ($((BX*BY)) threads/block, $((BX*CX)) columns/block)"
    nvcc -O3 -std=c++17 -arch=sm_89 -lineinfo -Iinclude -Xcompiler -fopenmp -lgomp \
         -DEPM_BX=$BX -DEPM_BY=$BY -DEPM_CX=$CX -o "$exe" \
         src/*.cu src/gen.cpp src/ref_cpu.cpp src/verify.cpp || { echo "BUILD FAILED $tag"; status=1; continue; }
    "$exe" $CHECK --skip-baseline | grep -E 'student_vs_ref|RESULT' || { echo ">> FAILED correctness $tag"; status=1; continue; }
    for r in $(seq 1 "$REPEATS"); do
      out=$("$exe" $BENCH --iters "$ITERS" --skip-ref --skip-baseline --baseline-ms "$BASELINE_MS") \
        || { echo ">> FAILED run $r $tag"; status=1; }
      ms=$(sed -n 's/^\[student\].*per_iter_ms=\([0-9.]*\).*/\1/p' <<<"$out")
      echo "run $r: $(grep '^\[student\]' <<<"$out")"
      echo "$BX,$BY,$CX,$((BX*BY)),$r,$ms" >> "$CSV"
    done
  done
done
echo; echo "sweep status=$status"
exit "$status"
