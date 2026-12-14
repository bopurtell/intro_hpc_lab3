#!/bin/bash
# University of Florida
# Author: Bohdan Purtell
# Course: EEL4930, Intro to HPC / GPU Computing, Lab 3
# Module: "run_epm.slurm"
# builds epm, runs the correctness cases, compute sanitizer and the benchmark timing
#
# AI-ASSISTED: written with an AI coding assistant to streamline running every
# required test in one go. Verified by running it on a HiPerGator L4 node;
# output is in logs/.
#
# usage (from epm/):  sbatch run_epm.slurm [all|test|bench]
#   or inside an allocation:  bash run_epm.slurm [all|test|bench]
#   TAG=name names the log for direct runs, ITERS / REPEATS change the timing
#SBATCH --job-name=epm
#SBATCH --account=eel4930
#SBATCH --partition=hpg-turin        # L4 GPUs also available on: hwgui
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8            # OpenMP threads for the CPU reference
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out      # logs/ must exist before submitting
#SBATCH --error=logs/%x-%j.out

set -u
MODE=${1:-all}
ITERS=${ITERS:-20}        # timed compute() calls per run
REPEATS=${REPEATS:-5}     # runs per version; the median is reported
BENCH="2045 2047 4000 7"  # H W atoms seed (benchmark size from sizes.txt)

# sbatch runs a spool copy of this file, so fall back to the submit dir
here=$(cd "$(dirname "$0")" && pwd)
if [[ -f $here/Makefile ]]; then
  cd "$here"
  # direct run: no #SBATCH --output, so tee into logs/
  mkdir -p logs
  exec > >(tee "logs/epm-${TAG:-$(date +%Y%m%d_%H%M%S)}.out") 2>&1
else
  cd "${SLURM_SUBMIT_DIR:-.}"
fi
[[ -f Makefile && -d src ]] || { echo "run from the epm/ directory"; exit 2; }
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
status=0

module purge
module load cuda/13.0.2

echo "== Environment =="
date
hostname
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,clocks.max.sm --format=csv
nvcc --version | tail -2
gcc --version | head -1
echo "mode=$MODE iters=$ITERS repeats=$REPEATS job=${SLURM_JOB_ID:-none}"
echo

echo "== Build =="
make clean && make || { echo "BUILD FAILED"; exit 1; }
echo

run() {  # print the command, run it, remember failures
  echo "\$ $*"
  "$@" || { echo ">> FAILED (exit $?): $*"; status=1; }
  echo
}

median() { sort -g | awk '{a[NR]=$1} END {if (NR==0) exit 1; print (NR%2) ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2}'; }

if [[ $MODE == all || $MODE == test ]]; then
  # sizes.txt cases plus 9001 atoms (more than one tile / constant chunk)
  echo "== Correctness (CPU reference) =="
  while read -r args; do run ./epm $args; done <<'EOF'
1 1 1 0
100 75 37 1
257 129 1003 2
33 17 4000 3
64 64 64 4
1 65 17 5
65 1 17 6
33 17 9001 8
EOF

  echo "== Compute Sanitizer (memcheck) =="
  run compute-sanitizer --tool memcheck --error-exitcode 1 ./epm 100 75 37 1
  run compute-sanitizer --tool memcheck --error-exitcode 1 ./epm 257 129 1003 2
  run compute-sanitizer --tool memcheck --error-exitcode 1 ./epm 33 17 9001 8

  echo "== Benchmark size vs CPU reference (1 iteration) =="
  run ./epm $BENCH --iters 1
fi

if [[ $MODE == all || $MODE == bench ]]; then
  echo "== Timing: $BENCH, --iters $ITERS, $REPEATS repeats (--skip-ref; student checked vs baseline) =="
  base_times=() stud_times=()
  for r in $(seq 1 "$REPEATS"); do
    out=$(./epm $BENCH --iters "$ITERS" --skip-ref) || { echo ">> FAILED run $r"; status=1; }
    echo "--- run $r"
    echo "$out"
    base_times+=("$(sed -n 's/^\[baseline\].*per_iter_ms=\([0-9.]*\).*/\1/p' <<<"$out")")
    stud_times+=("$(sed -n 's/^\[student\].*per_iter_ms=\([0-9.]*\).*/\1/p' <<<"$out")")
  done
  echo
  bmed=$(printf '%s\n' "${base_times[@]}" | median)
  smed=$(printf '%s\n' "${stud_times[@]}" | median)
  echo "== Timing summary (per_iter_ms, iters=$ITERS) =="
  echo "baseline runs: ${base_times[*]}"
  echo "student  runs: ${stud_times[*]}"
  echo "MEDIAN baseline_ms=$bmed student_ms=$smed"
  awk -v b="$bmed" -v s="$smed" 'BEGIN {if (s > 0) printf "MEDIAN SPEEDUP baseline/student = %.2fx\n", b/s}'
fi

echo
echo "overall status=$status"
exit "$status"
