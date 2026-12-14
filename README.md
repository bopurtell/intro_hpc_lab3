# Lab 3, Option A: Electrostatic Potential Map

My optimized version is `epm/src/student.cu`. The optimization log and analysis
are in `REPORT.md`.

Environment: HiPerGator `hpg-turin`, NVIDIA L4 (CC 8.9, driver 580.178.04),
CUDA 13.0 (V13.0.88, `cuda/13.0.2`), GCC 11.5.0.

## Build and run

On an L4 compute node:

```bash
module load cuda/13.0.2
cd epm
make
./epm 100 75 37 1                               # H W atoms seed, checked against the cpu reference
./epm 2045 2047 4000 7 --iters 20 --skip-ref    # benchmark timing, checked against the baseline
compute-sanitizer --tool memcheck --error-exitcode 1 ./epm 100 75 37 1
```

To run every test and the timing in one go:

```bash
sbatch run_epm.slurm              # log goes to logs/epm-<jobid>.out
TAG=final bash run_epm.slurm      # inside an allocation, log goes to logs/epm-final.out
bash sweep/run_sweep.sh           # extra credit sweep, then: python3 sweep/plot_sweep.py
```

## Results

The benchmark is `2045 2047 4000 7` with `--iters 20`. Times are medians of 5
runs. Each log also has the baseline's median, measured in the same runs.

| Version | Student median (ms) | Baseline median (ms) | Speedup | Log |
|---|---|---|---|---|
| Starter (copy of baseline) | 45.70 | 44.92 | 0.98x | `epm/logs/epm-a0_starter.out` |
| 1: shared memory tiling | 22.96 | 44.98 | 1.96x | `epm/logs/epm-a1_smem_tiling.out` |
| 2: + 4 points per thread | 15.42 | 44.95 | 2.92x | `epm/logs/epm-a2_coarsen_x4.out` |
| 3: constant memory instead of shared | 15.47 | 45.17 | 2.92x | `epm/logs/epm-a3_constant_mem.out` |
| **Final: attempt 2 with 16 points per thread** | **13.56** | **45.21** | **3.33x** | `epm/logs/epm-final.out` |

Each log has 8 correctness cases, the benchmark size checked against the CPU
reference, and 3 Compute Sanitizer runs. All of them pass, with 0 sanitizer
errors. The correctness cases are the 7 from `sizes.txt` plus 9001 atoms. The
final version's worst relative L2 error is 2.2e-6, and the tolerance is 1e-4.

## Timing

The driver uses CUDA events to time 20 back-to-back `compute()` calls after a
warm-up, then divides by 20. That covers only the kernel launch and the kernel
itself. Allocation, upload, download and the CPU reference are not included. I
ran each version 5 times with `--skip-ref` and report the median. In every run,
the student version runs right after the baseline. That makes it about 2-6%
slower than when it runs alone (see the report), so I only compare times taken
the same way.

## Problem encountered

TODO

## AI use

I used Claude Code (Claude Opus 5.5). It wrote:

- all the kernel code in `student.cu` and in the `attempts/` snapshots
  (shared memory tiling, coarsening, constant memory, and the CX=16 choice)
- `run_epm.slurm`, `sweep/run_sweep.sh` and `sweep/plot_sweep.py`
- this README and the first draft of `REPORT.md`, including all tables,
  throughput math and analysis text

It also built and ran every test, timing run and the sweep on my L4
allocation through `srun`. I picked Option A and the order of the attempts.

TODO: my own changes, and how I checked the results.
