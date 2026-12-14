# Lab 3, Option A: Electrostatic Potential Map

For every point `(h*i, h*j, z0)` of an `H x W` grid slice, the program sums the
contribution `q / distance` of every atom. The provided naive CUDA baseline uses
one thread per grid point and reads atoms from global memory. My optimized
version is in `epm/src/student.cu`. Both versions are checked against a
double-precision CPU reference and timed with CUDA events.

## Files

| File | Purpose |
|---|---|
| `epm/src/student.cu` | **My implementation** (setup / compute / fetch / teardown) |
| `epm/run_epm.slurm` | Slurm script: build, correctness cases, Compute Sanitizer, timing with medians |
| `epm/logs/` | Captured output from real runs (verification, sanitizer, raw timing) |
| `epm/src/baseline.cu` | Provided naive GPU baseline (unchanged) |
| `epm/src/main.cu`, `gen.cpp`, `ref_cpu.cpp`, `verify.cpp` | Provided driver, seeded generator, CPU reference, verifier (unchanged) |
| `epm/include/` | Provided fixed headers: geometry, `coulomb_term`, interface (unchanged) |
| `epm/Makefile`, `epm/sizes.txt` | Provided build flags and test sizes (unchanged) |

## Environment

<!-- Fill in from the "== Environment ==" section of the log you report from. -->

| Item | Value |
|---|---|
| Cluster | UF HiPerGator, node `TODO`, Slurm partition `hpg-turin` |
| Allocation | 1x L4 GPU, 8 CPU cores, 16 GB RAM |
| GPU | NVIDIA L4, compute capability 8.9 (`TODO` driver) |
| CUDA toolkit | `module load cuda/13.2.1` (`TODO` nvcc version) |
| Host compiler | `module load gcc/14.2.0` (GCC 14.2.0) |

## Build

On a GPU compute node with an L4 (not a login node):

```bash
module purge
module load cuda/13.2.1 gcc/14.2.0
cd epm
make            # nvcc -O3 -std=c++17 -arch=sm_89 -lineinfo -Iinclude -Xcompiler -fopenmp -lgomp
```

`make clean` removes the binary. The flags are fixed by the course Makefile.
`make OMP=0` builds without OpenMP, which only slows down the CPU reference.

## Run

```bash
./epm H W atoms seed [--iters N] [--skip-ref] [--skip-baseline] [--baseline-ms X]

./epm 100 75 37 1                                    # ragged correctness case
./epm 2045 2047 4000 7 --iters 1                     # benchmark size vs CPU reference
./epm 2045 2047 4000 7 --iters 20 --skip-ref         # timing, student checked vs baseline
compute-sanitizer --tool memcheck --error-exitcode 1 ./epm 100 75 37 1
```

A correct run prints `VERIFY student_vs_ref ... PASS` and `RESULT PASS`, and
exits with status 0. The relative L2 error must not exceed `1e-4`.

## Full test and timing run (Slurm)

The script runs everything in `sizes.txt` and writes its log to `epm/logs/`:

1. It records the environment (node, GPU, driver, nvcc, gcc) and does a clean build.
2. It runs all 7 correctness cases against the CPU reference, including the
   ragged sizes `1x1`, `1x65`, `65x1`, `100x75` and `257x129`.
3. It runs Compute Sanitizer memcheck on `100 75 37 1` and `257 129 1003 2`.
4. It checks the benchmark size (`2045 2047 4000 7`) once against the CPU reference.
5. It times 5 runs of the benchmark with `--iters 20 --skip-ref`, then prints
   each raw run, the median baseline and student `per_iter_ms`, and the
   speedup between those medians.

```bash
cd epm
sbatch run_epm.slurm              # all steps   -> logs/epm-<jobid>.out
sbatch run_epm.slurm test         # steps 1-4 only
sbatch run_epm.slurm bench        # steps 1 and 5 only
ITERS=50 REPEATS=7 sbatch run_epm.slurm bench

# Inside an interactive GPU allocation (salloc/srun), run it directly instead:
bash run_epm.slurm                # -> logs/epm-interactive-<timestamp>.out
```

The script exits nonzero and marks the line `>> FAILED` if any build,
verification or sanitizer step fails.

## Results

<!-- Fill in from your logs. The optimization log and analysis are in the report. -->

| Version | Median `per_iter_ms` (iters=20, 5 runs) | Speedup vs baseline | Log |
|---|---|---|---|
| Baseline | TODO | 1.00x | `epm/logs/TODO` |
| Final student | TODO | TODO | `epm/logs/TODO` |

## AI tool disclosure

<!-- Required by the lab. Edit this to match what you actually used and changed. -->

- **Tool:** Claude Code (Anthropic).
- **What it did:** wrote `epm/run_epm.slurm` and the first draft of this README.
  It also checked that the code compiles with `cuda/13.2.1` + `gcc/14.2.0` and
  that Slurm accepts the job request (`sbatch --test-only`).
- **My changes:** TODO
- **How I verified it:** TODO, for example by running the script on an L4 node
  and checking the logs in `epm/logs/`.
