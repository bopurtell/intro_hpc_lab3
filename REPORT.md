# Lab 3 Report: Electrostatic Potential Map (Option A)

Bohdan Purtell, EEL4930

**Setup.** NVIDIA L4 on HiPerGator (`hpg-turin`, node `c1105a-s6`): 58 SMs,
2040 MHz max SM clock, 65,536 registers per SM, CUDA 13.0.88, GCC 11.5.0. The
benchmark is `./epm 2045 2047 4000 7`: 4,186,115 grid points × 4000 atoms =
**16.74 billion atom-point terms** per map. Each version was run 5 times with
`--iters 20 --skip-ref`, and I report the median `per_iter_ms`. Correctness was
checked with the CPU reference and Compute Sanitizer in the same log.

## Optimization log

| # | Change | Before (ms) | After (ms) | Speedup vs previous | vs baseline | Log |
|---|---|---|---|---|---|---|
| 0 | starter (copy of baseline) | – | 45.70 | – | 0.98x | `epm-a0_starter.out` |
| 1 | tile atoms in shared memory | 45.70 | 22.96 | 1.99x | 1.96x | `epm-a1_smem_tiling.out` |
| 2 | 4 grid points per thread (CX=4) | 22.96 | 15.42 | 1.49x | 2.92x | `epm-a2_coarsen_x4.out` |
| 3 | atoms in constant memory instead | 15.42 | 15.47 | 1.00x (no gain) | 2.92x | `epm-a3_constant_mem.out` |
| final | attempt 2 with CX=16 (from the sweep) | 15.42 | 13.56 | 1.14x | 3.33x | `epm-final.out` |

All logs are in `epm/logs/`. Every version passed all correctness cases and had
0 sanitizer errors. Changing CX from 4 to 16 is only a parameter change, so I
don't count it as a separate attempt.

### Attempt 1: shared memory tiling

**Hypothesis.** In the baseline, every thread loops over all 4000 atoms, and each
atom costs 4 scalar global loads. All 256 threads in a block read the same atom
at the same time. If the block loads a tile of 256 atoms into shared memory
once (one `float4` per thread) and every thread reads from there, the loop does
one fast shared load per atom instead of 4 global loads. I expected a big
speedup.

**Change.** The block loads a tile of 256 atoms into shared memory, syncs, then
every thread sums over the tile. Threads outside the grid still help load and
still sync, so ragged sizes work.

**Result.** 45.70 → 22.96 ms (1.99x). This supported the hypothesis. Even though
all threads read the same address, the baseline was still paying for 4 load
instructions per atom and waiting on them. One shared-memory `float4` broadcast
is much cheaper.

### Attempt 2: thread coarsening (several points per thread)

**Hypothesis.** After attempt 1, each term still needs a shared load, dy and dz,
`dy*dy + dz*dz`, then dx, `rsqrtf`, a multiply and an add. Points in the same row
share y, so if one thread computes CX points in its row, the shared load and
`dy*dy + dz*dz` are done once per atom and reused CX times. I expected close to
2x, because the instructions per term go from about 10 to about 4.

**Change.** Each thread does CX = 4 points, spaced 16 columns apart so a warp's
stores stay coalesced. The grid gets 4 times fewer blocks in x.

**Result.** 22.96 → 15.42 ms (1.49x). It helped, but less than I expected. The
part I removed was not the expensive part: every term still needs its own
`rsqrtf`, and that runs on the slower special function units (see the
bottleneck section). The error changed slightly (9.43e-8 → 9.47e-8 on the
`100 75 37 1` case) because `dy² + dz²` is now added before `dx²`.

### Attempt 3: constant memory instead of shared memory (did not help)

**Hypothesis.** All threads in a warp read the same atom in the same iteration,
which is exactly the broadcast case the constant cache is built for. Moving the
atoms to `__constant__` memory removes the shared-memory staging and both
`__syncthreads()` per tile, so I expected a small speedup.

**Change.** Constant memory only holds 64 KB (4096 atoms). So `compute()` copies
each chunk of up to 4096 atoms into the constant buffer (device to device) and
launches once per chunk. The first chunk writes the output, and later chunks
add to it. I added a 9001-atom test case (3 chunks) to check this path.

**Result.** 15.42 → 15.47 ms, no change (within run-to-run noise). This is the
change that did not help. After attempt 2, atom loads are already shared by 4
points, so where the atoms come from barely matters. The time is set by the
`rsqrtf` work, which this change does not touch. It also adds a 64 KB limit and
an extra launch per 4096 atoms, so I went back to attempt 2.

## Analysis

### Bytes moved per output, data reuse, compute-to-memory ratio

- **Baseline:** each output reads all 4000 atoms, 16 B each, so 64,000 B
  loaded per output and 4 B stored. Over the whole map that is 268 GB of loads
  per call. At 44.92 ms that would be 5.96 TB/s, about 20 times the L4's
  300 GB/s DRAM bandwidth. So almost all of it must be coming from cache, not
  DRAM: every thread reads the same 64 KB of atoms.
- **Data actually needed from DRAM:** 64 KB of atoms in and 16.7 MB of
  output, about 16.8 MB per map. At the final 13.56 ms that is only 1.24 GB/s,
  0.4% of 300 GB/s.
- **Reuse:** each atom is used by all 4.19 million grid points. With tiling, a
  block loads every atom from global memory once and reuses it for 256 × CX
  points. That is 250 B of global loads per output in attempt 1, and 15.6 B in
  the final version (4096 points per block). Shared-memory traffic per term
  drops from 16 B (CX=1) to 1 B (CX=16).
- **Compute-to-memory ratio:** I count each term as about 10 FP32 operations: 3
  subtractions, 3 multiplies and 2 adds for d², a multiply by q and the add into
  the sum, plus one `rsqrtf`. Against the 16.8 MB of DRAM traffic, that is about
  10,000 FLOP/B. The L4's balance point is 30.3 TFLOPS / 300 GB/s ≈ 101 FLOP/B,
  so this problem is compute-bound by about 100x. Memory bandwidth is never the
  limit.

### Achieved throughput vs peak

Peaks I used:
- **FP32:** 30.3 TFLOPS, and **memory:** 300 GB/s, both from the NVIDIA L4
  datasheet.
- **`rsqrtf`:** 16 results per clock per SM for compute capability 8.9, from the
  CUDA C++ Programming Guide arithmetic instruction throughput table.
  58 SMs × 16 × 2.04 GHz = **1.89 trillion `rsqrtf` per second**. With one
  `rsqrtf` per term, the map can't run faster than **8.84 ms**.

| Version | ms | Terms/s | % of `rsqrtf` peak | FP32 (10 FLOP/term) | % of 30.3 TFLOPS |
|---|---|---|---|---|---|
| Baseline (starter) | 44.92 | 0.37 T | 19.7% | 3.7 TFLOPS | 12.3% |
| Attempt 1 | 22.96 | 0.73 T | 38.5% | 7.3 TFLOPS | 24.1% |
| Attempt 2 | 15.42 | 1.09 T | 57.4% | 10.9 TFLOPS | 35.8% |
| Final (CX=16) | 13.56 | 1.23 T | 65.2% | 12.3 TFLOPS | 40.8% |
| Best in sweep (run alone) | 12.82 | 1.31 T | 69.0% | 13.1 TFLOPS | 43.1% |

The baseline time is the a0 log's baseline median. These percentages use the
2040 MHz max clock. If the GPU ran slower under load, the real percentages are
higher.

### Likely bottleneck

The final kernel is limited by the special function units that compute
`rsqrtf`. `coulomb_term` is fixed, so there is one `rsqrtf` per term and no way
to avoid it. The final version reaches about 65-69% of that limit, while FP32
use is only about 41% and DRAM about 0.4%. Each attempt that cut other work got
closer to the `rsqrtf` limit, but with smaller gains each time (1.99x, then
1.49x, then 1.14x). Attempt 3 changed only how the atoms are loaded and made no
difference at all, which also points to `rsqrtf` as the bottleneck. The rest of
the gap is most likely loop overhead, the remaining FP32 work, and latency the
scheduler can't fully hide.

### A change that did not help

Attempt 3, constant memory, is described above. I expected it to remove the sync
and shared-load overhead, but after coarsening those were no longer on the
critical path, so it ran the same speed (15.42 vs 15.47 ms).

## Extra credit: block shape × points per thread sweep

I swept 4 block shapes (16×8, 16×16, 32×8, 32×16) × CX ∈ {1, 2, 4, 8, 16, 32}:
24 combinations, 5 runs each at the benchmark size, `--iters 20`. Each
combination was first checked against the CPU reference on `257 129 1003 2`,
and all 24 passed. Raw output is in `epm/sweep/sweep.log` and
`epm/sweep/results.csv`, and the plot is `epm/sweep/sweep.png`.

| Block | CX=1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| 16×8 | 22.33 | 17.03 | 14.87 | 13.54 | 12.88 | 13.12 |
| **16×16** | 21.97 | 16.72 | 14.62 | 13.50 | **12.82** | 13.17 |
| 32×8 | 22.07 | 17.03 | 14.60 | 13.50 | 13.11 | 13.41 |
| 32×16 | 21.81 | 16.80 | 14.73 | 13.45 | 12.89 | 16.99 |

![sweep](epm/sweep/sweep.png)

- **CX matters and block shape mostly doesn't.** At the same CX, the four
  shapes are within about 3% of each other, except 32×16 at CX=32.
- **Gains shrink as CX grows** (about 24%, 13%, 8% and 5% per doubling). The
  work that coarsening spreads out gets smaller each time, while the one
  `rsqrtf` per term stays.
- **Peak at CX=16, 16×16 (12.82 ms).** The final version uses this.
- **Fall-off at CX=32 because of registers.** From `-Xptxas -v`
  (`epm/sweep/registers.txt`), registers per thread are 29, 34, 40, 40, 48 and
  80 for CX = 1 to 32. At 80 registers, a 512-thread block needs 40,960 of the
  SM's 65,536 registers, so only 1 block (16 warps) fits per SM. That is too
  few warps to hide `rsqrtf` latency, and 32×16 jumps to 16.99 ms. Smaller
  blocks still fit 3 per SM (24 warps), so they only lose a little. **The
  limiting resource at the high end is registers per SM.**
- The final configuration passed all correctness cases and Compute Sanitizer
  (`epm/logs/epm-final.out`).

**Run-order note.** The same configuration measured 12.82 ms alone in the
sweep but 13.56 ms in `epm-final.out`, where it runs right after the baseline.
The starter code shows the same effect: identical to the baseline, but 1.7%
slower when it runs second. So I compare attempts only from runs made the same
way. The speedups in the log table are all from the full test script.
