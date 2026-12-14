// University of Florida
// Author: Bohdan Purtell
// Course: EEL4930, Intro to HPC / GPU Computing, Lab 3
// Module: "03_constant_mem.cu"
// attempt 3: atoms in constant memory instead of shared memory
// compute() copies 4096-atom chunks and launches once per chunk

#include <cuda_runtime.h>
#include "cuda_check.h"
#include "coulomb.h"
#include "problem.h"

// problem sizes and device buffers kept between calls
static EpmProblem s_p;
static float *s_atoms = nullptr, *s_out = nullptr;

// atoms in constant memory (64 KB = 4096 float4), CX points per thread
// later chunks add into the output, first chunk overwrites it
constexpr int BX = 16, BY = 16, CX = 4;
constexpr int CHUNK = 65536 / sizeof(float4);   // 4096 atoms

__constant__ float4 c_atoms[CHUNK];

// each thread sums every atom's contribution at its grid point(s)
__global__ void potential_student(int n, float* __restrict__ out,
                                  int H, int W, float h, float z0, int accumulate) {
  const int i0 = blockIdx.x * (BX * CX) + threadIdx.x;
  const int j = blockIdx.y * BY + threadIdx.y;
  if (j >= H) return;  // no __syncthreads here so early exit is fine
  const float y = h * j;
  float x[CX], sum[CX];
#pragma unroll
  for (int k = 0; k < CX; k++) { x[k] = h * (i0 + k * BX); sum[k] = 0.0f; }
  for (int a = 0; a < n; a++) {
    const float4 at = c_atoms[a];
    const float dy = y - at.y, dz = z0 - at.z;
    const float dyz2 = dy*dy + dz*dz;
#pragma unroll
    for (int k = 0; k < CX; k++) {
      const float dx = x[k] - at.x;
      sum[k] += coulomb_term(at.w, dx*dx + dyz2);
    }
  }
#pragma unroll
  for (int k = 0; k < CX; k++) {
    const int i = i0 + k * BX;
    if (i < W) {
      float* o = out + (size_t)j * W + i;
      *o = accumulate ? *o + sum[k] : sum[k];
    }
  }
}
// copy atoms to the gpu and allocate the output (untimed)
void epm_student_setup(const EpmProblem& p) {
  s_p = p;
  CHECK(cudaMalloc((void**)&s_atoms, (size_t)p.na * 4 * sizeof(float)));
  CHECK(cudaMemcpy(s_atoms, p.atoms, (size_t)p.na * 4 * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMalloc((void**)&s_out, (size_t)p.H * p.W * sizeof(float)));
}
// one full map per call, this is the timed part
void epm_student_compute() {
  const dim3 block(BX, BY);
  const dim3 grid((s_p.W + BX * CX - 1) / (BX * CX), (s_p.H + BY - 1) / BY);
  // walk the atoms one constant-memory chunk at a time
  for (int base = 0; base < s_p.na; base += CHUNK) {
    const int n = s_p.na - base < CHUNK ? s_p.na - base : CHUNK;
    // same stream, so each copy waits for the previous chunk's kernel
    CHECK(cudaMemcpyToSymbolAsync(c_atoms, s_atoms + (size_t)4 * base, (size_t)n * sizeof(float4),
                                  0, cudaMemcpyDeviceToDevice));
    potential_student<<<grid, block>>>(n, s_out, s_p.H, s_p.W, s_p.h, s_p.z0, base > 0);
    CHECK(cudaGetLastError());
  }
}
// copy the map back to the host (untimed)
void epm_student_fetch(float* potential) {
  CHECK(cudaMemcpy(potential, s_out, (size_t)s_p.H * s_p.W * sizeof(float), cudaMemcpyDeviceToHost));
}
// free gpu memory
void epm_student_teardown() {
  CHECK(cudaFree(s_atoms));
  CHECK(cudaFree(s_out));
  s_atoms = s_out = nullptr;
}
