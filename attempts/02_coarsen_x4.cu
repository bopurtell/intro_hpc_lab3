// University of Florida
// Author: Bohdan Purtell
// Course: EEL4930, Intro to HPC / GPU Computing, Lab 3
// Module: "02_coarsen_x4.cu"
// attempt 2: shared memory tiling plus 4 grid points per thread
// so each atom load and dy^2+dz^2 is reused 4 times

#include <cuda_runtime.h>
#include "cuda_check.h"
#include "coulomb.h"
#include "problem.h"

// problem sizes and device buffers kept between calls
static EpmProblem s_p;
static float *s_atoms = nullptr, *s_out = nullptr;

// shared memory tiling + each thread does CX points in its row, BX apart
constexpr int BX = 16, BY = 16, TILE = BX * BY, CX = 4;

// each thread sums every atom's contribution at its grid point(s)
__global__ void potential_student(const float4* __restrict__ atoms, int na,
                                  float* __restrict__ out,
                                  int H, int W, float h, float z0) {
  __shared__ float4 s_atoms[TILE];
  const int i0 = blockIdx.x * (BX * CX) + threadIdx.x;
  const int j = blockIdx.y * BY + threadIdx.y;
  const int t = threadIdx.y * BX + threadIdx.x;
  const float y = h * j;
  float x[CX], sum[CX];
#pragma unroll
  for (int k = 0; k < CX; k++) { x[k] = h * (i0 + k * BX); sum[k] = 0.0f; }
  for (int base = 0; base < na; base += TILE) {
    if (base + t < na) s_atoms[t] = atoms[base + t];
    __syncthreads();
    const int n = min(TILE, na - base);
    for (int a = 0; a < n; a++) {
      const float4 at = s_atoms[a];
      const float dy = y - at.y, dz = z0 - at.z;
      const float dyz2 = dy*dy + dz*dz;
#pragma unroll
      for (int k = 0; k < CX; k++) {
        const float dx = x[k] - at.x;
        sum[k] += coulomb_term(at.w, dx*dx + dyz2);
      }
    }
    __syncthreads();
  }
  // write only the points that are inside the grid
  if (j < H) {
#pragma unroll
    for (int k = 0; k < CX; k++) {
      const int i = i0 + k * BX;
      if (i < W) out[(size_t)j * W + i] = sum[k];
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
  // cudaMalloc memory is aligned, so atoms can be read as float4
  potential_student<<<grid, block>>>(reinterpret_cast<const float4*>(s_atoms), s_p.na, s_out,
                                     s_p.H, s_p.W, s_p.h, s_p.z0);
  CHECK(cudaGetLastError());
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
