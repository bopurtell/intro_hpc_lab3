// University of Florida
// Author: Bohdan Purtell
// Course: EEL4930, Intro to HPC / GPU Computing, Lab 3
// Module: "student.cu"
// optimized potential map: atoms tiled in shared memory, each thread
// computes CX grid points in one row so atom loads and dy^2+dz^2 get reused

#include <cuda_runtime.h>
#include "cuda_check.h"
#include "coulomb.h"
#include "problem.h"

// problem sizes and device buffers kept between calls
static EpmProblem s_p;
static float *s_atoms = nullptr, *s_out = nullptr;

// block shape and points per thread (sweep overrides these with -D)
#ifndef EPM_BX
#define EPM_BX 16
#endif
#ifndef EPM_BY
#define EPM_BY 16
#endif
#ifndef EPM_CX
#define EPM_CX 16
#endif
constexpr int BX = EPM_BX, BY = EPM_BY, TILE = BX * BY, CX = EPM_CX;

// each thread sums every atom's contribution at its grid point(s)
__global__ void potential_student(const float4* __restrict__ atoms, int na,
                                  float* __restrict__ out,
                                  int H, int W, float h, float z0) {
  // one tile of atoms, one float4 {x,y,z,q} per thread
  __shared__ float4 s_atoms[TILE];
  const int i0 = blockIdx.x * (BX * CX) + threadIdx.x;
  const int j = blockIdx.y * BY + threadIdx.y;
  const int t = threadIdx.y * BX + threadIdx.x;
  const float y = h * j;
  // this thread's points are BX apart so warp stores stay coalesced
  float x[CX], sum[CX];
#pragma unroll
  for (int k = 0; k < CX; k++) { x[k] = h * (i0 + k * BX); sum[k] = 0.0f; }
  for (int base = 0; base < na; base += TILE) {
    // whole block loads the tile, even threads past the grid edge
    if (base + t < na) s_atoms[t] = atoms[base + t];
    __syncthreads();
    const int n = min(TILE, na - base);
    for (int a = 0; a < n; a++) {
      const float4 at = s_atoms[a];
      const float dy = y - at.y, dz = z0 - at.z;
      const float dyz2 = dy*dy + dz*dz;  // same for all CX points in the row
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
