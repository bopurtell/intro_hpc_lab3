// University of Florida
// Author: Bohdan Purtell
// Course: EEL4930, Intro to HPC / GPU Computing, Lab 3
// Module: "01_smem_tiling.cu"
// attempt 1: atoms tiled in shared memory, one point per thread

#include <cuda_runtime.h>
#include "cuda_check.h"
#include "coulomb.h"
#include "problem.h"

// problem sizes and device buffers kept between calls
static EpmProblem s_p;
static float *s_atoms = nullptr, *s_out = nullptr;

// block loads a tile of atoms into shared memory, then every thread
// sums over the tile; edge threads still load and sync
constexpr int BX = 16, BY = 16, TILE = BX * BY;

// each thread sums every atom's contribution at its grid point(s)
__global__ void potential_student(const float4* __restrict__ atoms, int na,
                                  float* __restrict__ out,
                                  int H, int W, float h, float z0) {
  __shared__ float4 s_atoms[TILE];
  const int i = blockIdx.x * BX + threadIdx.x;
  const int j = blockIdx.y * BY + threadIdx.y;
  const int t = threadIdx.y * BX + threadIdx.x;
  const bool active = (i < W && j < H);
  const float x = h * i, y = h * j;
  float sum = 0.0f;
  for (int base = 0; base < na; base += TILE) {
    if (base + t < na) s_atoms[t] = atoms[base + t];
    __syncthreads();
    const int n = min(TILE, na - base);
    for (int a = 0; a < n; a++) {
      const float4 at = s_atoms[a];
      const float dx = x - at.x, dy = y - at.y, dz = z0 - at.z;
      sum += coulomb_term(at.w, dx*dx + dy*dy + dz*dz);
    }
    __syncthreads();
  }
  if (active) out[(size_t)j * W + i] = sum;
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
  const dim3 grid((s_p.W + BX - 1) / BX, (s_p.H + BY - 1) / BY);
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
