// How the int8 tensor pipe fills with few warps per SM (issue #112, Nov 12): register-only loops of independent
// mma.sync m16n8k32 s8, NACC accumulators per warp, ALU float FMAs issued between consecutive mma (0 = none), at 1 block
// per SM and 4 .. 32 warps per block. Prints TOPS and the share of the 64-warp peak (`mma_peak.cu`: 32.3 TOPS pinned).
// Build: nvcc -O3 -arch=sm_87 mma_occ.cu -o mma_occ      Run (clocks pinned): ./mma_occ
#include <cstdio>
#include <cuda_runtime.h>
template <int NACC, int ALU>
__global__ void occ(int* sink, int iters) {
    int d[NACC][4] = {};
    float f[NACC] = {};
    unsigned a[4] = {threadIdx.x, 2u, 3u, 4u}, b[2] = {5u, threadIdx.x};
    const float s = 1.0001f + threadIdx.x * 1e-6f;
    for (int i = 0; i < iters; i++) {
#pragma unroll
        for (int j = 0; j < NACC; j++) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+r"(d[j][0]), "+r"(d[j][1]), "+r"(d[j][2]), "+r"(d[j][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#pragma unroll
            for (int q = 0; q < ALU; q++) f[(j + q) % NACC] = fmaf(f[(j + q) % NACC], s, 1.f);
        }
    }
    int t = 0; float u = 0;
    for (int j = 0; j < NACC; j++) { t += d[j][0] + d[j][1] + d[j][2] + d[j][3]; u += f[j]; }
    if (t == 42 || u == 42.f) sink[0] = t;  // keeps both chains live (with && and ALU = 0 the loop is dead code)
}
template <int NACC, int ALU>
double tops(int* sink, int blocks, int threads) {
    const int iters = 16384 / NACC * 4;  // 65536 mma per warp
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int w = 0; w < 2; w++) occ<NACC, ALU><<<blocks, threads>>>(sink, iters);
    cudaDeviceSynchronize();
    if (cudaGetLastError() != cudaSuccess) return -1;
    float best = 1e30f;
    for (int r = 0; r < 3; r++) {
        cudaEventRecord(e0); occ<NACC, ALU><<<blocks, threads>>>(sink, iters); cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
    }
    const double mmas = (double)blocks * threads / 32 * iters * NACC;
    return mmas * 16 * 8 * 32 * 2 / best / 1e9;
}
int main() {
    int* si; cudaMalloc(&si, 4);
    const double peak = tops<8, 0>(si, 64, 256);
    printf("peak (64 blocks x 8 warps, 8 accumulators): %.1f TOPS\n", peak);
    printf("%-28s %7s %7s %7s %7s %7s\n", "warps per SM ->", "4", "8", "16", "24", "32");
    const int wps[] = {4, 8, 16, 24, 32};
#define ROW(NACC, ALU)                                                                             \
    { printf("%2d accumulators, %2d FMA/mma  ", NACC, ALU);                                         \
      for (int w : wps) { double t = tops<NACC, ALU>(si, 8, w * 32); printf(" %6.0f%%", 100 * t / peak); } \
      printf("\n"); }
    ROW(16, 0) ROW(8, 0) ROW(4, 0) ROW(16, 2) ROW(16, 4) ROW(16, 12) ROW(8, 4) ROW(8, 12)
}
