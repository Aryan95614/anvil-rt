// Peak tensor-core rate on this GPU: register-only loops of independent mma.sync, int8 m16n8k32 vs bf16 m16n8k16.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
__global__ void peak_s8(int* sink, int iters) {
    int d[8][4] = {};
    unsigned a[4] = {threadIdx.x, 2u, 3u, 4u}, b[2] = {5u, threadIdx.x};
    for (int i = 0; i < iters; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+r"(d[j][0]), "+r"(d[j][1]), "+r"(d[j][2]), "+r"(d[j][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
    int s = 0;
    for (int j = 0; j < 8; j++) s += d[j][0] + d[j][1] + d[j][2] + d[j][3];
    if (s == 42) sink[0] = s;
}
__global__ void peak_bf16(float* sink, int iters) {
    float d[8][4] = {};
    unsigned a[4] = {threadIdx.x, 2u, 3u, 4u}, b[2] = {5u, threadIdx.x};
    for (int i = 0; i < iters; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d[j][0]), "+f"(d[j][1]), "+f"(d[j][2]), "+f"(d[j][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
    float s = 0;
    for (int j = 0; j < 8; j++) s += d[j][0] + d[j][1] + d[j][2] + d[j][3];
    if (s == 42.f) sink[0] = s;
}
int main(int argc, char** argv) {
    const int blocks_arg = argc > 1 ? atoi(argv[1]) : 64, threads_arg = argc > 2 ? atoi(argv[2]) : 256;
    int* si; float* sf; cudaMalloc(&si, 4); cudaMalloc(&sf, 4);
    const int iters = 4096, blocks = blocks_arg, threads = threads_arg;  // 8 warps per block, 8 blocks per SM
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int w = 0; w < 2; w++) { peak_s8<<<blocks, threads>>>(si, iters); peak_bf16<<<blocks, threads>>>(sf, iters); }
    cudaDeviceSynchronize();
    float ms8, ms16;
    cudaEventRecord(e0); peak_s8<<<blocks, threads>>>(si, iters); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms8, e0, e1);
    cudaEventRecord(e0); peak_bf16<<<blocks, threads>>>(sf, iters); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms16, e0, e1);
    const double warps = (double)blocks * threads / 32, mmas = warps * iters * 8;
    printf("{\"blocks\": %d, \"threads\": %d, \"int8_tops\": %.1f, \"bf16_tflops\": %.1f, \"int8_over_bf16\": %.2f}\n", blocks, threads, mmas * 16 * 8 * 32 * 2 / ms8 / 1e9, mmas * 16 * 8 * 16 * 2 / ms16 / 1e9,
           (mmas * 16 * 8 * 32 * 2 / ms8) / (mmas * 16 * 8 * 16 * 2 / ms16));
}
