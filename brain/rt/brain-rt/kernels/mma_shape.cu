// What halves the int8 mma rate: 16 accumulators as in the GEMM (4 x 4 tiles), optionally a fold every 4 k32 steps
// (a 128-input group), a barrier every 4 steps, both; 8 warps per block, 1 block per SM (like the 128 x 128 tile).
#include <cstdio>
#include <cstdlib>
__device__ __forceinline__ float i2f_fast(int x) { return __int_as_float(x + 0x4B400000) - 12582912.f; }
template <int FOLD, int BAR, int NACC>
__global__ void __launch_bounds__(256, 1) bench(float* sink, int iters, float s0, float s1) {
    int acc[NACC][4] = {};
    float accf[NACC][4] = {};
    unsigned a[4] = {threadIdx.x, 2u, 3u, 4u}, b[2] = {5u, threadIdx.x};
    for (int i = 0; i < iters; i++) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
#pragma unroll
            for (int j = 0; j < NACC; j++)
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(acc[j][0]), "+r"(acc[j][1]), "+r"(acc[j][2]), "+r"(acc[j][3]) : "r"(a[0] + k), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1] + k));
        }
        if (FOLD) {
#pragma unroll
            for (int j = 0; j < NACC; j++) {
                accf[j][0] = fmaf(i2f_fast(acc[j][0]), s0, accf[j][0]);
                accf[j][1] = fmaf(i2f_fast(acc[j][1]), s1, accf[j][1]);
                accf[j][2] = fmaf(i2f_fast(acc[j][2]), s0, accf[j][2]);
                accf[j][3] = fmaf(i2f_fast(acc[j][3]), s1, accf[j][3]);
                acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0;
            }
        }
        if (BAR) __syncthreads();
    }
    float s = 0;
    for (int j = 0; j < NACC; j++) s += accf[j][0] + accf[j][1] + accf[j][2] + accf[j][3] + acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3];
    if (s == 42.f) sink[0] = s;
}
template <int FOLD, int BAR, int NACC>
void run(const char* name) {
    float* sf; cudaMalloc(&sf, 4);
    const int iters = 2048, blocks = 8, threads = 256;
    bench<FOLD, BAR, NACC><<<blocks, threads>>>(sf, iters, 0.01f, 0.02f);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0); bench<FOLD, BAR, NACC><<<blocks, threads>>>(sf, iters, 0.01f, 0.02f); cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    const double mmas = (double)blocks * threads / 32 * iters * 4 * NACC;
    printf("{\"case\": \"%s\", \"int8_tops\": %.1f}\n", name, mmas * 16 * 8 * 32 * 2 / ms / 1e9);
}
int main() {
    run<0, 0, 16>("16 acc, mma only");
    run<1, 0, 16>("16 acc + fold per 4");
    run<0, 1, 16>("16 acc + barrier per 4");
    run<1, 1, 16>("16 acc + fold + barrier");
    run<0, 0, 8>("8 acc, mma only");
    run<1, 1, 8>("8 acc + fold + barrier");
    run<0, 0, 32>("32 acc, mma only");
}
