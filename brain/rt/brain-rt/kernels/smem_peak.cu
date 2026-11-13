// Shared-memory ldmatrix.x4 throughput per SM (bytes per clock at the pinned GPU clock), the fragment-load rate the GEMM leans on.
#include <cstdio>
#include <cstdlib>
__global__ void ldm(unsigned* sink, int iters) {
    __shared__ __align__(16) unsigned char buf[16384];
    for (int i = threadIdx.x; i < 16384 / 4; i += blockDim.x) reinterpret_cast<unsigned*>(buf)[i] = i;
    __syncthreads();
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned acc = 0;
    for (int i = 0; i < iters; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const unsigned s = (unsigned)__cvta_generic_to_shared(buf + ((warp * 1024 + j * 128 + (lane % 16) * 80 + (lane / 16) * 16 + i * 32) & 16383 & ~15u));
            unsigned r0, r1, r2, r3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
            acc += r0 ^ r1 ^ r2 ^ r3;
        }
    }
    if (acc == 42) sink[0] = acc;
}
int main(int argc, char** argv) {
    const int blocks = argc > 1 ? atoi(argv[1]) : 16, threads = argc > 2 ? atoi(argv[2]) : 256, iters = 8192;
    unsigned* sink; cudaMalloc(&sink, 4);
    ldm<<<blocks, threads>>>(sink, iters); cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0); ldm<<<blocks, threads>>>(sink, iters); cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    const double bytes = (double)blocks * (threads / 32) * iters * 8 * 512;
    int clk; cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
    printf("{\"blocks\": %d, \"threads\": %d, \"smem_GBps\": %.0f, \"bytes_per_clk_per_sm\": %.0f}\n", blocks, threads, bytes / ms / 1e6, bytes / ms / 1e6 * 1e9 / (clk * 1e3) / 8);
}
