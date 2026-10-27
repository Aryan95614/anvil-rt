// Speed ceiling for W8A8 at pi0.5's prefix shapes (M = 832): cuBLAS int8 x int8 -> int32 on the int8 tensor cores
// vs cuBLAS bf16 x bf16 -> bf16 (the matmul Anvil runs after dequantizing). Both "TN" (each operand k-contiguous),
// the layout cuBLAS's int8 path wants. Not counted: quantizing activations to int8 and rescaling the int32 output
// (two cheap elementwise passes). Build: nvcc -O2 -arch=sm_86 w8a8_ceiling.cu -lcublas -o w8a8_ceiling
#include <cublas_v2.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <cstdio>

template <class F>
float time_ms(F f, int iters = 30) {
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 5; i++) f();
    cudaEventRecord(a);
    for (int i = 0; i < iters; i++) f();
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    return ms / iters;
}

int main() {
    const int M = 832;
    const int shapes[][2] = {{2048, 2048}, {2048, 256}, {2048, 16384}, {16384, 2048}};
    cublasHandle_t cb; cublasCreate(&cb);
    double tb = 0, ti = 0;
    for (auto& sh : shapes) {
        const int K = sh[0], N = sh[1];
        int8_t *a8, *w8; int32_t* c32; __nv_bfloat16 *ab, *wb, *cb16;
        cudaMalloc(&a8, (size_t)M * K); cudaMalloc(&w8, (size_t)N * K); cudaMalloc(&c32, (size_t)M * N * 4);
        cudaMalloc(&ab, (size_t)M * K * 2); cudaMalloc(&wb, (size_t)N * K * 2); cudaMalloc(&cb16, (size_t)M * N * 2);
        cudaMemset(a8, 1, (size_t)M * K); cudaMemset(w8, 1, (size_t)N * K);
        cudaMemset(ab, 0, (size_t)M * K * 2); cudaMemset(wb, 0, (size_t)N * K * 2);
        const float one = 1.f, zero = 0.f;
        const int32_t i1 = 1, i0 = 0;
        // column-major C^T (N x M) = W (N x K, stored k-contiguous -> op T) * A^T (K x M, k-contiguous -> op N)
        float t_bf16 = time_ms([&] {
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, wb, CUDA_R_16BF, K, ab, CUDA_R_16BF, K, &zero, cb16,
                         CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        });
        cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
        float t_i8 = time_ms([&] {
            st = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &i1, w8, CUDA_R_8I, K, a8, CUDA_R_8I, K, &i0, c32,
                              CUDA_R_32I, N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        });
        cudaDeviceSynchronize();
        int32_t probe = 0;
        cudaMemcpy(&probe, c32, 4, cudaMemcpyDeviceToHost);
        printf("{\"K\": %d, \"N\": %d, \"bf16_ms\": %.3f, \"int8_ms\": %.3f, \"speedup\": %.2f, \"status\": %d, \"probe_ok\": %s}\n",
               K, N, t_bf16, t_i8, t_bf16 / t_i8, (int)st, probe == K ? "true" : "false");
        tb += t_bf16; ti += t_i8;
        cudaFree(a8); cudaFree(w8); cudaFree(c32); cudaFree(ab); cudaFree(wb); cudaFree(cb16);
    }
    printf("{\"sum_bf16_ms\": %.2f, \"sum_int8_ms\": %.2f, \"speedup\": %.2f}\n", tb, ti, tb / ti);
}
