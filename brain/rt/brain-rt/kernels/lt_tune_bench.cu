// Does picking the matmul kernel by timing (as TensorRT does) beat cuBLAS's default pick for Anvil's f16 matmuls?
// For each pi0.5 shape: cublasGemmEx (f16 in/out, f16 accumulate, default algo) vs cuBLASLt with every heuristic
// candidate (up to 32) timed and the fastest kept. Prints per-component sums. Build:
// nvcc -O2 -arch=sm_86 lt_tune_bench.cu -lcublas -lcublasLt -o lt_tune_bench
#include <cstdio>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>

template <class F>
float time_ms(F f, int iters = 30) {
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 3; i++) f();
    cudaEventRecord(a);
    for (int i = 0; i < iters; i++) f();
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    return ms / iters;
}

int main() {
    struct S { const char* part; int M, K, N, count; };
    // count = how many times per chunk (layers x steps)
    S shapes[] = {
        {"siglip", 768, 1152, 1152, 27 * 4}, {"siglip", 768, 1152, 4304, 27}, {"siglip", 768, 4304, 1152, 27},
        {"vlm", 832, 2048, 2048, 36}, {"vlm", 832, 2048, 256, 36}, {"vlm", 832, 2048, 16384, 36}, {"vlm", 832, 16384, 2048, 18},
        {"expert", 50, 1024, 2048, 180}, {"expert", 50, 1024, 256, 360}, {"expert", 50, 2048, 1024, 180},
        {"expert", 50, 1024, 4096, 360}, {"expert", 50, 4096, 1024, 180}};
    cublasHandle_t h; cublasCreate(&h);
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    size_t ws_bytes = 32 << 20; void* ws; cudaMalloc(&ws, ws_bytes);
    double tot_def[3] = {0}, tot_lt[3] = {0};
    const char* parts[3] = {"siglip", "vlm", "expert"};
    for (auto& s : shapes) {
        const int M = s.M, K = s.K, N = s.N;
        __half *x, *w, *y;
        cudaMalloc(&x, (size_t)M * K * 2); cudaMalloc(&w, (size_t)K * N * 2); cudaMalloc(&y, (size_t)M * N * 2);
        cudaMemset(x, 0, (size_t)M * K * 2); cudaMemset(w, 0, (size_t)K * N * 2);
        __half one = __float2half(1.f), zero = __float2half(0.f);
        // row-major y(M,N) = x(M,K) @ w(K,N)  ==  column-major y^T(N,M) = w^T(N,K) @ x^T(K,M), buffers as they are
        float t_def = time_ms([&] { cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, w, CUDA_R_16F, N, x, CUDA_R_16F, K, &zero, y, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT); });
        cublasLtMatmulDesc_t op; cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_16F, CUDA_R_16F);
        cublasLtMatrixLayout_t la, lb, lc;
        cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, N, K, N);
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, K, M, K);
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, N, M, N);
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t res[32]; int nres = 0;
        cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 32, res, &nres);
        float best = 1e30f;
        for (int i = 0; i < nres; i++) {
            float t = time_ms([&] { cublasLtMatmul(lt, op, &one, w, la, x, lb, &zero, y, lc, y, lc, &res[i].algo, ws, ws_bytes, 0); }, 20);
            if (cudaGetLastError() == cudaSuccess && t < best) best = t;
        }
        int p = s.part[0] == 's' ? 0 : s.part[0] == 'v' ? 1 : 2;
        tot_def[p] += t_def * s.count; tot_lt[p] += best * s.count;
        printf("{\"part\": \"%s\", \"M\": %d, \"K\": %d, \"N\": %d, \"default_ms\": %.4f, \"tuned_ms\": %.4f, \"candidates\": %d}\n", s.part, M, K, N, t_def, best, nres);
        cudaFree(x); cudaFree(w); cudaFree(y);
    }
    for (int p = 0; p < 3; p++)
        printf("{\"part\": \"%s\", \"per_chunk_default_ms\": %.1f, \"per_chunk_tuned_ms\": %.1f}\n", parts[p], tot_def[p], tot_lt[p]);
    return 0;
}
