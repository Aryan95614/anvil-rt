// Speed ceiling for W8A8 (int8 weights AND int8 activations on int8 tensor cores) at pi0.5's prefix shapes, M = 832:
// TensorRT-LLM v0.15.0's SmoothQuant int8 GEMM (per-token x per-channel scales, bf16 out), best of its CUTLASS configs,
// vs cuBLAS bf16 (weights already dequantized). Timing only, plus a sanity check against an int32 CPU reference on a
// few outputs. Not counted: quantizing the activations to int8 each layer (one cheap pass over M x K).
#include "tensorrt_llm/kernels/cutlass_kernels/int8_gemm/int8_gemm.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace tensorrt_llm::kernels::cutlass_kernels;
namespace tk = tensorrt_llm::common;
namespace tkc = tensorrt_llm::cutlass_extensions;

template <class F>
float time_ms(F f, int iters = 20) {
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
    const int M = 832;
    const int shapes[][2] = {{2048, 2048}, {2048, 256}, {2048, 16384}, {16384, 2048}};
    std::mt19937 rng(0);
    std::uniform_int_distribution<int> qd(-127, 127);
    cublasHandle_t cb; cublasCreate(&cb);
    CutlassInt8GemmRunner<__nv_bfloat16> runner;
    const tk::QuantMode mode = tk::QuantMode::fromDescription(true, true, true, true);
    double tc = 0, ti = 0;
    for (auto& sh : shapes) {
        const int K = sh[0], N = sh[1];
        std::vector<int8_t> A((size_t)M * K), B((size_t)N * K);  // A row-major (M, K); B (N, K): each column's K run
        for (auto& x : A) x = (int8_t)qd(rng);
        for (auto& x : B) x = (int8_t)qd(rng);
        std::vector<float> sr(M, 0.01f), sc(N, 0.01f);
        int8_t *dA, *dB; float *dsr, *dsc; __nv_bfloat16 *dC, *dAb, *dWb;
        cudaMalloc(&dA, A.size()); cudaMalloc(&dB, B.size()); cudaMalloc(&dsr, M * 4); cudaMalloc(&dsc, N * 4);
        cudaMalloc(&dC, (size_t)M * N * 2); cudaMalloc(&dAb, (size_t)M * K * 2); cudaMalloc(&dWb, (size_t)K * N * 2);
        cudaMemcpy(dA, A.data(), A.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dB, B.data(), B.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsr, sr.data(), M * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dsc, sc.data(), N * 4, cudaMemcpyHostToDevice);
        cudaMemset(dAb, 0, (size_t)M * K * 2); cudaMemset(dWb, 0, (size_t)K * N * 2);
        const float one = 1.f, zero = 0.f;
        float t_cublas = time_ms([&] {
            cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, dWb, CUDA_R_16BF, N, dAb, CUDA_R_16BF, K, &zero, dC,
                         CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        });
        size_t wsb = runner.getWorkspaceSize(M, N, K);
        char* ws; cudaMalloc(&ws, wsb ? wsb : 1);
        float best = 1e9; int ok = 0; tkc::CutlassGemmConfig bc;
        for (auto& cfg : runner.getConfigs()) {
            auto run = [&] { runner.gemm(dA, dB, mode, dsc, dsr, dC, M, N, K, cfg, ws, wsb, 0); };
            try {
                run(); cudaDeviceSynchronize();
                if (cudaGetLastError() != cudaSuccess) continue;
                float t = time_ms(run); ok++;
                if (t < best) { best = t; bc = cfg; }
            } catch (...) { cudaGetLastError(); }
        }
        runner.gemm(dA, dB, mode, dsc, dsr, dC, M, N, K, bc, ws, wsb, 0);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> C((size_t)M * N);
        cudaMemcpy(C.data(), dC, C.size() * 2, cudaMemcpyDeviceToHost);
        double maxrel = 0;
        for (int s = 0; s < 16; s++) {
            int m = (s * 131) % M, n = (s * 977) % N;
            long acc = 0;
            for (int k = 0; k < K; k++) acc += (long)A[(size_t)m * K + k] * B[(size_t)n * K + k];
            double ref = acc * 0.01 * 0.01, got = __bfloat162float(C[(size_t)m * N + n]);
            maxrel = fmax(maxrel, fabs(got - ref) / fmax(1.0, fabs(ref)));
        }
        printf("{\"K\": %d, \"N\": %d, \"cublas_bf16_ms\": %.3f, \"trtllm_w8a8_ms\": %.3f, \"speedup\": %.2f, \"configs_ok\": %d, \"spot_check_rel\": %.4f}\n",
               K, N, t_cublas, best, t_cublas / best, ok, maxrel);
        tc += t_cublas; ti += best;
        cudaFree(dA); cudaFree(dB); cudaFree(dsr); cudaFree(dsc); cudaFree(dC); cudaFree(dAb); cudaFree(dWb); cudaFree(ws);
    }
    printf("{\"sum_cublas_ms\": %.2f, \"sum_w8a8_ms\": %.2f, \"speedup\": %.2f}\n", tc, ti, tc / ti);
    return 0;
}
