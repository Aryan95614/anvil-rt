// TensorRT-LLM's fine-grained int8 weight-only GEMM (v0.15.0, CUTLASS 19b4c5e) vs what Anvil does today (dequantize to
// bf16, then cuBLAS) at pi0.5's prefix shapes, M = 832: correctness (rel. L2 between the two) and time. For the
// TensorRT-LLM kernel every CUTLASS config it offers is timed and the fastest kept (TensorRT's tactic selection).
#include "tensorrt_llm/kernels/cutlass_kernels/cutlass_preprocessors.h"
#include "tensorrt_llm/kernels/cutlass_kernels/fpA_intB_gemm/fpA_intB_gemm.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace tensorrt_llm::kernels::cutlass_kernels;
namespace tkc = tensorrt_llm::cutlass_extensions;
using T = __nv_bfloat16;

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
    const int M = 832, G = 128;
    const int shapes[][2] = {{2048, 2048}, {2048, 256}, {2048, 16384}, {16384, 2048}, {1152, 1152}, {1152, 4304}, {4304, 1152}};
    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> qd(-127, 127);
    cublasHandle_t cb; cublasCreate(&cb);
    CutlassFpAIntBGemmRunner<T, uint8_t, cutlass::WeightOnlyQuantOp::FINEGRAINED_SCALE_ONLY> runner;
    double tot_trt = 0, tot_cublas = 0;
    for (auto& sh : shapes) {
        const int K = sh[0], N = sh[1];
        std::vector<T> A((size_t)M * K), Wd((size_t)K * N), S((size_t)(K / G) * N);
        std::vector<int8_t> Wq((size_t)K * N), Wp((size_t)K * N);
        std::vector<float> Sf((size_t)(K / G) * N);
        for (auto& x : A) x = __float2bfloat16(nd(rng));
        for (auto& s : Sf) s = 0.002f + 0.001f * fabsf(nd(rng));
        for (size_t i = 0; i < Wq.size(); i++) Wq[i] = (int8_t)qd(rng);
        for (size_t i = 0; i < S.size(); i++) S[i] = __float2bfloat16(Sf[i]);
        // Anvil's dequantize: (q * scale) in f32, rounded once to bf16, layout (K, N) = W^T
        for (int k = 0; k < K; k++)
            for (int n = 0; n < N; n++) Wd[(size_t)k * N + n] = __float2bfloat16((float)Wq[(size_t)k * N + n] * Sf[(size_t)(k / G) * N + n]);
        preprocess_weights_for_mixed_gemm(Wp.data(), Wq.data(), {(size_t)K, (size_t)N}, QuantType::W8_A16);
        T *dA, *dWd, *dS, *dC1, *dC2; int8_t* dWp;
        cudaMalloc(&dA, A.size() * 2); cudaMalloc(&dWd, Wd.size() * 2); cudaMalloc(&dS, S.size() * 2);
        cudaMalloc(&dC1, (size_t)M * N * 2); cudaMalloc(&dC2, (size_t)M * N * 2); cudaMalloc(&dWp, Wp.size());
        cudaMemcpy(dA, A.data(), A.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dWd, Wd.data(), Wd.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dS, S.data(), S.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dWp, Wp.data(), Wp.size(), cudaMemcpyHostToDevice);
        // cuBLAS, row-major C(M,N) = A(M,K) W(K,N): column-major C^T = W^T A^T
        const float one = 1.f, zero = 0.f;
        auto cublas = [&] {
            cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, dWd, CUDA_R_16BF, N, dA, CUDA_R_16BF, K, &zero, dC1,
                         CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        };
        float t_cublas = time_ms(cublas);
        size_t ws_bytes = runner.getWorkspaceSize(M, N, K);
        char* ws; cudaMalloc(&ws, ws_bytes ? ws_bytes : 1);
        float best = 1e9; int n_ok = 0;
        tkc::CutlassGemmConfig best_cfg;
        for (auto& cfg : runner.getConfigs()) {
            auto run = [&] { runner.gemm(dA, dWp, dS, nullptr, nullptr, dC2, M, N, K, G, cfg, ws, ws_bytes, 0); };
            try {
                run(); cudaDeviceSynchronize();
                if (cudaGetLastError() != cudaSuccess) continue;
                float t = time_ms(run);
                n_ok++;
                if (t < best) { best = t; best_cfg = cfg; }
            } catch (...) { cudaGetLastError(); }
        }
        runner.gemm(dA, dWp, dS, nullptr, nullptr, dC2, M, N, K, G, best_cfg, ws, ws_bytes, 0);
        cublas();
        cudaDeviceSynchronize();
        std::vector<T> C1((size_t)M * N), C2((size_t)M * N);
        cudaMemcpy(C1.data(), dC1, C1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(C2.data(), dC2, C2.size() * 2, cudaMemcpyDeviceToHost);
        double e = 0, r = 0;
        for (size_t i = 0; i < C1.size(); i++) {
            double a = __bfloat162float(C1[i]), b = __bfloat162float(C2[i]);
            e += (a - b) * (a - b); r += a * a;
        }
        printf("{\"K\": %d, \"N\": %d, \"cublas_bf16_ms\": %.3f, \"trtllm_w8_ms\": %.3f, \"configs_ok\": %d, \"rel_l2\": %.5f}\n",
               K, N, t_cublas, best, n_ok, sqrt(e / r));
        tot_trt += best; tot_cublas += t_cublas;
        cudaFree(dA); cudaFree(dWd); cudaFree(dS); cudaFree(dC1); cudaFree(dC2); cudaFree(dWp); cudaFree(ws);
    }
    printf("{\"note\": \"cuBLAS time excludes Anvil's per-call dequantize\", \"sum_cublas_ms\": %.2f, \"sum_trtllm_ms\": %.2f}\n", tot_cublas, tot_trt);
    return 0;
}
