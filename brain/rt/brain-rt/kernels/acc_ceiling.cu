// Why TensorRT's matmuls are faster (nsys, Oct 26): TensorRT-Edge-LLM runs fp16 x fp16 with fp16 accumulation
// (xmma ..._f16f16_f16f16_f16, trt_..._fp16_s16816gemm_fp16), Anvil bf16 x bf16 with fp32 accumulation. This times
// cuBLAS at every matmul shape of one pi0.5 VLM layer (M = 832 prefix tokens) and one action-expert layer (M = 50):
// bf16/fp32-acc (Anvil today), fp16/fp32-acc, fp16/fp16-acc (TensorRT's choice). Build:
// nvcc -O2 -arch=sm_86 acc_ceiling.cu -lcublas -o acc_ceiling
#include <cstdio>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

template <class F>
float time_ms(F f, int iters = 50) {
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
    struct Layer { const char* name; int M; int shapes[7][2]; int n; };
    // (K, N) per matmul: q, k, v, o, gate, up, down
    Layer layers[] = {{"vlm", 832, {{2048, 2048}, {2048, 256}, {2048, 256}, {2048, 2048}, {2048, 16384}, {2048, 16384}, {16384, 2048}}, 7},
                      {"expert", 50, {{1024, 2048}, {1024, 256}, {1024, 256}, {2048, 1024}, {1024, 4096}, {1024, 4096}, {4096, 1024}}, 7}};
    cublasHandle_t h; cublasCreate(&h);
    for (auto& L : layers) {
        float t_bf = 0, t_h32 = 0, t_h16 = 0;
        for (int s = 0; s < L.n; s++) {
            const int M = L.M, K = L.shapes[s][0], N = L.shapes[s][1];
            void *a, *w, *c;
            cudaMalloc(&a, (size_t)M * K * 2); cudaMalloc(&w, (size_t)K * N * 2); cudaMalloc(&c, (size_t)M * N * 2);
            cudaMemset(a, 0, (size_t)M * K * 2); cudaMemset(w, 0, (size_t)K * N * 2);
            float one = 1.f, zero = 0.f; __half oh = __float2half(1.f), zh = __float2half(0.f);
            // column-major C(N x M) = W(N x K) * A(K x M): row-major y(M x N) = x(M x K) W^T
            auto run = [&](cudaDataType t, cublasComputeType_t ct, const void* al, const void* be) {
                return time_ms([&] { cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, al, w, t, K, a, t, K, be, c, t, N, ct, CUBLAS_GEMM_DEFAULT); });
            };
            t_bf += run(CUDA_R_16BF, CUBLAS_COMPUTE_32F, &one, &zero);
            t_h32 += run(CUDA_R_16F, CUBLAS_COMPUTE_32F, &one, &zero);
            t_h16 += run(CUDA_R_16F, CUBLAS_COMPUTE_16F, &oh, &zh);
            cudaFree(a); cudaFree(w); cudaFree(c);
        }
        printf("{\"layer\": \"%s\", \"M\": %d, \"bf16_fp32acc_ms\": %.3f, \"fp16_fp32acc_ms\": %.3f, \"fp16_fp16acc_ms\": %.3f}\n",
               L.name, L.M, t_bf, t_h32, t_h16);
    }
    return 0;
}
