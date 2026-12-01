// Standalone check + timing of kernels/w8a8.cu at pi0.5's prefix shapes (M = 832; pin the clocks first: sudo jetson_clocks): exactness of a8_quant_bf16 against
// a double-precision CPU twin (rotation included), exactness of w8a8_gemm_bf16 against an int64 CPU reference on the
// kernel's own int8 inputs, then time quant + GEMM against cuBLAS int8 -> int32 (the ceiling) and cuBLAS bf16 (what
// Anvil runs after dequantizing). Build: nvcc -O3 -std=c++17 -arch=sm_87 w8a8.cu w8a8_test.cu -lcublas -o w8a8_test
#include <cublas_v2.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

extern "C" __global__ void a8_quant_bf16(const __nv_bfloat16*, int8_t*, float*, unsigned, unsigned, unsigned);
typedef void (*gemm_fn)(const int8_t*, const float*, const int8_t*, const float*, __nv_bfloat16*, unsigned, unsigned, unsigned);
extern "C" __global__ void w8a8_gemm_bf16(const int8_t*, const float*, const int8_t*, const float*, __nv_bfloat16*, unsigned, unsigned, unsigned);
extern "C" __global__ void w8a8_gemm3_bf16_gm2(const int8_t*, const float*, const int8_t*, const float*, __nv_bfloat16*, unsigned, unsigned, unsigned);
extern "C" __global__ void w8a8_gemm3b_bf16_gm2(const int8_t*, const float*, const int8_t*, const float*, __nv_bfloat16*, unsigned, unsigned, unsigned);
extern "C" __global__ void w8a8_gemm3_bf16_tc(const int8_t*, const float*, const int8_t*, const float*, __nv_bfloat16*, unsigned, unsigned, unsigned);
extern "C" __global__ void w8a8_gemm3b_bf16_tc(const int8_t*, const float*, const int8_t*, const float*, __nv_bfloat16*, unsigned, unsigned, unsigned);
#define GEMM_DECL(n) extern "C" __global__ void n(const int8_t*, const float*, const int8_t*, const float*, __nv_bfloat16*, unsigned, unsigned, unsigned);
GEMM_DECL(w8a8_gemm4_bf16)
#ifdef W8A8_V4_STUDY
GEMM_DECL(w8a8_gemm4_a) GEMM_DECL(w8a8_gemm4_b) GEMM_DECL(w8a8_gemm4_c) GEMM_DECL(w8a8_gemm4_d)
GEMM_DECL(w8a8_gemm4_e) GEMM_DECL(w8a8_gemm4_f) GEMM_DECL(w8a8_gemm4_g) GEMM_DECL(w8a8_gemm4_h)
#endif
struct Variant { const char* name; gemm_fn fn; int bm, bn, threads, rastm, smem; bool checked; int wcol; int group; };
static const Variant VARIANTS[] = {{"v2", w8a8_gemm_bf16, 128, 128, 256, 1, 110592, true, 0, 128}, {"v3", w8a8_gemm3_bf16_gm2, 128, 128, 256, 1, 113664, true, 0, 128}, {"v3b", w8a8_gemm3b_bf16_gm2, 128, 128, 256, 1, 113664, true, 0, 128}, {"v3_tc", w8a8_gemm3_bf16_tc, 128, 128, 256, 1, 113664, false, 0, 128}, {"v3b_tc", w8a8_gemm3b_bf16_tc, 128, 128, 256, 1, 113664, false, 0, 128},
    {"v4", w8a8_gemm4_bf16, 128, 128, 256, 1, 113664, true, 0, 128},
#ifdef W8A8_V4_STUDY
    {"v4a", w8a8_gemm4_a, 128, 128, 256, 1, 151552, true, 0, 128},
    {"v4b", w8a8_gemm4_b, 128, 128, 256, 1, 151552, true, 0, 128},
    {"v4c", w8a8_gemm4_c, 128, 128, 256, 1, 151552, true, 0, 128},
    {"v4d", w8a8_gemm4_d, 128, 128, 256, 1, 113664, true, 0, 128},
    {"v4e", w8a8_gemm4_e, 128, 128, 256, 1, 151552, false, 0, 128},
    {"v4f", w8a8_gemm4_f, 128, 128, 256, 1, 113664, false, 0, 128},
    {"v4g", w8a8_gemm4_g, 128, 128, 256, 1, 151552, false, 0, 128},
    {"v4h", w8a8_gemm4_h, 128, 128, 256, 1, 113664, true, 0, 128},
#endif
};
extern "C" __global__ void w8t_to_s8(const uint8_t*, int8_t*, unsigned, unsigned);

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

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

static float bf(const __nv_bfloat16& v) { return __bfloat162float(v); }

// Normalized Sylvester Hadamard of order 128 applied to one block, in double.
static void hadamard128(const double* in, double* out) {
    std::vector<double> v(in, in + 128);
    for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; i += 2 * len)
            for (int j = i; j < i + len; j++) {
                double a = v[j], b = v[j + len];
                v[j] = a + b; v[j + len] = a - b;
            }
    for (int i = 0; i < 128; i++) out[i] = v[i] / std::sqrt(128.0);
}

int main(int argc, char** argv) {
    const int M = argc > 1 ? atoi(argv[1]) : 832;
    const int shapes[][2] = {{2048, 2048}, {2048, 256}, {2048, 16384}, {16384, 2048}};
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> ud(0, 255);
    std::uniform_real_distribution<float> sd(1e-3f, 2e-2f);
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    printf("{\"gpu\": \"%s\", \"sms\": %d, \"l2_bytes\": %d, \"smem_per_block_optin\": %zu}\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize, prop.sharedMemPerBlockOptin);
    cublasHandle_t cb; cublasCreate(&cb);
    double sum_ours = 0, sum_i8 = 0, sum_bf = 0;
    // One PaliGemma layer runs the four shapes 2, 2, 2, 1 times: q,o / k,v / gate,up / down = 7 int8 GEMMs.
    static const int PER_LAYER[] = {2, 2, 2, 1};
    const int NV = (int)(sizeof(VARIANTS) / sizeof(VARIANTS[0]));
    std::vector<double> layer_v(NV, 0.0);
    double layer_i8 = 0, layer_bf = 0;
    int si = 0;
    int bad = 0;
    for (auto& sh : shapes) {
        const int K = sh[0], N = sh[1], G = K / 128;
        // Inputs: x bf16 with a few outliers (what rotation is for), qt (K, N) u8 as the W8T file, st (G, N) scales.
        std::vector<__nv_bfloat16> x((size_t)M * K);
        for (auto& v : x) { float f = nd(rng); if (ud(rng) == 0) f *= 20.f; v = __float2bfloat16(f); }
        std::vector<uint8_t> qt((size_t)K * N);
        for (auto& v : qt) v = (uint8_t)ud(rng);
        std::vector<float> st((size_t)G * N);
        for (auto& v : st) v = sd(rng);
        // Weight in the kernel's layout: W (N, K) int8, sw (N, G) f32.
        std::vector<float> sw((size_t)N * G), swc(N), sw2((size_t)N * (G / 2)), sa2((size_t)M * (G / 2));
        for (int n = 0; n < N; n++) for (int g = 0; g < G; g++) sw[(size_t)n * G + g] = st[(size_t)g * N + n];
        for (int n = 0; n < N; n++) swc[n] = sw[(size_t)n * G];
        for (int n = 0; n < N; n++) for (int g = 0; g < G / 2; g++) sw2[(size_t)n * (G / 2) + g] = sw[(size_t)n * G + 2 * g];

        __nv_bfloat16 *dx, *dout, *dout_bf, *dWb, *dxb; int8_t *dA, *dW; uint8_t* dqt; float *dsa, *dsw, *dswc, *dsw2, *dsa2; int32_t* dC32;
        CK(cudaMalloc(&dx, x.size() * 2)); CK(cudaMalloc(&dqt, qt.size())); CK(cudaMalloc(&dW, qt.size()));
        CK(cudaMalloc(&dA, (size_t)M * K)); CK(cudaMalloc(&dsa, (size_t)M * G * 4)); CK(cudaMalloc(&dsw, sw.size() * 4)); CK(cudaMalloc(&dswc, N * 4)); CK(cudaMemcpy(dswc, swc.data(), N * 4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&dsw2, sw2.size() * 4)); CK(cudaMemcpy(dsw2, sw2.data(), sw2.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&dsa2, (size_t)M * (G / 2) * 4));
        CK(cudaMalloc(&dout, (size_t)M * N * 2)); CK(cudaMalloc(&dC32, (size_t)M * N * 4));
        CK(cudaMalloc(&dout_bf, (size_t)M * N * 2)); CK(cudaMalloc(&dWb, (size_t)K * N * 2)); CK(cudaMalloc(&dxb, (size_t)M * K * 2));
        CK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dqt, qt.data(), qt.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsw, sw.data(), sw.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(dWb, 0, (size_t)K * N * 2)); CK(cudaMemset(dxb, 0, (size_t)M * K * 2));

        w8t_to_s8<<<dim3((N + 31) / 32, (K + 31) / 32), dim3(32, 8)>>>(dqt, dW, K, N);
        const unsigned qgrid = std::min<unsigned>(((unsigned)M * G + 7) / 8, 1024u);
        auto quant = [&] { a8_quant_bf16<<<qgrid, 256>>>(dx, dA, dsa, M, K, 1); };
        cudaFuncSetAttribute((const void*)w8a8_gemm_bf16, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * 256 * 144);
        auto gemm = [&] { w8a8_gemm_bf16<<<dim3((M + 127) / 128, N / 128), 256, 3 * 256 * 144>>>(dA, dsa, dW, dsw, dout, M, N, K); };
        quant(); gemm();
        CK(cudaDeviceSynchronize());
        CK(cudaGetLastError());

        {
            std::vector<float> sa_tmp((size_t)M * G);
            CK(cudaMemcpy(sa_tmp.data(), dsa, sa_tmp.size() * 4, cudaMemcpyDeviceToHost));
            for (int mm = 0; mm < M; mm++) for (int g2 = 0; g2 < G / 2; g2++) sa2[(size_t)mm * (G / 2) + g2] = sa_tmp[(size_t)mm * G + 2 * g2];
            CK(cudaMemcpy(dsa2, sa2.data(), sa2.size() * 4, cudaMemcpyHostToDevice));
        }
        // 1. Transpose check (spot).
        std::vector<int8_t> W((size_t)N * K);
        CK(cudaMemcpy(W.data(), dW, W.size(), cudaMemcpyDeviceToHost));
        int tbad = 0;
        for (int s = 0; s < 4096; s++) {
            int k = (s * 7919) % K, n = (s * 104729) % N;
            if (W[(size_t)n * K + k] != (int8_t)((int)qt[(size_t)k * N + n] - 128)) tbad++;
        }
        // 2. Quantization check against the double twin: scale exact to 1 ulp, codes exact except at exact ties.
        std::vector<int8_t> A((size_t)M * K); std::vector<float> sa((size_t)M * G);
        CK(cudaMemcpy(A.data(), dA, A.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sa.data(), dsa, sa.size() * 4, cudaMemcpyDeviceToHost));
        long qbad = 0, sbad = 0; int qoff1 = 0;
        std::vector<double> blk(128), rot(128);
        for (int m = 0; m < M; m += 37)
            for (int g = 0; g < G; g++) {
                for (int i = 0; i < 128; i++) blk[i] = bf(x[(size_t)m * K + g * 128 + i]);
                hadamard128(blk.data(), rot.data());
                double amax = 0;
                for (int i = 0; i < 128; i++) amax = std::fmax(amax, std::fabs(rot[i]));
                const float sc = std::fmax((float)amax / 127.f, 1e-12f), inv = 1.f / sc;
                if (std::fabs(sc - sa[(size_t)m * G + g]) > 2e-7f * sc) sbad++;
                for (int i = 0; i < 128; i++) {
                    int want = (int)std::fmin(std::fmax(std::nearbyint((float)rot[i] * inv), -127.0f), 127.0f);
                    int got = A[(size_t)m * K + g * 128 + i];
                    if (got != want) { if (std::abs(got - want) == 1) qoff1++; else qbad++; }
                }
            }
        // 3. GEMM check: exact int64 reference on the kernel's own int8 inputs, compared at bf16 resolution.
        std::vector<__nv_bfloat16> out((size_t)M * N);
        CK(cudaMemcpy(out.data(), dout, out.size() * 2, cudaMemcpyDeviceToHost));
        double maxrel = 0; int gbad = 0;
        for (int s = 0; s < 2048; s++) {
            int m = (s * 131 + 1) % M, n = (s * 977 + 3) % N;
            double ref = 0;
            for (int g = 0; g < G; g++) {
                long acc = 0;
                for (int k = g * 128; k < (g + 1) * 128; k++) acc += (long)A[(size_t)m * K + k] * W[(size_t)n * K + k];
                ref += (double)acc * sa[(size_t)m * G + g] * sw[(size_t)n * G + g];
            }
            double got = bf(out[(size_t)m * N + n]);
            double rel = std::fabs(got - ref) / std::fmax(std::fabs(ref), 1e-2);
            maxrel = std::fmax(maxrel, rel);
            if (rel > 1e-2) gbad++;
        }
        // 3b. Every variant against the same reference points, then timed.
        std::vector<int> vm(2048), vn(2048);
        for (int s = 0; s < 2048; s++) { vm[s] = (s * 131 + 1) % M; vn[s] = (s * 977 + 3) % N; }
        std::vector<double> refs(2048), refsc(2048), refs2(2048);
        for (int s = 0; s < 2048; s++) {
            double ref = 0, refc = 0, ref2 = 0;
            for (int g2 = 0; g2 < G; g2++) {
                long acc = 0;
                for (int k = g2 * 128; k < (g2 + 1) * 128; k++) acc += (long)A[(size_t)vm[s] * K + k] * W[(size_t)vn[s] * K + k];
                ref += (double)acc * sa[(size_t)vm[s] * G + g2] * sw[(size_t)vn[s] * G + g2];
                refc += (double)acc * sa[(size_t)vm[s] * G + g2] * swc[vn[s]];
                ref2 += (double)acc * sa2[(size_t)vm[s] * (G / 2) + g2 / 2] * sw2[(size_t)vn[s] * (G / 2) + g2 / 2];
            }
            refs[s] = ref; refsc[s] = refc; refs2[s] = ref2;
        }
        char vbuf[4096]; vbuf[0] = 0;
        for (const Variant& v : VARIANTS) {
            cudaMemset(dout, 0, (size_t)M * N * 2);
            cudaFuncSetAttribute((const void*)v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, v.smem);
            const float* wsc = v.wcol ? dswc : (v.group == 256 ? dsw2 : dsw);
            const float* asc = v.group == 256 ? dsa2 : dsa;
            auto run = [&] { if (v.rastm) v.fn<<<dim3((M + v.bm - 1) / v.bm, N / v.bn), v.threads, v.smem>>>(dA, asc, dW, wsc, dout, M, N, K); else v.fn<<<dim3(N / v.bn, (M + v.bm - 1) / v.bm), v.threads, v.smem>>>(dA, asc, dW, wsc, dout, M, N, K); };
            run(); cudaDeviceSynchronize();
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { snprintf(vbuf + strlen(vbuf), sizeof(vbuf) - strlen(vbuf), " \"%s\": \"%s\",", v.name, cudaGetErrorString(e)); continue; }
            cudaMemcpy(out.data(), dout, out.size() * 2, cudaMemcpyDeviceToHost);
            int vb = 0;
            for (int s = 0; s < 2048; s++) {
                double got = bf(out[(size_t)vm[s] * N + vn[s]]);
                const double want = v.wcol ? refsc[s] : (v.group == 256 ? refs2[s] : refs[s]);
                if (std::fabs(got - want) / std::fmax(std::fabs(want), 1e-2) > 1e-2) vb++;
            }
            float tv = 1e9; for (int rr = 0; rr < 3; rr++) tv = std::fmin(tv, time_ms(run));
            snprintf(vbuf + strlen(vbuf), sizeof(vbuf) - strlen(vbuf), " \"%s_ms\": %.3f, \"%s_bad\": %d,", v.name, tv, v.name, vb);
            layer_v[&v - VARIANTS] += PER_LAYER[si] * tv;
            if (v.checked) bad += vb;
        }
        // 4. Timing.
        float t_quant = 1e9, t_gemm = 1e9; for (int rr = 0; rr < 3; rr++) { t_quant = std::fmin(t_quant, time_ms(quant)); t_gemm = std::fmin(t_gemm, time_ms(gemm)); }
        const int32_t i1 = 1, i0 = 0; const float one = 1.f, zero = 0.f;
        cublasStatus_t st8 = CUBLAS_STATUS_SUCCESS;
        float t_i8 = 1e9; for (int rr = 0; rr < 3; rr++) t_i8 = std::fmin(t_i8, time_ms([&] {
            st8 = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &i1, dW, CUDA_R_8I, K, dA, CUDA_R_8I, K, &i0, dC32, CUDA_R_32I, N,
                               CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        }));
        // cuBLAS bf16 the way Anvil calls it: x (M, K) row-major @ Wt (K, N) row-major = column-major C^T = Wt^T... i.e. N-contiguous B.
        float t_bf = 1e9; for (int rr = 0; rr < 3; rr++) t_bf = std::fmin(t_bf, time_ms([&] {
            cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, dWb, CUDA_R_16BF, N, dxb, CUDA_R_16BF, K, &zero, dout_bf, CUDA_R_16BF, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }));
        printf("{%s \"M\": %d, \"K\": %d, \"N\": %d, \"transpose_bad\": %d, \"scale_bad\": %ld, \"code_bad\": %ld, \"code_off_by_1\": %d, "
               "\"gemm_maxrel\": %.2e, \"gemm_bad\": %d, \"quant_ms\": %.3f, \"gemm_ms\": %.3f, \"cublas_int8_ms\": %.3f, "
               "\"cublas_bf16_ms\": %.3f, \"cublas_int8_status\": %d}\n",
               vbuf, M, K, N, tbad, sbad, qbad, qoff1, maxrel, gbad, t_quant, t_gemm, t_i8, t_bf, (int)st8);
        bad += tbad + (int)sbad + (int)qbad + gbad;
        sum_ours += t_quant + t_gemm; sum_i8 += t_i8; sum_bf += t_bf;
        layer_i8 += PER_LAYER[si] * t_i8; layer_bf += PER_LAYER[si] * t_bf; si++;
        cudaFree(dx); cudaFree(dqt); cudaFree(dW); cudaFree(dA); cudaFree(dsa); cudaFree(dsw); cudaFree(dswc); cudaFree(dsw2); cudaFree(dsa2); cudaFree(dout); cudaFree(dC32);
        cudaFree(dout_bf); cudaFree(dWb); cudaFree(dxb);
    }
    printf("{\"M\": %d, \"gemms_per_layer\": 7,", M);
    for (int i = 0; i < NV; i++) printf(" \"%s_per_layer_ms\": %.2f,", VARIANTS[i].name, layer_v[i]);
    printf(" \"cublas_int8_per_layer_ms\": %.2f, \"cublas_bf16_per_layer_ms\": %.2f}\n", layer_i8, layer_bf);
    printf("{\"sum_quant_plus_gemm_ms\": %.2f, \"sum_cublas_int8_ms\": %.2f, \"sum_cublas_bf16_ms\": %.2f, \"bad\": %d}\n", sum_ours, sum_i8, sum_bf, bad);
    return bad != 0;
}
