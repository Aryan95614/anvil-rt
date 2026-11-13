// Standalone check + timing of kernels/attn.cu (pin the clocks first: sudo jetson_clocks). Random bf16 q / k / v, a
// double-precision reference of softmax(q k^T * scale) v with keys >= kv_real masked, max |diff| per case (bf16
// output and bf16 probabilities: expect ~1e-2 of the row's scale at most), then the kernel's time per layer at the
// prefix shape (M = 832 * 8 rows, 832 keys) and the expert shape (50 * 8 rows, 896 keys, 882 real).
//   nvcc -O3 -std=c++17 -arch=sm_87 -o attn_test attn_test.cu && ./attn_test
#include "attn.cu"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

static float bf(const __nv_bfloat16& v) { return __bfloat162float(v); }

struct Case { const char* name; unsigned M, S, kv_real; unsigned check_rows; };

int main() {
    const Case cases[] = {
        {"prefix 832x8 rows, 832 keys", 832 * 8, 832, 832, 512},
        {"expert 50x8 rows, 896 keys (882 real)", 50 * 8, 896, 882, 400},
        {"odd 100 rows, 72 keys (70 real)", 100, 72, 70, 100},
        {"one tile 16 rows, 8 keys (5 real)", 16, 8, 5, 16},
    };
    const float scale = 1.f / 16.f;
    cudaFuncSetAttribute(attn_bf16, cudaFuncAttributeMaxDynamicSharedMemorySize, ATTN_SMEM);
    int bad = 0;
    srand(7);
    for (const Case& c : cases) {
        std::vector<__nv_bfloat16> hq(c.M * ATTN_D), hk(c.S * ATTN_D), hv(c.S * ATTN_D), ho(c.M * ATTN_D);
        auto rnd = [] { return (rand() / (float)RAND_MAX) * 2.f - 1.f; };
        for (auto& x : hq) x = __float2bfloat16(rnd() * 2.f);  // scores up to ~|q||k| / 16: a few units, real softmax range
        for (auto& x : hk) x = __float2bfloat16(rnd() * 2.f);
        for (auto& x : hv) x = __float2bfloat16(rnd());
        __nv_bfloat16 *dq, *dk, *dv, *dout;
        CK(cudaMalloc(&dq, hq.size() * 2)); CK(cudaMalloc(&dk, hk.size() * 2)); CK(cudaMalloc(&dv, hv.size() * 2)); CK(cudaMalloc(&dout, ho.size() * 2));
        CK(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
        const dim3 grid((c.M + ATTN_BM - 1) / ATTN_BM), block(128);
        attn_bf16<<<grid, block, ATTN_SMEM>>>(dq, dk, dv, dout, c.M, c.S, c.kv_real, scale);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost));

        // Reference in double for the first check_rows rows.
        double max_diff = 0, max_ref = 0;
        std::vector<double> p(c.S);
        for (unsigned r = 0; r < c.check_rows; ++r) {
            double m = -1e300;
            for (unsigned s = 0; s < c.kv_real; ++s) {
                double acc = 0;
                for (unsigned d = 0; d < ATTN_D; ++d) acc += (double)bf(hq[r * ATTN_D + d]) * bf(hk[s * ATTN_D + d]);
                p[s] = acc * scale;
                m = std::max(m, p[s]);
            }
            double l = 0;
            for (unsigned s = 0; s < c.kv_real; ++s) { p[s] = std::exp(p[s] - m); l += p[s]; }
            for (unsigned d = 0; d < ATTN_D; ++d) {
                double o = 0;
                for (unsigned s = 0; s < c.kv_real; ++s) o += p[s] * bf(hv[s * ATTN_D + d]);
                o /= l;
                max_ref = std::max(max_ref, std::fabs(o));
                max_diff = std::max(max_diff, std::fabs(o - bf(ho[r * ATTN_D + d])));
            }
        }
        const bool ok = max_diff <= 1.5e-2 * std::max(1.0, max_ref);
        bad += !ok;
        printf("%-42s max |diff| %.3e (ref max %.3f) %s\n", c.name, max_diff, max_ref, ok ? "ok" : "FAIL");

        // Timing: 20 launches after 3 warm-ups.
        for (int i = 0; i < 3; ++i) attn_bf16<<<grid, block, ATTN_SMEM>>>(dq, dk, dv, dout, c.M, c.S, c.kv_real, scale);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a);
        for (int i = 0; i < 20; ++i) attn_bf16<<<grid, block, ATTN_SMEM>>>(dq, dk, dv, dout, c.M, c.S, c.kv_real, scale);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b);
        const double flop = 4.0 * c.M * (double)c.kv_real * ATTN_D;
        printf("%-42s %.3f ms per call, %.1f TFLOPS\n", "", ms / 20, flop / (ms / 20 * 1e-3) / 1e12);
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    }
    printf("%s\n", bad ? "ATTN_TEST FAILED" : "ATTN_TEST OK");
    return bad ? 1 : 0;
}
