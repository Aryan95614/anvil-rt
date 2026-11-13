// Standalone check of fi_attn.cu at pi0.5's prefix shape (832 tokens, 8 query heads, 1 KV head, dim 256): FlashInfer's
// output vs an f32 CPU reference of softmax(q k^T * scale) v, then its time. Build (on any sm_80+ box):
// nvcc -O2 -std=c++17 -arch=sm_86 -I$FLASHINFER/include fi_attn.cu fi_attn_test.cu -o fi_attn_test
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

extern "C" int brain_fi_prefill_bf16(const void*, const void*, const void*, void*, unsigned, unsigned, unsigned, float, void*);

int main() {
    const int T = 832, H = 8, D = 256;
    const float scale = 1.f / 16.f;
    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__nv_bfloat16> q(T * H * D), k(T * D), v(T * D);
    for (auto& x : q) x = __float2bfloat16(nd(rng));
    for (auto& x : k) x = __float2bfloat16(nd(rng));
    for (auto& x : v) x = __float2bfloat16(nd(rng));
    __nv_bfloat16 *dq, *dk, *dv, *dout;
    cudaMalloc(&dq, q.size() * 2); cudaMalloc(&dk, k.size() * 2); cudaMalloc(&dv, v.size() * 2); cudaMalloc(&dout, q.size() * 2);
    cudaMemcpy(dq, q.data(), q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, k.data(), k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
    int rc = brain_fi_prefill_bf16(dq, dk, dv, dout, T, T, H, scale, nullptr);
    cudaDeviceSynchronize();
    printf("{\"launch\": %d, \"cuda\": \"%s\"", rc, cudaGetErrorString(cudaGetLastError()));
    std::vector<__nv_bfloat16> out(q.size());
    cudaMemcpy(out.data(), dout, out.size() * 2, cudaMemcpyDeviceToHost);
    // f32 reference on the CPU for every 13th query row (all heads)
    double err = 0, ref2 = 0, maxe = 0;
    std::vector<float> s(T);
    for (int t = 0; t < T; t += 13)
        for (int h = 0; h < H; h++) {
            float mx = -1e30f;
            for (int j = 0; j < T; j++) {
                float a = 0;
                for (int d = 0; d < D; d++) a += __bfloat162float(q[(t * H + h) * D + d]) * __bfloat162float(k[j * D + d]);
                s[j] = a * scale;
                mx = fmaxf(mx, s[j]);
            }
            float sum = 0;
            for (int j = 0; j < T; j++) sum += (s[j] = expf(s[j] - mx));
            for (int d = 0; d < D; d++) {
                float r = 0;
                for (int j = 0; j < T; j++) r += s[j] / sum * __bfloat162float(v[j * D + d]);
                float g = __bfloat162float(out[(t * H + h) * D + d]);
                err += (g - r) * (g - r); ref2 += r * r; maxe = fmax(maxe, fabs(g - r));
            }
        }
    printf(", \"rel_l2_vs_f32\": %.5f, \"max_abs\": %.4f", sqrt(err / ref2), maxe);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 5; i++) brain_fi_prefill_bf16(dq, dk, dv, dout, T, T, H, scale, nullptr);
    cudaEventRecord(a);
    for (int i = 0; i < 50; i++) brain_fi_prefill_bf16(dq, dk, dv, dout, T, T, H, scale, nullptr);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    printf(", \"ms_per_call\": %.3f}\n", ms / 50);
    return 0;
}
