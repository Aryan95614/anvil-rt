// Fused element-wise kernels for brain-rt (bf16 in/out, f32 math, one rounding). Each replaces several candle ops
// that each made a full pass over memory (measured on the Orin: RMSNorm 4.4 ms, gelu then multiply 7.9 ms per layer).
#include <cuda_bf16.h>

// Gemma RMSNorm, one block per row: out = x * rsqrt(mean(x^2) + eps) * (1 + w).
extern "C" __global__ void rmsnorm_bf16(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                        __nv_bfloat16* __restrict__ out, unsigned int cols, float eps) {
    const __nv_bfloat16* xr = x + (size_t)blockIdx.x * cols;
    __nv_bfloat16* outr = out + (size_t)blockIdx.x * cols;
    float ss = 0.f;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss += v * v;
    }
    __shared__ float warp_sums[32];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? warp_sums[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (threadIdx.x == 0) warp_sums[0] = v;
    }
    __syncthreads();
    const float r = rsqrtf(warp_sums[0] / cols + eps);
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x)
        outr[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * r * (1.f + __bfloat162float(w[c])));
}

// Gemma MLP's middle: out = gelu_tanh(gate) * up.
extern "C" __global__ void geglu_bf16(const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ u,
                                      __nv_bfloat16* __restrict__ out, unsigned long long n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x) {
        const float x = __bfloat162float(g[i]);
        const float y = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        out[i] = __float2bfloat16_rn(y * __bfloat162float(u[i]));
    }
}
