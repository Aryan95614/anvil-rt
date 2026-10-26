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

// Rotary embedding (rotate-half layout) fused with the head transpose: x is read through its strides (a projection's
// (B,T,H,D) memory viewed as (B,H,T,D)) and written contiguous (B,H,T,D). cos/sin are f32 (B,T,D).
extern "C" __global__ void rope_bf16(const __nv_bfloat16* __restrict__ x, const float* __restrict__ cos,
                                     const float* __restrict__ sin, __nv_bfloat16* __restrict__ out, unsigned int B,
                                     unsigned int H, unsigned int T, unsigned int D, long long sb, long long sh,
                                     long long st, long long sd) {
    const size_t n = (size_t)B * H * T * D;
    const unsigned int half = D / 2;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x) {
        const unsigned int d = i % D, t = (i / D) % T, h = (i / ((size_t)D * T)) % H;
        const size_t b = i / ((size_t)D * T * H);
        const long long base = b * sb + h * sh + t * st;
        const float xi = __bfloat162float(x[base + d * sd]);
        const float xr = d < half ? -__bfloat162float(x[base + (d + half) * sd]) : __bfloat162float(x[base + (d - half) * sd]);
        const size_t cs = (b * T + t) * D + d;
        out[i] = __float2bfloat16_rn(xi * cos[cs] + xr * sin[cs]);
    }
}

// Attention probabilities for one-KV-head attention with the H query heads stacked: raw is (B, H*T, S) = q @ k^T,
// mask (B, T, S) with 1 = may attend. out = softmax(raw * scale + (mask ? 0 : mask_value)) per row, f32 math.
extern "C" __global__ void masked_softmax_bf16(const __nv_bfloat16* __restrict__ raw, const float* __restrict__ mask,
                                               __nv_bfloat16* __restrict__ out, unsigned int H, unsigned int T,
                                               unsigned int S, float scale, float mask_value) {
    const size_t row = blockIdx.x;
    const size_t b = row / ((size_t)H * T);
    const unsigned int t = (row % ((size_t)H * T)) % T;
    const __nv_bfloat16* r = raw + row * S;
    const float* m = mask + (b * T + t) * S;
    __shared__ float red[32];
    float mx = -INFINITY;
    for (unsigned int s = threadIdx.x; s < S; s += blockDim.x)
        mx = fmaxf(mx, __bfloat162float(r[s]) * scale + (m[s] > 0.5f ? 0.f : mask_value));
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -INFINITY;
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    mx = red[0];
    __syncthreads();
    float sum = 0.f;
    for (unsigned int s = threadIdx.x; s < S; s += blockDim.x)
        sum += __expf(__bfloat162float(r[s]) * scale + (m[s] > 0.5f ? 0.f : mask_value) - mx);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float inv = 1.f / red[0];
    for (unsigned int s = threadIdx.x; s < S; s += blockDim.x)
        out[row * S + s] = __float2bfloat16_rn(
            __expf(__bfloat162float(r[s]) * scale + (m[s] > 0.5f ? 0.f : mask_value) - mx) * inv);
}

// Linear-layer epilogues, one pass instead of candle's generic broadcast kernels (which run at ~10 GB/s on the
// Orin): out = act(y + bias[col]) and out = res + (y + bias[col]). The arithmetic is candle's own bf16 sequence (each
// op rounded to bf16, gelu = candle's gelu_fwd<bf16>), so results are bit-identical to y.broadcast_add(b).gelu() and
// res + y.broadcast_add(b). Two columns per thread (cols must be even).
__device__ __forceinline__ __nv_bfloat16 gelu_candle_bf16(__nv_bfloat16 x) {
    const __nv_bfloat16 x_sq = x * x;
    const __nv_bfloat16 x_cube = x_sq * x;
    const __nv_bfloat16 alpha = x + static_cast<__nv_bfloat16>(0.044715) * x_cube;
    const __nv_bfloat16 t = __float2bfloat16(tanhf(__bfloat162float(static_cast<__nv_bfloat16>(M_2_SQRTPI * M_SQRT1_2) * alpha)));
    return static_cast<__nv_bfloat16>(0.5) * x * (static_cast<__nv_bfloat16>(1.0) + t);
}

extern "C" __global__ void bias_act_bf16(const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ bias,
                                         __nv_bfloat16* __restrict__ out, unsigned long long n, unsigned int cols,
                                         unsigned int gelu) {
    const size_t n2 = n / 2;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n2; i += (size_t)blockDim.x * gridDim.x) {
        const unsigned int c = (unsigned int)((i * 2) % cols);
        __nv_bfloat16 a = y[2 * i] + bias[c], b = y[2 * i + 1] + bias[c + 1];
        if (gelu) {
            a = gelu_candle_bf16(a);
            b = gelu_candle_bf16(b);
        }
        reinterpret_cast<__nv_bfloat162*>(out)[i] = __halves2bfloat162(a, b);
    }
}

extern "C" __global__ void bias_residual_bf16(const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ bias,
                                              const __nv_bfloat16* __restrict__ res, __nv_bfloat16* __restrict__ out,
                                              unsigned long long n, unsigned int cols) {
    const size_t n2 = n / 2;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n2; i += (size_t)blockDim.x * gridDim.x) {
        const unsigned int c = (unsigned int)((i * 2) % cols);
        const __nv_bfloat16 a = res[2 * i] + (y[2 * i] + bias[c]), b = res[2 * i + 1] + (y[2 * i + 1] + bias[c + 1]);
        reinterpret_cast<__nv_bfloat162*>(out)[i] = __halves2bfloat162(a, b);
    }
}

// geglu_bf16 with 16-byte loads and stores: 8 elements per thread (n must be a multiple of 8). Same math per element
// (f32, one rounding), so bit-identical to geglu_bf16; the scalar version moved 2 bytes per load (~26 GB/s).
extern "C" __global__ void geglu8_bf16(const uint4* __restrict__ g, const uint4* __restrict__ u, uint4* __restrict__ out,
                                       unsigned long long n8) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n8; i += (size_t)blockDim.x * gridDim.x) {
        const uint4 gv = g[i], uv = u[i];
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        uint4 ov;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 x = __bfloat1622float2(g2[j]), up = __bfloat1622float2(u2[j]);
            const float a = 0.5f * x.x * (1.f + tanhf(0.7978845608028654f * (x.x + 0.044715f * x.x * x.x * x.x)));
            const float b = 0.5f * x.y * (1.f + tanhf(0.7978845608028654f * (x.y + 0.044715f * x.y * x.y * x.y)));
            o2[j] = __floats2bfloat162_rn(a * up.x, b * up.y);
        }
        out[i] = ov;
    }
}
