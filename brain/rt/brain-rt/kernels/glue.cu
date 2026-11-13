// Glue fusions for brain-rt (`src/glue.rs`, opt-in with BRAIN_FUSE_GLUE=1): two neighbouring small kernels as one
// launch, with the arithmetic of the pair copied expression for expression so the output is byte-identical to it.
#include <cuda_bf16.h>

#define GLUE_THREADS 256
#define GLUE_PER 8  // columns per thread kept in registers: rows up to 8 x 256 = 2048 wide

// Action expert, post-attention: sum = x + y * gate (fused.cu `gated_residual_impl`, bf16 multiply then bf16 add),
// then out = sum / sqrt(mean(sum^2) + eps) * (1 + scale) + shift (fused.cu `ada_rms_norm_impl`: same per-thread
// column order, same warp-shuffle tree, same f32 expression). One block per row; x, y, sum, out (B*T, W);
// gate (B, W); m (B, 3W) = [scale | shift | gate of the next residual]; rows of batch b = row / T.
extern "C" __global__ void __launch_bounds__(GLUE_THREADS) gated_residual_ada_rms_norm_bf16(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ m, __nv_bfloat16* __restrict__ sum, __nv_bfloat16* __restrict__ out,
    unsigned int W, unsigned int T, float eps) {
    const size_t row = blockIdx.x;
    const __nv_bfloat16* gb = g + (row / T) * W;
    const __nv_bfloat16* mb = m + (row / T) * 3 * (size_t)W;
    __shared__ float red[32];
    float s[GLUE_PER];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < GLUE_PER; i++) {
        const unsigned int c = threadIdx.x + i * GLUE_THREADS;
        if (c < W) {
            const size_t e = row * W + c;
            const __nv_bfloat16 v = x[e] + y[e] * gb[c];
            sum[e] = v;
            s[i] = __bfloat162float(v);
            ss += s[i] * s[i];
        }
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float rms = sqrtf(red[0] / W + eps);
#pragma unroll
    for (int i = 0; i < GLUE_PER; i++) {
        const unsigned int c = threadIdx.x + i * GLUE_THREADS;
        if (c < W) {
            const float scale = __bfloat162float(mb[c]), shift = __bfloat162float(mb[W + c]);
            out[row * W + c] = __float2bfloat16_rn(s[i] / rms * (scale + 1.f) + shift);
        }
    }
}
