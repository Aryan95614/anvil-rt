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
                                     long long st, long long sd, unsigned int token_major) {
    // token_major: write (B,T,H,D) instead of (B,H,T,D), the layout one-KV-head attention can use without a
    // transpose back (see gemma::attention_token_major).
    // Launch: one block per output row (grid B*H*T), one thread per element of the row (block D): the row's
    // (b, h, t) is worked out once per block instead of with 64-bit divisions for every element.
    const unsigned int row = blockIdx.x, d = threadIdx.x, half = D / 2;
    const unsigned int t = token_major ? (row / H) % T : row % T;
    const unsigned int h = token_major ? row % H : (row / T) % H;
    const unsigned int b = row / (H * T);
    const long long base = b * sb + h * sh + t * st;
    const float xi = __bfloat162float(x[base + d * sd]);
    const float xr = d < half ? -__bfloat162float(x[base + (d + half) * sd]) : __bfloat162float(x[base + (d - half) * sd]);
    const size_t cs = ((size_t)b * T + t) * D + d;
    out[(size_t)row * D + d] = __float2bfloat16_rn(xi * cos[cs] + xr * sin[cs]);
}

#define SOFTMAX_REG 8  // logits kept in registers per thread: rows up to 8 x 256 = 2048 keys

// Attention probabilities for one-KV-head attention with the H query heads stacked: raw is (B, H*T, S) = q @ k^T,
// mask (B, T, S) with 1 = may attend. out = softmax(raw * scale + (mask ? 0 : mask_value)) per row, f32 math.
extern "C" __global__ void masked_softmax_bf16(const __nv_bfloat16* __restrict__ raw, const float* __restrict__ mask,
                                               __nv_bfloat16* __restrict__ out, unsigned int H, unsigned int T,
                                               unsigned int S, float scale, float mask_value, unsigned int token_major) {
    // Rows are (head, token) pairs: head-major (h * T + t) or token-major (t * H + h).
    const size_t row = blockIdx.x;
    const size_t b = row / ((size_t)H * T);
    const unsigned int t = token_major ? (row % ((size_t)H * T)) / H : (row % ((size_t)H * T)) % T;
    const __nv_bfloat16* r = raw + row * S;
    const float* m = mask + (b * T + t) * S;
    __shared__ float red[32];
    if (S <= SOFTMAX_REG * blockDim.x) {
        // Fast path: each thread's logits stay in registers (one read of raw and mask instead of three). Same
        // element-to-thread assignment and reduction order as below, so the result is bit-identical.
        float v[SOFTMAX_REG];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < SOFTMAX_REG; j++) {
            const unsigned int s = threadIdx.x + j * blockDim.x;
            v[j] = s < S ? __bfloat162float(r[s]) * scale + (m[s] > 0.5f ? 0.f : mask_value) : -INFINITY;
            mx = fmaxf(mx, v[j]);
        }
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
        __syncthreads();
        if (threadIdx.x < 32) {
            float w = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -INFINITY;
            for (int o = 16; o > 0; o >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffff, w, o));
            if (threadIdx.x == 0) red[0] = w;
        }
        __syncthreads();
        mx = red[0];
        __syncthreads();
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < SOFTMAX_REG; j++) {
            v[j] = threadIdx.x + j * blockDim.x < S ? __expf(v[j] - mx) : 0.f;
            sum += v[j];
        }
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
        __syncthreads();
        if (threadIdx.x < 32) {
            float w = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
            for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(0xffffffff, w, o);
            if (threadIdx.x == 0) red[0] = w;
        }
        __syncthreads();
        const float inv = 1.f / red[0];
#pragma unroll
        for (int j = 0; j < SOFTMAX_REG; j++) {
            const unsigned int s = threadIdx.x + j * blockDim.x;
            if (s < S) out[row * S + s] = __float2bfloat16_rn(v[j] * inv);
        }
        return;
    }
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

// SigLIP self-attention (no mask), fused, on the tensor cores: q, k, v are the projections' own (B, T, H*72) layout and
// out is written in the same layout, so the head split/merge copies, the scale pass and the separate softmax are gone.
// Block = 4 warps = 64 queries of one (image, head); each warp owns 16 query rows. D = 72 is zero-padded to 80 (five
// 16-wide WMMA k-steps). Keys stream through shared memory 32 at a time, twice: pass 1 finds each row's max and
// softmax denominator, pass 2 accumulates P V with P = exp(s - max) in bf16 (as flash attention does), the output
// stays in WMMA accumulators, and is divided by the denominator once at the end. Scores and sums in f32.
// Requires T % 64 == 0 (SigLIP: 256). Launch: grid (T / 64, H, B), block 128.
#include <mma.h>
using namespace nvcuda;
#define SA_D 72
#define SA_DP 80
#define SA_LD 88   // smem row stride for Q/K/V (176 B: rows land on different banks)
#define SA_KC 32
#define SA_SLD 36  // f32 score row stride (16 rows of 32 would all sit on one bank)
#define SA_PLD 40  // bf16 probability row stride
extern "C" __global__ void siglip_attn_bf16(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                            const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
                                            unsigned int T, unsigned int H, float scale) {
    // Q (64 rows), K and V chunks (32 rows) at stride 88 bf16 = 22.5 KB, reused for the f32 output (4 x 16 x 80).
    __shared__ __align__(32) unsigned char sbuf[(64 + 2 * SA_KC) * SA_LD * 2];
    __nv_bfloat16 (*qs)[SA_LD] = reinterpret_cast<__nv_bfloat16 (*)[SA_LD]>(sbuf);
    __nv_bfloat16 (*ks)[SA_LD] = reinterpret_cast<__nv_bfloat16 (*)[SA_LD]>(sbuf + 64 * SA_LD * 2);
    __nv_bfloat16 (*vs)[SA_LD] = reinterpret_cast<__nv_bfloat16 (*)[SA_LD]>(sbuf + (64 + SA_KC) * SA_LD * 2);
    float (*os)[16][SA_DP] = reinterpret_cast<float (*)[16][SA_DP]>(sbuf);
    __shared__ __align__(32) float ss[4][16][SA_SLD];
    __shared__ __align__(32) __nv_bfloat16 ps[4][16][SA_PLD];
    const unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned int b = blockIdx.z, h = blockIdx.y, t0 = blockIdx.x * 64;
    const size_t row = (size_t)H * SA_D;
    const size_t base = (size_t)b * T * row + (size_t)h * SA_D;
    const uint4 z4 = make_uint4(0, 0, 0, 0);
    // A row of one head is 72 bf16 = 9 x 16 bytes (16-byte aligned: head offsets are multiples of 144 B); one more
    // zero vector pads it to 80.
    auto load_rows = [&](const __nv_bfloat16* src, __nv_bfloat16 (*dst)[SA_LD], unsigned int r0, unsigned int n) {
        for (unsigned int e = threadIdx.x; e < n * 10; e += blockDim.x) {
            const unsigned int r = e / 10, c = e % 10;
            const uint4 x = c < 9 ? reinterpret_cast<const uint4*>(src + base + (r0 + r) * row)[c] : z4;
            reinterpret_cast<uint4*>(dst[r])[c] = x;
        }
    };
    load_rows(q, qs, t0, 64);
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> qf[SA_DP / 16];
#pragma unroll
    for (int kk = 0; kk < SA_DP / 16; kk++) wmma::load_matrix_sync(qf[kk], &qs[warp * 16][kk * 16], SA_LD);

    // Lane l looks after row l / 2 of the warp's 16, columns (l % 2) * 16 .. + 16 of each 32-key chunk.
    const unsigned int r = lane / 2, c0 = (lane % 2) * 16;
    float m = -INFINITY, l = 0.f;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> of[SA_DP / 16];
#pragma unroll
    for (int n = 0; n < SA_DP / 16; n++) wmma::fill_fragment(of[n], 0.f);

    for (int pass = 0; pass < 2; pass++) {
        for (unsigned int j0 = 0; j0 < T; j0 += SA_KC) {
            load_rows(k, ks, j0, SA_KC);
            if (pass == 1) load_rows(v, vs, j0, SA_KC);
            __syncthreads();
            // S (16 x 32) = Q_warp K_chunk^T
#pragma unroll
            for (int n = 0; n < SA_KC / 16; n++) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
                wmma::fill_fragment(sf, 0.f);
#pragma unroll
                for (int kk = 0; kk < SA_DP / 16; kk++) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> kf;
                    wmma::load_matrix_sync(kf, &ks[n * 16][kk * 16], SA_LD);
                    wmma::mma_sync(sf, qf[kk], kf, sf);
                }
                wmma::store_matrix_sync(&ss[warp][0][n * 16], sf, SA_SLD, wmma::mem_row_major);
            }
            __syncwarp();
            if (pass == 0) {
                float cm = -INFINITY;
                for (int c = 0; c < 16; c++) cm = fmaxf(cm, ss[warp][r][c0 + c] * scale);
                cm = fmaxf(cm, __shfl_xor_sync(0xffffffff, cm, 1));
                const float mn = fmaxf(m, cm);
                float cs = 0.f;
                for (int c = 0; c < 16; c++) cs += __expf(ss[warp][r][c0 + c] * scale - mn);
                cs += __shfl_xor_sync(0xffffffff, cs, 1);
                l = l * __expf(m - mn) + cs;
                m = mn;
            } else {
                for (int c = 0; c < 16; c++) ps[warp][r][c0 + c] = __float2bfloat16(__expf(ss[warp][r][c0 + c] * scale - m));
                __syncwarp();
                // O (16 x 80) += P (16 x 32) V_chunk (32 x 80)
#pragma unroll
                for (int kk = 0; kk < SA_KC / 16; kk++) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> pf;
                    wmma::load_matrix_sync(pf, &ps[warp][0][kk * 16], SA_PLD);
#pragma unroll
                    for (int n = 0; n < SA_DP / 16; n++) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> vf;
                        wmma::load_matrix_sync(vf, &vs[kk * 16][n * 16], SA_LD);
                        wmma::mma_sync(of[n], pf, vf, of[n]);
                    }
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int n = 0; n < SA_DP / 16; n++) wmma::store_matrix_sync(&os[warp][0][n * 16], of[n], SA_DP, wmma::mem_row_major);
    __syncwarp();
    const float inv = 1.f / l;
    for (int c = c0 / 16 * 40; c < c0 / 16 * 40 + 40; c++)
        if (c < SA_D) out[base + (t0 + warp * 16 + r) * row + c] = __float2bfloat16_rn(os[warp][r][c] * inv);
}

// Action expert's adaptive RMSNorm in one pass (LeRobot PiGemmaRMSNorm): m = dense(cond) is (B, 3W) bf16 = [scale,
// shift, gate]; out = x / sqrt(mean(x^2) + eps) * (1 + scale) + shift, f32 math, one rounding; x (B*T, W) bf16,
// rows of batch b = row / T. The candle version ran ~8 small f32 kernels per norm (36 norms per denoising step).
extern "C" __global__ void ada_rms_norm_bf16(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ m,
                                             __nv_bfloat16* __restrict__ out, unsigned int W, unsigned int T,
                                             float eps) {
    const size_t row = blockIdx.x;
    const __nv_bfloat16* xr = x + row * W;
    const __nv_bfloat16* mb = m + (row / T) * 3 * (size_t)W;
    __shared__ float red[32];
    float ss = 0.f;
    for (unsigned int c = threadIdx.x; c < W; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss += v * v;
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
    for (unsigned int c = threadIdx.x; c < W; c += blockDim.x) {
        const float scale = __bfloat162float(mb[c]), shift = __bfloat162float(mb[W + c]);
        out[row * W + c] = __float2bfloat16_rn(__bfloat162float(xr[c]) / rms * (scale + 1.f) + shift);
    }
}

// x + y * gate (gate (B, W) broadcast over the T rows of each batch): candle's bf16 sequence (multiply rounded, then
// add rounded), so bit-identical to x + y.broadcast_mul(gate). Two columns per thread.
extern "C" __global__ void gated_residual_bf16(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                                               const __nv_bfloat16* __restrict__ g, __nv_bfloat16* __restrict__ out,
                                               unsigned long long n, unsigned int W, unsigned int T) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n / 2; i += (size_t)blockDim.x * gridDim.x) {
        const size_t e = 2 * i, row = e / W;
        const unsigned int c = e % W;
        const __nv_bfloat16* gb = g + (row / T) * W;
        const __nv_bfloat16 a = x[e] + y[e] * gb[c], b = x[e + 1] + y[e + 1] * gb[c + 1];
        reinterpret_cast<__nv_bfloat162*>(out)[i] = __halves2bfloat162(a, b);
    }
}

// x + y for same-shape contiguous bf16 tensors, 8 elements per thread through 16-byte loads (candle's add ran at
// ~14 GB/s on the Orin). bf16 add = exact sum rounded to nearest, as candle's operator+, so bit-identical.
extern "C" __global__ void add8_bf16(const uint4* __restrict__ x, const uint4* __restrict__ y, uint4* __restrict__ out,
                                     unsigned long long n8) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n8; i += (size_t)blockDim.x * gridDim.x) {
        const uint4 a = x[i], b = y[i];
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
        uint4 o;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
        for (int j = 0; j < 4; j++) o2[j] = __hadd2(a2[j], b2[j]);
        out[i] = o;
    }
}

// LayerNorm over the last dim (SigLIP): (x - mean) * rsqrt(var + eps) * w + b, f32 math, one rounding. One block of
// 128 threads per row; each thread keeps its elements in registers, and the variance is taken around the mean (two
// passes over registers) instead of candle's E[x^2] - E[x]^2, which loses precision. Rows up to 16 x 128 = 2048.
#define LN_REG 16
extern "C" __global__ void __launch_bounds__(128) layer_norm_bf16(const __nv_bfloat16* __restrict__ x,
                                                                  const __nv_bfloat16* __restrict__ w,
                                                                  const __nv_bfloat16* __restrict__ bias,
                                                                  __nv_bfloat16* __restrict__ out, unsigned int cols,
                                                                  float eps) {
    __shared__ float red[4];
    const __nv_bfloat16* r = x + (size_t)blockIdx.x * cols;
    const unsigned int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float v[LN_REG];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < LN_REG; j++) {
        const unsigned int c = tid + j * 128;
        v[j] = c < cols ? __bfloat162float(r[c]) : 0.f;
        sum += v[j];
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    const float mean = (red[0] + red[1] + red[2] + red[3]) / cols;
    __syncthreads();
    float sq = 0.f;
#pragma unroll
    for (int j = 0; j < LN_REG; j++) {
        const unsigned int c = tid + j * 128;
        const float dv = c < cols ? v[j] - mean : 0.f;
        sq += dv * dv;
    }
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / cols + eps);
#pragma unroll
    for (int j = 0; j < LN_REG; j++) {
        const unsigned int c = tid + j * 128;
        if (c < cols)
            out[(size_t)blockIdx.x * cols + c] =
                __float2bfloat16_rn((v[j] - mean) * inv * __bfloat162float(w[c]) + __bfloat162float(bias[c]));
    }
}
