// W8A8: int8 weights x int8 activations on the int8 tensor cores (mma.sync m16n8k32 s8), with one scale per 128
// inputs on BOTH sides, the configuration the Oct 25 study found closest to stock (BENCH-JETSON-2026-10-24.md,
// "Int8 activations, follow-up": rotated weights + per-128 activation scales, 0.0055 / 0.038 vs stock bf16 0.0042 / 0.052).
//
// Three kernels:
//   a8_quant_bf16   x (M, K) bf16 -> q (M, K) int8 + s (M, K / 128) f32 (rmsnorm_a8_bf16 / geglu_a8_bf16: the same
//                   packing fused into the norm / GELU that produces the input, so no bf16 pass in between). One warp per (row, 128-group). With rot = 1 the
//                   group is first rotated by the normalized 128-point Sylvester Hadamard (same matrix as
//                   qlinear::hadamard, computed as a butterfly in registers + shuffles), so the rotation that the
//                   rotated W8 files need costs no extra matmul. Scale = max|x| / 127 (floor 1e-12) as qlinear::fake_quant; the code is
//                   rint(x * (1 / scale)) (ties to even, one reciprocal per group), and the rotated value is not rounded
//                   to bf16 first; the Rust CPU twin (qlinear::a8_quant) does the same arithmetic.
//   w8a8_gemm_bf16  out (M, N) bf16 = sum over groups g of sa[m, g] * sw[n, g] * (A[m, g*128..] . W[n, g*128..]) with A
//                   (M, K) int8 row-major, W (N, K) int8 row-major (k-contiguous: the layout cuBLAS's int8 path wants
//                   too), sa (M, K/128), sw (N, K/128) f32. The int32 accumulator of each 128-group is rescaled into an
//                   f32 accumulator, so the group scales cost one FMA per output per group. Block 128 x 128, K step 64
//                   (two steps per group), 8 warps as 2 x 4 (warp tile 64 x 32), two-stage cp.async, ldmatrix fragments.
//                   Requires N % 128 == 0, K % 128 == 0; any M. Launch: grid (N / 128, ceil(M / 128)), block 256.
//   w8t_to_s8       qt (K, N) u8 (value + 128, the W8T file layout) -> (N, K) int8 (two's complement), once at load.
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

#define A8_GROUP 128

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    const int n = valid ? 16 : 0;  // 0 source bytes = zero fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void cp_async_wait_one() { asm volatile("cp.async.wait_group 1;\n" ::); }

// int32 -> f32 without the I2F unit (quarter rate on Ampere; it was the GEMM's floor): for |x| < 2^22,
// as_float(x + 0x4B400000) == 12582912 + x exactly, so one integer add and one float subtract do the conversion at full
// rate. A 128-input int8 group sums to at most 127 * 127 * 128 = 2,064,512 < 2^22.
__device__ __forceinline__ float i2f_fast(int x) { return __int_as_float(x + 0x4B400000) - 12582912.f; }

__device__ __forceinline__ void ldmatrix_x4(unsigned* r, const void* p) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s) : "memory");
}
// Not volatile: the compiler may interleave the mma with the next fragment loads (they only touch registers).
// mma_s8_zero: the same with C = 0, for the first k32 of a group (no accumulator reset instructions).
__device__ __forceinline__ void mma_s8_zero(int* d, const unsigned* a, const unsigned* b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}
__device__ __forceinline__ void mma_s8(int* d, const unsigned* a, const unsigned* b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---------------------------------------------------------------------------------------------------------------------
// One 128-group held as 4 values per lane of a warp (element lane * 4 + i): optional Hadamard rotation (natural-order
// fast Walsh-Hadamard transform = the Sylvester matrix of qlinear::hadamard, butterflies in registers then across
// lanes), one scale per group (max|v| / 127, floor 1e-12), codes rint(v * (1 / scale)) in -127..127, written as 4 bytes
// per lane; lane 0 writes the scale.
__device__ __forceinline__ void a8_group_pack(float v[4], unsigned int lane, unsigned int rot, int8_t* __restrict__ q,
                                              float* __restrict__ s) {
    if (rot) {
        const float t0 = v[0] + v[1], t1 = v[0] - v[1], t2 = v[2] + v[3], t3 = v[2] - v[3];
        v[0] = t0 + t2; v[1] = t1 + t3; v[2] = t0 - t2; v[3] = t1 - t3;
#pragma unroll
        for (unsigned int mask = 1; mask < 32; mask <<= 1) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float o = __shfl_xor_sync(0xffffffffu, v[i], mask);
                v[i] = (lane & mask) ? (o - v[i]) : (v[i] + o);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] *= 0.08838834764831845f;  // 1 / sqrt(128)
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (unsigned int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    const float sc = fmaxf(amax / 127.f, 1e-12f), inv = 1.f / sc;
    int packed = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int qi = (int)fminf(fmaxf(rintf(v[i] * inv), -127.f), 127.f);
        packed |= (qi & 0xff) << (8 * i);
    }
    *reinterpret_cast<int*>(q + lane * 4) = packed;
    if (lane == 0) *s = sc;
}

__device__ __forceinline__ void load4_bf16(const __nv_bfloat16* p, float v[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    v[0] = __low2float(p0); v[1] = __high2float(p0); v[2] = __low2float(p1); v[3] = __high2float(p1);
}

// Activation quantization (+ optional rotation) of a bf16 (M, K) input. Grid-stride over (row, group) items:
// grid (min(ceil(M * G / 8), 1024)), block 256.
extern "C" __global__ void __launch_bounds__(256) a8_quant_bf16(const __nv_bfloat16* __restrict__ x, int8_t* __restrict__ q,
                                                                float* __restrict__ s, unsigned int M, unsigned int K,
                                                                unsigned int rot) {
    const unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned int G = K / A8_GROUP, items = M * G;
    for (unsigned int it = blockIdx.x * 8 + warp; it < items; it += gridDim.x * 8) {
        const unsigned int m = it / G, g = it % G;
        const size_t base = (size_t)m * K + (size_t)g * A8_GROUP;
        float v[4];
        load4_bf16(x + base + lane * 4, v);
        a8_group_pack(v, lane, rot, q + base, s + (size_t)m * G + g);
    }
}

// Gemma RMSNorm fused with the quantization: out = x * rsqrt(mean(x^2) + eps) * (1 + w) in f32, straight into int8
// codes + scales (no bf16 round trip, no second pass over the row). One block of 256 per row; cols % 128 == 0.
extern "C" __global__ void __launch_bounds__(256) rmsnorm_a8_bf16(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                                  int8_t* __restrict__ q, float* __restrict__ s, unsigned int cols,
                                                                  float eps, unsigned int rot) {
    const __nv_bfloat16* xr = x + (size_t)blockIdx.x * cols;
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
    const unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32, G = cols / A8_GROUP;
    for (unsigned int g = warp; g < G; g += blockDim.x / 32) {
        const unsigned int c0 = g * A8_GROUP + lane * 4;
        float v[4], wv[4];
        load4_bf16(xr + c0, v);
        load4_bf16(w + c0, wv);
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = v[i] * r * (1.f + wv[i]);
        a8_group_pack(v, lane, rot, q + (size_t)blockIdx.x * cols + g * A8_GROUP, s + (size_t)blockIdx.x * G + g);
    }
}

// gelu_tanh(gate) * up in f32, straight into int8 codes + scales. `split`: gate and up are the two halves of one
// (rows, 2 * cols) buffer y; else two (rows, cols) buffers. One block of 256 per row; cols % 128 == 0.
__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
extern "C" __global__ void __launch_bounds__(256) geglu_a8_bf16(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                                                int8_t* __restrict__ q, float* __restrict__ s, unsigned int cols,
                                                                unsigned int split, unsigned int rot) {
    const size_t row = blockIdx.x;
    const __nv_bfloat16* gr = split ? gate + row * 2 * cols : gate + row * cols;
    const __nv_bfloat16* ur = split ? gate + row * 2 * cols + cols : up + row * cols;
    const unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32, G = cols / A8_GROUP;
    for (unsigned int g = warp; g < G; g += blockDim.x / 32) {
        const unsigned int c0 = g * A8_GROUP + lane * 4;
        float v[4], u[4];
        load4_bf16(gr + c0, v);
        load4_bf16(ur + c0, u);
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = gelu_tanh(v[i]) * u[i];
        a8_group_pack(v, lane, rot, q + row * cols + g * A8_GROUP, s + row * G + g);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The GEMM, templated on the tile: BM_ x BN_ outputs per block, BK_ inputs per pipeline step (32, 64 or 128), STAGES
// cp.async stages (>= 3), WM x WN warps (warp tile (BM_ / WM) x (BN_ / WN)).
// Pipeline (Nov 1, v2): a step waits until stages s AND s + 1 have landed (STAGES - 3 groups stay in flight), so the
// last k32 of step s already loads its fragments from stage s + 1 before the barrier of step s + 1: the tensor cores
// never drain at the barrier (the first version lost ~23 % there).
// Accumulation: int32 per 128-input group (exact), folded into f32 with the group's scales. WSC = 0: weight scale per
// (column, 128-group), fold = cvt + 2 mul + fma per output per group; WSC = 1: weight scale per column only, fold =
// cvt + fma per group and one multiply at the end (half the ALU work; a different, unstudied weight quantization).
// MODE 0: fold at the group's end; MODE 2: every mma from zero, folded at once (f32 accumulators only).
// DBG 1 = loads only, 2 = tensor cores only (no global loads), 3 = ... and no ldmatrix, 5 = no barrier: timing floors.
template <int BM_, int BN_, int BK_, int STAGES, int WM, int WN, bool RASTM, int MODE, int WSC, int DBG = 0, int GROUPK = A8_GROUP>
__device__ __forceinline__ void w8a8_gemm_body(const int8_t* __restrict__ A, const float* __restrict__ sa,
                                               const int8_t* __restrict__ W, const float* __restrict__ sw,
                                               __nv_bfloat16* __restrict__ out, unsigned int M, unsigned int N, unsigned int K) {
    constexpr int WARPS = WM * WN, THREADS = WARPS * 32;
    constexpr int LD = BK_ + 16;           // row stride in bytes (48, 80 or 144): ldmatrix's 8 rows hit 8 distinct bank groups
    constexpr int TM = BM_ / WM, TN = BN_ / WN, MI = TM / 16, NJ = TN / 8;  // warp tile and its m16 / n8 counts
    static_assert(TM % 16 == 0 && TN % 16 == 0 && MI >= 1 && NJ >= 2 && NJ % 2 == 0, "tile does not split over the warps");
    static_assert(STAGES >= 3, "the cross-stage fragment prefetch needs three stages or more");
    constexpr int CPR = BK_ / 16;  // 16-byte chunks per row
    constexpr int A_TOTAL = BM_ * CPR, W_TOTAL = BN_ * CPR;
    static_assert(BK_ <= GROUPK && GROUPK % BK_ == 0, "a stage must divide the scale group");
    constexpr int PER_GROUP = GROUPK / BK_;
    constexpr bool FOLD = MODE == 2;
    extern __shared__ __align__(16) int8_t smem[];
    typedef int8_t AStage[BM_][LD];
    typedef int8_t WStage[BN_][LD];
    AStage* as = reinterpret_cast<AStage*>(smem);
    WStage* ws = reinterpret_cast<WStage*>(smem + STAGES * BM_ * LD);

    const unsigned int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned int wm = warp / WN, wn = warp % WN;
    const unsigned int m0 = (RASTM ? blockIdx.x : blockIdx.y) * BM_, n0 = (RASTM ? blockIdx.y : blockIdx.x) * BN_;
    const unsigned int g = lane / 4, t = lane % 4;
    const unsigned int G = K / GROUPK;

    auto load_stage = [&](int stage, unsigned int k0) {
#pragma unroll
        for (int c = tid; c < A_TOTAL; c += THREADS) {
            const unsigned int r = c / CPR, cc = c % CPR;
            const bool valid = m0 + r < M;
            cp_async16(&as[stage][r][cc * 16], A + (size_t)(valid ? m0 + r : 0) * K + k0 + cc * 16, valid);
        }
#pragma unroll
        for (int c = tid; c < W_TOTAL; c += THREADS) {
            const unsigned int r = c / CPR, cc = c % CPR;
            cp_async16(&ws[stage][r][cc * 16], W + (size_t)(n0 + r) * K + k0 + cc * 16, true);
        }
        cp_async_commit();
    };

    int acc[FOLD ? 1 : MI][FOLD ? 1 : NJ][4];
    float accf[MI][NJ][4];
    float sr[MI][2], sc[NJ][2];  // the current group's row scales; the column scales (per group, or fixed when WSC = 1)
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) { if (!FOLD) acc[i][j][e] = 0; accf[i][j][e] = 0.f; }  // acc: the first k32 of each group overwrites

    auto load_scales = [&](unsigned int gi) {
        if (DBG == 6) {
#pragma unroll
            for (int i = 0; i < MI; i++) { sr[i][0] = 0.01f; sr[i][1] = 0.02f; }
#pragma unroll
            for (int j = 0; j < NJ; j++) { sc[j][0] = 0.5f; sc[j][1] = 0.25f; }
            return;
        }
#pragma unroll
        for (int i = 0; i < MI; i++) {
            const unsigned int row = m0 + wm * TM + i * 16 + g;
            sr[i][0] = row < M ? __ldg(sa + (size_t)row * G + gi) : 0.f;
            sr[i][1] = row + 8 < M ? __ldg(sa + (size_t)(row + 8) * G + gi) : 0.f;
        }
        if (WSC == 0 || gi == 0) {
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                const unsigned int col = n0 + wn * TN + j * 8 + 2 * t;
                sc[j][0] = WSC ? __ldg(sw + col) : __ldg(sw + (size_t)col * G + gi);
                sc[j][1] = WSC ? __ldg(sw + col + 1) : __ldg(sw + (size_t)(col + 1) * G + gi);
            }
        }
    };

    unsigned a[2][MI][4], b[2][NJ][2];
    auto load_frags = [&](int buf, int stage, int kk) {
        if (DBG == 3) {
#pragma unroll
            for (int i = 0; i < MI; i++) { a[buf][i][0] = lane + kk; a[buf][i][1] = i; a[buf][i][2] = 3; a[buf][i][3] = 4; }
#pragma unroll
            for (int j = 0; j < NJ; j++) { b[buf][j][0] = lane ^ j; b[buf][j][1] = kk; }
            return;
        }
#pragma unroll
        for (int i = 0; i < MI; i++)
            ldmatrix_x4(a[buf][i], &as[stage][wm * TM + i * 16 + (lane % 16)][kk + (lane / 16) * 16]);
#pragma unroll
        for (int j = 0; j < NJ; j += 2) {
            unsigned r[4];
            ldmatrix_x4(r, &ws[stage][wn * TN + j * 8 + (lane % 8) + 8 * (lane / 16)][kk + ((lane / 8) % 2) * 16]);
            b[buf][j][0] = r[0];
            b[buf][j][1] = r[1];
            b[buf][j + 1][0] = r[2];
            b[buf][j + 1][1] = r[3];
        }
    };

    const unsigned int steps = K / BK_;
    load_scales(0);
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < (int)steps) load_stage(s, s * BK_);
        else cp_async_commit();
    }
    // Stage 0 and 1 have landed; the first fragments come from stage 0.
    asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 3));
    __syncthreads();
    if (DBG != 1) load_frags(0, 0, 0);
    for (unsigned int s = 0; s < steps; s++) {
        if (s > 0) {
            asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 3));  // stages s and s + 1 are in
            if (DBG != 5) __syncthreads();  // every thread is done reading stage s - 1: its buffer is free
        }
        const unsigned int nxt = s + STAGES - 1;
        if ((DBG < 2 || DBG == 6) && nxt < steps) load_stage(nxt % STAGES, nxt * BK_);
        else cp_async_commit();
        const int cur = s % STAGES;
        if (DBG == 1) continue;
        if (FOLD && s % PER_GROUP == 0) load_scales(s / PER_GROUP);
#pragma unroll
        for (int kk = 0; kk < BK_; kk += 32) {
            const int buf = (kk / 32) & 1;
            // Next fragments land while these multiply: the rest of this stage, then the start of the next one.
            if (kk + 32 < BK_) load_frags(buf ^ 1, cur, kk + 32);
            else if (s + 1 < steps) load_frags(buf ^ 1, (s + 1) % STAGES, 0);
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) {
                    if (FOLD) {
                        int d[4] = {0, 0, 0, 0};
                        mma_s8(d, a[buf][i], b[buf][j]);
                        accf[i][j][0] = fmaf(i2f_fast(d[0]), sr[i][0] * sc[j][0], accf[i][j][0]);
                        accf[i][j][1] = fmaf(i2f_fast(d[1]), sr[i][0] * sc[j][1], accf[i][j][1]);
                        accf[i][j][2] = fmaf(i2f_fast(d[2]), sr[i][1] * sc[j][0], accf[i][j][2]);
                        accf[i][j][3] = fmaf(i2f_fast(d[3]), sr[i][1] * sc[j][1], accf[i][j][3]);
                    } else if (s % PER_GROUP == 0 && kk == 0) {
                        mma_s8_zero(acc[i][j], a[buf][i], b[buf][j]);  // first k32 of the group: no reset needed
                    } else {
                        mma_s8(acc[i][j], a[buf][i], b[buf][j]);
                    }
                }
        }
        if (!FOLD && (s + 1) % PER_GROUP == 0) {
            // End of a 128-input group: fold the exact int32 partial sums into f32 with this group's scales.
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) {
                    if (WSC) {
                        accf[i][j][0] = fmaf(i2f_fast(acc[i][j][0]), sr[i][0], accf[i][j][0]);
                        accf[i][j][1] = fmaf(i2f_fast(acc[i][j][1]), sr[i][0], accf[i][j][1]);
                        accf[i][j][2] = fmaf(i2f_fast(acc[i][j][2]), sr[i][1], accf[i][j][2]);
                        accf[i][j][3] = fmaf(i2f_fast(acc[i][j][3]), sr[i][1], accf[i][j][3]);
                    } else {
                        const float s00 = sr[i][0] * sc[j][0], s01 = sr[i][0] * sc[j][1], s10 = sr[i][1] * sc[j][0], s11 = sr[i][1] * sc[j][1];
                        accf[i][j][0] = fmaf(i2f_fast(acc[i][j][0]), s00, accf[i][j][0]);
                        accf[i][j][1] = fmaf(i2f_fast(acc[i][j][1]), s01, accf[i][j][1]);
                        accf[i][j][2] = fmaf(i2f_fast(acc[i][j][2]), s10, accf[i][j][2]);
                        accf[i][j][3] = fmaf(i2f_fast(acc[i][j][3]), s11, accf[i][j][3]);
                    }
                }
            if (s + 1 < steps) load_scales((s + 1) / PER_GROUP);
        }
    }

    // Accumulator layout (m16n8): c0, c1 at row g, columns 2t, 2t + 1; c2, c3 at row g + 8.
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            const unsigned int row = m0 + wm * TM + i * 16 + g, col = n0 + wn * TN + j * 8 + 2 * t;
            const float c0 = WSC ? sc[j][0] : 1.f, c1 = WSC ? sc[j][1] : 1.f;
            if (row < M)
                *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)row * N + col]) = __floats2bfloat162_rn(accf[i][j][0] * c0, accf[i][j][1] * c1);
            if (row + 8 < M)
                *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)(row + 8) * N + col]) = __floats2bfloat162_rn(accf[i][j][2] * c0, accf[i][j][3] * c1);
        }
}

// ---------------------------------------------------------------------------------------------------------------------
// GEMM body v3 (Nov 1, from the SASS: ~1,200 integer/address instructions per 64 mma in v2). Every address is computed
// once: global source pointers advance by BK bytes per step, shared-memory ldmatrix addresses are kept per stage with
// the k offset as an immediate, and the row / column scales of the current group travel through shared memory with the
// tiles (one cp.async float per thread per stage), so the fold reads them with LDS instead of LDG + address math.
// Fixed: 128 x 128 block, 8 warps of 64 x 32, BK_ = GROUPK (one group per stage), int32 group fold.
template <int STAGES, int GROUPK, int DBG = 0, int GROUP_M = 1>
__device__ __forceinline__ void w8a8_gemm_body3(const int8_t* __restrict__ A, const float* __restrict__ sa,
                                                const int8_t* __restrict__ W, const float* __restrict__ sw,
                                                __nv_bfloat16* __restrict__ out, unsigned int M, unsigned int N, unsigned int K) {
    constexpr int BM_ = 128, BN_ = 128, BK_ = GROUPK, THREADS = 256;
    constexpr int LD = BK_ + 16;
    constexpr int WM = 2, WN = 4, TM = BM_ / WM, TN = BN_ / WN, MI = TM / 16, NJ = TN / 8;  // 4 x 4 tiles per warp
    constexpr int CPR = BK_ / 16, A_CHUNKS = BM_ * CPR / THREADS, W_CHUNKS = BN_ * CPR / THREADS;
    constexpr int TILE_BYTES = (BM_ + BN_) * LD, SCALE_BYTES = (BM_ + BN_) * 4;  // per stage: tiles, then sa[128] + sw[128]
    constexpr int STAGE_BYTES = TILE_BYTES + SCALE_BYTES;
    extern __shared__ __align__(16) int8_t smem[];

    const unsigned int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned int wm = warp / WN, wn = warp % WN;
    // Block order: GROUP_M = 1 is M-fastest (blocks sharing a weight tile run back to back). GROUP_M > 1 walks the
    // grid in GROUP_M-row groups so the blocks resident at once form a GROUP_M x (8 / GROUP_M) patch and share both
    // input tiles through L2 (Triton's grouped ordering); the grid is 1-D then.
    unsigned int bm, bn;
    if (GROUP_M == 1) {
        bm = blockIdx.x; bn = blockIdx.y;
    } else {
        const unsigned int num_m = gridDim.x, num_n = gridDim.y, pid = blockIdx.x + blockIdx.y * gridDim.x;  // linear launch order
        const unsigned int per_group = GROUP_M * num_n, group = pid / per_group, first_m = group * GROUP_M;
        const unsigned int size_m = (num_m - first_m) < GROUP_M ? (num_m - first_m) : GROUP_M;
        bm = first_m + (pid % per_group) % size_m;
        bn = (pid % per_group) / size_m;
    }
    const unsigned int m0 = bm * BM_, n0 = bn * BN_;
    const unsigned int g = lane / 4, t = lane % 4;
    const unsigned int G = K / GROUPK;
    const unsigned int smem_base = (unsigned int)__cvta_generic_to_shared(smem);

    // Global sources of this thread's cp.async chunks (advance by BK_ per step) and their shared destinations per stage.
    const int8_t* a_src[A_CHUNKS];
    const int8_t* w_src[W_CHUNKS];
    bool a_valid[A_CHUNKS];
    unsigned int a_dst[A_CHUNKS], w_dst[W_CHUNKS];
#pragma unroll
    for (int i = 0; i < A_CHUNKS; i++) {
        const unsigned int c = tid + i * THREADS, r = c / CPR, cc = c % CPR;
        a_valid[i] = m0 + r < M;
        a_src[i] = A + (size_t)(a_valid[i] ? m0 + r : 0) * K + cc * 16;
        a_dst[i] = smem_base + r * LD + cc * 16;
    }
#pragma unroll
    for (int i = 0; i < W_CHUNKS; i++) {
        const unsigned int c = tid + i * THREADS, r = c / CPR, cc = c % CPR;
        w_src[i] = W + (size_t)(n0 + r) * K + cc * 16;
        w_dst[i] = smem_base + BM_ * LD + r * LD + cc * 16;
    }
    // This thread's one scale float per stage: threads 0..127 a row scale, 128..255 a column scale.
    const bool scale_row = tid < BM_;
    const unsigned int srow = scale_row ? (m0 + tid < M ? m0 + tid : M - 1) : n0 + (tid - BM_);
    const float* scale_src = (scale_row ? sa + (size_t)srow * G : sw + (size_t)srow * G);
    const unsigned int scale_dst = smem_base + TILE_BYTES + tid * 4;

    // ldmatrix shared addresses (k = 0) per fragment; the k offset within a stage is an immediate.
    unsigned int a_frag[MI], w_frag[NJ / 2];
#pragma unroll
    for (int i = 0; i < MI; i++) a_frag[i] = smem_base + (wm * TM + i * 16 + (lane % 16)) * LD + (lane / 16) * 16;
#pragma unroll
    for (int j = 0; j < NJ / 2; j++)
        w_frag[j] = smem_base + BM_ * LD + (wn * TN + j * 16 + (lane % 8) + 8 * (lane / 16)) * LD + ((lane / 8) % 2) * 16;
    // Scale slots this thread folds with: rows g, g + 8 of each m16 tile; columns 2t, 2t + 1 of each n8 tile.
    unsigned int sr_addr[MI], sc_addr[NJ];
#pragma unroll
    for (int i = 0; i < MI; i++) sr_addr[i] = smem_base + TILE_BYTES + (wm * TM + i * 16 + g) * 4;
#pragma unroll
    for (int j = 0; j < NJ; j++) sc_addr[j] = smem_base + TILE_BYTES + BM_ * 4 + (wn * TN + j * 8 + 2 * t) * 4;

    auto issue_stage = [&](int stage) {
        const unsigned int off = stage * STAGE_BYTES;
#pragma unroll
        for (int i = 0; i < A_CHUNKS; i++) {
            const int n = a_valid[i] ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a_dst[i] + off), "l"(a_src[i]), "r"(n));
            a_src[i] += BK_;
        }
#pragma unroll
        for (int i = 0; i < W_CHUNKS; i++) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(w_dst[i] + off), "l"(w_src[i]));
            w_src[i] += BK_;
        }
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(scale_dst + off), "l"(scale_src));
        scale_src += 1;
        cp_async_commit();
    };

    int acc[MI][NJ][4];
    float accf[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) { acc[i][j][e] = 0; accf[i][j][e] = 0.f; }

    unsigned int a[2][MI][4], b[2][NJ][2];
    auto load_frags = [&](int buf, unsigned int off, int kk) {
#pragma unroll
        for (int i = 0; i < MI; i++)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[buf][i][0]), "=r"(a[buf][i][1]), "=r"(a[buf][i][2]), "=r"(a[buf][i][3]) : "r"(a_frag[i] + off + kk) : "memory");
#pragma unroll
        for (int j = 0; j < NJ / 2; j++)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b[buf][2 * j][0]), "=r"(b[buf][2 * j][1]), "=r"(b[buf][2 * j + 1][0]), "=r"(b[buf][2 * j + 1][1]) : "r"(w_frag[j] + off + kk) : "memory");
    };

    const unsigned int steps = K / BK_;
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < (int)steps) issue_stage(s);
        else cp_async_commit();
    }
    asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 3));
    __syncthreads();
    if (DBG != 1) load_frags(0, 0, 0);
    unsigned int cur_off = 0;
    for (unsigned int s = 0; s < steps; s++) {
        if (s > 0) {
            asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 3));
            __syncthreads();
        }
        const unsigned int nxt = s + STAGES - 1;
        if (DBG < 2 && nxt < steps) issue_stage(nxt % STAGES);
        else cp_async_commit();
        if (DBG == 1) { cur_off = (cur_off + STAGE_BYTES) % (STAGES * STAGE_BYTES); continue; }
        const unsigned int nxt_off = (s + 1) % STAGES * STAGE_BYTES;
#pragma unroll
        for (int kk = 0; kk < BK_; kk += 32) {
            const int buf = (kk / 32) & 1;
            if (kk + 32 < BK_) load_frags(buf ^ 1, cur_off, kk + 32);
            else if (s + 1 < steps) load_frags(buf ^ 1, nxt_off, 0);
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) {
                    if (kk == 0) mma_s8_zero(acc[i][j], a[buf][i], b[buf][j]);
                    else mma_s8(acc[i][j], a[buf][i], b[buf][j]);
                }
        }
        // Fold this group's exact int32 sums with its scales, read from shared memory.
        float sr[MI][2], sc[NJ][2];
#pragma unroll
        for (int i = 0; i < MI; i++) {
            asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(sr[i][0]) : "r"(sr_addr[i] + cur_off));
            asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(sr[i][1]) : "r"(sr_addr[i] + cur_off + 32));
        }
#pragma unroll
        for (int j = 0; j < NJ; j++)
            asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(sc[j][0]), "=f"(sc[j][1]) : "r"(sc_addr[j] + cur_off));
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                const float s00 = sr[i][0] * sc[j][0], s01 = sr[i][0] * sc[j][1], s10 = sr[i][1] * sc[j][0], s11 = sr[i][1] * sc[j][1];
                accf[i][j][0] = fmaf(i2f_fast(acc[i][j][0]), s00, accf[i][j][0]);
                accf[i][j][1] = fmaf(i2f_fast(acc[i][j][1]), s01, accf[i][j][1]);
                accf[i][j][2] = fmaf(i2f_fast(acc[i][j][2]), s10, accf[i][j][2]);
                accf[i][j][3] = fmaf(i2f_fast(acc[i][j][3]), s11, accf[i][j][3]);
            }
        cur_off = nxt_off;
    }

#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            const unsigned int row = m0 + wm * TM + i * 16 + g, col = n0 + wn * TN + j * 8 + 2 * t;
            if (row < M)
                *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)row * N + col]) = __floats2bfloat162_rn(accf[i][j][0], accf[i][j][1]);
            if (row + 8 < M)
                *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)(row + 8) * N + col]) = __floats2bfloat162_rn(accf[i][j][2], accf[i][j][3]);
        }
}
template <int STAGES, int GROUPK, int DBG = 0, int GROUP_M = 1>
__device__ __forceinline__ void w8a8_gemm_body3b(const int8_t* __restrict__ A, const float* __restrict__ sa,
                                                const int8_t* __restrict__ W, const float* __restrict__ sw,
                                                __nv_bfloat16* __restrict__ out, unsigned int M, unsigned int N, unsigned int K) {
    constexpr int BM_ = 128, BN_ = 128, BK_ = GROUPK, THREADS = 256;
    constexpr int LD = BK_ + 16;
    constexpr int WM = 2, WN = 4, TM = BM_ / WM, TN = BN_ / WN, MI = TM / 16, NJ = TN / 8;  // 4 x 4 tiles per warp
    constexpr int CPR = BK_ / 16, A_CHUNKS = BM_ * CPR / THREADS, W_CHUNKS = BN_ * CPR / THREADS;
    constexpr int TILE_BYTES = (BM_ + BN_) * LD, SCALE_BYTES = (BM_ + BN_) * 4;  // per stage: tiles, then sa[128] + sw[128]
    constexpr int STAGE_BYTES = TILE_BYTES + SCALE_BYTES;
    extern __shared__ __align__(16) int8_t smem[];

    const unsigned int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned int wm = warp / WN, wn = warp % WN;
    // Block order: GROUP_M = 1 is M-fastest (blocks sharing a weight tile run back to back). GROUP_M > 1 walks the
    // grid in GROUP_M-row groups so the blocks resident at once form a GROUP_M x (8 / GROUP_M) patch and share both
    // input tiles through L2 (Triton's grouped ordering); the grid is 1-D then.
    unsigned int bm, bn;
    if (GROUP_M == 1) {
        bm = blockIdx.x; bn = blockIdx.y;
    } else {
        const unsigned int num_m = gridDim.x, num_n = gridDim.y, pid = blockIdx.x + blockIdx.y * gridDim.x;  // linear launch order
        const unsigned int per_group = GROUP_M * num_n, group = pid / per_group, first_m = group * GROUP_M;
        const unsigned int size_m = (num_m - first_m) < GROUP_M ? (num_m - first_m) : GROUP_M;
        bm = first_m + (pid % per_group) % size_m;
        bn = (pid % per_group) / size_m;
    }
    const unsigned int m0 = bm * BM_, n0 = bn * BN_;
    const unsigned int g = lane / 4, t = lane % 4;
    const unsigned int G = K / GROUPK;
    const unsigned int smem_base = (unsigned int)__cvta_generic_to_shared(smem);

    // Global sources of this thread's cp.async chunks (advance by BK_ per step) and their shared destinations per stage.
    const int8_t* a_src[A_CHUNKS];
    const int8_t* w_src[W_CHUNKS];
    bool a_valid[A_CHUNKS];
    unsigned int a_dst[A_CHUNKS], w_dst[W_CHUNKS];
#pragma unroll
    for (int i = 0; i < A_CHUNKS; i++) {
        const unsigned int c = tid + i * THREADS, r = c / CPR, cc = c % CPR;
        a_valid[i] = m0 + r < M;
        a_src[i] = A + (size_t)(a_valid[i] ? m0 + r : 0) * K + cc * 16;
        a_dst[i] = smem_base + r * LD + cc * 16;
    }
#pragma unroll
    for (int i = 0; i < W_CHUNKS; i++) {
        const unsigned int c = tid + i * THREADS, r = c / CPR, cc = c % CPR;
        w_src[i] = W + (size_t)(n0 + r) * K + cc * 16;
        w_dst[i] = smem_base + BM_ * LD + r * LD + cc * 16;
    }
    // This thread's one scale float per stage: threads 0..127 a row scale, 128..255 a column scale.
    const bool scale_row = tid < BM_;
    const unsigned int srow = scale_row ? (m0 + tid < M ? m0 + tid : M - 1) : n0 + (tid - BM_);
    const float* scale_src = (scale_row ? sa + (size_t)srow * G : sw + (size_t)srow * G);
    const unsigned int scale_dst = smem_base + TILE_BYTES + tid * 4;

    // ldmatrix shared addresses (k = 0) per fragment; the k offset within a stage is an immediate.
    unsigned int a_frag[STAGES][MI], w_frag[STAGES][NJ / 2];
#pragma unroll
    for (int st = 0; st < STAGES; st++) {
#pragma unroll
        for (int i = 0; i < MI; i++) a_frag[st][i] = smem_base + st * STAGE_BYTES + (wm * TM + i * 16 + (lane % 16)) * LD + (lane / 16) * 16;
#pragma unroll
        for (int j = 0; j < NJ / 2; j++)
            w_frag[st][j] = smem_base + st * STAGE_BYTES + BM_ * LD + (wn * TN + j * 16 + (lane % 8) + 8 * (lane / 16)) * LD + ((lane / 8) % 2) * 16;
    }
    // Scale slots this thread folds with: rows g, g + 8 of each m16 tile; columns 2t, 2t + 1 of each n8 tile.
    unsigned int sr_addr[MI], sc_addr[NJ];
#pragma unroll
    for (int i = 0; i < MI; i++) sr_addr[i] = smem_base + TILE_BYTES + (wm * TM + i * 16 + g) * 4;
#pragma unroll
    for (int j = 0; j < NJ; j++) sc_addr[j] = smem_base + TILE_BYTES + BM_ * 4 + (wn * TN + j * 8 + 2 * t) * 4;

    auto issue_stage = [&](int stage) {
        const unsigned int off = stage * STAGE_BYTES;
#pragma unroll
        for (int i = 0; i < A_CHUNKS; i++) {
            const int n = a_valid[i] ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a_dst[i] + off), "l"(a_src[i]), "r"(n));
            a_src[i] += BK_;
        }
#pragma unroll
        for (int i = 0; i < W_CHUNKS; i++) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(w_dst[i] + off), "l"(w_src[i]));
            w_src[i] += BK_;
        }
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(scale_dst + off), "l"(scale_src));
        scale_src += 1;
        cp_async_commit();
    };

    int acc[MI][NJ][4];
    float accf[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) { acc[i][j][e] = 0; accf[i][j][e] = 0.f; }

    unsigned int a[2][MI][4], b[2][NJ][2];
    auto load_frags = [&](int buf, auto st_c, auto kk_c) {
        constexpr int st = decltype(st_c)::value, kk = decltype(kk_c)::value;
#pragma unroll
        for (int i = 0; i < MI; i++)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+%5];\n"
                         : "=r"(a[buf][i][0]), "=r"(a[buf][i][1]), "=r"(a[buf][i][2]), "=r"(a[buf][i][3]) : "r"(a_frag[st][i]), "n"(kk) : "memory");
#pragma unroll
        for (int j = 0; j < NJ / 2; j++)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+%5];\n"
                         : "=r"(b[buf][2 * j][0]), "=r"(b[buf][2 * j][1]), "=r"(b[buf][2 * j + 1][0]), "=r"(b[buf][2 * j + 1][1]) : "r"(w_frag[st][j]), "n"(kk) : "memory");
    };

    const unsigned int steps = K / BK_;
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < (int)steps) issue_stage(s);
        else cp_async_commit();
    }
    asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 3));
    __syncthreads();
    if (DBG != 1) load_frags(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    // One pipeline step on stage CUR (a compile-time constant, so every shared address is a register + immediate).
    auto step = [&](auto cur_c, unsigned int s) {
        constexpr int CUR = decltype(cur_c)::value, NXT = (CUR + 1) % STAGES;
        if (s > 0) {
            asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 3));
            __syncthreads();
        }
        const unsigned int nxt = s + STAGES - 1;
        if (DBG < 2 && nxt < steps) issue_stage(nxt % STAGES);
        else cp_async_commit();
        if (DBG == 1) return;
        auto kstep = [&](auto kk_c) {
            constexpr int kk = decltype(kk_c)::value;
            constexpr int buf = (kk / 32) & 1;
            if constexpr (kk + 32 < BK_) load_frags(buf ^ 1, std::integral_constant<int, CUR>{}, std::integral_constant<int, kk + 32>{});
            else if (s + 1 < steps) load_frags(buf ^ 1, std::integral_constant<int, NXT>{}, std::integral_constant<int, 0>{});
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) {
                    if constexpr (kk == 0) mma_s8_zero(acc[i][j], a[buf][i], b[buf][j]);
                    else mma_s8(acc[i][j], a[buf][i], b[buf][j]);
                }
        };
        static_assert(BK_ == 128, "the unrolled k loop below assumes 4 k32 steps");
        kstep(std::integral_constant<int, 0>{});
        kstep(std::integral_constant<int, 32>{});
        kstep(std::integral_constant<int, 64>{});
        kstep(std::integral_constant<int, 96>{});
        float sr[MI][2], sc[NJ][2];
#pragma unroll
        for (int i = 0; i < MI; i++) {
            asm volatile("ld.shared.f32 %0, [%1+%2];\n" : "=f"(sr[i][0]) : "r"(sr_addr[i]), "n"(CUR * STAGE_BYTES));
            asm volatile("ld.shared.f32 %0, [%1+%2];\n" : "=f"(sr[i][1]) : "r"(sr_addr[i]), "n"(CUR * STAGE_BYTES + 32));
        }
#pragma unroll
        for (int j = 0; j < NJ; j++)
            asm volatile("ld.shared.v2.f32 {%0,%1}, [%2+%3];\n" : "=f"(sc[j][0]), "=f"(sc[j][1]) : "r"(sc_addr[j]), "n"(CUR * STAGE_BYTES));
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                const float s00 = sr[i][0] * sc[j][0], s01 = sr[i][0] * sc[j][1], s10 = sr[i][1] * sc[j][0], s11 = sr[i][1] * sc[j][1];
                accf[i][j][0] = fmaf(i2f_fast(acc[i][j][0]), s00, accf[i][j][0]);
                accf[i][j][1] = fmaf(i2f_fast(acc[i][j][1]), s01, accf[i][j][1]);
                accf[i][j][2] = fmaf(i2f_fast(acc[i][j][2]), s10, accf[i][j][2]);
                accf[i][j][3] = fmaf(i2f_fast(acc[i][j][3]), s11, accf[i][j][3]);
            }
    };
    static_assert(STAGES == 3, "the unrolled step loop below assumes 3 stages");
    unsigned int s = 0;
    for (; s + 3 <= steps; s += 3) {
        step(std::integral_constant<int, 0>{}, s);
        step(std::integral_constant<int, 1>{}, s + 1);
        step(std::integral_constant<int, 2>{}, s + 2);
    }
    if (s < steps) step(std::integral_constant<int, 0>{}, s++);
    if (s < steps) step(std::integral_constant<int, 1>{}, s++);

#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            const unsigned int row = m0 + wm * TM + i * 16 + g, col = n0 + wn * TN + j * 8 + 2 * t;
            if (row < M)
                *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)row * N + col]) = __floats2bfloat162_rn(accf[i][j][0], accf[i][j][1]);
            if (row + 8 < M)
                *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)(row + 8) * N + col]) = __floats2bfloat162_rn(accf[i][j][2], accf[i][j][3]);
        }
}
#define W8A8_SMEM3(STAGES, GROUPK) ((STAGES) * (256 * ((GROUPK) + 16) + 256 * 4))

#define W8A8_INST3B(name, STAGES, GROUPK, DBG, GROUP_M)                                                                 \
    extern "C" __global__ void __launch_bounds__(256, 1) name(const int8_t* __restrict__ A, const float* __restrict__ sa, \
                                                              const int8_t* __restrict__ W, const float* __restrict__ sw, \
                                                              __nv_bfloat16* __restrict__ out, unsigned int M,         \
                                                              unsigned int N, unsigned int K) {                        \
        w8a8_gemm_body3b<STAGES, GROUPK, DBG, GROUP_M>(A, sa, W, sw, out, M, N, K);                                     \
    }
W8A8_INST3B(w8a8_gemm3b_bf16_gm2, 3, 128, 0, 2)  // v3 with static stage indices (unrolled by 3)
W8A8_INST3B(w8a8_gemm3b_bf16_tc, 3, 128, 2, 2)
#define W8A8_INST3(name, STAGES, GROUPK, DBG, GROUP_M)                                                                           \
    extern "C" __global__ void __launch_bounds__(256, 1) name(const int8_t* __restrict__ A, const float* __restrict__ sa, \
                                                              const int8_t* __restrict__ W, const float* __restrict__ sw, \
                                                              __nv_bfloat16* __restrict__ out, unsigned int M,         \
                                                              unsigned int N, unsigned int K) {                        \
        w8a8_gemm_body3<STAGES, GROUPK, DBG, GROUP_M>(A, sa, W, sw, out, M, N, K);                                               \
    }
W8A8_INST3(w8a8_gemm3_bf16, 3, 128, 0, 1)      // 3 stages of 128 (113 KB), M-fastest
W8A8_INST3(w8a8_gemm3_bf16_gm2, 3, 128, 0, 2)  // grouped order, 2 x 4 patches
W8A8_INST3(w8a8_gemm3_bf16_gm4, 3, 128, 0, 4)  // grouped order, 4 x 2 patches
W8A8_INST3(w8a8_gemm3_bf16_gm8, 3, 128, 0, 8)  // grouped order, 8 x 1 (= all M blocks of one N column, then the next)
W8A8_INST3(w8a8_gemm3_bf16_tc, 3, 128, 2, 1)   // no global loads (floor)

// ---------------------------------------------------------------------------------------------------------------------
// GEMM body v4 (Nov 12, issue #112; measurements in `results/gemm_v4_2026-11-12/`). Same tiles and fold as v3. What
// Nsight Compute and `mma_occ.cu` showed on the board, and the switch that answers each:
//   - One warp per sub-core already fills the int8 tensor pipe (97 % of peak at 4 warps per SM), so occupancy is not
//     the limit; every other instruction a warp issues costs ~0.6 cycle of tensor time, and so does every stall.
//   - v3 warps spend 24-26 % of their cycles throttled on the load queues (lg_throttle + mio_throttle): each thread
//     issues the 9 cp.async of a stage back to back. cuBLAS's int8 kernel (CUTLASS) has ~2 % there.
//     SPREAD: 1 = the 9 copies go out 2-3 per k32 step, between the mma runs; 2 = in the first 3 of the 4 k32 steps.
//   - PRELOAD 1 = v3's fragment preload across the stage boundary (a stage must be complete one barrier before it is
//     read); 0 = a stage is first read after its own barrier, so with SPREAD it has a whole step to land.
//   - SKIP: warps whose 64 rows are all >= M (the last block at M = 832) only issue their copies and keep the
//     barriers; no fragment loads, mma or fold.
//   - MAGIC: the first mma of a group starts from 0x4B400000 instead of 0, so int -> float is a reinterpret and one
//     subtract (see i2f_fast); the integer adds leave the fold, where the tensor pipe idles.
//   - PAIR: one barrier per two stages (4 stage buffers, 152 KB): the barrier costs 11 % with one per stage.
//     Needs K % 256 == 0.
// Tried and dropped (slower): one cp.async per 7 mma; the fold of group g interleaved tile by tile into the first k32
// step of group g + 1.
__device__ __forceinline__ void mma_s8_from(int* d, const unsigned* a, const unsigned* b, int c) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c));
}
template <int STAGES, int GROUPK, int DBG, int GROUP_M, int SPREAD, int PRELOAD, int SKIP, int MAGIC, int PAIR>
__device__ __forceinline__ void w8a8_gemm_body4(const int8_t* __restrict__ A, const float* __restrict__ sa,
                                                const int8_t* __restrict__ W, const float* __restrict__ sw,
                                                __nv_bfloat16* __restrict__ out, unsigned int M, unsigned int N, unsigned int K) {
    constexpr int BM_ = 128, BN_ = 128, BK_ = GROUPK, THREADS = 256;
    constexpr int LD = BK_ + 16;
    constexpr int WM = 2, WN = 4, TM = BM_ / WM, TN = BN_ / WN, MI = TM / 16, NJ = TN / 8;  // 4 x 4 tiles per warp
    constexpr int CPR = BK_ / 16, A_CHUNKS = BM_ * CPR / THREADS, W_CHUNKS = BN_ * CPR / THREADS;
    constexpr int TILE_BYTES = (BM_ + BN_) * LD, SCALE_BYTES = (BM_ + BN_) * 4;
    constexpr int STAGE_BYTES = TILE_BYTES + SCALE_BYTES, RING_BYTES = STAGES * STAGE_BYTES;
    constexpr int KSTEPS = BK_ / 32;                          // mma k-steps per stage
    constexpr int PARTS = SPREAD == 2 ? KSTEPS - 1 : KSTEPS;  // k-steps a stage's copies are spread over
    constexpr int SPB = PAIR ? 2 : 1;                         // stages per barrier
    constexpr int AHEAD = PAIR ? 2 : STAGES - 1;              // a stage is issued AHEAD steps before it is read
    constexpr int WAITN = PAIR ? 0 : (PRELOAD ? STAGES - 3 : STAGES - 2);  // copy groups that may be in flight at a barrier
    static_assert(!PAIR || (STAGES == 4 && !PRELOAD), "PAIR: 4 stage buffers, fragments read after the pair's barrier");
    extern __shared__ __align__(16) int8_t smem[];

    const unsigned int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned int wm = warp / WN, wn = warp % WN;
    unsigned int bm, bn;
    if (GROUP_M == 1) {
        bm = blockIdx.x; bn = blockIdx.y;
    } else {
        const unsigned int num_m = gridDim.x, num_n = gridDim.y, pid = blockIdx.x + blockIdx.y * gridDim.x;
        const unsigned int per_group = GROUP_M * num_n, group = pid / per_group, first_m = group * GROUP_M;
        const unsigned int size_m = (num_m - first_m) < GROUP_M ? (num_m - first_m) : GROUP_M;
        bm = first_m + (pid % per_group) % size_m;
        bn = (pid % per_group) / size_m;
    }
    const unsigned int m0 = bm * BM_, n0 = bn * BN_;
    const unsigned int g = lane / 4, t = lane % 4;
    const unsigned int G = K / GROUPK;
    const unsigned int smem_base = (unsigned int)__cvta_generic_to_shared(smem);

    const int8_t* a_src[A_CHUNKS];
    const int8_t* w_src[W_CHUNKS];
    bool a_valid[A_CHUNKS];
    unsigned int a_dst[A_CHUNKS], w_dst[W_CHUNKS];
#pragma unroll
    for (int i = 0; i < A_CHUNKS; i++) {
        const unsigned int c = tid + i * THREADS, r = c / CPR, cc = c % CPR;
        a_valid[i] = m0 + r < M;
        a_src[i] = A + (size_t)(a_valid[i] ? m0 + r : 0) * K + cc * 16;
        a_dst[i] = smem_base + r * LD + cc * 16;
    }
#pragma unroll
    for (int i = 0; i < W_CHUNKS; i++) {
        const unsigned int c = tid + i * THREADS, r = c / CPR, cc = c % CPR;
        w_src[i] = W + (size_t)(n0 + r) * K + cc * 16;
        w_dst[i] = smem_base + BM_ * LD + r * LD + cc * 16;
    }
    const bool scale_row = tid < BM_;
    const unsigned int srow = scale_row ? (m0 + tid < M ? m0 + tid : M - 1) : n0 + (tid - BM_);
    const float* scale_src = (scale_row ? sa + (size_t)srow * G : sw + (size_t)srow * G);
    const unsigned int scale_dst = smem_base + TILE_BYTES + tid * 4;

    // Part q of a stage's copies (q = 0 .. PARTS - 1): chunk i of each tile with i % PARTS == q, the scale with part 0,
    // the commit with the last part.
    auto issue_part = [&](unsigned int off, int q) {
#pragma unroll
        for (int i = 0; i < A_CHUNKS; i++)
            if (i % PARTS == q) {
                const int n = a_valid[i] ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a_dst[i] + off), "l"(a_src[i]), "r"(n));
                a_src[i] += BK_;
            }
#pragma unroll
        for (int i = 0; i < W_CHUNKS; i++)
            if (i % PARTS == q) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(w_dst[i] + off), "l"(w_src[i]));
                w_src[i] += BK_;
            }
        if (q == 0) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(scale_dst + off), "l"(scale_src));
            scale_src += 1;
        }
        if (q == PARTS - 1) cp_async_commit();
    };
    auto issue_stage = [&](unsigned int off) {
#pragma unroll
        for (int q = 0; q < PARTS; q++) issue_part(off, q);
    };
    auto barrier = [&] {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(WAITN));
        if (DBG != 3) __syncthreads();  // DBG 3: no barrier (wrong results; sizes the barrier)
    };

    const unsigned int steps = K / BK_;
#pragma unroll
    for (int s = 0; s < AHEAD; s++) {
        if (s < (int)steps) issue_stage(s * STAGE_BYTES);
        else cp_async_commit();
    }
    unsigned int iss_off = (AHEAD % STAGES) * STAGE_BYTES;  // buffer of the stage issued next (stage step + AHEAD)

    if (SKIP && m0 + wm * TM >= M) {  // no real row in this warp: its copies and the barriers only
        if (PRELOAD) barrier();
        for (unsigned int s = 0; s < steps; s += SPB) {
            if (!PRELOAD || s > 0) barrier();
#pragma unroll
            for (int u = 0; u < SPB; u++) {
                if (DBG < 2 && s + u + AHEAD < steps) issue_stage(iss_off);
                else cp_async_commit();
                iss_off = iss_off + STAGE_BYTES == RING_BYTES ? 0 : iss_off + STAGE_BYTES;
            }
        }
        return;
    }

    // ldmatrix shared addresses (k = 0) per fragment, and the scale slots this thread folds with.
    unsigned int a_frag[MI], w_frag[NJ / 2];
#pragma unroll
    for (int i = 0; i < MI; i++) a_frag[i] = smem_base + (wm * TM + i * 16 + (lane % 16)) * LD + (lane / 16) * 16;
#pragma unroll
    for (int j = 0; j < NJ / 2; j++)
        w_frag[j] = smem_base + BM_ * LD + (wn * TN + j * 16 + (lane % 8) + 8 * (lane / 16)) * LD + ((lane / 8) % 2) * 16;
    unsigned int sr_addr[MI], sc_addr[NJ];
#pragma unroll
    for (int i = 0; i < MI; i++) sr_addr[i] = smem_base + TILE_BYTES + (wm * TM + i * 16 + g) * 4;
#pragma unroll
    for (int j = 0; j < NJ; j++) sc_addr[j] = smem_base + TILE_BYTES + BM_ * 4 + (wn * TN + j * 8 + 2 * t) * 4;

    const int acc0 = MAGIC ? 0x4B400000 : 0;
    int acc[MI][NJ][4];
    float accf[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) accf[i][j][e] = 0.f;

    unsigned int a[2][MI][4], b[2][NJ][2];
    auto load_frags = [&](int buf, unsigned int off, int kk) {
#pragma unroll
        for (int i = 0; i < MI; i++)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[buf][i][0]), "=r"(a[buf][i][1]), "=r"(a[buf][i][2]), "=r"(a[buf][i][3]) : "r"(a_frag[i] + off + kk) : "memory");
#pragma unroll
        for (int j = 0; j < NJ / 2; j++)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b[buf][2 * j][0]), "=r"(b[buf][2 * j][1]), "=r"(b[buf][2 * j + 1][0]), "=r"(b[buf][2 * j + 1][1]) : "r"(w_frag[j] + off + kk) : "memory");
    };

    if (PRELOAD) {
        barrier();
        load_frags(0, 0, 0);
    }
    unsigned int cur_off = 0;
    for (unsigned int s = 0; s < steps; s += SPB) {
        if (!PRELOAD || s > 0) barrier();
        if (!PRELOAD) load_frags(0, cur_off, 0);
#pragma unroll
        for (int u = 0; u < SPB; u++) {
            const bool issue = DBG < 2 && s + u + AHEAD < steps;
            const unsigned int nxt_off = cur_off + STAGE_BYTES == RING_BYTES ? 0 : cur_off + STAGE_BYTES;
            if (!SPREAD) {
                if (issue) issue_stage(iss_off);
                else cp_async_commit();
            }
#pragma unroll
            for (int kk = 0; kk < BK_; kk += 32) {
                if (SPREAD && kk / 32 < PARTS) {
                    if (issue) issue_part(iss_off, kk / 32);
                    else if (kk / 32 == PARTS - 1) cp_async_commit();
                }
                const int buf = (kk / 32) & 1;  // KSTEPS is even: the first k-step of a stage always reads buffer 0
                if (kk + 32 < BK_) load_frags(buf ^ 1, cur_off, kk + 32);
                else if (PRELOAD ? s + 1 < steps : u + 1 < SPB) load_frags(buf ^ 1, nxt_off, 0);
#pragma unroll
                for (int i = 0; i < MI; i++)
#pragma unroll
                    for (int j = 0; j < NJ; j++) {
                        if (kk == 0) mma_s8_from(acc[i][j], a[buf][i], b[buf][j], acc0);
                        else mma_s8(acc[i][j], a[buf][i], b[buf][j]);
                    }
            }
            // Fold this group's exact int32 sums with its scales, read from shared memory.
            float sr[MI][2], sc[NJ][2];
#pragma unroll
            for (int i = 0; i < MI; i++) {
                asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(sr[i][0]) : "r"(sr_addr[i] + cur_off));
                asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(sr[i][1]) : "r"(sr_addr[i] + cur_off + 32));
            }
#pragma unroll
            for (int j = 0; j < NJ; j++)
                asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(sc[j][0]), "=f"(sc[j][1]) : "r"(sc_addr[j] + cur_off));
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) {
                    const float s00 = sr[i][0] * sc[j][0], s01 = sr[i][0] * sc[j][1], s10 = sr[i][1] * sc[j][0], s11 = sr[i][1] * sc[j][1];
                    if (MAGIC) {
                        accf[i][j][0] = fmaf(__int_as_float(acc[i][j][0]) - 12582912.f, s00, accf[i][j][0]);
                        accf[i][j][1] = fmaf(__int_as_float(acc[i][j][1]) - 12582912.f, s01, accf[i][j][1]);
                        accf[i][j][2] = fmaf(__int_as_float(acc[i][j][2]) - 12582912.f, s10, accf[i][j][2]);
                        accf[i][j][3] = fmaf(__int_as_float(acc[i][j][3]) - 12582912.f, s11, accf[i][j][3]);
                    } else {
                        accf[i][j][0] = fmaf(i2f_fast(acc[i][j][0]), s00, accf[i][j][0]);
                        accf[i][j][1] = fmaf(i2f_fast(acc[i][j][1]), s01, accf[i][j][1]);
                        accf[i][j][2] = fmaf(i2f_fast(acc[i][j][2]), s10, accf[i][j][2]);
                        accf[i][j][3] = fmaf(i2f_fast(acc[i][j][3]), s11, accf[i][j][3]);
                    }
                }
            cur_off = nxt_off;
            iss_off = iss_off + STAGE_BYTES == RING_BYTES ? 0 : iss_off + STAGE_BYTES;
        }
    }

#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            const unsigned int row = m0 + wm * TM + i * 16 + g, col = n0 + wn * TN + j * 8 + 2 * t;
            if (row < M)
                *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)row * N + col]) = __floats2bfloat162_rn(accf[i][j][0], accf[i][j][1]);
            if (row + 8 < M)
                *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)(row + 8) * N + col]) = __floats2bfloat162_rn(accf[i][j][2], accf[i][j][3]);
        }
}
// Dynamic shared memory: W8A8_SMEM3(STAGES, 128). Launch as v3 (gm2): grid (ceil(M / 128), N / 128), block 256.
#define W8A8_INST4(name, STAGES, DBG, SPREAD, PRELOAD, SKIP, MAGIC, PAIR)                                                 \
    extern "C" __global__ void __launch_bounds__(256, 1) name(const int8_t* __restrict__ A, const float* __restrict__ sa, \
                                                              const int8_t* __restrict__ W, const float* __restrict__ sw, \
                                                              __nv_bfloat16* __restrict__ out, unsigned int M,         \
                                                              unsigned int N, unsigned int K) {                        \
        w8a8_gemm_body4<STAGES, 128, DBG, 2, SPREAD, PRELOAD, SKIP, MAGIC, PAIR>(A, sa, W, sw, out, M, N, K);            \
    }
#ifdef W8A8_V4_STUDY  // study slots for kernels/w8a8_test.cu (results/gemm_v4_2026-11-12/README.md)
W8A8_INST4(w8a8_gemm4_a, 4, 0, 1, 0, 1, 1, 1)  // pair
W8A8_INST4(w8a8_gemm4_b, 4, 0, 2, 0, 1, 1, 1)  // pair, copies in the first 3 k-steps
W8A8_INST4(w8a8_gemm4_c, 4, 0, 1, 0, 0, 1, 1)  // pair without SKIP
W8A8_INST4(w8a8_gemm4_d, 3, 0, 1, 0, 0, 1, 0)  // v4 without SKIP
W8A8_INST4(w8a8_gemm4_e, 4, 2, 1, 0, 1, 1, 1)  // pair without global loads (floor)
W8A8_INST4(w8a8_gemm4_f, 3, 2, 1, 0, 1, 1, 0)  // v4 without global loads (floor)
W8A8_INST4(w8a8_gemm4_g, 4, 3, 1, 0, 1, 1, 1)  // pair without loads and barrier (floor)
W8A8_INST4(w8a8_gemm4_h, 3, 0, 2, 0, 1, 1, 0)  // v4, copies in the first 3 k-steps
#endif
W8A8_INST4(w8a8_gemm4_bf16, 3, 0, 1, 0, 1, 1, 0)  // spread, own-barrier read, skip, magic; 3 stages (113 KB)
W8A8_INST4(w8a8_gemm4_s2_bf16, 2, 0, 1, 0, 1, 1, 0)  // 2 stages (74 KB = 75,776 B) for <=99 KB smem GPUs

// Instantiations. Launch: grid (N / BN, ceil(M / BM)) (RASTM: grid (ceil(M / BM), N / BN)), block WM * WN * 32, dynamic shared
// memory STAGES * (BM + BN) * (BK + 16) bytes (set the max-dynamic-shared-memory attribute when above 48 KB). N % BN == 0, K % 128 == 0.
#define W8A8_SMEM(BM_, BN_, BK_, STAGES) ((STAGES) * ((BM_) + (BN_)) * ((BK_) + 16))
#define W8A8_INST(name, BM_, BN_, BK_, STAGES, WM, WN, MINB, RASTM, MODE, WSC, DBG, GROUPK)                                           \
    extern "C" __global__ void __launch_bounds__(WM * WN * 32, MINB) name(const int8_t* __restrict__ A,                 \
                                                                          const float* __restrict__ sa,                 \
                                                                          const int8_t* __restrict__ W,                 \
                                                                          const float* __restrict__ sw,                 \
                                                                          __nv_bfloat16* __restrict__ out,              \
                                                                          unsigned int M, unsigned int N, unsigned int K) { \
        w8a8_gemm_body<BM_, BN_, BK_, STAGES, WM, WN, RASTM, MODE, WSC, DBG, GROUPK>(A, sa, W, sw, out, M, N, K);                     \
    }
// Shipped kernels (Nov 1, pipeline v2 + fast int -> float + zero-start mma; kernels/w8a8_test.cu times them all):
//   w8a8_gemm_bf16        per-(column, 128-group) weight scales, exact to the W8 files: 128 x 128 block, 8 warps of
//                         64 x 32, 3 stages of 128 (110 KB dynamic shared memory).
//   w8a8_gemm_bf16_g256   scales per 256 inputs on both sides (half the fold work; needs 256-group weights).
//   w8a8_gemm_bf16_wcol   per-column weight scales (sw is (N) f32): the fold is one FMA per output per group.
W8A8_INST(w8a8_gemm_bf16, 128, 128, 128, 3, 2, 4, 1, true, 0, 0, 0, 128)
W8A8_INST(w8a8_gemm_bf16_g256, 128, 128, 128, 3, 2, 4, 1, true, 0, 0, 0, 256)
W8A8_INST(w8a8_gemm_bf16_wcol, 128, 128, 128, 3, 2, 4, 1, true, 0, 1, 0, 128)
// Occupancy experiments (the profiler: 2 warps per scheduler, 4.7 cycles per issued instruction, top stall "wait"):
W8A8_INST(w8a8_gemm_bf16_w16, 128, 128, 128, 3, 4, 4, 1, true, 0, 0, 0, 128)      // 16 warps of 32 x 32, 3 stages of 128 (110 KB)
W8A8_INST(w8a8_gemm_bf16_w16s4, 128, 128, 64, 4, 4, 4, 1, true, 0, 0, 0, 128)     // 16 warps of 32 x 32, 4 stages of 64 (82 KB)
W8A8_INST(w8a8_gemm_bf16_w16g256, 128, 128, 128, 3, 4, 4, 1, true, 0, 0, 0, 256)  // 16 warps + 256-groups
W8A8_INST(w8a8_gemm_bf16_tc_only, 128, 128, 128, 3, 2, 4, 1, true, 0, 0, 2, 128)  // no global loads (floor)

// ---------------------------------------------------------------------------------------------------------------------
// qt (K, N) u8 (q + 128) -> (N, K) int8 (q). grid (ceil(N / 32), ceil(K / 32)), block (32, 8).
extern "C" __global__ void w8t_to_s8(const uint8_t* __restrict__ qt, int8_t* __restrict__ out, unsigned int K, unsigned int N) {
    __shared__ uint8_t tile[32][33];
    const unsigned int n0 = blockIdx.x * 32, k0 = blockIdx.y * 32;
#pragma unroll
    for (int r = 0; r < 32; r += 8) {
        const unsigned int k = k0 + threadIdx.y + r, n = n0 + threadIdx.x;
        if (k < K && n < N) tile[threadIdx.y + r][threadIdx.x] = qt[(size_t)k * N + n];
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 32; r += 8) {
        const unsigned int n = n0 + threadIdx.y + r, k = k0 + threadIdx.x;
        if (k < K && n < N) out[(size_t)n * K + k] = (int8_t)(tile[threadIdx.x][threadIdx.y + r] ^ 0x80u);
    }
}
