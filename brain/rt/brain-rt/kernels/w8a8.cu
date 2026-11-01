// W8A8: int8 weights x int8 activations on the int8 tensor cores (mma.sync m16n8k32 s8), with one scale per 128
// inputs on BOTH sides, the configuration the Oct 25 study found closest to stock (BENCH-JETSON-2026-10-24.md,
// "Int8 activations, follow-up": rotated weights + per-128 activation scales, 0.0055 / 0.038 vs stock bf16 0.0042 / 0.052).
//
// Three kernels:
//   a8_quant_bf16   x (M, K) bf16 -> q (M, K) int8 + s (M, K / 128) f32. One warp per (row, 128-group). With rot = 1 the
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
__device__ __forceinline__ void mma_s8(int* d, const unsigned* a, const unsigned* b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---------------------------------------------------------------------------------------------------------------------
// Activation quantization (+ optional rotation). Grid-stride over (row, group) items: grid (min(ceil(M * G / 8), 1024)), block 256.
extern "C" __global__ void __launch_bounds__(256) a8_quant_bf16(const __nv_bfloat16* __restrict__ x, int8_t* __restrict__ q,
                                                                float* __restrict__ s, unsigned int M, unsigned int K,
                                                                unsigned int rot) {
    const unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned int G = K / A8_GROUP, items = M * G;
    for (unsigned int it = blockIdx.x * 8 + warp; it < items; it += gridDim.x * 8) {
        const unsigned int m = it / G, g = it % G;
        const size_t base = (size_t)m * K + (size_t)g * A8_GROUP + lane * 4;
        const uint2 raw = *reinterpret_cast<const uint2*>(x + base);
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        float v[4] = {__low2float(p0), __high2float(p0), __low2float(p1), __high2float(p1)};
        if (rot) {
            // Element index e = lane * 4 + i. Butterflies over bits 0, 1 (in registers) then bits 2..6 (across lanes):
            // the natural-order fast Walsh-Hadamard transform = the Sylvester matrix of qlinear::hadamard.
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
        *reinterpret_cast<int*>(q + base) = packed;
        if (lane == 0) s[(size_t)m * G + g] = sc;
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
template <int BM_, int BN_, int BK_, int STAGES, int WM, int WN, bool RASTM, int MODE, int WSC, int DBG = 0>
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
    static_assert(BK_ <= A8_GROUP && A8_GROUP % BK_ == 0, "a stage must divide the 128-input group");
    constexpr int PER_GROUP = A8_GROUP / BK_;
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
    const unsigned int G = K / A8_GROUP;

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
            for (int e = 0; e < 4; e++) { if (!FOLD) acc[i][j][e] = 0; accf[i][j][e] = 0.f; }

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
                    acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;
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

// Instantiations. Launch: grid (N / BN, ceil(M / BM)) (RASTM: grid (ceil(M / BM), N / BN)), block WM * WN * 32, dynamic shared
// memory STAGES * (BM + BN) * (BK + 16) bytes (set the max-dynamic-shared-memory attribute when above 48 KB). N % BN == 0, K % 128 == 0.
#define W8A8_SMEM(BM_, BN_, BK_, STAGES) ((STAGES) * ((BM_) + (BN_)) * ((BK_) + 16))
#define W8A8_INST(name, BM_, BN_, BK_, STAGES, WM, WN, MINB, RASTM, MODE, WSC, DBG)                                           \
    extern "C" __global__ void __launch_bounds__(WM * WN * 32, MINB) name(const int8_t* __restrict__ A,                 \
                                                                          const float* __restrict__ sa,                 \
                                                                          const int8_t* __restrict__ W,                 \
                                                                          const float* __restrict__ sw,                 \
                                                                          __nv_bfloat16* __restrict__ out,              \
                                                                          unsigned int M, unsigned int N, unsigned int K) { \
        w8a8_gemm_body<BM_, BN_, BK_, STAGES, WM, WN, RASTM, MODE, WSC, DBG>(A, sa, W, sw, out, M, N, K);                     \
    }
// Shipped kernels (Nov 1, pipeline v2 + fast int -> float; kernels/w8a8_test.cu times them all):
//   w8a8_gemm_bf16        per-(column, group) weight scales, exact to the W8 files: 128 x 128 block, 8 warps of 64 x 32,
//                         3 stages of 128 (110 KB dynamic shared memory).
//   w8a8_gemm_bf16_wcol   per-column weight scales (sw is (N) f32): the fold is one FMA per output per group, ~6 % faster.
W8A8_INST(w8a8_gemm_bf16, 128, 128, 128, 3, 2, 4, 1, true, 0, 0, 0)
W8A8_INST(w8a8_gemm_bf16_wcol, 128, 128, 128, 3, 2, 4, 1, true, 0, 1, 0)
// For the record: timing floors of the shipped tile.
W8A8_INST(w8a8_gemm_bf16_tc_only, 128, 128, 128, 3, 2, 4, 1, true, 0, 0, 2)  // no global loads
W8A8_INST(w8a8_gemm_bf16_tc_noldm, 128, 128, 128, 3, 2, 4, 1, true, 0, 0, 3) // ... and no ldmatrix
W8A8_INST(w8a8_gemm_bf16_small, 64, 128, 128, 3, 2, 4, 2, true, 0, 0, 0)     // 64 x 128, 8 warps of 32 x 32 (83 KB)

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
