// Fused attention for pi0.5's Gemma (one key/value head, head dim 256), bf16 in, f32 scores and softmax in
// registers, bf16 out: one kernel per layer instead of q k^T (cuBLAS), the masked softmax pass and probs @ v
// (cuBLAS). The (rows x keys) score matrix never touches memory. FlashAttention-2 structure, our own code
// (mma.sync m16n8k16 bf16 + ldmatrix + cp.async, as kernels/w8_gemm.cu).
//
// Shapes. q is token-major (T, H, 256) after RoPE = a plain (M = T * H, 256) row matrix (every query row attends the
// same keys, since there is one KV head); k, v are (S, 256) after RoPE / as projected; out (M, 256) = (T, H * 256).
// Only keys [0, kv_real) count; keys in [kv_real, S) are padding and get zero weight (so the prefix needs no mask and
// the expert's padded 896-key buffer with 882 real keys works as is). Any S >= 1 (rows >= S are zero-filled), any M.
//
// Tiles: block 64 query rows (4 warps x 16 rows), 64 keys per step; q tile in shared memory (padded rows), k / v
// tiles in shared memory (XOR-swizzled 16-byte chunks, no padding), both double-buffered: 64 x 528 + 4 x 32,768 =
// 164,864 B dynamic shared memory (the Orin allows 166,912). Per step and warp: 128 mma for q k^T (8 key tiles x 16
// k-steps), online softmax on 32 accumulator registers (row max / sum across the 4 lanes of a row), the probabilities
// repacked as A fragments without a round trip (C-fragment layout of m16n8 == A-fragment layout of m16k16), 128 mma
// for p v into the 128-register output accumulator. Scores are scaled by `scale * log2(e)` so exp2 serves as exp.
// Launch: grid ceil(M / 64), block 128, dynamic smem ATTN_SMEM.
#include <cuda_bf16.h>
#include <stdint.h>

#define ATTN_NEG_INF __int_as_float(0xff800000)

#define ATTN_BM 64
#define ATTN_BN 64
#define ATTN_D 256
#define ATTN_Q_LD (ATTN_D + 8)   // bf16 row stride of the q tile (528 B: ldmatrix rows land in distinct banks)
#define ATTN_KV_BYTES (ATTN_BN * ATTN_D * 2)  // one k or v tile, 32,768 B
#define ATTN_Q_BYTES (ATTN_BM * ATTN_Q_LD * 2) // 33,792 B
#define ATTN_SMEM (ATTN_Q_BYTES + 4 * ATTN_KV_BYTES)

__device__ __forceinline__ void attn_cp_async16(void* smem, const void* gmem, bool valid) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    const int n = valid ? 16 : 0;  // 0 source bytes = zero fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void attn_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void attn_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void attn_ldmatrix_x4(unsigned* r, const void* p) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void attn_ldmatrix_x4_trans(unsigned* r, const void* p) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void attn_mma(float* d, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ unsigned attn_pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<unsigned*>(&v);
}

// Byte offset of 16-byte chunk `c` (0..31) of row `r` inside a swizzled k / v tile.
__device__ __forceinline__ unsigned attn_kv_off(unsigned r, unsigned c) { return r * (ATTN_D * 2) + ((c ^ (r & 7u)) << 4); }

// Issue the cp.async loads of k (or v) rows [key0, key0 + BN) into `tile`; rows at or past S are zero-filled.
template <int BN>
__device__ __forceinline__ void attn_load_kv(unsigned char* tile, const __nv_bfloat16* __restrict__ src, unsigned key0, unsigned S, unsigned tid) {
#pragma unroll
    for (int i = 0; i < BN / 4; ++i) {
        const unsigned idx = tid + i * 128;  // BN * 32 chunks per tile
        const unsigned r = idx >> 5, c = idx & 31;
        const unsigned key = key0 + r;
        const bool valid = key < S;
        attn_cp_async16(tile + attn_kv_off(r, c), src + (valid ? key : 0) * ATTN_D + c * 8, valid);
    }
}

template <int BN>
__device__ __forceinline__ void attn_body(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                                          __nv_bfloat16* __restrict__ out, unsigned int M, unsigned int S, unsigned int kv_real, float scale) {
    static_assert(BN == 64 || BN == 32);
    constexpr unsigned KV_BYTES = BN * ATTN_D * 2;
    constexpr int NT = BN / 8, NP = BN / 16, KK_PV = BN / 16;
    extern __shared__ __align__(128) unsigned char attn_smem[];
    __nv_bfloat16* qs = reinterpret_cast<__nv_bfloat16*>(attn_smem);
    unsigned char* const kbase = attn_smem + ATTN_Q_BYTES;              // k tiles: stage 0, stage 1
    unsigned char* const vbase = attn_smem + ATTN_Q_BYTES + 2 * KV_BYTES;  // v tiles: stage 0, stage 1

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned g = lane >> 2, t = lane & 3;
    const unsigned row0 = blockIdx.x * ATTN_BM;
    const unsigned n_tiles = (kv_real + BN - 1) / BN;
    const float sl2 = scale * 1.4426950408889634f;

    // q tile: 64 rows x 32 chunks, 16 per thread; rows past M zero-filled.
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const unsigned idx = tid + i * 128;
        const unsigned r = idx >> 5, c = idx & 31;
        const unsigned row = row0 + r;
        const bool valid = row < M;
        attn_cp_async16(qs + r * ATTN_Q_LD + c * 8, q + (valid ? row : 0) * ATTN_D + c * 8, valid);
    }
    attn_load_kv<BN>(kbase, k, 0, S, tid);
    attn_load_kv<BN>(vbase, v, 0, S, tid);
    attn_cp_commit();

    float o[32][4];
#pragma unroll
    for (int i = 0; i < 32; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
    float m0 = ATTN_NEG_INF, m1 = ATTN_NEG_INF, l0 = 0.f, l1 = 0.f;  // rows g and g + 8 of this warp's 16

    for (unsigned j = 0; j < n_tiles; ++j) {
        const unsigned cur = j & 1;
        unsigned char* const kcur = kbase + cur * KV_BYTES;
        unsigned char* const vcur = vbase + cur * KV_BYTES;
        if (j + 1 < n_tiles) {
            // The other buffers were consumed in step j - 1 (both sides synced below), so refill them now.
            attn_load_kv<BN>(kbase + (cur ^ 1) * KV_BYTES, k, (j + 1) * BN, S, tid);
            attn_load_kv<BN>(vbase + (cur ^ 1) * KV_BYTES, v, (j + 1) * BN, S, tid);
            attn_cp_commit();
            attn_cp_wait<1>();
        } else {
            attn_cp_wait<0>();
        }
        __syncthreads();

        // s = q k^T for this warp's 16 rows x BN keys.
        float s[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) { s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f; }
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            unsigned a[4];
            attn_ldmatrix_x4(a, qs + (warp * 16 + (lane & 15)) * ATTN_Q_LD + kk * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < NP; ++np) {
                // Two key tiles (8 keys each) per ldmatrix: lanes 0-7 / 8-15 -> keys np*16.. chunks 2kk, 2kk+1;
                // lanes 16-23 / 24-31 -> keys np*16+8.., same chunks.
                unsigned b[4];
                const unsigned r = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const unsigned c = 2 * kk + ((lane >> 3) & 1);
                attn_ldmatrix_x4(b, kcur + attn_kv_off(r, c));
                attn_mma(s[2 * np], a, b);
                attn_mma(s[2 * np + 1], a, b + 2);
            }
        }

        // Online softmax (scores in the log2 domain). Mask padded keys of the last tile.
        if (j + 1 == n_tiles && (kv_real & (BN - 1)) != 0) {
            const unsigned lim = kv_real - j * BN;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const unsigned c0 = nt * 8 + 2 * t;
                if (c0 >= lim) { s[nt][0] = s[nt][2] = ATTN_NEG_INF; }
                if (c0 + 1 >= lim) { s[nt][1] = s[nt][3] = ATTN_NEG_INF; }
            }
        }
        float mx0 = ATTN_NEG_INF, mx1 = ATTN_NEG_INF;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            s[nt][0] *= sl2; s[nt][1] *= sl2; s[nt][2] *= sl2; s[nt][3] *= sl2;
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = exp2f(m0 - mn0), al1 = exp2f(m1 - mn1);  // exp2(-inf) = 0 on the first tile
        float rs0 = 0.f, rs1 = 0.f;
        unsigned p[KK_PV][4];  // A fragments of the probabilities: KK_PV k-steps of 16 keys
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float p0 = exp2f(s[nt][0] - mn0), p1 = exp2f(s[nt][1] - mn0);
            const float p2 = exp2f(s[nt][2] - mn1), p3 = exp2f(s[nt][3] - mn1);
            rs0 += p0 + p1; rs1 += p2 + p3;
            const int kk = nt >> 1, hi = nt & 1;
            p[kk][hi * 2 + 0] = attn_pack_bf16(p0, p1);  // row g:   a0 (keys 2t, 2t+1) or a2 (keys 8 + 2t, ..)
            p[kk][hi * 2 + 1] = attn_pack_bf16(p2, p3);  // row g+8: a1 or a3
        }
        rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
        rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
        rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
        rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
        l0 = l0 * al0 + rs0; l1 = l1 * al1 + rs1;
        m0 = mn0; m1 = mn1;
#pragma unroll
        for (int i = 0; i < 32; ++i) { o[i][0] *= al0; o[i][1] *= al0; o[i][2] *= al1; o[i][3] *= al1; }

        // o += p v: KK_PV k-steps (16 keys) x 32 n-tiles (8 dims), two n-tiles per ldmatrix.trans.
#pragma unroll
        for (int kk = 0; kk < KK_PV; ++kk) {
#pragma unroll
            for (int np = 0; np < 16; ++np) {
                unsigned b[4];
                const unsigned r = kk * 16 + (lane & 15);
                const unsigned c = 2 * np + (lane >> 4);
                attn_ldmatrix_x4_trans(b, vcur + attn_kv_off(r, c));
                attn_mma(o[2 * np], p[kk], b);
                attn_mma(o[2 * np + 1], p[kk], b + 2);
            }
        }
        __syncthreads();  // everyone is done with kcur / vcur before step j + 1 refills them
    }

    // out = o / l, bf16, rows g and g + 8, two adjacent columns per store.
    const float inv0 = 1.f / l0, inv1 = 1.f / l1;
    const unsigned r0 = row0 + warp * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
        const unsigned col = nt * 8 + 2 * t;
        if (r0 < M) *reinterpret_cast<unsigned*>(out + r0 * ATTN_D + col) = attn_pack_bf16(o[nt][0] * inv0, o[nt][1] * inv0);
        if (r1 < M) *reinterpret_cast<unsigned*>(out + r1 * ATTN_D + col) = attn_pack_bf16(o[nt][2] * inv1, o[nt][3] * inv1);
    }
}

extern "C" __global__ void __launch_bounds__(128, 1)
attn_bf16(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
          __nv_bfloat16* __restrict__ out, unsigned int M, unsigned int S, unsigned int kv_real, float scale) {
    attn_body<64>(q, k, v, out, M, S, kv_real, scale);
}

extern "C" __global__ void __launch_bounds__(128, 1)
attn_k32_bf16(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
              __nv_bfloat16* __restrict__ out, unsigned int M, unsigned int S, unsigned int kv_real, float scale) {
    attn_body<32>(q, k, v, out, M, S, kv_real, scale);
}
