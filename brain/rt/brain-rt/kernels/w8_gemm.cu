// Fused W8 x bf16 GEMM: out (M, N) bf16 = x (M, K) bf16 @ W where W is stored pre-transposed int8 (qt (K, N) u8 =
// value + 128) with one f32 scale per `group` inputs (st (K / group, N)). The int8 tile is dequantized to bf16 in
// shared memory right before it is used, so the bf16 weight never goes to DRAM (the unfused path wrote it out and
// read it back: ~5 bytes of traffic per weight instead of 1). Tensor cores: mma.sync m16n8k16 bf16, f32 accumulate.
//
// Tiles: block 128 x 128 (M x N), K step 32; 8 warps as 2 x 4, each warp 64 x 32 (4 x 4 mma tiles). Two-stage
// cp.async pipeline for x and the int8 tile. Requires N % 128 == 0, K % 32 == 0, group % 32 == 0; any M.
// Launch: grid (N / 128, ceil(M / 128)), block 256.
#include <cuda_bf16.h>
#include <stdint.h>

#define BM 128
#define BN 128
#define BK 32
#define A_LD (BK + 8)    // bf16 row stride of the x tile (80 B rows: ldmatrix without bank conflicts)
#define B_LD (BN + 8)    // bf16 row stride of the dequantized weight tile

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    const int n = valid ? 16 : 0;  // 0 source bytes = zero fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void cp_async_wait_one() { asm volatile("cp.async.wait_group 1;\n" ::); }

__device__ __forceinline__ void ldmatrix_x4(unsigned* r, const void* p) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldmatrix_x4_trans(unsigned* r, const void* p) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void mma_bf16(float* d, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

extern "C" __global__ void __launch_bounds__(256) w8_gemm_bf16(const __nv_bfloat16* __restrict__ x,
                                                               const uint8_t* __restrict__ qt,
                                                               const float* __restrict__ st,
                                                               __nv_bfloat16* __restrict__ out, unsigned int M,
                                                               unsigned int N, unsigned int K, unsigned int group) {
    __shared__ __align__(16) __nv_bfloat16 as[2][BM][A_LD];
    __shared__ __align__(16) uint8_t qs[2][BK][BN];
    __shared__ __align__(16) __nv_bfloat16 bs[BK][B_LD];

    const unsigned int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned int wm = warp / 4, wn = warp % 4;  // warp tile origin: rows wm * 64, cols wn * 32
    const unsigned int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

    auto load_stage = [&](int stage, unsigned int k0) {
        // x tile: 128 rows x 32 bf16 = 4 x 16 B per row, 512 chunks, 2 per thread.
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const unsigned int c = tid + i * 256, r = c / 4, cc = c % 4;
            const bool valid = m0 + r < M;
            cp_async16(&as[stage][r][cc * 8], x + (size_t)(valid ? m0 + r : 0) * K + k0 + cc * 8, valid);
        }
        // int8 tile: 32 rows x 128 B = 8 x 16 B per row, 256 chunks, 1 per thread.
        const unsigned int r = tid / 8, cc = tid % 8;
        cp_async16(&qs[stage][r][cc * 16], qt + (size_t)(k0 + r) * N + n0 + cc * 16, true);
        cp_async_commit();
    };

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;

    const unsigned int steps = K / BK;
    load_stage(0, 0);
    for (unsigned int s = 0; s < steps; s++) {
        const int cur = s & 1;
        if (s + 1 < steps) {
            load_stage(cur ^ 1, (s + 1) * BK);
            cp_async_wait_one();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();
        // Dequantize this step's int8 tile into bs: 16 weights per thread (one 16-byte read).
        {
            const unsigned int k0 = s * BK, r = tid / 8, cc = tid % 8;
            const uint4 w = *reinterpret_cast<const uint4*>(&qs[cur][r][cc * 16]);
            const float* sc = st + (size_t)((k0 + r) / group) * N + n0 + cc * 16;
            const unsigned int wv[4] = {w.x, w.y, w.z, w.w};
            __nv_bfloat162 o[8];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float4 s4 = reinterpret_cast<const float4*>(sc)[q];
                const unsigned int v = wv[q];
                o[2 * q] = __floats2bfloat162_rn(((float)(v & 0xff) - 128.f) * s4.x, ((float)((v >> 8) & 0xff) - 128.f) * s4.y);
                o[2 * q + 1] = __floats2bfloat162_rn(((float)((v >> 16) & 0xff) - 128.f) * s4.z, ((float)(v >> 24) - 128.f) * s4.w);
            }
            uint4* dst = reinterpret_cast<uint4*>(&bs[r][cc * 16]);
            dst[0] = *reinterpret_cast<const uint4*>(&o[0]);
            dst[1] = *reinterpret_cast<const uint4*>(&o[4]);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            unsigned a[4][4], b[4][2];
#pragma unroll
            for (int i = 0; i < 4; i++)
                ldmatrix_x4(a[i], &as[cur][wm * 64 + i * 16 + (lane % 16)][kk + (lane / 16) * 8]);
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                unsigned t[4];
                // lanes 0-15: rows kk..kk+15 at column j*8; lanes 16-31: the same rows at column (j+1)*8
                ldmatrix_x4_trans(t, &bs[kk + (lane % 16)][wn * 32 + j * 8 + (lane / 16) * 8]);
                b[j][0] = t[0];
                b[j][1] = t[1];
                b[j + 1][0] = t[2];
                b[j + 1][1] = t[3];
            }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) mma_bf16(acc[i][j], a[i], b[j]);
        }
        __syncthreads();
    }

    // Accumulator layout (m16n8): c0, c1 at row lane / 4, columns (lane % 4) * 2 + {0, 1}; c2, c3 at row + 8.
    const unsigned int gr = lane / 4, gc = (lane % 4) * 2;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const unsigned int row = m0 + wm * 64 + i * 16 + gr, col = n0 + wn * 32 + j * 8 + gc;
            if (row < M)
                *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)row * N + col]) = __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
            if (row + 8 < M)
                *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)(row + 8) * N + col]) = __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
        }
}
