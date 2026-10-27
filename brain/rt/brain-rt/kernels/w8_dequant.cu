// Fused W8 -> bf16 dequantize (see brain_ref.w8): out[r, c] = (q[r, c] - 128) * scale[r, c / group], rounded to bf16.
// One pass: reads the int8 weight once and writes bf16 once (candle's op-by-op path made five passes in f32).
// Each thread handles 4 consecutive weights; cols and group are multiples of 4, so the 4 share one scale.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// One 16-bit element type (bf16 or f16), its pair type and conversions.
template <class E> struct Half16;
template <> struct Half16<__nv_bfloat16> {
    using T2 = __nv_bfloat162;
    static __device__ __forceinline__ float f(__nv_bfloat16 x) { return __bfloat162float(x); }
    static __device__ __forceinline__ __nv_bfloat16 r(float x) { return __float2bfloat16_rn(x); }
    static __device__ __forceinline__ __nv_bfloat16 rd(float x) { return __float2bfloat16(x); }
    static __device__ __forceinline__ float2 f2(T2 x) { return __bfloat1622float2(x); }
    static __device__ __forceinline__ T2 r2(float a, float b) { return __floats2bfloat162_rn(a, b); }
    static __device__ __forceinline__ T2 pair(__nv_bfloat16 a, __nv_bfloat16 b) { return __halves2bfloat162(a, b); }
};
template <> struct Half16<__half> {
    using T2 = __half2;
    static __device__ __forceinline__ float f(__half x) { return __half2float(x); }
    static __device__ __forceinline__ __half r(float x) { return __float2half_rn(x); }
    static __device__ __forceinline__ __half rd(float x) { return __float2half(x); }
    static __device__ __forceinline__ float2 f2(T2 x) { return __half22float2(x); }
    static __device__ __forceinline__ T2 r2(float a, float b) { return __floats2half2_rn(a, b); }
    static __device__ __forceinline__ T2 pair(__half a, __half b) { return __halves2half2(a, b); }
};
// `extern "C"` entry points: <name>_bf16 and <name>_f16 per template below.
#include <stdint.h>

template <class E>
__device__ __forceinline__ void w8_dequant_impl(const uint8_t* __restrict__ q, const float* __restrict__ scale,
                                           E* __restrict__ out, unsigned int rows, unsigned int cols,
                                           unsigned int group) {
    const unsigned int groups = cols / group;
    const size_t n4 = (size_t)rows * cols / 4;
    for (size_t v = blockIdx.x * (size_t)blockDim.x + threadIdx.x; v < n4; v += (size_t)blockDim.x * gridDim.x) {
        const size_t i = v * 4;
        const unsigned int r = i / cols, c = i % cols;
        const float s = scale[(size_t)r * groups + c / group];
        const uchar4 b = reinterpret_cast<const uchar4*>(q)[v];
        typename Half16<E>::T2* o = reinterpret_cast<typename Half16<E>::T2*>(out) + v * 2;
        o[0] = Half16<E>::r2(((float)b.x - 128.f) * s, ((float)b.y - 128.f) * s);
        o[1] = Half16<E>::r2(((float)b.z - 128.f) * s, ((float)b.w - 128.f) * s);
    }
}
extern "C" __global__ void w8_dequant_bf16(const uint8_t* __restrict__ q, const float* __restrict__ scale, __nv_bfloat16* __restrict__ out, unsigned int rows, unsigned int cols, unsigned int group) { w8_dequant_impl<__nv_bfloat16>(q, scale, out, rows, cols, group); }
extern "C" __global__ void w8_dequant_f16(const uint8_t* __restrict__ q, const float* __restrict__ scale, __half* __restrict__ out, unsigned int rows, unsigned int cols, unsigned int group) { w8_dequant_impl<__half>(q, scale, out, rows, cols, group); }

// Same arithmetic, written transposed: out is (cols, rows), i.e. W^T, so the matmul reads a contiguous right-hand side
// (candle's matmul against a transposed view is ~1.8x slower on the Orin). 32x32 tiles through shared memory keep both
// the int8 reads and the bf16 writes coalesced. Launch: grid (ceil(cols/32), ceil(rows/32)), block (32, 8).
#define TILE 32
extern "C" __global__ void w8_dequant_bf16_t(const uint8_t* __restrict__ q, const float* __restrict__ scale,
                                             __nv_bfloat16* __restrict__ out, unsigned int rows, unsigned int cols,
                                             unsigned int group) {
    __shared__ __nv_bfloat16 tile[TILE][TILE + 1];
    const unsigned int groups = cols / group;
    const unsigned int c0 = blockIdx.x * TILE, r0 = blockIdx.y * TILE;
    for (unsigned int j = threadIdx.y; j < TILE; j += blockDim.y) {
        const unsigned int r = r0 + j, c = c0 + threadIdx.x;
        if (r < rows && c < cols) {
            const float s = scale[(size_t)r * groups + c / group];
            tile[j][threadIdx.x] = __float2bfloat16_rn(((float)q[(size_t)r * cols + c] - 128.f) * s);
        }
    }
    __syncthreads();
    for (unsigned int j = threadIdx.y; j < TILE; j += blockDim.y) {
        const unsigned int c = c0 + j, r = r0 + threadIdx.x;
        if (c < cols && r < rows) out[(size_t)c * rows + r] = tile[threadIdx.x][j];
    }
}

// Pre-transposed layout (`weight.qt` (in, out), `weight.scale_t` (in / group, out), see brain_ref.w8): the output W^T
// is already in storage order, so this is a pure streaming pass, no transpose. out[i, o] = (qt[i, o] - 128) *
// st[i / group, o]; same arithmetic and rounding as above, so bit-identical. One block row per weight row (no 64-bit
// index division, which dominated a grid-stride version); each thread does 8 consecutive weights: one 8-byte load, two
// float4 scale loads, one 16-byte store (cols must be a multiple of 8). Launch: grid (ceil(cols / 8 / 256), rows), 256.
template <class E>
__device__ __forceinline__ void w8t_dequant_impl(const uint8_t* __restrict__ qt, const float* __restrict__ st,
                                            E* __restrict__ out, unsigned int rows, unsigned int cols,
                                            unsigned int group) {
    const unsigned int r = blockIdx.y, c8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c8 * 8 >= cols) return;
    const size_t v = (size_t)r * (cols / 8) + c8;
    const float4* s = reinterpret_cast<const float4*>(st + (size_t)(r / group) * cols + c8 * 8);
    const float4 s0 = s[0], s1 = s[1];
    const uint2 b = reinterpret_cast<const uint2*>(qt)[v];
    const float x[8] = {(float)(b.x & 0xff), (float)((b.x >> 8) & 0xff), (float)((b.x >> 16) & 0xff), (float)(b.x >> 24),
                        (float)(b.y & 0xff), (float)((b.y >> 8) & 0xff), (float)((b.y >> 16) & 0xff), (float)(b.y >> 24)};
    typename Half16<E>::T2 o[4];
    o[0] = Half16<E>::r2((x[0] - 128.f) * s0.x, (x[1] - 128.f) * s0.y);
    o[1] = Half16<E>::r2((x[2] - 128.f) * s0.z, (x[3] - 128.f) * s0.w);
    o[2] = Half16<E>::r2((x[4] - 128.f) * s1.x, (x[5] - 128.f) * s1.y);
    o[3] = Half16<E>::r2((x[6] - 128.f) * s1.z, (x[7] - 128.f) * s1.w);
    reinterpret_cast<uint4*>(out)[v] = *reinterpret_cast<const uint4*>(o);
}
extern "C" __global__ void w8t_dequant_bf16(const uint8_t* __restrict__ qt, const float* __restrict__ st, __nv_bfloat16* __restrict__ out, unsigned int rows, unsigned int cols, unsigned int group) { w8t_dequant_impl<__nv_bfloat16>(qt, st, out, rows, cols, group); }
extern "C" __global__ void w8t_dequant_f16(const uint8_t* __restrict__ qt, const float* __restrict__ st, __half* __restrict__ out, unsigned int rows, unsigned int cols, unsigned int group) { w8t_dequant_impl<__half>(qt, st, out, rows, cols, group); }

// w8t_dequant_bf16 with 16 weights per thread: one 16-byte load, four float4 scale loads, two 16-byte stores (cols
// must be a multiple of 16). Same arithmetic, so bit-identical. Launch: grid (ceil(cols / 16 / 256), rows), 256.
template <class E>
__device__ __forceinline__ void w8t_dequant16_impl(const uint8_t* __restrict__ qt, const float* __restrict__ st,
                                              E* __restrict__ out, unsigned int rows, unsigned int cols,
                                              unsigned int group) {
    const unsigned int r = blockIdx.y, c16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c16 * 16 >= cols) return;
    const size_t v = (size_t)r * (cols / 16) + c16;
    const float4* s = reinterpret_cast<const float4*>(st + (size_t)(r / group) * cols + c16 * 16);
    const uint4 b = reinterpret_cast<const uint4*>(qt)[v];
    const unsigned int w[4] = {b.x, b.y, b.z, b.w};
    uint4 o[2];
    typename Half16<E>::T2* o2 = reinterpret_cast<typename Half16<E>::T2*>(o);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const float4 sk = s[k];
        const unsigned int x = w[k];
        o2[2 * k] = Half16<E>::r2(((float)(x & 0xff) - 128.f) * sk.x, ((float)((x >> 8) & 0xff) - 128.f) * sk.y);
        o2[2 * k + 1] = Half16<E>::r2(((float)((x >> 16) & 0xff) - 128.f) * sk.z, ((float)(x >> 24) - 128.f) * sk.w);
    }
    uint4* dst = reinterpret_cast<uint4*>(out) + v * 2;
    dst[0] = o[0];
    dst[1] = o[1];
}
extern "C" __global__ void w8t_dequant16_bf16(const uint8_t* __restrict__ qt, const float* __restrict__ st, __nv_bfloat16* __restrict__ out, unsigned int rows, unsigned int cols, unsigned int group) { w8t_dequant16_impl<__nv_bfloat16>(qt, st, out, rows, cols, group); }
extern "C" __global__ void w8t_dequant16_f16(const uint8_t* __restrict__ qt, const float* __restrict__ st, __half* __restrict__ out, unsigned int rows, unsigned int cols, unsigned int group) { w8t_dequant16_impl<__half>(qt, st, out, rows, cols, group); }
