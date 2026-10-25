// Fused W8 -> bf16 dequantize (see brain_ref.w8): out[r, c] = (q[r, c] - 128) * scale[r, c / group], rounded to bf16.
// One pass: reads the int8 weight once and writes bf16 once (candle's op-by-op path made five passes in f32).
// Each thread handles 4 consecutive weights; cols and group are multiples of 4, so the 4 share one scale.
#include <cuda_bf16.h>
#include <stdint.h>

extern "C" __global__ void w8_dequant_bf16(const uint8_t* __restrict__ q, const float* __restrict__ scale,
                                           __nv_bfloat16* __restrict__ out, unsigned int rows, unsigned int cols,
                                           unsigned int group) {
    const unsigned int groups = cols / group;
    const size_t n4 = (size_t)rows * cols / 4;
    for (size_t v = blockIdx.x * (size_t)blockDim.x + threadIdx.x; v < n4; v += (size_t)blockDim.x * gridDim.x) {
        const size_t i = v * 4;
        const unsigned int r = i / cols, c = i % cols;
        const float s = scale[(size_t)r * groups + c / group];
        const uchar4 b = reinterpret_cast<const uchar4*>(q)[v];
        __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out) + v * 2;
        o[0] = __floats2bfloat162_rn(((float)b.x - 128.f) * s, ((float)b.y - 128.f) * s);
        o[1] = __floats2bfloat162_rn(((float)b.z - 128.f) * s, ((float)b.w - 128.f) * s);
    }
}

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
