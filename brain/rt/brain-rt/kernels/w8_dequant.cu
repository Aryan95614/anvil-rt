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
