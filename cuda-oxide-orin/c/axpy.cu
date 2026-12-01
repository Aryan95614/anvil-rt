// Aliasing micro-test: out[i] = fmaf(a[i], s, b[i]), `chunk` consecutive elements per thread in a plain loop.
extern "C" __global__ void axpy_plain(const float* a, const float* b, float* out, float s, unsigned int chunk, unsigned long long n) {
    const unsigned long long base = (blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x) * chunk;
    if (base + chunk > n) return;
    for (unsigned long long k = 0; k < chunk; k++) out[base + k] = fmaf(a[base + k], s, b[base + k]);
}
extern "C" __global__ void axpy_restrict(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, float s, unsigned int chunk, unsigned long long n) {
    const unsigned long long base = (blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x) * chunk;
    if (base + chunk > n) return;
    for (unsigned long long k = 0; k < chunk; k++) out[base + k] = fmaf(a[base + k], s, b[base + k]);
}
