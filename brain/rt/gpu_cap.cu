// Jetson stand-in on a bigger GPU: hold every byte of GPU memory above a cap (default 7 GB) so everything else on the
// card sees at most that much, like the Orin Nano's 7.6 GB shared with the OS. Runs until killed.
// build: nvcc -O2 gpu_cap.cu -o gpu_cap      run: ./gpu_cap [cap_mb=7168] &
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

int main(int argc, char** argv) {
    const size_t cap = (size_t)(argc > 1 ? atol(argv[1]) : 7168) << 20;
    size_t free_b, total_b;
    cudaMemGetInfo(&free_b, &total_b);
    if (free_b <= cap) { printf("free %zu MB <= cap, nothing held\n", free_b >> 20); return 0; }
    size_t hold = free_b - cap, held = 0;
    while (held < hold) {  // in 256 MB pieces, so fragmentation cannot stop it short
        size_t n = hold - held < (256u << 20) ? hold - held : (256u << 20);
        void* p;
        if (cudaMalloc(&p, n) != cudaSuccess) break;
        held += n;
    }
    cudaMemGetInfo(&free_b, &total_b);
    printf("holding %zu MB; free for everything else: %zu MB of %zu\n", held >> 20, free_b >> 20, total_b >> 20);
    fflush(stdout);
    for (;;) pause();
}
