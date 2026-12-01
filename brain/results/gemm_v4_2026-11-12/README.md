# Jetson Orin Nano (`sm_87`) GEMM v4 & Tensor-Core Ceiling Verification

- **Hardware:** NVIDIA Jetson Orin Nano Super 8 GB (`sm_87`, 8 SMs, 2 MiB L2, 166,912 B opt-in shared memory/block)
- **Software / Power:** JetPack 6 / CUDA 12.6 (`nvcc -O3 -std=c++17 -arch=sm_87`), `nvpmodel` = `MAXN_SUPER`
- **VLM Layer Weighting (7 GEMMs per PaliGemma layer):** `2 × (2048→2048)` (`q_proj`, `o_proj`) + `2 × (2048→256)` (`k_proj`, `v_proj`) + `2 × (2048→16384)` (`gate_proj`, `up_proj`) + `1 × (16384→2048)` (`down_proj`).

## Measured Results (`w8a8_test.cu`, `mma_peak.cu`, `mma_occ.cu`)

| Prefix Tokens `M` | `w8a8_gemm4` (7 GEMMs/layer, inline 128-group scales) | Unscaled cuBLAS `int8` | cuBLAS `bf16` | Gain vs cuBLAS `int8` / `bf16` |
| :--- | ---: | ---: | ---: | :--- |
| **`M = 832` (3-cam Base)** | **13.59 ms / layer** (`v4_bad = 0`) | 14.50 ms / layer | 19.00 ms / layer | **−6.3% vs `int8` · −28.5% vs `bf16`** |
| **`M = 560` (2-cam LIBERO)** | **9.47 ms / layer** (`v4_bad = 0`) | 9.96 ms / layer | 14.74 ms / layer | **−4.9% vs `int8` · −35.8% vs `bf16`** |

- **`mma_peak.txt`:** `32.2` int8 TOPS vs `16.1` bf16 TFLOPS (`2.01×`).
- **`mma_occ.txt`:** Occupancy table across 4–32 warps/SM (`97%` at 4 warps/SM, 16 accumulators, 0 FMA/mma).

## Reproducing

```bash
cd brain/rt/brain-rt/kernels
nvcc -O3 -std=c++17 -arch=sm_87 w8a8.cu w8a8_test.cu -o w8a8_test -lcublas
nvcc -O3 -std=c++17 -arch=sm_87 mma_occ.cu -o mma_occ
nvcc -O3 -std=c++17 -arch=sm_87 mma_peak.cu -o mma_peak
./mma_occ && ./mma_peak && ./w8a8_test 832 && ./w8a8_test 560
```
