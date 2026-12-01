# Cross-Device CUDA & CPU Portability Guide

`anvil-rt` compiles custom PTX kernels once (`sm_80` forward-compatible PTX by default in release wheels, or host-probed via `build.rs`) and inspects CUDA Driver attributes **per GPU ordinal** at runtime (`src/device.rs`) so the same codebase and wheel run out-of-the-box across Tegra edge boards, consumer GeForce cards, datacenter accelerators, pre-Ampere cloud GPUs, and CPU-only hosts.

---

## Instant Hardware & Kernel-Routing Probe (`< 5 ms`, Zero Weights)

Verify which backend, shared-memory tier, dtype, and kernels `anvil-rt` selects on any machine before downloading the 3.3 GB checkpoint:

```bash
# CLI (Rust binary)
./brain/rt/target/release/brain-rt --fast doctor --device cuda
./brain/rt/target/release/brain-rt --fast doctor --device cuda:1   # multi-GPU ordinal
```

```python
# Python SDK (git+https://github.com/Aryan95614/anvil-rt.git#subdirectory=sdk/python)
import anvil_rt
print(anvil_rt.device_info("auto"))
```

```c
/* C / C++ ABI (`include/anvil_rt.h`) */
char json[1024];
if (anvil_rt_device_info("cuda", json, sizeof(json)) == 0) {
    puts(json);
}
```

Example output on an **8 GB NVIDIA Jetson Orin Nano Super** (`sm_87`):

```json
{
  "backend": "cuda",
  "device": "cuda:0",
  "gpu_name": "Orin",
  "compute_cap": 87,
  "integrated_memory": true,
  "max_optin_smem_bytes": 166912,
  "total_vram_mib": 7607,
  "free_vram_mib": 6120,
  "fits_pi05_w8t": true,
  "tier": "cuda_tegra_164k",
  "recommended_dtype": "bf16",
  "w8a8_kernel": "w8a8_gemm4_bf16",
  "w8a8_smem_bytes": 113664,
  "attn_kernel": "attn_bf16",
  "attn_smem_bytes": 164864
}
```

---

## Zero-Step `pip install` From Git / Source Across Any Machine

[`sdk/python/hatch_build.py`](../sdk/python/hatch_build.py) hooks into `pip install` so installing directly from Git or a local checkout compiles `libbrain_rt` automatically when prebuilt binaries are not staged in `anvil_rt/_lib/`:

```bash
pip install "git+https://github.com/Aryan95614/anvil-rt.git#subdirectory=sdk/python"
```

During wheel build, `hatch_build.py` + [`brain/rt/brain-rt/build.rs`](../brain/rt/brain-rt/build.rs):
1. Detects `nvcc` (`$CUDA_HOME/bin/nvcc`, `%CUDA_PATH%\bin\nvcc.exe` on Windows, `/usr/local/cuda/bin/nvcc`, or `PATH`).
2. On Linux Tegra (`/etc/nv_tegra_release`), automatically runs `bash brain/rt/jetson-sync-alloc.sh` if `brain/rt/.cargo/config.toml` is not yet present, and adds `-C target-feature=+fp16` on `aarch64` Linux.
3. Clamps `--ptx` compilation to `>= sm_80` (so building on a `sm_75` T4 host still compiles valid PTX) and probes `nvcc --ptx -arch=sm_<cap>` — automatically falling back to forward-compatible `-arch=sm_80` PTX when `nvcc` predates a newer GPU (for example, an RTX 5090 `sm_120` inside a CUDA 12.6 container).
4. Stages `libbrain_rt_cuda.{so,dylib,dll}` + pure-Rust CPU `libbrain_rt.{so,dylib,dll}` into the wheel via Hatch `force_include` without dirtying the git working tree.

---

## Hardware Tier Reference

| Tier ID | Devices | Compute Cap | Opt-In Shared Mem | Recommended `dtype` | `W8A8` GEMM Kernel | Prefix Attention Kernel |
| :--- | :--- | :---: | ---: | :---: | :--- | :--- |
| `cuda_tegra_164k` | Jetson Orin Nano / NX / AGX Orin | `sm_87` | `164 KB` (`166,912 B`) | `bf16` | `w8a8_gemm4_bf16` (`111 KB`, 3-stage) | `attn_bf16` (`161 KB`, `BN=64`) |
| `cuda_sm80_plus_99k` | GeForce RTX 30xx / 40xx / 50xx, Cloud L4 / L40S | `sm_86`, `sm_89`, `sm_120` | `99 KB` (`101,376 B`) | `bf16` | `w8a8_gemm4_s2_bf16` (`74 KB`, 2-stage) | `attn_k32_bf16` (`97 KB`, `BN=32`) |
| `cuda_datacenter_164k` | A100, H100 / H200, B200 | `sm_80`, `sm_90`, `sm_100` | `164–228 KB` | `bf16` | `w8a8_gemm4_bf16` (`111 KB`, 3-stage) | `attn_bf16` (`161 KB`, `BN=64`) |
| `cuda_pre_ampere_f16_cublas` | V100, Colab T4, RTX 20xx | `sm_70`, `sm_75` | `64–96 KB` | `f16` | `cublas_f16_dequant_once` | `candle_cublas_f16` |
| `cpu_f32` | Apple Silicon (`M1–M4`), x86_64 / ARM64 CPU | — | — | `f32` | `cpu_twin` (pure Rust) | `cpu_twin` (pure Rust) |

---

### 1. Jetson Orin Nano / Orin NX / AGX Orin (`sm_87`, 8–64 GB Unified Tegra RAM)

- **Allocator requirement (8 GB boards):** On Tegra unified memory (`CU_DEVICE_ATTRIBUTE_INTEGRATED == 1`), CUDA's `cudaMallocAsync` memory pool is capped near `~2.5 GB` regardless of pool release thresholds, and an unbounded synchronous free list fragments variable-length language prefix buffers into `NvMap error 12` kernel OOMs. Run `bash brain/rt/jetson-sync-alloc.sh` once before `cargo build` (automatic in `pip install` via `hatch_build.py`) to enable the `256 MiB` bounded-LRU `cuMemAlloc` allocator ([`alloc_cache.rs`](../brain/rt/brain-rt/src/alloc_cache.rs), `CUDARC_CACHE_MAX_MB=256`).
- **Kernels:** Orin exposes `166,912 B` (`164 KB`) of opt-in dynamic shared memory per SM, running the 3-stage `cp.async` `w8a8_gemm4_bf16` (`113,664 B`, `13.59 ms/layer` at `M = 832`) and `BN=64` token-major `attn_bf16` (`164,864 B`) kernels at `323.4 ms` p50 / `327.8 ms` p99 (`n = 100`, 2-camera, `4,828 MiB` RAM).
- **CUDA toolkit > 13.4:** `hatch_build.py` automatically clamps `CUDARC_CUDA_VERSION=13.4` if `nvcc` reports a version newer than `cudarc 0.19.10`'s known feature set; if invoking `cargo build` manually on CUDA 13.5+, export `CUDARC_CUDA_VERSION=13.4`.
- **TensorRT SigLIP (`BRAIN_TRT_SIGLIP`):** Build with `--features cuda,trt` on Jetson Orin to enable TensorRT 10.3 FP16 SigLIP; non-`trt` builds explicitly refuse `BRAIN_TRT_SIGLIP` instead of silently ignoring it.

```bash
bash brain/rt/jetson-sync-alloc.sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path brain/rt/Cargo.toml --features cuda
./brain/rt/target/release/brain-rt --fast doctor --device cuda
```

### 2. Consumer GeForce RTX 30xx (`sm_86`), RTX 40xx (`sm_89`), RTX 50xx (`sm_120`), & Cloud L4 / L40S (`99 KB` Cap)

- **OS support:** Native Linux, Windows Subsystem for Linux (**WSL2**), and native **Windows** (`PowerShell` / MSVC with `CUDA_PATH` and automatic `os.add_dll_directory` CUDA DLL resolution).
- **Automatic `<= 99 KB` shared-memory routing:** Consumer Ampere/Ada/Blackwell SMs and datacenter Ada L4/L40S cap `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` at **`101,376 B` (`99 KB`)** — below the `111 KB` and `161 KB` Tegra/A100 kernels. `device::use_99k_kernel` queries each GPU's opt-in limit at launch and automatically dispatches:
  - `w8a8_gemm4_s2_bf16` (`75,776 B` / `74 KB`, 2-stage `cp.async` pipeline — **bit-identical `0.0` max diff** vs 3-stage).
  - `attn_k32_bf16` (`99,328 B` / `97 KB`, `BN=32` KV tile — **`<= 1` `bf16` ULP** vs `BN=64`).
  - Pass `--rtx-99k` (or `BRAIN_RTX_99K=1` / `rtx_99k=True`) on A100/Orin to force-test this exact path on larger-smem hardware; pass `BRAIN_RTX_99K=0` to disable override.
- **No `jetson-sync-alloc.sh` needed:** Discrete PCIe GPUs (`integrated_memory: false`) have full dedicated VRAM access through standard `cudaMallocAsync`. (`>= 8 GB` laptop/desktop VRAM recommended; entry-level `4 GB` / busy `6 GB` laptop GPUs fail fast in `< 5 ms` via `preflight_vram` before reading `4.1 GiB` of tensors, with instructions to free VRAM, run `--device cpu --dtype f32`, or set `BRAIN_SKIP_VRAM_CHECK=1`.)
- **Blackwell (`sm_120`) on CUDA 12.6:** All custom `.cu` files emit PTX (`--ptx`) using `sm_80` tensor-core instructions (`mma.sync.aligned.m16n8k32.s32.s8.s8.s32`, `mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32`, `cp.async`, `ldmatrix`). When `nvcc` predates `sm_120`, `build.rs` and `hatch_build.py` emit forward-compatible `sm_80` PTX that the NVIDIA driver JIT-compiles to native `sm_120` SASS at first launch. *(If invoking `cargo build` directly on an RTX 50xx with CUDA < 12.8, pass `CUDA_COMPUTE_CAP=80 cargo build ...` so upstream `candle-kernels` also emits `compute_80` PTX rather than `compute_120a`.)*

### 3. Datacenter Ampere A100 (`sm_80`), Hopper H100 / H200 (`sm_90`), & Blackwell B200 (`sm_100`)

- **Kernels:** `164 KB` (A100) and `228 KB` (H100 / B200) opt-in shared memory run the full 3-stage `w8a8_gemm4_bf16` (`111 KB`) and `BN=64` `attn_bf16` (`161 KB`) kernels via forward-compatible `sm_80` PTX JIT.
- **Multi-GPU (`"cuda:0"` .. `"cuda:7"`):** Both the CLI (`--device cuda:2`), C ABI (`anvil_rt_load(..., "cuda:2", ...)`), and Python SDK (`AnvilEngine(..., device="cuda:2")`) cache `CudaCaps` **per device ordinal**, so heterogeneous nodes (e.g., an A100 on `cuda:0` and an L4 on `cuda:1`) route each GPU independently.

### 4. Pre-Ampere GPUs — Volta V100 (`sm_70`) & Turing Colab T4 / RTX 20xx (`sm_75`)

- `cp.async`, `bf16` tensor cores, and `m16n8k32` `int8` `mma.sync` were introduced in Ampere (`sm_80`).
- When `compute_cap < 80`:
  - `device::supports_sm80_ptx` gates off all custom `sm_80+` PTX kernels (`w8a8`, `attn`, `glue`, `fused`, `w8_dequant`, `w8_gemm`).
  - `Pi05Config::dequant_all_once()` unpacks the `W8T` weights once at load time on CPU and transfers `FP16` tensors to the GPU, executing all matmuls through `candle` / `cuBLAS` `FP16` tensor cores.
  - `AnvilEngine(..., dtype="auto")` automatically selects `dtype="f16"` (`recommended_dtype == "f16"`); on the CLI, pass `--device cuda --dtype f16` (`>= 12 GB` VRAM recommended because dequantized VLM weights reside in `FP16`).

### 5. Apple Silicon (`M1–M4`) & x86_64 / ARM64 CPU Laptops (`cpu_f32`)

- Build without `--features cuda` (`cargo build --release --manifest-path brain/rt/Cargo.toml`) and run with `--device cpu --dtype f32` on macOS, Linux, or native Windows (`MSVC` / `PowerShell`).
- **8 GB / 16 GB laptop memory mode & Apple AMX BLAS:** On CPU, `Pi05Config::for_device` keeps SigLIP and the 2B PaliGemma VLM packed as `W8T` (`u8` + `f32` group scales) and unpacks only the 300M action expert once at load — holding peak memory footprint near **`~4.5 GB`** (`4.73 GB` RSS, `3.56 s` chunk on Apple Silicon AMX instead of `~12 GB` `f32`) while macOS builds link `Accelerate.framework` (`cblas_sgemm` on Apple Silicon AMX) out of the box. Set `BRAIN_CPU_DEQUANT_ALL=1` on high-RAM workstations to unpack all layers once at load.
- In Python, unified Linux wheels bundle both `libbrain_rt_cuda.so` and `libbrain_rt.so`: `_ffi.py` tries `libbrain_rt_cuda` first and falls back cleanly to pure-Rust `libbrain_rt` when `libcudart.so.12` is absent, and `AnvilEngine(..., device="auto")` falls back to `"cpu"` (`dtype="f32"`) if no physical CUDA GPU is attached.
