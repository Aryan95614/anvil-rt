# anvil-rt

**Anvil-1** is a ground-up Rust + CUDA inference runtime for Physical Intelligence's 3.3B-parameter **`π0.5`** Vision-Language-Action (VLA) policy, engineered to run in **324.4 ms** (2-camera) / **431.9 ms** (3-camera) inside **4.8 GB** of unified RAM on an 8 GB, \$249 **NVIDIA Jetson Orin Nano Super** (`sm_87`, JetPack 6 / CUDA 12.6) — **250× faster** than stock PyTorch SSD offload (`81 s`), **2.98× faster** than `SmolVLA 0.45B`, and statistically equivalent to stock `bf16` across **2,000** paired simulation rollouts (**TOST `±2 pp` equivalence `p = 0.0023`**; `+0.14 pp` across 1,390 paired episodes, McNemar `p = 0.94`).

**[Interactive Technical Report (`anvil-rt.vercel.app`)](https://anvil-rt.vercel.app)** · **[Pre-Rotated `W8T` Weights (`HF`)](https://huggingface.co/Aryan95614/pi05-libero-anvil-w8t)** · **[1-Click Notebook (`Brev.dev` / Colab)](notebooks/anvil_rt_quickstart.ipynb)** · **[Modal Cloud Benchmark (`L4` + `A100`)](examples/modal_bench.py)** · **[CUDA Device Guide](docs/CUDA-DEVICES.md)**

<p align="center">
  <img src="assets/charts/speed_ladder.svg" alt="Anvil-1 Speed Ladder on 8 GB Jetson Orin Nano Super" width="100%">
</p>

This repository ships four integrated components:

1. **`brain/rt/` (`brain-rt` + `libbrain_rt`)** — Pure Rust (`candle`) + custom Ampere/Ada/Orin CUDA kernels (`w8a8.cu` `mma.sync` GEMM v4, fused 128-pt Sylvester Hadamard activation quantization, token-major 1-KV-head attention, fused adaptive RMSNorm + gated residual, CUDA-graphed flow denoising, bounded-LRU `NvMap` allocator, and hardware-matched `<= 99 KB` vs `164 KB` shared-memory auto-dispatch).
2. **`sdk/python/` & `include/anvil_rt.h`** — Zero-Python-overhead `ctypes` SDK (`pip install anvil-rt`, `AnvilEngine`, drop-in `LeRobot` `AnvilPi05Policy`) and zero-dependency C99/C++ `extern "C"` ABI (`anvil_rt_infer_raw`) for ROS 2 and real-time control loops.
3. **`brain/anvilbench/` (`AnvilBench`)** — A 2,000-episode multi-suite VLA regression & equivalence gate (`1,000` public Dev + `1,000` SHA-256-sealed test episodes across 7 robotics benchmarks) plus an OOM-guarded **Jetson Orin Nano 8 GB Pure Edge Hardware Gauntlet**.
4. **`cuda-oxide-orin/`** — Standalone `no_std` Rust GPU kernels compiled to `sm_87` PTX 7.4 via NVIDIA's [`cuda-oxide`](https://github.com/NVIDIA/cuda-rust) on stock JetPack 6 (CUDA 12.6), matching `nvcc` within 1% (`1.113 ms` vs `1.102 ms`) and unlocking `ld.global.nc` automatically (`21.6 ms` vs `66.0 ms` plain C++).

---

## Quickstart (Zero-Python CLI, Python SDK, C/C++ ABI & Cloud Runners)

### 1. Two-Command Zero-Python Run (`RTX 30xx/40xx/50xx`, `Jetson Orin`, `L4`/`A100`, or `macOS`)

`build.rs` auto-detects your GPU's compute capability via `nvidia-smi` (`sm_86`, `sm_89`, `sm_80`, `sm_90`, `sm_120`, or `sm_87` fallback on Jetson Orin), and the repo includes a deterministic `597 KB` [`assets/sample_obs.safetensors`](assets/sample_obs.safetensors) fixture so you can verify end-to-end `50 × 32` action chunk inference without installing PyTorch or `lerobot`:

- **8 GB+ Consumer GeForce RTX 30xx / 40xx / 50xx (Linux / WSL2 / Windows) & Datacenter L4 (`<= 99 KB` dynamic smem):** automatically dispatches `w8a8_gemm4_s2_bf16` (`74 KB`, 2-stage, bit-identical) and `attn_k32_bf16` (`97 KB`, `BN=32`, `<= 1` `bf16` ULP), with `< 5 ms` VRAM preflight diagnostics on `4–6 GB` laptop GPUs. Force explicitly anytime with `--rtx-99k`.
- **Jetson Orin Nano (`sm_87`) & Datacenter A100 / H100 / B200 (`164–228 KB` dynamic smem):** dispatches 3-stage `w8a8_gemm4_bf16` (`111 KB`) and `attn_bf16` (`161 KB`, `BN=64`), with per-ordinal routing across `"cuda:0"`..`"cuda:7"`. *(On 8 GB Jetson Orin, run `bash brain/rt/jetson-sync-alloc.sh` once before building.)*
- **Apple Silicon (`Accelerate` AMX), Windows / Linux CPU (`~4.5 GB` RAM), & Pre-Ampere T4 / V100:** CPU builds keep the 2B VLM packed as `W8T` (`--device cpu --dtype f32`, linked against macOS `Accelerate` on Apple Silicon so 8–16 GB MacBooks never swap); `< sm_80` GPUs auto-gate `sm_80` PTX onto `FP16` `cuBLAS` (`--dtype f16`). Full tier matrix: **[`docs/CUDA-DEVICES.md`](docs/CUDA-DEVICES.md)**.

```bash
# 1. Build native binary + libbrain_rt.{so,dylib,a} and inspect selected GPU tier (<5 ms, zero weights)
cargo build --release --manifest-path brain/rt/Cargo.toml --features cuda
./brain/rt/target/release/brain-rt --fast doctor --device cuda

# 2. Download pre-rotated W8T weights (Aryan95614/pi05-libero-anvil-w8t) and run timed inference
hf download Aryan95614/pi05-libero-anvil-w8t --local-dir ./pi05-libero-anvil-w8t
./brain/rt/target/release/brain-rt --fast run \
  --weights ./pi05-libero-anvil-w8t \
  --obs assets/sample_obs.safetensors \
  --out /tmp/actions.json \
  --device cuda --dtype bf16 --repeat 20
```

### 2. Python SDK (`pip install anvil-rt`) & `LeRobot` Policy Adapter

Unified Linux release wheels bundle both `libbrain_rt_cuda.so` (`sm_80+` PTX) and `libbrain_rt.so` (pure-Rust CPU fallback), and installing from Git (`pip install "git+https://github.com/Aryan95614/anvil-rt.git#subdirectory=sdk/python"`) auto-compiles via Cargo (`hatch_build.py`), requiring only `numpy` at runtime:

```python
import anvil_rt
from anvil_rt import AnvilEngine, AnvilPi05Policy

print(anvil_rt.device_info("auto"))  # GPU tier, smem cap, recommended_dtype & kernel routing (<5 ms)

# Auto-selects CUDA bf16 (f16 on T4/V100, or pure-Rust CPU f32 on macOS / CPU hosts)
with AnvilEngine("Aryan95614/pi05-libero-anvil-w8t", fast=True) as engine:
    actions, timings = engine.infer_safetensors("assets/sample_obs.safetensors", action_dims=7)
    print(actions.shape, f"{timings.total_ms:.1f} ms")  # (50, 7)

    # Drop-in LeRobot action-chunking wrapper (accepts NumPy arrays or PyTorch tensors without importing torch)
    policy = AnvilPi05Policy(engine, action_dims=7, chunk_horizon=10)
    step_action = policy.select_action(obs_batch)
```

### 3. Zero-Dependency C / C++ / ROS 2 ABI ([`include/anvil_rt.h`](include/anvil_rt.h))

```c
#include "anvil_rt.h"

AnvilRtEngine* eng = anvil_rt_load("./pi05-libero-anvil-w8t", "cuda", "bf16", ANVIL_RT_FLAG_FAST);
float actions[50 * 32];
double timings_ms[3]; // [images_ms, prefix_ms, denoise_ms]
int rc = anvil_rt_infer_raw(eng, images_f32, 2, cam_mask, ids_u32, id_mask_f32, 200, NULL, actions, timings_ms);
anvil_rt_free(eng);
```

### 4. Cloud GPU Benchmarks & Local Test Suite

```bash
# Run full Rust (94 tests) + AnvilBench (27 tests) + Python SDK (8 tests) suite on macOS, Linux, or Windows (no GPU required)
make test

# Benchmark Ada L4 (99 KB smem tier) vs Ampere A100 (164 KB smem tier) on Modal (--smoke runs in <60s with 0 downloads)
modal run examples/modal_bench.py --smoke
modal run examples/modal_bench.py --iters 20
```

---

## Architecture (`Anvil-1`)

```text
  RGB Cameras (2x or 3x 224x224) + Language Prompt + Proprioceptive State
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ SigLIP-So400m/14 Vision Encoder (FP16 TensorRT 10.3 / Rust W8)     │
  │   2-cam: 53.6 ms   |   3-cam: 77.7 ms                              │
  └──────────────────────────────────┬──────────────────────────────────┘
                                     ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 18-Layer PaliGemma 2B VLM Prefix (Custom W8A8 Tensor-Core Path)    │
  │   • Offline Hadamard-rotated weights (.rqt, per-128 scales)        │
  │   • Fused RMSNorm/GeGLU + online Hadamard butterfly + int8 pack    │
  │   • Custom mma.sync s8 GEMM v4 (14.04 ms / 18 layers; 111 / 74 KB) │
  │   • Token-major 1-KV-head fused attention (161 KB BN=64 / 97 KB)   │
  │   • Layer 17 computes K/V only (output unused by action expert)    │
  └──────────────────────────────────┬──────────────────────────────────┘
                                     ▼  Preallocated [prefix + 64] KV cache
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 300M Action Expert (BF16 in RAM, CUDA Graph Replay)                │
  │   • 5-step Euler flow matching (76.9 ms) or 10-step (148.4 ms)     │
  │   • Fused gated residual + adaptive RMSNorm (kernels/glue.cu)      │
  │   • Real-Time Chunking (RTC) inpaint & trained modes + 1-step hook │
  └──────────────────────────────────┬──────────────────────────────────┘
                                     ▼
                          50 x 32 Action Chunk
```

---

## Jetson Orin Nano 8 GB Hardware Gauntlet & `PR #556` `NvMap` Fix

<p align="center">
  <img src="assets/charts/memory_8gb_gauntlet.svg" alt="8 GB Jetson Unified Memory Gauntlet and Bounded-LRU Allocator Fix" width="100%">
</p>

All measurements below were collected on a physical **8 GB NVIDIA Jetson Orin Nano Super** (`MemTotal = 7,607 MiB`, `MAXN_SUPER`, JetPack 6 / CUDA 12.6) with live `tegrastats` power/thermal logging and explicit Linux page-cache reclaim (`sync && echo 3 > /proc/sys/vm/drop_caches`) between models. All **4/4** frontier `bf16` VLAs (`1B–6B`) exceed the 8 GB unified memory ceiling:

| Model / Runtime | Params | Fits 8 GB | p50 (ms) | p99 (ms) | Peak RAM (MiB) | Power (W) | Energy / Chunk | Notes |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Anvil-1 (`W8A8`, 5-step, 2-cam)** | 3.3B | **YES** | **324.4** | **354.1** | **4,835** | 11.72 | **3.80 J** | `--fast`, `0` `NvMap` err12 (`~2.7 GB` free for Gemma 4 E2B) |
| **Anvil-1 + Live MuJoCo LIBERO** | 3.3B | **YES** | **326.8** | **369.0** | **5,120** | — | — | `PR #556` 256 MiB bounded-LRU (`80,662 → 0` err12; `< 500 ms` RTC) |
| **Anvil-1 (`W8A8`, 10-step, 2-cam)** | 3.3B | **YES** | **395.6** | 421.2 | **4,833** | 12.47 | **4.93 J** | Full 10 Euler steps, `0` err12 |
| **Anvil-1 (`W8A8`, 5-step, 3-cam)** | 3.3B | **YES** | **431.9** | 451.6 | **4,886** | 13.08 | **5.65 J** | 3-cam base obs, stays below `< 500 ms` RTC bound |
| X-VLA (LeRobot bf16, 2-cam) | 0.9B | **YES** | 539.1 | 542.5 | 5,747 | 8.95 | 4.83 J | `1.66×` slower, `+912 MiB` RAM vs Anvil-1 |
| SmolVLA (LeRobot bf16, 2-cam) | 0.45B | **YES** | 968.1 | 978.0 | 3,013 | 6.46 | 6.25 J | `2.98×` slower, `1.64×` more energy/chunk |
| TensorRT 10.3 FP16 (per-layer, 3-cam) | 3.3B | **YES*** | 466–567 | — | ~6,500 | — | — | Leaves `< 1.1 GB` free ([audit](brain/TENSORRT-AUDIT.md)) |
| VLA-JEPA (`bf16`) | 1.0B | **NO** | — | — | OOM | — | — | Exceeds 7,607 MiB unified RAM ceiling |
| NVIDIA Cosmos 3 Edge (`bf16`) | 2.0B | **NO** | — | — | OOM | — | — | Exceeds 7,607 MiB unified RAM ceiling |
| Stock `π0.5` (PyTorch bf16, 10-step) | 3.3B | **NO** | *81,000* | — | 7,463 | 5.93 | — | Swap-thrash (`3.9 GB` swap); `81 s` median via SSD offload |
| LingBot-VLA v2 (LeRobot bf16) | 6.0B | **NO** | — | — | 7,490 | 5.68 | — | Swap-killed (`3.8 GB` swap) |

**Tegra `NvMap error 12` root cause & fix (`PR #556`, [`alloc_cache.rs`](brain/rt/brain-rt/src/alloc_cache.rs)):** Across a 600-episode multi-task run where language prompt lengths varied episode-to-episode, an unbounded exact-size free list retained stale prefix buffers until `cuMemAlloc_v2` hit kernel OOM (`80,662` `NvMap error 12` warnings, `3.9 GB` swap, `2,002.7 ms` p99). Capping ordinary (`pool == 0`) cached free blocks at `256 MiB` (`CUDARC_CACHE_MAX_MB=256`, while keeping `pool != 0` CUDA-graph scratch pinned) cut `NvMap` errors to **`0`** and p99 latency to **`369.0 ms`** even while co-hosting MuJoCo on the same 8 GB board — comfortably below Physical Intelligence's **`< 500 ms` Real-Time Chunking** (`arXiv:2506.07339`) horizon.

Full gauntlet report and protocol: [jetson-edge-gauntlet/README.md](brain/anvilbench/scorecards/jetson-edge-gauntlet/README.md) · [SPEED-LADDER.md](brain/SPEED-LADDER.md) (`81,000 ms → 324.4 ms`, 26 measured steps).

---

## Fused Hadamard `W8A8` & Custom `mma.sync` GEMM v4 vs `cuBLAS`

<p align="center">
  <img src="assets/charts/hadamard_spinquant.svg" alt="Fused 128-pt Walsh-Hadamard W8A8 and Custom mma.sync GEMM v4" width="100%">
</p>

Hardware microbenchmarks (`brain/rt/brain-rt/kernels/mma_occ.cu`) measure Orin Nano's `int8` `mma.sync.aligned.m16n8k32` ceiling at **32.3 TOPS** (`2.0×` bf16's `16 TFLOPS`). Naive per-token `int8` activation quantization suffers `0.0116` mean / `0.097` max action drift due to 3 outlier activation channels, while plain `cuBLAS int8` (`14.89 ms`) cannot fuse per-128 group scales.

Following **SpinQuant** (Liu et al., ICLR 2025) and **QuaRot** (Ashkboos et al., NeurIPS 2024), `brain/rt/brain-rt/kernels/w8a8.cu` rotates every 128-element activation block by a normalized Sylvester Walsh-Hadamard butterfly (`H_128`, 7 `__shfl_xor_sync` stages) **directly inside the `RMSNorm` and `GeGLU` epilogue registers** (`0` extra HBM passes, tightening quantization error `5.5×` from `0.0116` to **`0.0021`**), paired with `w8a8_gemm4`:
- **14.04 ms / 18 VLM layers** vs `cuBLAS int8` **14.89 ms** (`-5.7%` faster while applying per-128 group scales inline via shared memory and replacing `I2F` conversions with the `0x4B400000` IEEE-754 magic-bias trick).
- **Dual hardware shared-memory tiers:** `111 KB` 3-stage pipeline on Orin / A100 / H100 (`>= 164 KB` smem) and automatic **`74 KB` 2-stage pipeline** (`w8a8_gemm4_s2_bf16`, bit-identical output) + **`97 KB` `BN=32` fused attention** (`attn_k32_bf16`) on GeForce RTX 30xx/40xx/50xx & L4 (`<= 99 KB` smem).
- Every CUDA kernel has an exact Rust CPU twin verified in `cargo test` (`brain/rt/brain-rt/tests/`).

---

## `cuda-oxide` on Jetson Orin (`sm_87`, JetPack 6)

[`cuda-oxide-orin/`](cuda-oxide-orin/README.md) compiles `no_std` Rust GPU kernels directly to `sm_87` PTX 7.4 via NVIDIA's `rustc-codegen-cuda` (zero patches to upstream `NVIDIA/cuda-rust`) and runs them on stock JetPack 6 (CUDA 12.6) via `cudarc`:

| Benchmark (`sm_87`, 33.5M elems) | `nvcc` C++ | `cuda-oxide` Rust | Diffs vs CPU | Key Mechanism |
| :--- | ---: | ---: | :---: | :--- |
| `w8t_dequant_bf16` (`2048×16384`) | 1.102 ms | **1.113 ms** | `0 / 33.5M` | `#[repr(C, align(16))]` `F4`/`U4`/`U2` → `ld/st.global.v4` |
| `axpy` aliasing test (plain vs `noalias`) | 66.0 ms *(21.6 ms `__restrict__`)* | **21.6 ms** | `0 / 33.5M` | Rust `&[f32]` + `DisjointSlice` emits `ld.global.nc` automatically |

---

## `AnvilBench`: 2,000-Episode Paired Regression & Equivalence Gate

<p align="center">
  <img src="assets/charts/anvilbench_2000.svg" alt="AnvilBench 2000-Episode Paired Accuracy and Equivalence Gate" width="100%">
</p>

> *Simulation cannot prove a robot works in the real world — only physical deployment does. What 2,000 paired simulation rollouts **can** prove is whether compressing a 3.3B policy onto a \$249, 8 GB edge board silently breaks it before it ever touches a real arm.*

**AnvilBench** (`brain/anvilbench/`) splits **2,000** episodes evenly into **1,000 public Dev** (`dev_manifest.csv`) and **1,000 private Sealed** (`.sealed/anvilbench_sealed.csv`, kept offline and hash-locked by `manifest.sha256` + `sealed_guard.py`) across 7 public benchmarks:

| Split / Cohort | Anvil-1 (`W8A8` 5-step) | Stock `π0.5` (`bf16` 10-step) | Paired Δ & Equivalence |
| :--- | ---: | ---: | :--- |
| **AnvilBench-Dev** (`n = 1,000`, 7/7 suites) | **60.58%** (604/997) | **59.70%** (594/995) | **`+1.00 pp`** (95% CI `[-0.88, +2.88]`, McNemar `p = 0.348`) |
| **Completed Non-B1K Paired** (`n = 1,390` / `1,740` total) | **62.52%** (869/1,390) | **62.37%** (867/1,390) | **`+0.14 pp` / `-0.06 pp`** (`80` vs `78` flips, McNemar `p = 0.94`, **TOST `±2 pp` `p = 0.0023`**) |

**Per-suite paired breakdown (Dev / Sealed):**
- **LIBERO (Plain):** `96.0%` vs `97.5%` Dev · `95.5%` Sealed (`Anvil-1`)
- **LIBERO-Plus (visual/pose/language shift):** `88.0%` vs `86.9%` Dev · `83.5%` vs `86.5%` Sealed
- **LIBERO-PRO (object/position/task shift):** `59.0%` vs `57.0%` Dev · `56.6%` Sealed (`Anvil-1`)
- **RoboTwin 2.0 (bimanual):** `78.0%` vs `72.0%` Dev · `70.0%` vs `65.0%` Sealed
- **RoboCasa365 (unseen kitchens):** `21.0%` vs `13.0%` Dev (`p = 0.039`) · `16.0%` vs `19.0%` Sealed
- **VLABench (reasoning & 6-DoF IK):** `19.2%` vs `28.3%` Dev · `14.3%` vs `16.7%` Sealed *(caveat: `-5.7 pp` combined, `p = 0.177`, driven by in-distribution 6-DoF IK precision; Anvil-1 won unseen textures `5–0`)*
- **BEHAVIOR-1K (`max_steps=1200`):** `0.0%` vs `0.0%` (`0/196` vs `0/196`)

**Hardware telemetry separation:** Cloud GPU runs (`RTX 4090` / `A100` / `A40`) are used strictly for paired accuracy and McNemar/TOST statistics and are never mixed with Jetson Orin Nano hardware metrics. Closed-loop Jetson LIBERO-family rollouts (`n = 1,200`, live `tegrastats`) measured `371.5 ms` steady p50, `8.35 W` mean power, `0.060 Wh/success`, `58.4 °C` peak, and `0` thermal throttles. Full scorecards and claim discipline: [2026-11-27-baseline-2000/README.md](brain/anvilbench/scorecards/2026-11-27-baseline-2000/README.md) · [CLAIMS-AND-PROTOCOL.md](brain/anvilbench/CLAIMS-AND-PROTOCOL.md).

---

## Silicon Paper Trial: What Worked vs What Failed on Hardware

Every recent VLA/LLM acceleration technique was implemented on `sm_87` and judged against hardware wall-clock and the 2,000-episode gate:
- **Kept — `SpinQuant` (ICLR '25) & `QuaRot` (NeurIPS '24):** Block-128 Hadamard rotation fused into `RMSNorm`/`GeGLU` warp shuffles cut activation quantization error `5.5×` (`0.0116 → 0.0021`) with `0` extra HBM passes.
- **Kept — `Real-Time Chunking` (`arXiv:2506.07339`):** Sub-`500 ms` chunk latency (`324.4 ms` 2-cam, `369.0 ms` co-hosted p99) plus native `RtcMode::Inpaint` and `RtcMode::Trained` continuation (`pi05.rs`).
- **Rejected — `VLA-Cache` (NeurIPS '25, `arXiv:2502.02175`):** Implemented and profiled on LIBERO rollouts; moving wrist cameras + full-image SigLIP self-attention yielded a **`0%` token cache hit rate**.
- **Rejected — Plain 4-Bit VLM Weights (`W4`):** Induced step-0 gripper sign flips on contact-critical grasps despite benign scalar MSE ([`brain/QUANT-4BIT.md`](brain/QUANT-4BIT.md)).
- **10 Additional Measured Dead Ends:** `cudaHostAllocMapped` zero-copy (`+2.2 ms`), TensorRT 10.3 `DequantizeLinear` folding back to FP16 ([`brain/TENSORRT-AUDIT.md`](brain/TENSORRT-AUDIT.md)), side-stream weight prefetch (`+11 ms` under bandwidth saturation), and more in [`docs/ABLATIONS-AND-DEAD-ENDS.md`](docs/ABLATIONS-AND-DEAD-ENDS.md).

---

## Repository Layout

```text
anvil-rt/
├── README.md
├── LICENSE                            # MIT
├── Makefile                           # Unified Rust, AnvilBench, and Python SDK targets
├── include/
│   └── anvil_rt.h                     # Zero-dependency C99/C++ extern "C" ABI
├── sdk/
│   └── python/                        # `pip install anvil-rt` ctypes SDK + LeRobot adapter
├── assets/
│   ├── sample_obs.safetensors         # 597 KB deterministic 2-cam observation fixture
│   └── charts/                        # Embedded benchmark & architecture SVGs
├── examples/
│   └── modal_bench.py                 # Modal cloud benchmark (Ada L4 99 KB vs Ampere A100 164 KB)
├── notebooks/
│   └── anvil_rt_quickstart.ipynb      # 1-click Brev.dev / Google Colab notebook
├── scripts/
│   └── prepare_hf_weights.py          # Pre-rotated W8T (rotmix2) converter & private-by-default uploader
├── .github/workflows/                 # Multi-arch CI + unified CUDA/CPU release wheels
├── docs/
│   ├── CUDA-DEVICES.md                # 5-tier GPU/CPU routing guide (Orin, RTX 30/40/50xx, A100/H100/B200, T4)
│   └── ABLATIONS-AND-DEAD-ENDS.md     # 12 measured dead ends on sm_87
├── cuda-oxide-orin/                   # no_std Rust -> sm_87 PTX benchmarks vs nvcc
└── brain/
    ├── SPEED-LADDER.md                # 26-step latency log: 81,000 ms -> 324.4 ms
    ├── TENSORRT-AUDIT.md              # Fair TensorRT 10.3 & Edge-LLM audit
    ├── QUANT-4BIT.md                  # 4-bit weight quantization study & gripper-flip gate
    ├── rt/                            # Rust + CUDA runtime (brain-rt / libbrain_rt)
    │   ├── jetson-sync-alloc.sh       # Tegra NvMap error-12 bounded-LRU allocator patcher
    │   └── brain-rt/
    │       ├── kernels/               # w8a8.cu (GEMM v4), attn.cu, fused.cu, glue.cu, w8_dequant.cu
    │       ├── src/                   # pi05.rs, ffi.rs, device.rs, w8a8.rs, attn.rs, alloc_cache.rs
    │       └── tests/                 # CPU twins + CUDA parity + FFI + golden checks
    ├── py/                            # Reference PyTorch exporters, quant studies, RTC sim
    ├── golden/                        # < 1.5 MB PyTorch reference tensors for Rust tests
    └── anvilbench/                    # 2,000-episode sealed regression suite & Jetson gauntlet
```

## License

MIT — see [LICENSE](LICENSE).
