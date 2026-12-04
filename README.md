# anvil-rt

**Anvil-1** is a ground-up Rust + CUDA inference runtime for Physical Intelligence's 3.3B-parameter **`π0.5`** Vision-Language-Action (VLA) policy, engineered to run in **323.4 ms** p50 / **327.8 ms** p99 (2-camera, 5-step, `n = 100`) / **432.2 ms** (3-camera, 5-step) inside **4.8 GB** (`4,828 MiB`) of unified RAM on an 8 GB, \$249 **NVIDIA Jetson Orin Nano Super** (`sm_87`, JetPack 6 / CUDA 12.6) — **beating NVIDIA's `cuBLAS int8` per VLM layer** (`13.59 ms` vs `14.50 ms`, `−6.3%`, and `−28.5%` vs `cuBLAS bf16`), **~187×–250× faster** than stock PyTorch SSD offload (`81 s`, 3-cam 10-step), **2.45× faster** than `SmolVLA 0.45B` at iso-10-step (**2.99×** at equivalence-tested 5-step), **1.25× faster** than clean 2-cam `X-VLA 0.9B` at iso-10-step (**1.52×** at 5-step), and statistically equivalent to stock `bf16` across **1,936 completed paired rollouts** (`2,000`-case manifest; **TOST `±2 pp` equivalence `p = 0.0023`**, `88 vs 89` flips, `−0.05 pp`, McNemar `p = 1.000`; `1,740` non-B1K pairs `−0.06 pp`, TOST `p = 0.0055`).

**[Deep-Dive Essay (`Anvil-1`)](https://aryanlikestocode.com/writings/anvil-1)** · **[Benchmark Essay (`AnvilBench`)](https://aryanlikestocode.com/anvilbench)** · **[Pre-Rotated `W8T` Weights (`HF`)](https://huggingface.co/Aryan95614/pi05-libero-anvil-w8t)** · **[1-Click NVIDIA Brev Launchable (`L4`)](https://brev.nvidia.com/launchable/deploy?launchableID=env-3MqytKnPezgQ7l5qwHV8c8I1Il1)** · **[Colab Notebook](https://colab.research.google.com/github/Aryan95614/anvil-rt/blob/main/notebooks/anvil_rt_quickstart.ipynb)** · **[Modal Benchmark (`L4` + `A100`)](examples/modal_bench.py)** · **[CUDA Device Guide](docs/CUDA-DEVICES.md)**

<p align="center">
  <img src="assets/charts/speed_ladder.svg" alt="Anvil-1 Speed Ladder on 8 GB Jetson Orin Nano Super" width="100%">
</p>

This repository ships four integrated components:

1. **`brain/rt/` (`brain-rt` + `libbrain_rt`)** — Pure Rust (`candle`) + custom Ampere/Ada/Orin CUDA kernels (`w8a8.cu` `mma.sync` GEMM v4 beating NVIDIA `cuBLAS int8` at `13.59 ms` vs `14.50 ms` per VLM layer, fused 128-pt Sylvester Hadamard activation quantization, token-major 1-KV-head attention, fused adaptive RMSNorm + gated residual, CUDA-graphed flow denoising, bounded-LRU `NvMap` allocator, and hardware-matched `<= 99 KB` vs `164 KB` shared-memory auto-dispatch).
2. **`sdk/python/` & `include/anvil_rt.h`** — Zero-Python-overhead `ctypes` SDK (`pip install "git+https://github.com/Aryan95614/anvil-rt.git#subdirectory=sdk/python"`, `AnvilEngine`, drop-in `LeRobot` `AnvilPi05Policy`) and zero-dependency C99/C++ `extern "C"` ABI (`anvil_rt_infer_raw`) for ROS 2 and real-time control loops.
3. **`brain/anvilbench/` (`AnvilBench`)** — A 2,000-episode multi-suite VLA regression & equivalence gate (`1,000` public Dev + `1,000` held-out test episodes across 7 robotics benchmarks, with `400` LIBERO/LIBERO-PRO cases pinned ahead of time by SHA-256 hash `0b4f284c` + `sealed_guard.py`) plus an OOM-guarded **Jetson Orin Nano 8 GB Pure Edge Hardware Gauntlet**.
4. **`cuda-oxide-orin/`** — Standalone `no_std` Rust GPU kernels compiled to `sm_87` PTX 7.4 via NVIDIA's [`cuda-oxide`](https://github.com/NVIDIA/cuda-rust) on stock JetPack 6 (CUDA 12.6), matching `nvcc` within 1% (`1.113 ms` vs `1.102 ms`) and unlocking `ld.global.nc` automatically (`21.6 ms` vs `66.0 ms` plain C++).

---

## Quickstart (Zero-Python CLI, Python SDK, C/C++ ABI & Cloud Runners)

### 1. Two-Command Zero-Python Run (`RTX 30xx/40xx/50xx`, `Jetson Orin`, `L4`/`A100`, or `macOS`)

`build.rs` auto-detects your GPU's compute capability via `nvidia-smi` (`sm_86`, `sm_89`, `sm_80`, `sm_90`, `sm_120`, or `sm_87` fallback on Jetson Orin), and the repo includes a deterministic `597 KB` [`assets/sample_obs.safetensors`](assets/sample_obs.safetensors) fixture so you can verify end-to-end `50 × 32` action chunk inference without installing PyTorch or `lerobot`:

- **8 GB+ Consumer GeForce RTX 30xx / 40xx / 50xx (Linux / WSL2 / Windows) & Datacenter L4 (`<= 99 KB` dynamic smem):** automatically dispatches `w8a8_gemm4_s2_bf16` (`74 KB`, 2-stage, bit-identical) and `attn_k32_bf16` (`97 KB`, `BN=32`, `<= 1` `bf16` ULP), with `< 5 ms` VRAM preflight diagnostics on `4–6 GB` laptop GPUs. Force explicitly anytime with `--rtx-99k`.
- **Jetson Orin Nano (`sm_87`) & Datacenter A100 / H100 / B200 (`164–228 KB` dynamic smem):** dispatches 3-stage `w8a8_gemm4_bf16` (`111 KB`) and `attn_bf16` (`161 KB`, `BN=64`), with per-ordinal routing across `"cuda:0"`..`"cuda:7"`. *(On 8 GB Jetson Orin, run `bash brain/rt/jetson-sync-alloc.sh` once before building.)*
- **Apple Silicon (`Accelerate` AMX: `4.73 GB` RSS / `3.56s`), Windows / Linux CPU (`~4.5 GB` RAM), & Pre-Ampere T4 / V100:** CPU builds keep the 2B VLM packed as `W8T` (`--device cpu --dtype f32`, linked against macOS `Accelerate` on Apple Silicon so 8–16 GB MacBooks never swap); `< sm_80` GPUs auto-gate `sm_80` PTX onto `FP16` `cuBLAS` (`--dtype f16`). Full tier matrix: **[`docs/CUDA-DEVICES.md`](docs/CUDA-DEVICES.md)**.

```bash
# --- CUDA GPUs (RTX 30xx/40xx/50xx, L4, A100/H100, Jetson Orin) ---
# 1. Build native binary + libbrain_rt.{so,dylib,a} and inspect selected GPU tier (<5 ms, zero weights)
#    (Add `--features cuda,trt` on Jetson Orin when using the TensorRT SigLIP engine.)
cargo build --release --manifest-path brain/rt/Cargo.toml --features cuda
./brain/rt/target/release/brain-rt --fast doctor --device cuda

# 2. Download pre-rotated W8T weights (Aryan95614/pi05-libero-anvil-w8t) and run timed inference
hf download Aryan95614/pi05-libero-anvil-w8t --local-dir ./pi05-libero-anvil-w8t
./brain/rt/target/release/brain-rt --fast run \
  --weights ./pi05-libero-anvil-w8t \
  --obs assets/sample_obs.safetensors \
  --out /tmp/actions.json \
  --device cuda --dtype bf16 --repeat 20

# --- macOS (Apple Silicon Accelerate AMX) & CPU-only hosts ---
cargo build --release --manifest-path brain/rt/Cargo.toml
./brain/rt/target/release/brain-rt run \
  --weights ./pi05-libero-anvil-w8t \
  --obs assets/sample_obs.safetensors \
  --out /tmp/actions.json \
  --device cpu --dtype f32 --repeat 5
```

### 2. Python SDK (`sdk/python`) & `LeRobot` Policy Adapter

```bash
pip install "git+https://github.com/Aryan95614/anvil-rt.git#subdirectory=sdk/python"
```

Unified Linux release wheels bundle both `libbrain_rt_cuda.so` (`sm_80+` PTX) and `libbrain_rt.so` (pure-Rust CPU fallback), and installing from Git auto-compiles via Cargo (`hatch_build.py`), requiring only `numpy` and `huggingface-hub` at runtime:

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
# Run full Rust + AnvilBench (31 tests) + Python SDK (13 tests) suite on macOS, Linux, or Windows (no GPU required)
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
  │   • Custom mma.sync s8 GEMM v4 (13.59 ms / layer; 111 / 74 KB)     │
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

All measurements below were collected on a physical **8 GB NVIDIA Jetson Orin Nano Super** (`MemTotal = 7,607 MiB`, `MAXN_SUPER`, JetPack 6 / CUDA 12.6) with live `tegrastats` power/thermal logging and explicit Linux page-cache reclaim (`sync && echo 3 > /proc/sys/vm/drop_caches`) between models; all 13 raw `jetson_bench.json` artifacts are committed in [`scorecards/jetson-edge-gauntlet/raw/`](brain/anvilbench/scorecards/jetson-edge-gauntlet/raw/). Under stock LeRobot/PyTorch `from_pretrained()`, all **5/5** frontier `bf16` VLAs (`1B–6B`) exceed the 7,607 MiB unified memory ceiling:

| Model / Runtime | Params | Steps | Cams | Fits 8 GB | p50 (ms) | p99 (ms) | Peak RAM (MiB) | Infer Power (W) | Infer Energy / Chunk | Notes |
| :--- | ---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Anvil-1 (`W8A8`, TRT SigLIP)** | 3.3B | 5-step | 2-cam | **YES** | **323.4** | **327.8** | **4,828** | 18.16 | **5.87 J** | `--fast` (`n=100` chunks, `0` err12, `~2.7 GiB` free; [`raw_v2`](brain/anvilbench/scorecards/jetson-edge-gauntlet/raw_v2/anvil1_w8a8_5step_2cam.json)) |
| **Anvil-1 (`W8A8`, TRT SigLIP)** | 3.3B | 10-step | 2-cam | **YES** | **394.9** | 419.1 | **4,836** | 15.33 | **6.05 J** | Iso-10-step (`2.45×` vs SmolVLA, `1.25×` vs X-VLA), `0` err12 ([`raw_v2`](brain/anvilbench/scorecards/jetson-edge-gauntlet/raw_v2/anvil1_w8a8_10step_2cam.json)) |
| **Anvil-1 (`W8A8`, TRT SigLIP)** | 3.3B | 5-step | 3-cam | **YES** | **432.2** | 447.9 | **4,894** | 16.09 | **6.95 J** | 3-cam base obs, stays below `< 500 ms` RTC bound ([`raw_v2`](brain/anvilbench/scorecards/jetson-edge-gauntlet/raw_v2/anvil1_w8a8_5step_3cam.json)) |
| **Anvil-1 (`W8A8`, TRT SigLIP)** | 3.3B | 10-step | 3-cam | **YES** | **505.4** | 510.2 | **4,890** | 16.38 | **8.28 J** | Exact iso-step, iso-cam match vs TensorRT 10.3 (`−37` to `−62 ms`, `~1.6 GB` less RAM; [`raw_v2`](brain/anvilbench/scorecards/jetson-edge-gauntlet/raw_v2/anvil1_w8a8_10step_3cam.json)) |
| X-VLA (LeRobot bf16) | 0.9B | 10-step | 2-cam | **YES** | 493.1 | 495.7 | 6,373 | 19.80 | 9.76 J | Clean 2-cam (`empty_camera_0` skipped): `1.25×` slower iso-10-step (`1.52×` vs 5-step), `1.66×` higher infer energy, `+1,545 MiB` RAM ([`raw_v2`](brain/anvilbench/scorecards/jetson-edge-gauntlet/raw_v2/xvla_900m.json)) |
| SmolVLA (LeRobot bf16) | 0.45B | 10-step | 2-cam | **YES** | 967.6 | 977.6 | 3,735 | 7.74 | 7.48 J | `2.45×` slower iso-10-step (`2.99×` vs 5-step), `1.27×` higher infer energy ([`raw_v2`](brain/anvilbench/scorecards/jetson-edge-gauntlet/raw_v2/smolvla_450m.json)) |
| TensorRT 10.3 FP16 (per-layer) | 3.3B | 10-step | 3-cam | **YES*** | 542–567 | — | ~6,500 | — | — | Leaves `< 1.1 GB` free ([audit](brain/TENSORRT-AUDIT.md)) |
| VLA-JEPA (LeRobot bf16) | 1.0B | default | 2-cam | **NO** | — | — | 7,477 *(+3,733 swap)* | 4.82* | — | Swap-killed (`>3,500 MiB` growth; [`raw`](brain/anvilbench/scorecards/jetson-edge-gauntlet/raw/vla_jepa.json)) |
| NVIDIA Cosmos 3 Edge (bf16) | 2.0B | default | 2-cam | **NO** | — | — | 7,526 *(+3,902 swap)* | 5.71* | — | Swap-killed (`>3,500 MiB` growth; [`raw`](brain/anvilbench/scorecards/jetson-edge-gauntlet/raw/cosmos3_edge.json)) |
| Stock `π0` (PyTorch bf16) | 3.3B | 10-step | 2-cam | **NO** | — | — | 7,509 *(+3,862 swap)* | 5.92* | — | Swap-killed (`>3,500 MiB` growth; [`raw`](brain/anvilbench/scorecards/jetson-edge-gauntlet/raw/pi0_libero.json)) |
| Stock `π0.5` (PyTorch bf16) | 3.3B | 10-step | 2-cam | **NO** | *81,000** | — | 7,463 *(+3,917 swap)* | 5.93* | — | Swap-killed (`3.83 GiB` swap); `*81 s` median on 3-cam SSD offload |
| LingBot-VLA v2 (LeRobot bf16) | 6.0B | default | 3-cam | **NO** | — | — | 7,490 *(+3,765 swap)* | 5.68* | — | Swap-killed (`3.68 GiB` swap; [`raw`](brain/anvilbench/scorecards/jetson-edge-gauntlet/raw/lingbot_vla_v2_6b.json)) |

*Note: Power/energy in the top 6 rows (`raw_v2/`) are segmented strictly to the active inference loop (`infer_mean_power_w × p50_ms`); OOM rows (`*`) report whole-process mean power before swap-kill. Both v1 (`raw/`, 13 files) and v2 (`raw_v2/`, 6 files) raw JSONs are committed in [`scorecards/jetson-edge-gauntlet/`](brain/anvilbench/scorecards/jetson-edge-gauntlet/README.md).*

**Tegra `NvMap error 12` root cause & fix (`PR #556`, [`alloc_cache.rs`](brain/rt/brain-rt/src/alloc_cache.rs)):** Across our pre-fix 600-episode co-hosted Dev LIBERO-family run on the board (`1,200` Dev + Sealed Jetson LIBERO-family rollouts total at `371.5 ms` steady p50 / `7,485 MiB` peak RAM), an unbounded exact-size free list retained stale prefix buffers across variable-length prompts until `cuMemAlloc_v2` hit kernel OOM (`80,662` Dev `NvMap error 12` log lines, `3,885 MiB` swap, `2,826.4 ms` pooled p99). Capping ordinary (`pool == 0`) cached free blocks (`CUDARC_CACHE_MAX_MB=256`, while keeping `pool != 0` CUDA-graph scratch pinned) eliminates unbounded free-list growth; pure-inference gauntlet runs log **`0` `NvMap` errors** (`323.4 ms` p50 / `327.8 ms` p99 over `n = 100` chunks, comfortably below Physical Intelligence's **`< 500 ms` Real-Time Chunking** `arXiv:2506.07339` horizon).

Full gauntlet report and protocol: [jetson-edge-gauntlet/README.md](brain/anvilbench/scorecards/jetson-edge-gauntlet/README.md) · [post-fix co-hosted 10/10 LIBERO](brain/anvilbench/scorecards/2026-11-30-cohosted-postfix-10ep/summary.md) · [SPEED-LADDER.md](brain/SPEED-LADDER.md) (`81,000 ms → 323.4 ms`, 26 measured steps).

---

## Fused Hadamard `W8A8` & Custom `mma.sync` GEMM v4 vs NVIDIA `cuBLAS`

<p align="center">
  <img src="assets/charts/hadamard_spinquant.svg" alt="Fused 128-pt Walsh-Hadamard W8A8 and Custom mma.sync GEMM v4" width="100%">
</p>

Hardware microbenchmarks (`brain/results/gemm_v4_2026-11-12/mma_peak.txt`) measure Orin Nano's `int8` `mma.sync.aligned.m16n8k32` ceiling at **32.2 TOPS** (`2.01×` bf16's `16.1 TFLOPS`). Naive per-token `int8` VLM quantization introduces `0.0081` mean action error on the 6-frame LIBERO reference grid (`0.0100` across all layers) due to outlier activation channels, while plain NVIDIA `cuBLAS int8` (`14.50 ms` per VLM layer at `M = 832`) cannot fuse per-128 group scales.

Following **SpinQuant** (Liu et al., ICLR 2025) and **QuaRot** (Ashkboos et al., NeurIPS 2024), `brain/rt/brain-rt/kernels/w8a8.cu` rotates every 128-element activation block by a normalized Sylvester Walsh-Hadamard butterfly (`H_128`, 7 stages: **2 inside each thread's registers + 5 across the warp via `__shfl_xor_sync`**) **directly inside the `RMSNorm` and `GeGLU` epilogues** (`0` extra HBM passes; combined rotation + per-128 group scales cut VLM activation quantization error **`5.7×`** from `0.0081` to **`0.0014`** mean / `8.3×` max on 6 real LIBERO frames, and `4.6×` across all layers `0.0100 → 0.0022`), paired with `w8a8_gemm4`:
- **13.59 ms per VLM layer** (`MAXN_SUPER`, `M = 832`, 7 GEMMs/layer; [`brain/results/gemm_v4_2026-11-12/`](brain/results/gemm_v4_2026-11-12/README.md)) vs `cuBLAS int8` **14.50 ms** (**`−6.3%` faster**) and `cuBLAS bf16` **19.00 ms** (**`−28.5%` faster**) — and **9.47 ms vs 9.96 ms (`−4.9%`)** at 2-cam `M = 560` — while applying per-128 group scales inline via shared memory and replacing `I2F` conversions with the `0x4B400000` IEEE-754 magic-bias trick. On-board Orin 7-cell Hadamard rotation JSONs: [`brain/results/w8a8_rotation_2026-11-30/`](brain/results/w8a8_rotation_2026-11-30/README.md).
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

**AnvilBench** (`brain/anvilbench/`) splits **2,000** episodes evenly into **1,000 public Dev** (`dev_manifest.csv`) and **1,000 held-out test episodes** (`.sealed/anvilbench_sealed.csv`, kept offline from tuning; the `400` held-out LIBERO and LIBERO-PRO cases were SHA-256 pinned ahead of time by `0b4f284c` in `manifest.sha256` + `sealed_guard.py`, and the remaining `600` slots were filled across the other 5 benchmarks) across 7 public benchmarks:

| Split / Cohort | Anvil-1 (`W8A8` 5-step) | Stock `π0.5` (`bf16` 10-step) | Paired Δ & Equivalence (`scorer.py`) |
| :--- | ---: | ---: | :--- |
| **Pooled All-7 Suites** (`n = 1,936` completed pairs) | **58.47%** (1,132/1,936) | **58.52%** (1,133/1,936) | **`−0.05 pp`** (`88 vs 89` flips, 95% CI `[−1.40, +1.30]`, McNemar `p = 1.000`, **TOST `±2 pp` `p = 0.0023`**) |
| **Pooled Non-B1K** (`n = 1,740` completed pairs) | **65.06%** (1,132/1,740) | **65.11%** (1,133/1,740) | **`−0.06 pp`** (`88 vs 89` flips, 95% CI `[−1.56, +1.44]`, McNemar `p = 1.000`, **TOST `±2 pp` `p = 0.0055`**) |
| **AnvilBench-Dev** (`n = 994` completed pairs) | **60.56%** (602/994) | **59.76%** (594/994) | **`+0.80 pp`** (`49 vs 41` flips, 95% CI `[−1.07, +2.67]`, McNemar `p = 0.461`) |
| **AnvilBench-Sealed** (`n = 942` completed pairs) | **56.26%** (530/942) | **57.22%** (539/942) | **`−0.96 pp`** (`39 vs 48` flips, 95% CI `[−2.90, +0.98]`, McNemar `p = 0.391`; Anvil-1 all-1,000 `57.34%`) |

**Per-suite paired breakdown (Dev / Sealed, completed pairs):**
- **LIBERO (Plain):** `96.0%` vs `97.5%` Dev · **`95.5%` vs `95.5%`** Sealed (`191/200` dead tie, `p = 1.000`)
- **LIBERO-Plus (visual/pose/language shift):** `88.0%` vs `86.9%` Dev · `83.5%` vs `86.5%` Sealed
- **LIBERO-PRO (object/position/task shift):** `59.0%` vs `57.0%` Dev · `48.0%` vs `50.0%` Sealed (`n = 150` paired; Anvil-1 full-200 `56.6%`, `40/50 = 80.0%` on Sealed `object` where Stock had 48 infra crashes; worst-case 48-row imputation still holds at `88 vs 97`, `p = 0.56`)
- **RoboTwin 2.0 (bimanual, 4-way Dev):** Anvil-1 **`78.0%`** vs Stock `π0.5` `72.0%` (`70.0%` vs `65.0%` Sealed) · ties 6B **LingBot-VLA v2** (`81.0%`, OOM on Jetson, `p = 0.678`) · beats **SmolVLA 0.45B** (`61.0%`, **`+17.0 pp`**, `22 vs 5`, **`p = 0.0015`**; [`robotwin_4way/`](brain/anvilbench/scorecards/2026-11-29-canonical-2000/robotwin_4way/))
- **LIBERO-PRO Multi-Model (Dev, `n = 151` matched):** Anvil-1 **`49.7%`** beats **NVIDIA Cosmos 3 Edge** (`43.0%`, **`+6.6 pp`**, `15 vs 5`, **`p = 0.0414`**, OOM on Jetson) and **Stock `π0`** (`12.6%`, `p < 0.0001`; [`libero_multimodel/`](brain/anvilbench/scorecards/2026-11-29-canonical-2000/libero_multimodel/))
- **RoboCasa365 (unseen kitchens):** `21.0%` vs `13.0%` Dev (`atomic_seen` `58.3%` vs `36.1%`, nominal `p = 0.039`; reverses on Sealed `16.0%` vs `19.0%`; `composite` `0%` for both)
- **VLABench (reasoning & 6-DoF IK):** `19.2%` vs `28.3%` Dev · `14.9%` vs `17.0%` Sealed *(zero of 25 sub-slices survive Holm-Bonferroni correction, `min adj. p = 0.56`; Sealed partial progress tied `36.7%` vs `36.1%`)*
- **BEHAVIOR-1K (`max_steps=1200`):** `0.0%` vs `0.0%` (`0/196` vs `0/196`, base checkpoint ceiling; excluded in `n = 1,740` co-primary cohort)

**Hardware telemetry separation:** Cloud GPU runs (`RTX 4090` / `A100` / `A40`, running Rust W8 SigLIP without `BRAIN_TRT_SIGLIP`) are used strictly for paired accuracy and McNemar/TOST statistics and are never mixed with Jetson Orin Nano hardware metrics. Pre-fix co-hosted Jetson LIBERO-family rollouts (`600` Dev + `600` Sealed = `1,200` total, TRT SigLIP, live `tegrastats`) measured `371.5 ms` steady p50, `7,485 MiB` peak RAM, `8.35 W` mean power, `0.060 Wh/success`, `58.4 °C` peak, and `0` thermal throttles (`80,662` `NvMap error 12` faults across the `600` Dev rollouts); post-fix bounded-LRU co-hosted verification (`CUDARC_CACHE_MAX_MB=64`, [`2026-11-30-cohosted-postfix-10ep`](brain/anvilbench/scorecards/2026-11-30-cohosted-postfix-10ep/summary.md)) completed **10/10 (`100%`, `0` crashes)** at `398.0 ms` p50, `8.57 W`, `55.25 °C`, cutting `gpu_alloc_errors` by **84%** (`21.1/ep`, `0` across steady-state episodes 1–4 of batch 0). Canonical SHA-256 ledger & scorecards: [2026-11-29-canonical-2000/](brain/anvilbench/scorecards/2026-11-29-canonical-2000/RUN_LEDGER.json) · [CLAIMS-AND-PROTOCOL.md](brain/anvilbench/CLAIMS-AND-PROTOCOL.md).

---

## Silicon Paper Trial: What Worked vs What Failed on Hardware

Every recent VLA/LLM acceleration technique was implemented on `sm_87` and judged against hardware wall-clock and the 2,000-episode gate:
- **Kept — `SpinQuant` (ICLR '25) & `QuaRot` (NeurIPS '24):** Block-128 Hadamard rotation (2 stages in thread registers + 5 via `__shfl_xor_sync`) fused into `RMSNorm`/`GeGLU` with per-128 group scales cut activation quantization error (`0.0081 → 0.0014` VLM, `5.7×` CPU f32 grid; `0.0029` LIBERO / `0.0059` Base mean L1 on-board `sm_87` in [`brain/results/w8a8_rotation_2026-11-30/`](brain/results/w8a8_rotation_2026-11-30/README.md)) with `0` extra HBM passes.
- **Kept — `Real-Time Chunking` (`arXiv:2506.07339`):** Sub-`500 ms` chunk latency (`323.4 ms` p50 / `327.8 ms` p99 2-cam `n = 100`; `432.2 ms` p50 / `447.9 ms` p99 3-cam) plus native `RtcMode::Inpaint` and `RtcMode::Trained` continuation (`pi05.rs`).
- **Rejected — `VLA-Cache` (NeurIPS '25, `arXiv:2502.02175`):** Whole-camera caching (`BRAIN_CAM_CACHE`) hit **`0%`** across closed-loop LIBERO chunks, and patch-level profiling (`brain_ref.token_reuse`) showed that while **`78–83%`** of patches stay still on a fixed camera, only **`1–4%`** stay still on the moving wrist camera alongside full-image SigLIP self-attention.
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
│   └── python/                        # Zero-Python-overhead ctypes SDK + LeRobot adapter
├── assets/
│   ├── sample_obs.safetensors         # 597 KB deterministic 2-cam observation fixture
│   └── charts/                        # Embedded benchmark & architecture SVGs
├── examples/
│   └── modal_bench.py                 # Modal cloud benchmark (Ada L4 99 KB vs Ampere A100 164 KB)
├── notebooks/
│   └── anvil_rt_quickstart.ipynb      # 1-click NVIDIA Brev (brev.nvidia.com) / Colab notebook
├── scripts/
│   ├── brev_setup.sh                  # NVIDIA Brev Launchable VM setup (pre-builds brain-rt + weights)
│   └── prepare_hf_weights.py          # Pre-rotated W8T (rotmix2) converter & private-by-default uploader
├── .github/workflows/                 # Multi-arch CI + unified CUDA/CPU release wheels
├── docs/
│   ├── CUDA-DEVICES.md                # 5-tier GPU/CPU routing guide (Orin, RTX 30/40/50xx, A100/H100/B200, T4)
│   └── ABLATIONS-AND-DEAD-ENDS.md     # 12 measured dead ends on sm_87
├── cuda-oxide-orin/                   # no_std Rust -> sm_87 PTX benchmarks vs nvcc
└── brain/
    ├── SPEED-LADDER.md                # 26-step latency log: 81,000 ms -> 323.4 ms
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

## Repository History Note

This public runtime (`anvil-rt`) was extracted from a larger private robotics repository to release the standalone inference engine, custom CUDA/`cuda-oxide` kernels, and `AnvilBench` evaluation suite cleanly. All development happened outside of academic and co-op hours; unrelated history was filtered during extraction, so the public history spans a shorter window than the underlying build. Every kernel, profiler trace, and benchmark artifact reflects iterative, hands-on engineering and hardware verification on a physical 8 GB Jetson Orin Nano.

## License

MIT — see [LICENSE](LICENSE).
