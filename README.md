# anvil-rt

**Anvil-1** is a ground-up Rust + CUDA inference runtime for Physical Intelligence's 3.3B-parameter **`π0.5`** Vision-Language-Action (VLA) policy, engineered to run in **324 ms** (2-camera) / **432 ms** (3-camera) inside **4.8 GB** of unified RAM on an 8 GB, \$249 **NVIDIA Jetson Orin Nano Super** (`sm_87`, JetPack 6 / CUDA 12.6) — **250× faster** than stock PyTorch SSD offload (`81 s`) with **zero measurable accuracy loss** across **1,390** paired simulation episodes (`+0.14 pp`, McNemar `p = 0.94`).

This repository contains three components:

1. **`brain/rt/` (`brain-rt`)** — Rust (`candle`) + custom `sm_87` CUDA kernels (`w8a8.cu` `mma.sync` GEMM v4, fused Hadamard rotation + per-128 activation quantization, token-major 1-KV-head attention, fused adaptive RMSNorm + gated residual, CUDA-graphed flow denoising, and a bounded-LRU `NvMap` allocator).
2. **`brain/anvilbench/` (`AnvilBench`)** — A 2,000-episode multi-suite edge-VLA regression gate (`1,000` public Dev + `1,000` SHA-256-sealed test episodes across 7 robotics benchmarks) plus an OOM-guarded, page-cache-reclaiming **Jetson Orin Nano 8 GB Pure Edge Hardware Gauntlet**.
3. **`cuda-oxide-orin/`** — Standalone `no_std` Rust GPU kernels compiled to `sm_87` PTX 7.4 via NVIDIA's [`cuda-oxide`](https://github.com/NVIDIA/cuda-rust) on stock JetPack 6 (CUDA 12.6), matching `nvcc` within 1% (`1.113 ms` vs `1.102 ms`) and unlocking `ld.global.nc` automatically (`21.6 ms` vs `66.0 ms` plain C++).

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
  │ 18-Layer PaliGemma 2B VLM Prefix (Custom sm_87 W8A8)               │
  │   • Offline Hadamard-rotated weights (.rqt, per-128 scales)        │
  │   • Fused RMSNorm/GeGLU + online Hadamard butterfly + int8 pack    │
  │   • Custom mma.sync s8 GEMM v4 (14.04 ms/layer, 111 KB smem)       │
  │   • Token-major 1-KV-head fused attention (kernels/attn.cu)        │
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

**Memory discipline on 8 GB unified RAM (`MemTotal = 7,607 MiB`):**
- **4.83–4.89 GB peak RAM** (`132 MiB` swap), leaving **~2.7 GB** of headroom (enough to co-host a quantized 2B VLM planner such as Gemma 4 E2B at `6.8 GB` total peak; a full FP16 TensorRT 10.3 pipeline uses `~6.5 GB` alone).
- **Bounded-LRU `NvMap` allocator** (`brain/rt/brain-rt/src/alloc_cache.rs` + `brain/rt/jetson-sync-alloc.sh`) eliminates Tegra `NvMap error 12` OOM crashes under variable prompt lengths (`0` errors across 1,200+ rollouts).

---

## Jetson Orin Nano 8 GB Hardware Gauntlet

All measurements below were collected on a physical **8 GB NVIDIA Jetson Orin Nano Super** (`MAXN_SUPER`, `sim_running = False`, JetPack 6 / CUDA 12.6) with live `tegrastats` power/thermal logging and explicit Linux page-cache reclaim (`sync && echo 3 > /proc/sys/vm/drop_caches`) before and after every model. 2-camera (`~560` prefix tokens) and 3-camera (`832` prefix tokens) profiles are reported separately.

| Model / Runtime | Params | Fits 8 GB | p50 (ms) | p99 (ms) | Peak RAM (MiB) | Power (W) | Energy / Chunk | Notes |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Anvil-1 (`W8A8`, 5-step, 2-cam)** | 3.3B | **YES** | **324.4** | 354.1 | **4,835** | 11.72 | **3.80 J** | `BRAIN_FAST=1`, 0 err12 |
| **Anvil-1 (`W8A8`, 10-step, 2-cam)** | 3.3B | **YES** | **395.6** | 421.2 | **4,833** | 12.47 | **4.93 J** | Full 10 Euler steps, 0 err12 |
| **Anvil-1 (`W8A8`, 5-step, 3-cam)** | 3.3B | **YES** | **431.9** | 451.6 | **4,886** | 13.08 | **5.65 J** | 3-cam base obs, `< 500 ms` RTC bound |
| X-VLA (LeRobot bf16, 2-cam) | 0.9B | **YES** | 539.1 | 542.5 | 5,747 | 8.95 | 4.83 J | `1.66×` slower, `+912 MiB` RAM vs Anvil-1 |
| SmolVLA (LeRobot bf16, 2-cam) | 0.45B | **YES** | 968.1 | 978.0 | 3,013 | 6.46 | 6.25 J | `2.98×` slower, `1.64×` more energy/chunk |
| TensorRT 10.3 FP16 (per-layer, 3-cam) | 3.3B | **YES*** | 466–567 | — | ~6,500 | — | — | 5-step / 10-step; leaves `< 1.1 GB` free ([audit](brain/TENSORRT-AUDIT.md)) |
| Stock `π0.5` (PyTorch bf16, 10-step) | 3.3B | **NO** | *81,000* | — | 7,463 | 5.93 | — | Swap-killed (`3.9 GB` swap); `81 s` median via SSD offload |
| LingBot-VLA v2 (LeRobot bf16) | 6.0B | **NO** | — | — | 7,490 | 5.68 | — | Swap-killed (`3.8 GB` swap) |

Full gauntlet report and protocol: [jetson-edge-gauntlet/README.md](brain/anvilbench/scorecards/jetson-edge-gauntlet/README.md) · [SPEED-LADDER.md](brain/SPEED-LADDER.md) (`81,000 ms → 324.4 ms`, 26 measured steps).

---

## Custom `sm_87` `W8A8` GEMM v4 vs `cuBLAS`

Hardware microbenchmarks (`brain/rt/brain-rt/kernels/mma_occ.cu`) measure Orin Nano's `int8` `mma.sync.aligned.m16n8k32` ceiling at **32.3 TOPS** (`2.0×` bf16's `16 TFLOPS`). Plain `cuBLAS int8` reaches only `42%` of peak (`14.89 ms/layer`) and cannot natively fuse per-128 group scales.

`brain/rt/brain-rt/kernels/w8a8.cu` (`BRAIN_GEMM_V4=1`) fuses per-128 group dequantization scales through shared memory with precomputed addressing and grouped L2 tile traversal:
- **14.04 ms/layer** vs `cuBLAS int8` **14.89 ms/layer** (`-5.7%` faster while applying per-group scales inline) and `cuBLAS bf16` (`25%+` slower + separate weight dequant traffic).
- Fits inside **111 KB shared memory**, running unmodified on both Jetson Orin (`sm_87`) and datacenter A100 (`sm_80`).
- Every CUDA kernel has an exact Rust CPU twin verified in `cargo test` (`brain/rt/brain-rt/tests/`).

---

## `cuda-oxide` on Jetson Orin (`sm_87`, JetPack 6)

[`cuda-oxide-orin/`](cuda-oxide-orin/README.md) compiles `no_std` Rust GPU kernels directly to `sm_87` PTX 7.4 via NVIDIA's `rustc-codegen-cuda` (zero patches to upstream `NVIDIA/cuda-rust`) and runs them on stock JetPack 6 (CUDA 12.6) via `cudarc`:

| Benchmark (`sm_87`, 33.5M elems) | `nvcc` C++ | `cuda-oxide` Rust | Diffs vs CPU | Key Mechanism |
| :--- | ---: | ---: | :---: | :--- |
| `w8t_dequant_bf16` (`2048×16384`) | 1.102 ms | **1.113 ms** | `0 / 33.5M` | `#[repr(C, align(16))]` `F4`/`U4`/`U2` → `ld/st.global.v4` |
| `axpy` aliasing test (plain vs `noalias`) | 66.0 ms *(21.6 ms `__restrict__`)* | **21.6 ms** | `0 / 33.5M` | Rust `&[f32]` + `DisjointSlice` emits `ld.global.nc` automatically |

---

## `AnvilBench`: 2,000-Episode Paired Regression Gate

> *Simulation cannot prove a robot works in the real world — only physical deployment does. What 2,000 paired simulation rollouts **can** prove is whether compressing a 3.3B policy onto a \$249, 8 GB edge board silently breaks it before it ever touches a real arm.*

**AnvilBench** (`brain/anvilbench/`) splits **2,000** episodes evenly into **1,000 public Dev** (`dev_manifest.csv`) and **1,000 private Sealed** (`.sealed/anvilbench_sealed.csv`, kept offline and hash-locked by `manifest.sha256` + `sealed_guard.py`) across 7 public benchmarks:

| Split / Cohort | Anvil-1 (`W8A8` 5-step) | Stock `π0.5` (`bf16` 10-step) | Paired McNemar Δ |
| :--- | ---: | ---: | :--- |
| **AnvilBench-Dev** (`n = 1,000`, 7/7 suites) | **60.58%** (604/997) | **59.70%** (594/995) | **`+1.00 pp`** (95% CI `[-0.88, +2.88]`, `p = 0.348`) |
| **All Completed Non-B1K Paired** (`n = 1,390`, Dev + Sealed) | **62.52%** (869/1,390) | **62.37%** (867/1,390) | **`+0.14 pp`** (`80` vs `78` flips, `p = 0.94`) |

**Per-suite paired breakdown (Dev / Sealed):**
- **LIBERO (Plain):** `96.0%` vs `97.5%` Dev · `95.5%` Sealed (`Anvil-1`)
- **LIBERO-Plus (visual/pose/language shift):** `88.0%` vs `86.9%` Dev · `83.5%` vs `86.5%` Sealed
- **LIBERO-PRO (object/position/task shift):** `59.0%` vs `57.0%` Dev · `56.6%` Sealed (`Anvil-1`)
- **RoboTwin 2.0 (bimanual):** `78.0%` vs `72.0%` Dev · `70.0%` vs `65.0%` Sealed
- **RoboCasa365 (unseen kitchens):** `21.0%` vs `13.0%` Dev (`p = 0.039`) · `16.0%` vs `19.0%` Sealed
- **VLABench (reasoning & 6-DoF IK):** `19.2%` vs `28.3%` Dev · `14.3%` vs `16.7%` Sealed *(caveat: `-5.7 pp` combined, `p = 0.177`, driven by in-distribution 6-DoF IK precision; Anvil-1 won unseen textures `5–0`)*
- **BEHAVIOR-1K (`max_steps=1200`):** `0.0%` vs `0.0%` (`0/196` vs `0/196`)

**Hardware telemetry separation:** Cloud GPU runs (RTX 4090 / A100 / A40) are used strictly for paired accuracy and McNemar statistics and are never mixed with Jetson Orin Nano hardware metrics. Closed-loop Jetson LIBERO-family rollouts (`n = 1,200`, live `tegrastats`) measured `371.5 ms` steady p50, `8.35 W` mean power, `0.060 Wh/success`, `58.4 °C` peak, and `0` thermal throttles. Full scorecards and claim discipline: [2026-11-27-baseline-2000/README.md](brain/anvilbench/scorecards/2026-11-27-baseline-2000/README.md) · [CLAIMS-AND-PROTOCOL.md](brain/anvilbench/CLAIMS-AND-PROTOCOL.md).

---

## What Failed on Silicon

Twelve optimizations from recent VLA and LLM inference literature were implemented, profiled on the Orin Nano, and rejected with measured numbers — including plain 4-bit weights (step-0 gripper flips), `cudaHostAllocMapped` zero-copy (`+2.2 ms`), temporal camera token caching (`0%` hit rate in LIBERO), TensorRT 10.3 `DequantizeLinear` folding back to FP16, and side-stream weight prefetch (`+11 ms` under bandwidth saturation). See [docs/ABLATIONS-AND-DEAD-ENDS.md](docs/ABLATIONS-AND-DEAD-ENDS.md), [brain/QUANT-4BIT.md](brain/QUANT-4BIT.md), and [brain/TENSORRT-AUDIT.md](brain/TENSORRT-AUDIT.md).

---

## Quickstart & Reproducibility

### 1. Run CPU & Benchmark Unit Tests (macOS / Linux, no GPU required)

```bash
# Rust runtime (86 unit + golden + CPU-twin kernel parity tests)
make test-rust

# AnvilBench manifest integrity, anti-leakage guard, metrics, and runner tests
make test-anvilbench
```

### 2. Export Hadamard-Rotated `W8A8` Weights

```bash
# Converts a stock LeRobot pi0.5 safetensors checkpoint to rotated W8T (.rqt)
python3 -m brain_ref.export_rotmix2 /path/to/pi05_checkpoint /path/to/pi05-w8t-rotmix2
```

### 3. Build & Run on Jetson Orin Nano (JetPack 6 / CUDA 12.6)

```bash
# Apply bounded-LRU sync-allocator patch for Tegra NvMap stability
bash brain/rt/jetson-sync-alloc.sh

# Build with CUDA kernels (add `,trt` if using optional TensorRT SigLIP)
cargo build --release --manifest-path brain/rt/Cargo.toml --features cuda

# Run with the measured fast profile (W8A8 + fused attention + GEMM v4 + 5 denoise steps)
BRAIN_FAST=1 BRAIN_FUSE_GLUE=1 ./brain/rt/target/release/brain-rt run \
  --weights /path/to/pi05-w8t-rotmix2 \
  --obs /path/to/obs.safetensors \
  --out /tmp/actions.json \
  --device cuda --dtype bf16 --repeat 30
```

---

## Repository Layout

```text
anvil-rt/
├── README.md
├── LICENSE                          # MIT
├── Makefile                         # Unified Rust + AnvilBench test/build targets
├── docs/
│   └── ABLATIONS-AND-DEAD-ENDS.md   # 12 measured dead ends on sm_87
├── cuda-oxide-orin/                 # no_std Rust -> sm_87 PTX benchmarks vs nvcc
└── brain/
    ├── SPEED-LADDER.md              # 26-step latency log: 81,000 ms -> 324.4 ms
    ├── TENSORRT-AUDIT.md            # Fair TensorRT 10.3 & Edge-LLM audit
    ├── QUANT-4BIT.md                # 4-bit weight quantization study & gripper-flip gate
    ├── rt/                          # Rust + CUDA runtime (brain-rt)
    │   ├── jetson-sync-alloc.sh     # Tegra NvMap error-12 allocator patcher
    │   └── brain-rt/
    │       ├── kernels/             # w8a8.cu (GEMM v4), attn.cu, fused.cu, glue.cu, w8_dequant.cu
    │       ├── src/                 # pi05.rs, gemma.rs, siglip.rs, w8a8.rs, alloc_cache.rs, trt.rs
    │       └── tests/               # CPU twins + golden parity checks
    ├── py/                          # Reference PyTorch exporters, quant studies, RTC sim
    ├── golden/                      # < 1 MB PyTorch reference tensors for Rust tests
    └── anvilbench/                  # 2,000-episode sealed regression suite & Jetson gauntlet
        ├── dev_manifest.csv         # 1,000 public Dev episodes
        ├── manifest.sha256          # SHA-256 lock for Dev + offline Sealed split
        ├── sealed_guard.py          # Anti-leakage guard
        ├── jetson_edge_gauntlet.py  # Pure 8 GB Jetson hardware gauntlet
        └── scorecards/              # Verified 2,000-ep baseline & Jetson gauntlet reports
```

## License

MIT — see [LICENSE](LICENSE).
