# AnvilBench v1.0 Baseline Results (2026-11-27 / 2026-11-28)

**Purpose:** Paired edge-deployment regression gate comparing **Anvil-1 Baseline** (`brain-rt` W8A8 `rotmix2`, 5 denoise steps — zero add-ons or fine-tunes yet) against **Stock `pi0.5`** (bf16, 10 denoise steps) on identical task instances across 7 public benchmarks.

## Headline Summary

| Split | Anvil-1 (W8A8 5-step) | Stock `pi0.5` (bf16 10-step) | Paired McNemar Δ |
| :--- | ---: | ---: | ---: |
| **AnvilBench-Dev (1,000 vs 1,000 — 7/7 suites complete)** | **60.58%** (604/997) | **59.70%** (594/995) | **`+1.00 pp`** (95% CI `-0.88..+2.88`, `p = 0.348`) |
| **AnvilBench Sealed (1,000 Anvil-1 · 600 Stock across 5/7 suites)** | **57.34%** (570/994) | **55.0%** *(on 5 completed suites)* | **Sealed − Dev gap: `-3.24 pp`** |
| **All 1,390 Completed Non-B1K Paired Episodes (Dev + Sealed)** | **62.52%** (869/1,390) | **62.37%** (867/1,390) | **`+0.14 pp`** (`80` vs `78` flips, `p = 0.94`) |

## Per-Suite Paired Breakdown

| Suite | Dev: Anvil-1 | Dev: Stock | Dev Δ | Sealed: Anvil-1 | Sealed: Stock | Sealed Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LIBERO (Plain)** | 96.0% (192/200) | 97.5% (195/200) | `-1.5 pp` | 95.5% (191/200) | *Queued (200)* | — |
| **LIBERO-PRO** | 59.0% (118/200) | 57.0% (114/200) | `+2.0 pp` | 56.6% (112/198) | *Queued (200)* | — |
| **LIBERO-Plus** | 88.0% (176/200) | 86.9% (172/198) | `+1.1 pp` | 83.5% (167/200) | 86.5% (173/200) | `-3.0 pp` |
| **RoboCasa365** | 21.0% (21/100) | 13.0% (13/100) | `+8.0 pp` (`p=0.039`) | 16.0% (16/100) | 19.0% (19/100) | `-3.0 pp` |
| **VLABench** | 19.2% (19/99) | 28.3% (28/99) | `-9.1 pp` | 14.3% (14/98) | 16.7% (16/96) | `-2.4 pp` |
| **RoboTwin 2.0** | 78.0% (78/100) | 72.0% (72/100) | `+6.0 pp` | 70.0% (70/100) | 65.0% (65/100) | `+5.0 pp` |
| **BEHAVIOR-1K** | 0.0% (0/98) | 0.0% (0/98) | `0.0 pp` | 0.0% (0/98) | 0.0% (0/98) | `0.0 pp` |

## Hardware Telemetry Boundary (Strict Separation)
- **Physical 8 GB Jetson Orin Nano Super** (1,200 LIBERO-family rollouts, live `tegrastats`): steady p50 **371.5 ms**, **171.8 successes/hr** (Dev LIBERO-family), peak RAM **7,485 MiB** (`<= 7,607 MiB`, 8 GB fit `True`), mean power **8.35 W**, **0.060 Wh/success**, peak **58.4 °C** (0 thermal throttles).
- **Cloud Simulation Hosts** (RTX 4090, A100 80 GB `sm_80` running exact same `brain-rt` W8A8 111 KB-smem kernel, and A40 48 GB for RoboTwin/OmniGibson): cloud RAM/latency are **never** reported as Jetson edge metrics. *(Note: the merged `anvil1_*_paired_1000.json/.md` files compute `max(peak_ram_mib)` across all merged rows, which reflects cloud OmniGibson RAM ~35 GiB rather than Jetson RAM.)*

## Provenance & Open Coverage Gap
- Raw per-episode JSONLs (4,000 total rows) and all 4 quantized `rotmix2` 8-bit checkpoints are archived in off-box object storage and synced locally outside git (`~/.cache/brain/anvilbench/`).
- **Known gap in Nov 27 snapshot (400 rows, subsequently closed in `2026-11-29-canonical-2000/`):** Stock held-out `libero` (200) and `libero_pro` (200) failed initial environment setup before downloading `LIBERO-Pro` and were completed in the canonical Nov 29 run.
