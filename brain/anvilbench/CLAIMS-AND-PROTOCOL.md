# AnvilBench Claims, Positioning & Multi-Model Evaluation Protocol

Authoritative reference for writing public copy, scorecards, PRs, or running future VLA / World Model comparisons on AnvilBench.

---

## 1. Non-Negotiable Scientific Claim Discipline

1. **NEVER call Anvil-1 "lossless" (unqualified).**
   - W8A8 quantization + 5 vs 10 denoise steps is *not* bit-identical (`88` Anvil-only wins vs `89` Stock-only wins across `1,936` completed Dev + Sealed paired episodes; non-significant `-5.7 pp` dip on VLABench, `p = 0.18`).
   - **Use instead:** *"zero measurable accuracy loss"*, *"empirically lossless"*, or *"quantization without regret"* — always paired with the exact canonical numbers (Nov 29 run-of-record):
     - **Pooled All-7 Suites (Dev + Sealed, `n = 1,936` completed pairs):** `58.47%` vs `58.52%`, **`Δ = −0.05 pp`** (`95% CI [−1.40, +1.30]`, `88` vs `89` flips, exact McNemar **`p = 1.000`**; **TOST equivalence at `±2 pp`: `p = 0.0023`**; **677-cluster task bootstrap: `[−1.40, +1.30] pp`, design effect `0.99`**; macro-average across 7 suites **`+0.11 pp [−1.54, +1.77]`**, heterogeneity `p = 0.27`).
     - **Pooled Non-B1K (`n = 1,740` completed pairs, excluding 196 structural `0-0` B1K ties):** `65.06%` vs `65.11%`, **`Δ = −0.06 pp`** (`95% CI [−1.56, +1.44]`, `88` vs `89` flips, exact McNemar **`p = 1.000`**).
     - **AnvilBench-Dev (`n = 994` completed / `1,000` crash-inclusive):** `+0.80 pp` completed (`60.58%` vs `59.70%`, `49` vs `41`, `p = 0.461`); `+1.00 pp` crash-inclusive (`[-0.88, +2.88]`, `51` vs `41`, `p = 0.348`).
     - **AnvilBench-Sealed (`n = 942` completed pairs):** `56.26%` vs `57.22%`, `Δ = −0.96 pp` (`39` vs `48`, `p = 0.391`; Anvil-1 independent full-1000 completed rate `57.34%`, Sealed−Dev gap `−3.24 pp`; merged Stock independent `57.08%`).
     - **Missing-data sensitivity (48 `libero_pro:object` Stock Sealed infra crashes):** Anvil-1 passed `40/48` (`83.3%`) on those rows. Even under adversarial worst-case imputation (assuming Stock passed `48/48`), pooled parity holds at `88 vs 97` (`p = 0.56`, CI `[−1.80, +0.89]`); worst-case over all 64 unpaired episodes is `88 vs 107` (`p = 0.20`).
     - **Multiple-comparison control:** No individual slice survives Holm-Bonferroni correction across 25 slices (`min adj. p = 0.56`), including both RoboCasa `atomic_seen` Dev (`+22.2 pp` nominal `p = 0.039`, reverses on Sealed) and VLABench `track_1` pooled (`p = 0.023` nominal).
     - **Always disclose open ceilings & caveats:** BEHAVIOR-1K (`max_steps=1200`) is `0.0%` (`0/196` vs `0/196`) and RoboCasa composite tasks are `0.0%` (`0/128`) for both models (base `pi0.5` ceiling, not quantization loss). Always quote the `n = 1,740` non-B1K parity CI alongside `n = 1,936`. *(Note: the earlier Nov 27 `1,390`-pair `80 vs 78` figure predated Box 1's Stock Sealed LIBERO/PRO rerun and is superseded by the canonical Nov 29 `1,936 / 1,740`-pair run-of-record ledger.)*

2. **Make "Sim Is a Regression Gate, Not a SOTA Trophy" Self-Evident.**
   - Never frame AnvilBench as a general-purpose robotics SOTA leaderboard.
   - Core premise (state plainly, never defensively):
     > *Simulation cannot prove a robot works in the real world—only physical deployment does. What 2,000 paired simulation rollouts **can** prove is whether compressing a 3B policy onto a \$249, 8 GB edge board silently breaks it before it ever touches a real arm.*
   - Highlight the `96% -> 24% -> 0%` generalization cliff shared identically by Stock `pi0.5` and Anvil-1 — exposing the plain-LIBERO illusion rather than hiding behind it.
   - Physical robot tasks always live on their own separate physical deployment scorecard alongside sim.

3. **Strict Hardware Telemetry Separation (ZERO Cloud-to-Edge Mixing).**
   - **Never** report datacenter GPU (A100/A40/4090) latency, peak RAM, wattage, or throughput as Jetson edge numbers.
   - Note that merged unified scorecards (`anvil1_*_paired_1000.json`) compute `max(peak_ram_mib)` across cloud OmniGibson + Jetson rows (`~35 GiB`) — always cite **Jetson-only** hardware telemetry separately:
     - **Pure-inference Edge-Bench v2 (`scorecards/jetson-edge-gauntlet/raw_v2/`, `sim_running = False`, `MAXN_SUPER`):** `323.4 ms` p50 / `327.8 ms` p99 (`n = 100`, 2-cam 5-step, `4,828 MiB`, `18.16 W` / `5.87 J` infer-only, `0` NvMap err-12); `394.9 ms` (10-step 2-cam); `432.2 ms` (5-step 3-cam); `505.4 ms` (10-step 3-cam iso-TRT).
     - **Co-hosted MuJoCo LIBERO on Jetson:** Pre-fix (`n = 1,200`, TRT SigLIP) `371.5 ms` steady p50, `7,485 MiB` peak RAM, `8.35 W`, `0.060 Wh`/pass, `58.4 °C`, `80,662` NvMap err-12 across 600 Dev rollouts; post-fix PR #556 bounded-LRU (`CUDARC_CACHE_MAX_MB=64`, `scorecards/2026-11-30-cohosted-postfix-10ep/`) **10/10 (`100%`, `0` crashes)** at `398.0 ms` p50, `8.57 W`, `0.0616 Wh`/pass, `55.25 °C`, `7,488 MiB` peak RAM (Python+MuJoCo EGL itself uses `~2.6 GB`), `84%` reduction in alloc faults (`21.1/ep`, `0` in steady episodes 1–4).

---

## 2. Clean Two-Track Multi-Model Evaluation Protocol (Accuracy vs Edge Latency)

To compare new VLA / World Models (`SmolVLA`, `GR00T N1.7`, `OpenVLA-OFT`, `V-JEPA 2`, `DreamZero`, `pi05_drift`, etc.) cleanly **without** forcing heavy 3D simulators onto the 8 GB Jetson or contaminating Jetson latency with MuJoCo RAM pressure:

### Track A — Physical Jetson Orin Nano 8 GB (Pure Edge Hardware Bench, `$0`)
Run sequentially on the Jetson (`~/anvilbench/run_jetson_hw_bench.sh`) for **every** candidate model:
1. **Standardized pre-run reset:** `jetson drop-caches` + wait until board temperature `< 50 °C`.
2. **2-minute Pure Inference Bench (ZERO simulator overhead!):** Replay fixed, real observation frames (2-camera LIBERO + 3-camera RoboCasa/B1K) for 10 warmup + 100 timed chunks under live `tegrastats`.
   - Measures clean, apples-to-apples **real-robot-representative** latency (`p50 / p95 / p99 ms`), `peak_ram_mib`, `fits_8gb_jetson`, `mean_power_w`, `energy_wh_per_chunk`, `peak_temp_c`, and `gpu_alloc_errors`.
   - If a model OOMs or exceeds the real-time cutoff (e.g., `> 5,000 ms/chunk` swap thrash like Stock PyTorch `pi0.5` at `81,000 ms`), log `fits_8gb_jetson = False` + measured failure and advance automatically.
3. **Optional Closed-Loop Jetson LIBERO Verification:** For models that pass the 2-minute 8 GB fit test and are candidates for physical deployment, run sequential closed-loop LIBERO-family Dev rollouts overnight on the Jetson to verify real end-to-end edge parity.

### Track B — Cloud Sim Fleet (Paired Accuracy & McNemar ONLY)
Before spending `$1`, build a **Checkpoint × Suite Availability Matrix** so models are only evaluated on suites they have valid weights for (or explicitly claim zero-shot generalization on). Then rent each sim box **once** and loop models sequentially over the shared `ws://127.0.0.1:<port>` protocol (one ~80-line `serve_<model>_ws.py` adapter per model; mandatory 1-episode `status == "completed"` rehearsal before queuing):
- **Box 1 — RTX 4090 (`~$0.40/hr`):** LIBERO + LIBERO-PRO + LIBERO-Plus (`600` Dev + `600` Sealed) — universal cliff test (`~$0.80/model`).
- **Box 2 — A100 80 GB (`~$1.40/hr`):** VLABench + RoboCasa365 (`~$2.00/model`).
- **Box 3 — A40 48 GB (`~$0.60/hr`):** RoboTwin 2.0 (`~$0.60/model`) + optional 2×-sharded BEHAVIOR-1K (`~$4/model`, only for models supporting R1Pro whole-home).
- Every model writes to its own isolated directory (`runs/<model>_<split>_<suite>/`), archives results off-box, and is scored head-to-head against both `Stock pi0.5` and `Anvil-1` via `scorer.py`.

---

## 3. Jetson Unified RAM & Reclaimable Page-Cache Protocol (Mandatory)
On 8 GB unified-memory Tegra devices (`MemTotal = 7,607 MiB`), Linux aggressively retains downloaded weight files in **reclaimable page cache** (`Buffers + Cached + SReclaimable`, often `1,000–3,000+ MiB`). Although Linux *can* reclaim clean page cache under pressure, Tegra's `NvMap` GPU allocator can trigger `error 12` or push active pages into swap if reclaim lags behind a large CUDA allocation.

Therefore, every Jetson benchmark runner MUST:
1. **Measure & log reclaimable RAM before dropping:** Record `mem_free_before_mib`, `buff_cache_reclaimable_mib` (`Buffers + Cached + SReclaimable`), and `mem_available_before_mib` from `/proc/meminfo`.
2. **Explicitly relinquish reclaimable cache before AND after every model:** Run `sudo sync && echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null`, wait 2s, and record `mem_free_after_mib` + `reclaimed_mib` directly into each model's `jetson_bench.json` and the summary Markdown report.
3. **Never touch root `/` (`7.2 GB` free):** Store all HuggingFace caches (`HF_HOME=/ssd/anvilbench/hf_cache`), virtualenvs, and logs on `/ssd` (`55 GB` free), and purge each model's cached weights after its timing completes if `/ssd` free space dips below `15 GB`.
