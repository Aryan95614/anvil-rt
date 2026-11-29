# AnvilBench Claims, Positioning & Multi-Model Evaluation Protocol

Authoritative reference for writing public copy, scorecards, PRs, or running future VLA / World Model comparisons on AnvilBench.

---

## 1. Non-Negotiable Scientific Claim Discipline

1. **NEVER call Anvil-1 "lossless" (unqualified).**
   - W8A8 quantization + 5 vs 10 denoise steps is *not* bit-identical (`80` Anvil-only wins vs `78` Stock-only wins across `1,390` completed non-B1K paired episodes; non-significant `-5.7 pp` dip on VLABench, `p = 0.18`).
   - **Use instead:** *"zero measurable accuracy loss"*, *"empirically lossless"*, or *"quantization without regret"* — always paired with the exact numbers:
     - **AnvilBench-Dev (1,000 vs 1,000, all 7 suites):** `+1.00 pp` (`60.58%` vs `59.70%`, 95% CI `[-0.88, +2.88]`, crash-inclusive McNemar `p = 0.348`).
     - **All 1,390 completed non-B1K paired episodes (Dev + Sealed):** `+0.14 pp` (`62.52%` vs `62.37%`, `80` vs `78` flips, `p = 0.94`), ruling out any average drop `> ~1.2 pp`.
     - **Always disclose the caveat:** VLABench shows `-5.7 pp` combined (`17.2%` vs `22.9%`, `p = 0.177`, driven by in-distribution 6-DoF IK precision `track_1`; Anvil-1 won unseen textures `track_6` `5–0`).
     - **Always disclose open gaps:** 400 Stock Sealed `libero` + `libero_pro` rows queued until rerun; BEHAVIOR-1K (`max_steps=1200`) is `0.0%` for both models (`0/196` vs `0/196`).

2. **Make "Sim Is a Regression Gate, Not a SOTA Trophy" Self-Evident.**
   - Never frame AnvilBench as a general-purpose robotics SOTA leaderboard.
   - Core premise (state plainly, never defensively):
     > *Simulation cannot prove a robot works in the real world—only physical deployment does. What 2,000 paired simulation rollouts **can** prove is whether compressing a 3B policy onto a \$249, 8 GB edge board silently breaks it before it ever touches a real arm.*
   - Highlight the `96% -> 24% -> 0%` generalization cliff shared identically by Stock `pi0.5` and Anvil-1 — exposing the plain-LIBERO illusion rather than hiding behind it.
   - Physical robot tasks always live on their own separate physical deployment scorecard alongside sim.

3. **Strict Hardware Telemetry Separation (ZERO Cloud-to-Edge Mixing).**
   - **Never** report datacenter GPU (A100/A40/4090) latency, peak RAM, wattage, or throughput as Jetson edge numbers.
   - Note that merged unified scorecards (`anvil1_*_paired_1000.json`) compute `max(peak_ram_mib)` across cloud OmniGibson + Jetson rows (`~35 GiB`) — always cite the **Jetson-only** hardware telemetry separately (`371.5 ms` steady p50, `7,485 MiB` peak RAM / 8 GB fit `True`, `8.35 W`, `0.060 Wh`/pass, `58.4 °C`, `171.8` successes/hr on LIBERO-family Dev).

---

## 2. Clean Two-Track Multi-Model Evaluation Protocol (Accuracy vs Edge Latency)

To compare new VLA / World Models (`SmolVLA`, `GR00T N1.7`, `OpenVLA-OFT`, `V-JEPA 2`, `DreamZero`, `pi05_drift`, etc.) cleanly **without** forcing heavy 3D simulators onto the 8 GB Jetson or contaminating Jetson latency with sim RAM pressure:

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
