# Jetson Orin Nano 8 GB — Pure Edge Hardware Gauntlet (2026-11-28 / 2026-11-30)

- **Host:** Physical 8 GB NVIDIA Jetson Orin Nano Super (`MAXN_SUPER`, `MemTotal = 7,607 MiB`, `sim_running = False`, JetPack 6 / CUDA 12.6)
- **Raw artifacts:** Canonical Edge-Bench v2 JSONs (`6` fitting configs, `2026-11-30`) live in [`raw_v2/`](raw_v2/); full v1 pass + all 5 frontier OOM/swap-kill + 3 excluded config-error JSONs (`13` files) live in [`raw/`](raw/).
- **Protocol:** Isolated subprocess per model, live `tegrastats` power/thermal/RAM logging, OOM & swap-growth watchdog (`> 3,500 MiB` under stock LeRobot/PyTorch `from_pretrained()`), and explicit Linux page-cache reclaim (`sync && echo 3 > /proc/sys/vm/drop_caches`) before/after every model.
- **Canonical headline summary (`raw_v2/`):** `Anvil-1` 5-step 2-cam (`323.4 ms` p50 / `327.8 ms` p99, `n = 100`, `4,828 MiB`, `5.87 J` infer-only) is **`2.99×` faster** than `SmolVLA 0.45B` (`967.6 ms`, `7.48 J`, `1.27×` lower infer energy) and **`1.52×` faster** than clean 2-cam `X-VLA 0.9B` (`493.1 ms`, `6,373 MiB`, `9.76 J`, `1.66×` lower infer energy). At exact iso-10-step (`394.9 ms`), `Anvil-1` is **`2.45×` faster** than `SmolVLA` and **`1.25×` faster** than `X-VLA`; at exact iso-10-step 3-cam (`505.4 ms`), `Anvil-1` beats TensorRT 10.3 FP16 (`542–567 ms`) by `37–62 ms` in `~1.6 GB` less RAM.

## Canonical Edge-Bench v2 (`2026-11-30` — Clean 2-Cam X-VLA, `n=100` Headline Chunks, Inference-Only Power)

Re-measured on the same physical 8 GB Jetson Orin Nano Super (`MAXN_SUPER`, `MemTotal = 7,607 MiB`, `sim_running = False`, PR #556 bounded-LRU `brain-rt`) with four protocol upgrades: (1) `empty_camera_*` padding keys skipped for X-VLA (`live_cameras = 2`), (2) `n = 100` timed chunks on the headline 5-step 2-cam row, (3) `tegrastats` power segmented strictly to the active inference loop (`infer_mean_power_w` / `infer_energy_mj_per_chunk`), and (4) `anvil1_w8a8_10step_3cam` added for exact iso-step, iso-camera parity against TensorRT 10.3 FP16 (`542–567 ms`).

| Model | Params | Steps | Live Cams | Chunks | p50 (ms) | p99 (ms) | Peak RAM (MiB) | Infer Power (W) | Infer Energy (J/chunk) | err12 | Raw Artifact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Anvil-1 (`W8A8` 5-step, 2-cam, `n=100`) | 3.3B | 5 | 2 | 100 | **323.44** | 327.77 | 4,828 | 18.16 | **5.87** | 0 | [`raw_v2/anvil1_w8a8_5step_2cam.json`](raw_v2/anvil1_w8a8_5step_2cam.json) |
| Anvil-1 (`W8A8` 10-step, 2-cam) | 3.3B | 10 | 2 | 30 | **394.92** | 419.08 | 4,836 | 15.33 | **6.05** | 0 | [`raw_v2/anvil1_w8a8_10step_2cam.json`](raw_v2/anvil1_w8a8_10step_2cam.json) |
| Anvil-1 (`W8A8` 5-step, 3-cam) | 3.3B | 5 | 3 | 30 | **432.15** | 447.87 | 4,894 | 16.09 | **6.95** | 0 | [`raw_v2/anvil1_w8a8_5step_3cam.json`](raw_v2/anvil1_w8a8_5step_3cam.json) |
| Anvil-1 (`W8A8` 10-step, 3-cam, iso-TRT) | 3.3B | 10 | 3 | 30 | **505.39** | 510.21 | 4,890 | 16.38 | **8.28** | 0 | [`raw_v2/anvil1_w8a8_10step_3cam.json`](raw_v2/anvil1_w8a8_10step_3cam.json) |
| X-VLA (`LeRobot bf16`, clean 2-cam) | 0.9B | 10 | 2 | 30 | **493.12** | 495.69 | 6,373 | 19.80 | **9.76** | 0 | [`raw_v2/xvla_900m.json`](raw_v2/xvla_900m.json) |
| SmolVLA (`LeRobot bf16`, 2-cam) | 0.45B | 10 | 2 | 30 | **967.64** | 977.57 | 3,735 | 7.74 | **7.48** | 0 | [`raw_v2/smolvla_450m.json`](raw_v2/smolvla_450m.json) |

## Frontier `bf16` 8 GB Fit Gate (`raw/`, 5/5 OOM / Swap-Killed)

| Model | Params | Steps | Cams | Status | Fits 8 GB | Peak RAM (MiB) | Peak Swap (MiB) | Whole-Run Mean Power (W) | Peak Temp (°C) | Raw JSON |
| :--- | ---: | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| `vla_jepa` | 1.0B | default | 2-cam | `oom_or_swap_killed` | **NO** | 7,477 | 3,733 | 4.82 | 49.1 | [`vla_jepa.json`](raw/vla_jepa.json) |
| `cosmos3_edge` | 2.0B | default | 2-cam | `oom_or_swap_killed` | **NO** | 7,526 | 3,902 | 5.71 | 49.7 | [`cosmos3_edge.json`](raw/cosmos3_edge.json) |
| `pi0_libero` | 3.3B | 10-step (default) | 2-cam | `oom_or_swap_killed` | **NO** | 7,509 | 3,862 | 5.92 | 50.2 | [`pi0_libero.json`](raw/pi0_libero.json) |
| `stock_pi05_bf16` | 3.3B | 10-step (default) | 2-cam | `oom_or_swap_killed` | **NO** | 7,463 | 3,917 | 5.93 | 50.1 | [`stock_pi05_bf16.json`](raw/stock_pi05_bf16.json) |
| `lingbot_vla_v2_6b` | 6.0B | default | 3-cam | `oom_or_swap_killed` | **NO** | 7,490 | 3,765 | 5.67 | 49.1 | [`lingbot_vla_v2_6b.json`](raw/lingbot_vla_v2_6b.json) |

- **All 5/5 frontier `bf16` VLAs (`1B–6B`) exceed the 7,607 MiB unified RAM ceiling under stock LeRobot/PyTorch.**
- **Config/registry errors excluded from OOM count (`fits_8gb_jetson: null`):** [`groot_n16_3b.json`](raw/groot_n16_3b.json), [`molmoact2.json`](raw/molmoact2.json), and [`pi0_fast_libero.json`](raw/pi0_fast_libero.json) failed at Python config parsing (`1,244–1,416 MiB` RAM) before weight allocation and are never counted as 8 GB OOMs.
- **Historical Pass-1/2 archive (`raw/`):** The earlier `2026-11-28/29` `n = 30` whole-run-power JSONs (`anvil1_*`, `xvla_900m` with `empty_camera_0` padding, `smolvla_450m`) remain preserved unmodified in [`raw/`](raw/) for audit provenance; all public tables cite Edge-Bench v2 (`raw_v2/`).
