# Jetson Orin Nano 8 GB — Pure Edge Hardware Gauntlet (2026-11-28 / 2026-11-29)

- **Host:** Physical 8 GB NVIDIA Jetson Orin Nano Super (`MAXN_SUPER`, `MemTotal = 7,607 MiB`, `sim_running = False`, JetPack 6 / CUDA 12.6)
- **Protocol:** `brain/anvilbench/jetson_edge_gauntlet.py` — isolated subprocess per model, live `tegrastats` power/thermal/RAM logging, OOM & swap-growth guard (`> 3,500 MiB`), and explicit Linux page-cache reclaim (`sync && echo 3 > /proc/sys/vm/drop_caches`) before and after every model.
- **Note on camera counts:** 2-camera LIBERO (`~560` prefix tokens) and 3-camera Base (`832` prefix tokens) are reported separately and never mixed.

## Hardware-Verified Results

| Model | Params | Status | Fits 8 GB | p50 (ms) | p99 (ms) | Peak RAM (MiB) | Peak Swap (MiB) | Power (W) | mJ / chunk | Peak Temp (°C) |
| :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Anvil-1 (W8A8 5-step, 2-cam LIBERO)** | 3.3B | `ok` | **YES** | **324.4** | 354.1 | **4,835** | 133 | 11.72 | **3,803** | 53.3 |
| **Anvil-1 (W8A8 10-step, 2-cam LIBERO)** | 3.3B | `ok` | **YES** | **395.6** | 421.2 | **4,833** | 132 | 12.47 | **4,934** | 55.1 |
| **Anvil-1 (W8A8 5-step, 3-cam Base)** | 3.3B | `ok` | **YES** | **431.9** | 451.6 | **4,886** | 132 | 13.08 | **5,648** | 57.9 |
| **X-VLA (LeRobot bf16, 2-cam)** | 0.9B | `ok` | **YES** | 539.1 | 542.5 | 5,747 | 139 | 8.95 | 4,827 | 55.4 |
| **SmolVLA (LeRobot bf16, 2-cam)** | 0.45B | `ok` | **YES** | 968.1 | 978.0 | 3,013 | 132 | 6.46 | 6,250 | 50.3 |
| **Stock `pi0.5` (PyTorch bf16 10-step)** | 3.3B | `oom_or_swap_killed` | **NO** | — *(81,000 ms SSD offload)* | — | 7,463 | 3,917 | 5.93 | — | 50.1 |
| **LingBot-VLA v2 (LeRobot bf16)** | 6.0B | `oom_or_swap_killed` | **NO** | — | — | 7,490 | 3,765 | 5.68 | — | 49.1 |

- **GPU `NvMap error 12` count:** `0` across all completed runs.
- **Key observation:** At 3.3B parameters (`3.7×` larger than X-VLA and `7.3×` larger than SmolVLA), Anvil-1 runs **`1.66×` faster than X-VLA** (`324.4 ms` vs `539.1 ms`) using **`912 MiB` less RAM** (`4,835` vs `5,747 MiB`), and **`2.98×` faster than SmolVLA** (`324.4 ms` vs `968.1 ms`) at **`1.64×` lower energy per chunk** (`3.80 J` vs `6.25 J`).
- **Loader-error entries excluded from OOM count:** `0xAnkitSingh/GR00T-N1.6-LIBERO` (`ValueError: Missing 'type' field in config.json`) and `lerobot/VLA-JEPA-LIBERO` (`ModuleNotFoundError: gymnasium` in the isolated inference venv) errored at Python loader startup before weight allocation and are therefore not counted as 8 GB OOMs.
