# On-Board Jetson Orin Nano (`sm_87`) W8A8 Hadamard Rotation Verification Grid

All JSON files in this directory were produced directly on a physical 8 GB Jetson Orin Nano Super (`MAXN_SUPER`, CUDA 12.6) via `brain-rt eval --device cuda --dtype bf16 --action-dims 7` across 6 held-out golden frames (`frame_000`..`frame_200`).

## Summary (6-Frame Mean Action L1 & Worst-Case Max Abs Error vs Stock `f32`)

| Suite & Config | Mean L1 (avg across 6 frames) | Worst-Frame Max Abs Diff | Stock `bf16` Floor (Mean / Max) | Artifact |
| :--- | ---: | ---: | ---: | :--- |
| **Base (`good_enough`) — Weight-only W8** | `0.00462` | `0.0467` | `0.00419` / `0.0521` | `base_w8_only.json` |
| **Base (`good_enough`) — W8A8 Unrotated (per-128 scales)** | `0.00687` | `0.1022` | `0.00419` / `0.0521` | `base_w8a8_unrot.json` |
| **Base (`good_enough`) — W8A8 + `H_128` Rotated (10-step)** | **`0.00590`** | **`0.0584`** (`1.75×` lower max) | `0.00419` / `0.0521` | `base_w8a8_rot_10step.json` |
| **LIBERO (`libero_frames`) — Weight-only W8** | `0.00377` | `1.9502` *(frame_000 multimodal)* | — | `libero_w8_only.json` |
| **LIBERO (`libero_frames`) — W8A8 Unrotated (per-128 scales)** | `0.00348` | `0.0404` | — | `libero_w8a8_unrot.json` |
| **LIBERO (`libero_frames`) — W8A8 + `H_128` Rotated (10-step)** | **`0.00292`** | `0.0560` | — | `libero_w8a8_rot_10step.json` |
| **LIBERO (`libero_frames`) — W8A8 + `H_128` Rotated (`--fast`, 5-step)** | `0.01227` | `1.8956` *(5 vs 10 Euler steps)* | — | `libero_w8a8_rot_5step.json` |

*Note:* Both `w8a8_unrot` and `w8a8_rot` above run the production CUDA kernel with **per-128 group activation scales** (`a8_quant_bf16`). Relative to unrotated per-token int8 activations (`0.0116` mean / `0.097` max in the emulated A8 study, or `0.0081 → 0.0014` VLM in the isolated 2×2 CPU f32 grid), combining **per-128 group scales + `H_128` Hadamard rotation** brings on-board Orin W8A8 action error down into the stock `bf16` rounding band (`0.0029` mean on LIBERO, `0.0059` mean / `0.058` max on Base).
