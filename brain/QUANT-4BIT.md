# 4-bit weights for Anvil-1: how much they cost (Oct 27)

**Verdict: plain 4-bit weights are too lossy for the language model and the action expert; not used.** The memory win is
real (Anvil's ~3.5 GB on the Jetson would drop to ~1.6-1.9 GB), but the accuracy loss is about the size of the
policy's own randomness, and it flips gripper commands early in the chunk (actions the robot executes).

## Method

`python -m brain_ref.w4_gate golden/local/libero_frames` (`py/src/brain_ref/w4_gate.py`). Stock LeRobot pi0.5 with the
LIBERO weights, full precision (f32, Mac CPU); each linear layer's weight rounded to n-bit integers with one scale per
`group` inputs per output row (symmetric round-to-nearest, the plain baseline; activations unchanged, as in a
weight-only kernel). Scored like `brain-rt eval`: |actions - stock| over the 7 real LIBERO action dims of the 50-step
chunk, on the 6 real LIBERO frames x 2 noise seeds (12 chunks). A "flip" is a chunk whose worst error is > 0.5: in
every case here it is the gripper (dim 6) switching open/closed.

## Results

| Weights | Mean error | vs today's 8-bit | Gripper flips (of 12) | Where |
|---|---|---|---|---|
| none (stock) | 0.0000003 | | 0 | |
| **8-bit SigLIP + VLM (Anvil today)** | **0.0021** | 1x | 1 | step 41 of 50 (the known borderline frame) |
| 4-bit SigLIP only | 0.0083 | 4x | 1 | step 48 |
| 4-bit expert only | 0.0152 | 7x | 2 | step 0 (the first action) |
| 4-bit VLM only | 0.0253 | 12x | 2 | step 41 |
| 4-bit SigLIP + VLM | 0.0293 | 14x | 3 | step 6 |
| 4-bit SigLIP + VLM, scale per 32 inputs | 0.0212 | 10x | 1 | step 0 |

Bars: stock pi0.5's own bf16 rounding error 0.0042 (base frames); stock's seed-to-seed spread on these frames 0.031 (the
policy's randomness; `results/trt_edge_llm_rtx3060_2026-10-26`). 4-bit VLM error (0.021-0.029) is 70-95% of that
spread; 8-bit (0.0021) is 7%.

## What it would buy, and what is left

- Memory: VLM 2.04 -> ~1.1 GB, expert 0.86 -> ~0.24 GB, SigLIP 0.43 -> ~0.23 GB (est.): ~1.7 GB freed.
- Speed: not automatically. On the Orin, NVIDIA's own int8 weight-in-the-loop kernel was slower than unpack + cuBLAS
  (670 vs 660 ms, `results/f16_jetson_2026-10-27/w8tl.txt`).
- Not tried (no training, so not ruled out by the sunk-cost rule): calibrated 4-bit (GPTQ / AWQ), typically 2-3x less
  error than plain rounding; 4-bit for SigLIP only (small win, ~0.2 GB); 8-bit action expert (0.86 -> 0.43 GB). Any of
  them would need this test, then LIBERO on the Jetson, before use.

## On the Jetson (Oct 27): same rounding through brain-rt (bf16, CUDA), LIBERO frames

`brain-rt eval --dir golden/local/libero_frames` with study weight files (`python -m brain_ref.w8 --study <arm>`: exact
n-bit levels in the W8T storage, so brain-rt runs them unchanged).

| Weights | Mean error vs stock f32 |
|---|---|
| Anvil today (8-bit VLM + SigLIP, bf16 expert) | 0.0038 |
| **8-bit action expert** | **0.0038** (no measurable change; 0.86 -> 0.43 GB) |
| 4-bit action expert | 0.0156 |
| 4-bit language model | 0.0271 |

LIBERO (100 episodes per arm, paired with the 91/100 TensorRT-SigLIP baseline): running (`jetson/libero_study.sh`).
