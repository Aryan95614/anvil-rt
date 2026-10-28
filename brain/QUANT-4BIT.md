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

LIBERO (`jetson/libero_study.sh`, paired with the 91/100 TensorRT-SigLIP baseline, `python -m brain_ref.quant_study`):

| Arm (owner's call Oct 27: language model only) | Episodes | Success | Base, same episodes | McNemar p |
|---|---|---|---|---|
| **4-bit language model** | 100 | **89** | 91 | 0.79 (6 vs 8) |
| 4-bit action expert (stopped: 4x the error, little extra memory) | 55 | 45 | 49 | 0.22 |

Expansion queued: base and 4-bit language model, 200 more paired episodes each on new start layouts (LIBERO picks
the layout from the episode index, so `libero_eval.offset_init_states` shifts it). 300 paired episodes resolve a ~5
point drop; 100 only ~10.

## Packed 4-bit language model in brain-rt (Oct 27)

The 4-bit study stored 4-bit values in 8-bit storage (same memory). Now it is real:
- `python -m brain_ref.w8 --pack4 <study_vlm4> <out>` packs the 126 language-model layers two weights per byte
  (`weight.q4t`, (in / 2, out); scales unchanged).
- brain-rt `QLinear::W4T` dequantizes them per call with `w4t_dequant_{bf16,f16}` (`kernels/w8_dequant.cu`).
- The weights are bit-identical to the study file: `tests/qlinear.rs` `packed_4bit_kernel_is_bit_identical` passes on
  the Jetson for bf16 and f16, and `brain-rt eval` error is the same to 5 digits.

Jetson, LIBERO weights, robot config (bf16 + TensorRT SigLIP + ltune), `jetson/lm4_bench.sh`, 3 alternating rounds
(`results/lm4_jetson_2026-10-27/bench.txt`):

| | Anvil today | 4-bit language model |
|---|---|---|
| Weight file | 4.38 GB | **3.39 GB** |
| RAM after load (`serve`, `used` delta) | 3846 MB | **2899 MB (-947)** |
| Peak RAM during a chunk | 4451-4460 MB | **3517-3527 MB (-930)** |
| Chunk (median of 10) | 531-544 ms | 526-536 ms (no clear difference: +-10 ms between runs) |
| Mean error vs stock f32 | 0.0039 | 0.0275 |

Side effect: LIBERO libero_10 tasks 0-1 ran out of memory (or thrashed at 4.8 s per step) beside the simulator with the
8-bit-storage study file; with the packed file they run at ~16 steps/s.

An earlier version of the bench reported equal peak RAM for both: its sampler was started before the previous row's
stop file was removed, so every later row reused the first row's peak. Fixed in `lm4_bench.sh`.

## Combinations on the Jetson (Oct 27)

`jetson/combo_bench.sh`, robot config, LIBERO weights. Error is the mean vs stock f32 (10 steps) on
golden/local/libero_frames. Results are in `results/combo_jetson_2026-10-27/bench.txt`.

| Combination | Chunk | Peak RAM (Anvil alone) | Peak RAM beside Gemma 4 (total) | Error |
|---|---|---|---|---|
| Anvil before today (8-bit language model) | 545 ms | 4458 MB | 6651 MB | 0.0039 |
| **4-bit language model** | 534 ms | 3538 MB | **5703 MB** | 0.0275 |
| 4-bit + 8 denoising steps | 493 ms | 3524 MB | | 0.0283 |
| **4-bit + 5 denoising steps** (pi0.7 uses 5) | **461 ms** | 3523 MB | **5725 MB** | **0.0292** |
| 4-bit + 8-bit action expert, dequantized at load | 541 ms | 3575 MB | | 0.0265 |
| 4-bit + 8-bit action expert kept 8-bit (`BRAIN_EXPERT_DEQUANT_ONCE=0`) | 654 ms | 3249 MB | | 0.0265 |
| 4-bit + 4 language-model layers unpacked | 509 ms | 4149 MB | | 0.0275 |
| 4-bit + 5 steps + 4 layers unpacked | 445 ms | 4152 MB | 6316 MB | 0.0292 |

- **5 denoising steps: -73 ms (-14%) for +0.0017 error.** LIBERO (`lm4s5`, 4-bit + 5 steps): **91/100 vs base 91/100 on the
  same episodes (6 vs 6, McNemar p = 1.0).** No measurable loss at 100 episodes (resolves about 10 points).
- **Correction:** brain-rt dequantizes the action expert to bf16 at load, so an 8-bit expert file saves disk, not RAM. The
  earlier "-0.43 GB" was wrong. Keeping it 8-bit in RAM saves 290 MB but costs +120 ms (180 dequantizes per chunk), so it is not worth it.
- **Unpacking language-model layers:** -25 ms for +610 MB. That spends the headroom the add-ons need, so it is off.
- **Robot headroom, measured:** the 4-bit language model beside Gemma 4 peaks at 5.70 of 7.61 GB, which leaves **~1.9 GB free**.
- **Open item:** after the runs, Gemma 4 answered "say ok" (max_tokens 5) with empty content. This was also seen on Oct 27 after
  the TensorRT run. It is likely the token budget being spent on thinking, but this is unverified.
