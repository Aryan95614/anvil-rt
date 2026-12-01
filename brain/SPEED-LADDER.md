# pi0.5 on an 8 GB Jetson Orin Nano: the speed ladder (Oct 24, 2026)

One action chunk = 3 camera images + a 200-token prompt -> 50 future actions (10 denoising steps). All numbers measured
on the board (Jetson Orin Nano Super, MAXN_SUPER), same inputs and noise every time. Accuracy is against stock LeRobot
pi0.5 in full precision (f32); actions reach about 0.9.

| # | Step | Chunk time | Error vs stock (mean / max) | Lossless? |
|---|---|---|---|---|
| 0 | **Stock PyTorch pi0.5, measured end to end** (LeRobot, its bf16 mode, layers that do not fit offloaded to the SSD with accelerate) | **81 s** median (best 66 s, worst 103 s; 6 chunks, 2 sessions) | 0.0011 / 0.011 | — |
| — | Stock PyTorch, per-part estimate if it fitted in memory (bf16) | 2.13 s | (bf16 alone: max 0.006 / 0.008) | — |
| 1 | Our Rust + candle port, f32 (Mac CPU) | — | max 0.0000025 | yes: same model |
| 2 | 8-bit weights so it fits (one scale per 128 weights) | 7.04 s | 0.0016 / 0.037 | **the one lossy step** |
| 3 | Fused int8 -> bf16 dequantize kernel | 4.09 s | identical to step 2 (0.0 difference) | yes |
| 4 | Matmul without copying the weight; all cameras in one image batch | 2.48 s | 0.0016 / 0.049 (mean unchanged) | yes (bf16 rounding only) |
| 5 | Weights stored transposed (tiled transpose kernel) | 2.42 s | same math, new layout | yes |
| 6 | Fused RMSNorm, fused gelu x up | 2.23 s | kernels within one bf16 step; layer error unchanged | yes |
| 7 | Fused rotary + masked softmax; one-KV-head attention as one matmul | 1.51 s | 0.0016 / 0.053 (mean unchanged) | yes (bf16 rounding only) |
| 8 | Action expert kept unquantized (no extra memory) | 1.52 s | 0.0016 / 0.045 | improves accuracy |
| 9 | CUDA Graph replay of the denoising step | 1.48 s | bit-identical to step 8 | yes |
| 10 | 8-bit weights stored pre-transposed: dequantize is a streaming pass, no transpose | 1.29 s | bit-identical to step 9 | yes |
| 11 | Masked cameras and prompt padding dropped from the prefix (968 -> 800 tokens here) | 1.21 s | f32: exact (4e-6); bf16: 0.0051 / 0.074 on LIBERO frames (step 9: 0.0044 / 0.045) | yes (bf16 rounding only) |
| 12 | Fused bias / bias+gelu / bias+residual epilogues (candle's generic add ran at ~10 GB/s) | 1.10 s | bit-identical to step 11 | yes |
| 13 | 16-byte vectorized gelu x up and 8-bit dequantize | 1.077 s | bit-identical | yes |
| 14 | SigLIP attention as one tensor-core kernel (flash-style; no head split/merge copies) | 1.052 s | 0.0046 / 0.045 on LIBERO frames (stock bf16: 0.0042 / 0.052) | yes (more accurate than step 11) |
| 15 | That kernel without shared-memory bank conflicts, 16-byte loads | 1.013 s | bit-identical to step 14 | yes |
| 16 | One-KV-head attention token-major (RoPE writes (T,H,D); no transpose back), prefix and denoising | 0.995 s | bit-identical to step 15 | yes |
| 17 | Last VLM layer computes only keys/values (its output feeds nothing) | 0.965 s | bit-identical | yes |
| 18 | Action expert: adaptive RMSNorm in one kernel (was ~8 small f32 kernels), gated residual fused | 0.899 s | 0.0046 / 0.049 (stock bf16 0.0042 / 0.052) | yes (f32 sum order only) |
| 19 | Denoising keys/values in preallocated [prefix + 64] buffers: no per-step concat, attention length a multiple of 64 | **0.847 s** | 0.0046 / 0.047 | yes (masked padding, bf16 rounding only) |
| 20 | Borrowed from TensorRT's profile (nsys): rotary embedding one block per row (no per-element 64-bit division), attention softmax from registers (one read instead of three), vectorized residual add | **0.826 s** | 0.0046 / 0.047 | **bit-identical** actions to step 19 |
| 21 (opt-in) | Hybrid: SigLIP as a TensorRT 10.3 fp16 engine called from Rust on candle's stream (`--features trt`, `BRAIN_TRT_SIGLIP=<engine dir>`); only the engine for the camera count in use is loaded, plan memory-mapped | **0.744 s** (SigLIP 160 -> 78 ms) | 0.0053 / 0.045 (worst case better, mean worse) | **LIBERO 91 / 100** (stock 85, Rust build 88; p = 0.34 / 0.73): no loss. RAM +65 MB steady, +457 MB peak at load; beside Gemma 4 (memory-mapped) peak 6.79 / 7.61 GB, chunk 0.750 s (`jetson/trt/both_trt.sh`); 3 LIBERO tasks first ran out of GPU memory beside the simulator and passed on an idle board (logs kept) |
| 22 (opt-in) | Memory for speed: `BRAIN_VLM_DEQUANT_ONCE=N` keeps the first N VLM layers dequantized (bf16, +110 MB each) instead of dequantizing every chunk | N = 6: **-36 ms**; N = 18: **-81 ms** (0.755 s, +2 GB) | same | **bit-identical** actions. Measured beside Gemma 4 with TensorRT SigLIP (`jetson/trt/robot_config.sh`): N = 0 0.745 s at 6.88 / 7.61 GB peak; N = 4 0.734 s at 7.38 GB (too tight); N = 6 out of memory. So with the agent on board: N = 0 |

With two cameras (LIBERO, prefix 968 -> ~560 tokens) step 11 is 1.17 -> 0.93 s per chunk.

**Against stock PyTorch, measured (Oct 25):** same board, same input, same session: stock LeRobot pi0.5 takes
**66-103 s per chunk** (median 81 s; it only fits by swapping layers in from the SSD, and bigger GPU budgets
either thrash or crash), Anvil-1 took **1.21 s** then: **55x faster than stock's best run, 67x its median**; at step 19 (**0.847 s**) that is **78x / 96x**, at error
0.0017 / 0.045 vs stock's own bf16 0.0011 / 0.011 against full precision. `results/stock_pytorch_jetson_2026-10-25/`.

**Task success (LIBERO simulator, Oct 25):** LIBERO-fine-tuned pi0.5 (`lerobot/pi05_libero_finetuned`), stock LeRobot vs
ours (8-bit, Rust), same scenes and seeds, 100 episodes each: **85 / 100 vs 85 / 100**. LIBERO-Spatial 42 vs 45 / 50,
LIBERO-10 43 vs 40 / 50; every disagreement is a single episode either way (exact McNemar p = 0.25 per suite). No
measurable loss in task success. (Ours ran on CPU in f32 there, so this tests the 8-bit step; the GPU kernels differ
from it only by bf16 rounding.) **On the Jetson GPU build** (step 19: W8, bf16, all custom kernels, CUDA graphs), same
100 episodes: **88 / 100** vs stock's 85. LIBERO-Spatial 46 vs 42, LIBERO-10 42 vs 43; McNemar p = 0.29 and 1.0, so
no measurable difference either way. One task first hit a CUDA out-of-memory and was re-run (log kept).
`results/libero_jetson_2026-10-25/`.

**Against TensorRT 10.3, measured (Oct 25), per part at the same shapes:** TensorRT fp16 is faster on every part it
can build: SigLIP (3 images) 75.8 vs 159 ms, one VLM layer 20.6 vs 32.2 ms, one expert layer-step 0.80 vs 1.31 ms.
A single engine for the whole 18-layer VLM cannot be built on the board (killed out of memory, even with a capped
workspace), but per-layer engines can: **a full fp16 TensorRT pipeline fits on its own (~1 GB left) and runs a
3-camera chunk in 542-567 ms**, vs Anvil-1's 826 ms (744 ms with TensorRT SigLIP). So TensorRT end to end is
~1.4-1.5x faster here. Anvil-1's edge is memory: 8-bit weights leave room for Gemma 4 beside it, the fp16 pipeline
does not. Not yet measured: TensorRT with 8-bit weights, and NVIDIA's own pi0.5 port (TensorRT-Edge-LLM).
`TENSORRT-AUDIT.md`, `results/trt_fair_2026-10-25/`. `results/trt_jetson_2026-10-25/`.

**Where the time goes (nsys, one 3-camera chunk at step 19):** the matmuls run at about the GPU's peak (cuBLAS
`ampere_bf16_s16816gemm`, ~8.5 TFLOPS, 440 ms), like TensorRT's; the gap is around them: 8-bit weight dequantize 90 ms
(at memory bandwidth), and glue kernels at 9-23 GB/s (bias + GELU 32 ms, LayerNorm 18, softmax 17, rotary 16). Step 20
fixed the ones that could stay bit-identical. Tried and kept opt-in because they are not lossless: bias/GELU/residual
inside the matmul (cuBLASLt epilogue, `BRAIN_LT=1`, -16 ms, error 0.0050 / 0.049) and a faster LayerNorm
(`BRAIN_FAST_LAYERNORM=1`, about -13 ms, error 0.0052 / 0.057, past stock bf16's 0.052); both together 0.797 s at
0.0059 / 0.060. Tried, slower (kept opt-in for later): fused 8-bit matmul that turns int8 weights into mma fragments in registers
(TensorRT-LLM's weight-only idea; `BRAIN_W8_GEMM=2` 0.928 s, `=3` with no duplicated dequantize 0.870 s, vs 0.826 s);
correct (tests pass) but limited by shared-memory reads of the input tile and the per-element conversion. Matching
cuBLAS needs TensorRT-LLM's interleaved weight layout and fast int8->bf16 conversion: a real kernel project.
Tried, no effect: fat LTO + one codegen unit + `-C target-cpu=native` (826.5 vs 826.6 ms, actions identical; the
GPU is the bottleneck, not the CPU code). Tried and dropped: dequantizing the next layer on a second stream (+11 ms, +376 MB: the matmuls
already use the memory bandwidth).

**The point:** after making it fit (step 2), every speedup is lossless. The mean error stays at 0.0016 from 7.04 s down
to 1.48 s (4.8x), and each step is either bit-identical or differs only by bf16 rounding (checked against Rust CPU twins
and against stock PyTorch's own bf16 error: on one layer ours is 0.568 mean vs PyTorch's 0.638). The single lossy
decision is 8-bit weights, and it is what lets the model run on the board at all. Single camera: 1.26 s per chunk.

**Is it good enough? (real LIBERO frames, 6 frames x 8 seeds)** Our full Jetson stack vs stock f32: mean 0.0044, worst
0.045. Stock pi0.5 vs itself in its own bf16 mode: mean 0.0042, worst 0.052. Stock vs itself with a different noise
seed: mean 0.22, worst 1.48. So our error is the size of stock's own bf16 rounding and 50x smaller than the policy's
own randomness. (Fidelity to stock, not task success: that is the LIBERO simulator test, next.)

How to defend each number: every kernel has a CPU twin and a test (`brain/rt/brain-rt/tests/`); the end-to-end checks
compare against stock LeRobot outputs saved from Python (`brain/py/src/brain_ref/dump_e2e.py`); full log in
`brain/BENCH-JETSON-2026-10-24.md`.

## Nov 1: int8 tensor cores (W8A8): step 23, opt-in

Aryan asked for the Jetson's int8 tensor cores the way the M5's neural accelerators were used. Measured on the board
(`MAXN_SUPER`, [`results/gemm_v4_2026-11-12/`](results/gemm_v4_2026-11-12/README.md)): int8 mma peak **32.2 TOPS = 2.01x bf16** (16.1 TFLOPS); cuBLAS int8 runs at **14.50 ms** per 7-GEMM VLM layer (`M = 832`, 38% of the 5.67 ms int8 theoretical peak) vs cuBLAS bf16 **19.00 ms** per layer. The accuracy-passing W8A8 configuration (Oct 25: rotated
weights + per-128 activation scales, 0.0055 / 0.038 emulated; verified on-board in [`results/w8a8_rotation_2026-11-30/`](results/w8a8_rotation_2026-11-30/README.md)) needs group scales on both operands, so it needs our own
kernel: `kernels/w8a8.cu` (rotation + quantization fused into one pass, mma.sync s8 GEMM with per-group int32 -> f32
fold, exact against a CPU reference; `w8a8.rs`, `QLinear::W8A8`, `BRAIN_W8A8=1`). Across the 4-shape harness sum (`119.5 G` ops, peak `3.70 ms`), v1 took 12.7 ms vs 13.0 ms bf16 (cuBLAS int8 10.5 ms); with GEMM v4 (`M = 832`, 7-GEMM VLM layer = `183.2 G` ops, peak `5.67 ms`), **`w8a8_gemm4` runs in 13.59 ms/layer vs 14.50 ms/layer cuBLAS int8 (−6.3%) and 19.00 ms/layer cuBLAS bf16 (−28.5%)** (and **9.47 ms vs 9.96 ms** at 2-cam `M = 560`).

| # | Step | Chunk time | Error vs stock (mean / max) | Lossless? |
|---|---|---|---|---|
| 23 (opt-in) | `BRAIN_W8A8=1`: VLM matmuls on the int8 tensor cores, no dequantize pass (rotation + int8 packing fused into the norm / GELU kernels), GEMM v3 (every address precomputed, group scales staged through shared memory, grouped block order for L2); weights: `brain_ref.export_rotmix2` | **578 ms** (today's build 745-766; prefix 609 -> 420) | frames 0.0028 / 0.056 on LIBERO (today 0.0031 / 0.048); **LIBERO 85-87 / 100 over three runs vs 91** (Spatial tied, LIBERO-10 -4 to -6) | no: the int8-activation step costs ~5 / 100 on LIBERO-10; stays opt-in until the add-ons or a finer quantizer recover it |

End to end: 766 -> 661 ms with the first kernel (the dequantize pass and its traffic go away on top of the matmul),
-> 655 with the packers fused into the norm / GELU, -> **578 ms with GEMM v3** (Nsight Compute showed ~12 instructions
issued per mma, 1,200 integer / address ops per 64 mma, tensor pipe 30 %; v3 computes every address once, stages the
scales through shared memory and walks the grid in 2-row groups: 10.1 ms sum of the 4 harness shapes vs cuBLAS int8 9.7–10.5 ms, bf16 13.0–13.3 ms; weighted to all 7 GEMMs per VLM layer at `M = 832`: v3 15.83 ms, v4 **13.59 ms** vs cuBLAS int8 14.50 ms, bf16 19.00 ms).
TensorRT fp16 end to end on this board: 542-567 ms. `results/w8a8_jetson_2026-11-01/` has the ceilings, floors and the
end-to-end bench (`jetson/w8a8_bench.sh`).

## Nov 1 night: the fusion plan (step 24, in progress): TensorRT's chunk time without TensorRT and without the int8 loss

Owner's call after the W8A8 result (578 ms at LIBERO 85 vs 91): "matched" means time *and* skill, so the next
levers must not change the math. What TensorRT-Edge-LLM does that we do not is fusion, not tensor-core magic (it
is fp16 only; our bf16 matmul already runs at 97 % of the tensor-core peak). Sizing from the only kernel trace we
have (`results/nsys_rtx3060_2026-10-26/`, bf16 build, 3060 numbers x ~2.8 for the Orin): attention 15 ms vs
TensorRT's 14 (so a fused attention kernel is worth ~10-15 ms on the Orin, not more); dequantize 22 (gone with
W8A8); "norm + GELU + rope + elementwise + copies" 35 vs TensorRT's 7 (~80 ms on the Orin: the real target);
2x the kernel launches. The int8 build's own breakdown is unknown until `jetson/profile_chunk.sh` runs on the board.

Done off-board (board unreachable, nothing compiled yet; commit 72c6964): `kernels/attn.cu` + `src/attn.rs`
(`BRAIN_ATTN=1`, prefix and expert, baked into the denoise graph), `rope8_bf16` (16-byte rope, bit-identical),
`jetson/profile_chunk.sh`. Next on the board, in order: (1) `attn_test` harness + `cargo test --features cuda`
(attn, fused); (2) the nsys breakdown of today / int8 / int8 + attn; (3) fuse whatever the breakdown names
(candidates: residual adds into the GEMM epilogue, the packers' copies, cos/sin gathers); (4) a prefix-wide CUDA
graph only if the trace shows launch gaps worth > 10 ms; (5) chunk time + frame error + one LIBERO run on the
bf16 default build (the fusions are exact, so 91 is the expectation, to be shown not assumed).

**Nov 3, on the board (`results/attn_jetson_2026-11-03/`):** fused attention passes (4/4 harness, 20/20 cargo) and
buys 15.5 ms (757.8 -> 742.3 ms per chunk, error inside the bar). The nsys trace kills two of the three planned
items: prefix launch gaps total 1.5 ms (no CUDA-graph win) and rope/norm folding is worth <= 9 ms. cuBLAS time doubles
with the rows (6.5 -> 7.0 TFLOPS from M = 832 to 3328), so the VLM matmuls are compute-bound and int8 weight streaming
cannot halve them; the expert at M = 50 is bandwidth-bound (75 GB/s). Floor for a fully fused bf16 build ~628 ms vs
TensorRT 542-567; tying needs a dequant-fused own GEMM (-76), glue fusion (-40) and int8 expert weights (-55..-70).

## Nov 11–28: GEMM v4, fused glue, 5-step denoise, and bounded-LRU `NvMap` allocator (steps 24–26)

| # | Step | Chunk time (Orin Nano Super, `MAXN_SUPER`) | Peak RAM | Notes |
|---|---|---|---|---|
| 24 | `BRAIN_ATTN=1` (own fused attention kernel, `kernels/attn.cu`) + `BRAIN_FUSE_GLUE=1` (fused gated residual + adaptive RMSNorm, `kernels/glue.cu`) | **550.8 ms** (3-cam, 10-step, W8A8) | ~4.8 GB | Actions bit-identical to unfused path (`tests/glue.rs`). |
| 25 | **`BRAIN_GEMM_V4=1`** (`kernels/w8a8.cu` GEMM v4: `13.59 ms/layer` vs `cuBLAS int8` `14.50 ms/layer` at `M=832`, `−6.3%`; `9.47 vs 9.96 ms/layer` at `M=560`, `111 KB` smem) | **505.4 ms** p50 (3-cam, 10-step, `raw_v2`) | **4,890 MiB** | Actions bit-identical to GEMM v3 (`v4_bad=0`). |
| 26 | **`BRAIN_FAST=1`** (`W8A8 + ATTN + GEMM_V4 + FUSE_GLUE + 5 denoise steps`) + bounded-LRU `NvMap` allocator (`src/alloc_cache.rs`, `0` error-12) | **432.2 ms** p50 (3-cam Base) · **323.4 ms** p50 / **327.8 ms** p99 (2-cam LIBERO, `n=100`) · **394.9 ms** p50 (2-cam, 10-step) | **4,828–4,894 MiB** (`15.3–18.2 W` infer-only) | Paired `AnvilBench` (`n = 1,936` All-7 / `1,740` Non-B1K): **`−0.05 pp` / `−0.06 pp`** (`88 vs 89` flips, McNemar `p = 1.000`, **TOST `±2 pp` `p = 0.0023` / `0.0055`**). Full hardware gauntlet in `brain/anvilbench/scorecards/jetson-edge-gauntlet/README.md` (`raw_v2/`). |
