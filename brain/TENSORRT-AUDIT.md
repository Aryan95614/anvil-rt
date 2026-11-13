# Did we do TensorRT properly? (audit, 2026-10-25 night)

Aryan asked for an honest check of every TensorRT claim. Status per item: **OK** (done right), **GAP** (not done or
not proven; claim must be weakened until tested), **FIXED** (was wrong, corrected).

## The per-part baseline (`results/trt_jetson_2026-10-25/`)

| # | Item | Status | Notes |
|---|---|---|---|
| 1 | Same board, same shapes (3 cameras, 832-token prefix, 50 actions), stock LeRobot math and real pi05_base weights | OK | `brain_ref.export_trt` uses LeRobot's own layers |
| 2 | TensorRT at its best runtime settings: fp16, CUDA Graphs, no host copies, 2 s warm-up, 200 iterations | OK | trtexec `--useCudaGraph --noDataTransfers` |
| 3 | TensorRT outputs checked against PyTorch fp32 | OK | rel. L2 0.002-0.007 (fp16) |
| 4 | Builder effort | **OK (tested)** | rebuilt at `builderOptimizationLevel=5`: SigLIP 77.3 ms, VLM layer 21.0, expert step 0.80, the same as the default build (75.8 / 20.6 / 0.80). The default was already TensorRT's best. `results/trt_fair_2026-10-25/` |
| 5 | "TensorRT cannot build the whole 18-layer VLM on the board" | **OK (tested)** | with the workspace capped at 1 GB the build was again killed by the kernel's out-of-memory killer (trtexec at 7.1 GB peak; the summary line said "exit 0", a bug in the wrapper's status, the kernel log shows the kill). True as stated: a single whole-VLM engine cannot be built on this board. It can be built per layer, see 6 |
| 6 | "fp16 pi0.5 would not fit beside the OS" | **WRONG, corrected** | measured (`jetson/trt/trt_pipeline.cpp`): SigLIP + 18 VLM layer engines + the 18-layer expert engine, one shared 65 MB scratch buffer, all load with **~1.0-1.15 GB still free**. A full 3-camera chunk (SigLIP, 18 layers, 10 expert steps; glue such as the time MLP and action projections not included) takes **542-567 ms** (two runs) vs Anvil 826 ms (744 with TensorRT SigLIP): **TensorRT end to end is ~1.4-1.5x faster on this board.** It does not fit beside Gemma 4 (needs ~2 GB). First attempt gave each engine its own scratch memory and ran out at the expert engine (777 MB free, 850 needed); that was our test's fault, not TensorRT's |
| 7 | bf16 TensorRT SigLIP | GAP | build ran out of memory with default workspace; not retried with a cap |
| 8 | Timing method | OK, stated | TensorRT: trtexec GPU compute time with graphs; Anvil parts: host-timed with a sync per iteration. In-process, our bench timed the TensorRT SigLIP engine at 76.8 ms vs trtexec's 75.8, so the methods agree within ~1 ms |
| 9 | Memory budget is not equal | **OK (tested)** | TensorRT ran fp16 weights (2 bytes), Anvil 8-bit (1 byte). Tried 8-bit weights in TensorRT 10.3 (int8 weight + per-column scale through DequantizeLinear, `brain_ref.trt_w8`; 4 variants: f32 or fp16 scales, `--fp16`, `--int8`, `--stronglyTyped`): every engine came out 210 MB, the fp16 size, at the same speed (21.0-21.9 ms): TensorRT folds the dequantize back into fp16 weights. Plain TensorRT has no 8-bit-weight path for this model on sm_87; TensorRT-Edge-LLM lists INT8/INT4 for Orin (open). `results/trt_w8_2026-10-26/` |
| 10 | Expert step attention length | minor | TensorRT 832+50 keys, Anvil 832+64 (padded buffer); slightly favours TensorRT |
| 10b | **NVIDIA's own pi0.5 TensorRT port** | **MEASURED on the RTX 3060** (Jetson still open), see section below | TensorRT-Edge-LLM 0.11 ships pi0.5: separate visual / prefix / action (+ cond) engines, a paged one-KV-head cache with its XQA attention kernel, fp16 only, validated against openpi fp32. Jetson Orin is a listed target (JetPack 6.2+ for fp16). This is the real "TensorRT done properly" baseline; we have not run it. Installing it is a download: needs Aryan's go. [docs](https://nvidia.github.io/TensorRT-Edge-LLM/0.11.0/developer_guide/models/pi05.html) |
| 11 | Run once, frozen | OK | logs, versions, scripts in the results folder; first failed pass (no `/usr/bin/time`) kept |

## The hybrid (TensorRT SigLIP inside Anvil, `src/trt.rs`)

| # | Item | Status | Notes |
|---|---|---|---|
| 12 | Same CUDA context and stream as candle | OK | cudarc retains the primary context; engine enqueued on candle's stream, so the single-stream memory reuse stays safe |
| 13 | One engine per checkpoint | OK | LIBERO fine-tune changed all SigLIP weights; base and LIBERO engines built separately |
| 14 | Engine output vs ours | OK | rel. L2 0.010 vs Anvil's 8-bit SigLIP (TensorRT vs fp32 was 0.002, so most of that is our 8-bit weights) |
| 15 | Accuracy vs stock | OK, mixed | 0.0053 / 0.045 vs ours 0.0046 / 0.047, stock bar 0.0042 / 0.052 |
| 16 | Memory | FIXED | first measurement (+1.26 GB) loaded both camera-count engines (two copies of the weights). Now one engine, plan memory-mapped: +65 MB steady, +457 MB peak; beside Gemma 4 peak 6.79 / 7.61 GB |
| 17 | Loading | FIXED | loading on the first chunk ran out of GPU memory under LIBERO (one 828 MB block not free); now loaded with the model |
| 18 | LIBERO task success | **OK (tested)** | 100 episodes, same seeds: **91 / 100** vs stock 85 (spatial 44 vs 42, LIBERO-10 47 vs 43; McNemar p 0.73 / 0.34): no loss. 3 LIBERO-10 tasks ran out of GPU memory beside the simulator (twice each) and passed when rerun on an idle board: the memory margin under the simulator is thin. `results/libero_jetson_trt_2026-10-25/` |

Also measured: all 18 expert layers as one engine, one denoising step: **15.1 ms** (10 steps ~151 ms vs Anvil's
171 ms denoise).

## To run tonight (after LIBERO frees the board)

- 5 and 6: build the 18-layer VLM with a capped workspace; if it still fails, build per-layer engines and measure
  whether a full fp16 TensorRT pipeline (SigLIP + 18 layers + expert) fits and how fast a chunk is.
- 4: rebuild the per-part engines at `builderOptimizationLevel=5`, re-time.
- 9: if time allows, an 8-bit-weight TensorRT engine.

Every result goes into `results/` and replaces the GAP lines above, whichever way it falls.

## NVIDIA TensorRT-Edge-LLM pi0.5, measured (Oct 26, RTX 3060 stand-in)

NVIDIA's own port (TensorRT-Edge-LLM `1231d641`, `experimental_models/pi05`, fp16; credit NVIDIA) builds and runs on
x86 + sm_86. It took TensorRT 10.16.1 and a generated sm_86 CuTe artifact, plus two small CUDA-12.4 patches (a
cudart shim and an NVRTC include path). Same idle-GPU window, both under the 7 GB cap, 3 cameras, 10 steps, 50x32,
prefix 832:

| | chunk median / p90 | peak GPU memory | error vs stock f32 (LIBERO, mean / max) |
|---|---|---|---|
| **Edge-LLM fp16** | **191.3 / 191.6 ms** | 6530 MiB | **0.0015 / 0.033** |
| Anvil today (8-bit) | 326.0 / 326.1 ms | 3778 MiB | 0.0039 / 1.95 (one outlier, frame_000; 0.0026 / 0.019 without it) |
| Anvil best (W8TL + FlashInfer) | 298.4 / 298.6 ms | 3704 MiB | n/a |

**NVIDIA's TensorRT port is 1.70x faster than Anvil (1.56x vs Anvil's best) and more accurate.** It uses 1.7x the GPU
memory: it fits the 7 GB cap but leaves no room for Gemma 4. Per stage: SigLIP 26.8 vs 57.7 ms, VLM prefix 120.5 vs
197.5, denoise 43.9 vs 70.7. Jetson unmeasured: our fp16 TensorRT Jetson/3060 part ratios (2.8-3.4) suggest
~460-650 ms, near our own per-layer TensorRT (542-567) and below Anvil's 826. Host memory (counts on Orin's unified
memory) was not measured. The Anvil frame_000 outlier needs a follow-up. Details, commands, patches and raw logs: `results/trt_edge_llm_rtx3060_2026-10-26/`.

