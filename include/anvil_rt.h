#ifndef ANVIL_RT_H
#define ANVIL_RT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AnvilRtEngine AnvilRtEngine;

/* Runtime flags for `anvil_rt_load` (explicit environment variables still win). */
#define ANVIL_RT_FLAG_FAST        (1u << 0) /* BRAIN_FAST=1 + BRAIN_FUSE_GLUE=1 */
#define ANVIL_RT_FLAG_RTX_99K     (1u << 1) /* BRAIN_RTX_99K=1 (<=99 KB smem kernels) */
#define ANVIL_RT_FLAG_DRIFT_1STEP (1u << 2) /* BRAIN_DRIFT_1STEP=1 (1-NFE distilled head) */

/* Fixed PaliGemma prompt token length expected by pi0.5 (`MAX_TOKENS = 200`). */
#define ANVIL_RT_MAX_TOKENS 200u

/* NUL-terminated runtime version string (e.g. "0.1.0"). */
const char* anvil_rt_version(void);

/* Thread-local NUL-terminated error message from the most recent failed call ("" if none). */
const char* anvil_rt_last_error(void);

/* Returns 1 if this library was compiled with `--features cuda`, else 0. */
int anvil_rt_has_cuda(void);

/* Write a NUL-terminated JSON hardware & kernel-routing report for `device` ("cpu", "cuda", or "cuda:N") into
 * `out_json` (up to `cap` bytes). Returns 0 on success, -1 on error (inspect `anvil_rt_last_error()`). */
int anvil_rt_device_info(const char* device, char* out_json, size_t cap);

/* Load a pi0.5 checkpoint directory onto `device` ("auto", "cpu", "cuda", or "cuda:N") with `dtype` ("auto", "bf16", "f16", "f32").
 * Returns NULL on error (inspect `anvil_rt_last_error()`). */
AnvilRtEngine* anvil_rt_load(const char* weights_dir, const char* device, const char* dtype, uint32_t flags);

/* Write a NUL-terminated JSON summary of the engine's resolved per-instance options (`denoise_steps`, `fast`,
 * `siglip_backend`, etc.) into `out_json` (up to `cap` bytes). Returns 0 on success, -1 on error. */
int anvil_rt_engine_info(AnvilRtEngine* engine, char* out_json, size_t cap);

/* Encode a pi0.5 language task + robot state into 200 PaliGemma token IDs and attention mask (`ANVIL_RT_MAX_TOKENS`).
 * - `engine_nullable`: optional `AnvilRtEngine*` (when non-NULL and `tokenizer_json_nullable` is NULL, lazily loads and
 *   caches `<weights_dir>/tokenizer.json` or `$BRAIN_TOKENIZER` on the engine)
 * - `tokenizer_json_nullable`: optional explicit path to a HuggingFace `tokenizer.json` file (may be NULL)
 * - `task`: NUL-terminated UTF-8 task instruction (e.g. "pick up the black bowl")
 * - `state_f64`: `state_len` float64 state values (may be NULL iff `state_len == 0`). When `q01_f64_nullable` and
 *   `q99_f64_nullable` are non-NULL, normalizes via LeRobot QUANTILES `2*(s - q01)/(q99 - q01) - 1`; when both are
 *   NULL, `state_f64` is discretized directly into 256 bins over [-1, 1].
 * - `out_ids_200`: output buffer for 200 `uint32_t` token IDs (`<bos>` + prompt, right-padded with 0)
 * - `out_mask_200`: output buffer for 200 `float` mask values (`1.0f` real token, `0.0f` padding)
 * Returns 0 on success, -1 on error (inspect `anvil_rt_last_error()`). */
int anvil_rt_encode_prompt(
    AnvilRtEngine* engine_nullable,
    const char* tokenizer_json_nullable,
    const char* task,
    const double* state_f64,
    size_t state_len,
    const double* q01_f64_nullable,
    const double* q99_f64_nullable,
    uint32_t* out_ids_200,
    float* out_mask_200
);

/* Run inference from an observation `.safetensors` file (`image_0..N`, `image_mask`, `ids`, `id_mask`, optional `noise`).
 * Writes 50 * 32 = 1600 floats into `out_actions_50x32` and, if non-NULL, `[images_ms, prefix_ms, denoise_ms]` into
 * `out_timings_ms_3`. Returns 0 on success, -1 on error. */
int anvil_rt_infer_safetensors(
    AnvilRtEngine* engine,
    const char* obs_path,
    float* out_actions_50x32,
    double* out_timings_ms_3
);

/* Run zero-disk in-memory inference:
 * - `images_f32`: `num_cams * 3 * 224 * 224` float32 values in [-1, 1] (`1 <= num_cams <= 3`)
 * - `image_mask`: `num_cams` bytes (`!= 0` means camera active)
 * - `ids_u32`: `seq_len` uint32 token IDs (`1 <= seq_len <= 512`)
 * - `id_mask_f32`: `seq_len` float32 mask values (`1.0` real, `0.0` pad)
 * - `noise_f32_nullable`: optional `50 * 32` float32 initial noise (NULL -> standard normal)
 * - `out_actions_50x32`: output buffer for `50 * 32 = 1600` float32 normalized actions
 * - `out_timings_ms_3`: optional output buffer for `[images_ms, prefix_ms, denoise_ms]` (may be NULL)
 * Returns 0 on success, -1 on error. */
int anvil_rt_infer_raw(
    AnvilRtEngine* engine,
    const float* images_f32,
    size_t num_cams,
    const uint8_t* image_mask,
    const uint32_t* ids_u32,
    const float* id_mask_f32,
    size_t seq_len,
    const float* noise_f32_nullable,
    float* out_actions_50x32,
    double* out_timings_ms_3
);

/* Destroy an engine returned by `anvil_rt_load` (no-op on NULL). */
void anvil_rt_free(AnvilRtEngine* engine);

#ifdef __cplusplus
}
#endif

#endif /* ANVIL_RT_H */
