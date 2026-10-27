//! pi0.5 sizes, copied from LeRobot `get_gemma_config` and `PI05Config`.

#[derive(Debug, Clone, Copy)]
pub struct GemmaConfig {
    pub width: usize,
    pub depth: usize,
    pub mlp: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Adaptive RMSNorm conditioned on the flow-matching time (action expert only).
    pub adarms: bool,
    /// W8 weights: dequantize once at load and keep them (the expert runs 180 times per chunk) instead of per call.
    pub dequant_once: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Pi05Config {
    pub vlm: GemmaConfig,
    pub expert: GemmaConfig,
    pub chunk: usize,
    pub max_state_dim: usize,
    pub max_action_dim: usize,
    pub steps: usize,
    pub image_size: usize,
    pub max_tokens: usize,
    /// W8 SigLIP + projector: dequantize once at load (see `GemmaConfig::dequant_once`).
    pub vision_dequant_once: bool,
}

impl Pi05Config {
    pub fn base() -> Self {
        Self {
            vlm: GemmaConfig { width: 2048, depth: 18, mlp: 16_384, heads: 8, kv_heads: 1, head_dim: 256, adarms: false, dequant_once: false },
            expert: GemmaConfig { width: 1024, depth: 18, mlp: 4096, heads: 8, kv_heads: 1, head_dim: 256, adarms: true, dequant_once: true },
            chunk: 50,
            max_state_dim: 32,
            max_action_dim: 32,
            steps: 10,
            image_size: 224,
            max_tokens: 200,
            vision_dequant_once: false,
        }
    }

    /// Every W8 layer dequantized once at load: same numbers, no per-call dequantize. For the CPU, where memory is
    /// plentiful and per-call dequantizing (single-threaded elementwise ops) dominates; f32 costs 4 bytes per weight.
    pub fn dequant_all_once(mut self) -> Self {
        self.vlm.dequant_once = true;
        self.vision_dequant_once = true;
        self
    }
}

/// `BRAIN_PROFILE`: named sets of the opt-in switches, each measured on the 3060 (`results/stack_rtx3060_2026-10-26`).
/// A switch already set in the environment wins over the profile. Switches whose feature is not compiled in do nothing.
/// - `fast-exact`: NVIDIA int8 matmul (W8TL), FlashInfer, cuBLASLt epilogues, fast LayerNorm. 326 -> 292 ms on the
///   3060, error vs stock unchanged within noise (0.0055 vs 0.0053).
/// - `fast`: `fast-exact` + skip VLM layer 16 + 8 denoising steps. 268 ms on the 3060 (Jetson est. ~0.62 s with
///   TensorRT SigLIP), error 0.0107 (2x, ~5% of stock's own seed spread); LIBERO check pending.
pub fn profile_env(name: &str) -> Option<&'static [(&'static str, &'static str)]> {
    const EXACT: &[(&str, &str)] =
        &[("BRAIN_W8TL", "1"), ("BRAIN_FLASHINFER", "1"), ("BRAIN_LT", "1"), ("BRAIN_FAST_LAYERNORM", "1")];
    const FAST: &[(&str, &str)] = &[
        ("BRAIN_W8TL", "1"),
        ("BRAIN_FLASHINFER", "1"),
        ("BRAIN_LT", "1"),
        ("BRAIN_FAST_LAYERNORM", "1"),
        ("BRAIN_SKIP_LAYERS", "16"),
        ("BRAIN_DENOISE_STEPS", "8"),
    ];
    match name {
        "fast-exact" => Some(EXACT),
        "fast" => Some(FAST),
        _ => None,
    }
}

/// Applies `BRAIN_PROFILE` to this process's environment (before any model loads or threads start). Errors on an
/// unknown profile name.
pub fn apply_profile() -> Result<(), String> {
    let Ok(name) = std::env::var("BRAIN_PROFILE") else { return Ok(()) };
    let vars = profile_env(&name).ok_or_else(|| format!("unknown BRAIN_PROFILE {name:?} (fast, fast-exact)"))?;
    for (k, v) in vars {
        if std::env::var_os(k).is_none() {
            std::env::set_var(k, v);
        }
    }
    Ok(())
}

#[cfg(test)]
mod profile_tests {
    use super::profile_env;

    #[test]
    fn fast_is_fast_exact_plus_the_lossy_switches() {
        let (exact, fast) = (profile_env("fast-exact").unwrap(), profile_env("fast").unwrap());
        assert!(exact.iter().all(|e| fast.contains(e)));
        assert!(fast.contains(&("BRAIN_SKIP_LAYERS", "16")) && fast.contains(&("BRAIN_DENOISE_STEPS", "8")));
        assert!(!exact.iter().any(|(k, _)| *k == "BRAIN_SKIP_LAYERS" || *k == "BRAIN_DENOISE_STEPS"));
        assert!(profile_env("turbo").is_none());
    }
}
