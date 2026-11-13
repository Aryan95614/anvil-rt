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
/// - `fast-exact`: NVIDIA int8 matmul (W8TL), FlashInfer, fast LayerNorm. Within stock's own bf16 error bar.
///   (cuBLASLt epilogues, `BRAIN_LT`, are left out: max error 0.076 > stock bf16's 0.052, for 4 ms on the image path
///   only, which TensorRT SigLIP replaces on the robot.)
/// - `fast`: `fast-exact` + skip VLM layer 16 + 8 denoising steps (lossy: error ~2x, ~5% of stock's own seed
///   spread); LIBERO check pending. Model cuts that any runtime could take, so not part of a runtime comparison.
/// Asking for a switch whose feature is not compiled in is an error (`apply_profile`), not a silent no-op.
pub fn profile_env(name: &str) -> Option<&'static [(&'static str, &'static str)]> {
    const EXACT: &[(&str, &str)] = &[("BRAIN_W8TL", "1"), ("BRAIN_FLASHINFER", "1"), ("BRAIN_FAST_LAYERNORM", "1")];
    const FAST: &[(&str, &str)] = &[
        ("BRAIN_W8TL", "1"),
        ("BRAIN_FLASHINFER", "1"),
        ("BRAIN_FAST_LAYERNORM", "1"),
        ("BRAIN_SKIP_LAYERS", "16"),
        ("BRAIN_DENOISE_STEPS", "8"),
    ];
    // For `--dtype f16` (f16-accumulating matmuls): tuned cuBLASLt matmuls without split-K, SigLIP kept dequantized
    // (+~0.4 GB). 3060: 206.6 ms per chunk, error 0.0045 / 0.050 (results/f16_rtx3060_2026-10-26). `f16-max` also
    // keeps the 18 VLM layers dequantized (+~2 GB; no longer fits beside Gemma 4 on the 8 GB Jetson): 193 ms.
    const F16: &[(&str, &str)] = &[("BRAIN_LTUNE", "1"), ("BRAIN_LTUNE_NOSPLITK", "1"), ("BRAIN_VISION_DEQUANT_ONCE", "1")];
    const F16_MAX: &[(&str, &str)] =
        &[("BRAIN_LTUNE", "1"), ("BRAIN_LTUNE_NOSPLITK", "1"), ("BRAIN_VISION_DEQUANT_ONCE", "1"), ("BRAIN_VLM_DEQUANT_ONCE", "18")];
    match name {
        "fast-exact" => Some(EXACT),
        "fast" => Some(FAST),
        "f16" => Some(F16),
        "f16-max" => Some(F16_MAX),
        _ => None,
    }
}

/// Applies `BRAIN_PROFILE` to this process's environment (before any model loads or threads start). Errors on an
/// unknown profile name.
pub fn apply_profile() -> Result<(), String> {
    let Ok(name) = std::env::var("BRAIN_PROFILE") else { return Ok(()) };
    let vars = profile_env(&name).ok_or_else(|| format!("unknown BRAIN_PROFILE {name:?} (f16, f16-max, fast, fast-exact)"))?;
    let missing = missing_features(vars);
    if !missing.is_empty() {
        return Err(format!("BRAIN_PROFILE {name} needs cargo features {missing:?} (rebuild with --features brain-rt/...)"));
    }
    for (k, v) in vars {
        if std::env::var_os(k).is_none() {
            std::env::set_var(k, v);
        }
    }
    Ok(())
}

/// Features a profile's switches need that this build lacks.
fn missing_features(vars: &[(&str, &str)]) -> Vec<&'static str> {
    let need = |k: &str| match k {
        "BRAIN_W8TL" => Some(("w8tl", cfg!(feature = "w8tl"))),
        "BRAIN_FLASHINFER" => Some(("flashinfer", cfg!(feature = "flashinfer"))),
        "BRAIN_FAST_LAYERNORM" => Some(("cuda", cfg!(feature = "cuda"))),
        "BRAIN_LTUNE" => Some(("ltune", cfg!(feature = "ltune"))),
        _ => None,
    };
    vars.iter().filter_map(|(k, _)| need(k)).filter(|(_, on)| !on).map(|(f, _)| f).collect()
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
        assert!(!exact.iter().any(|(k, _)| *k == "BRAIN_LT"), "cuBLASLt epilogues are not within the error bar");
    }

    #[test]
    fn a_build_without_the_features_refuses_the_profile() {
        let missing = super::missing_features(profile_env("fast").unwrap());
        assert_eq!(missing.contains(&"w8tl"), !cfg!(feature = "w8tl"));
        assert_eq!(missing.contains(&"flashinfer"), !cfg!(feature = "flashinfer"));
    }
}
