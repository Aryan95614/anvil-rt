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

    /// Every W8 layer dequantized once at load: same numbers, no per-call dequantize. Used on pre-Ampere CUDA (`< sm_80`
    /// FP16 cuBLAS) or when `BRAIN_CPU_DEQUANT_ALL=1` is requested on high-RAM CPU hosts.
    pub fn dequant_all_once(mut self) -> Self {
        self.vlm.dequant_once = true;
        self.vision_dequant_once = true;
        self
    }

    /// Hardware-matched memory layout:
    /// - CPU (laptops / Apple Silicon): keeps SigLIP + 2B VLM packed as `W8T` (~2.8 GB) and only unpacks the 300M
    ///   action expert (`~1.2 GB` f32), cutting peak footprint from ~12 GB to ~4.5 GB (`BRAIN_CPU_DEQUANT_ALL=1` opts out).
    /// - Pre-Ampere CUDA (`< sm_80`): unpacks into `FP16` once at load for cuBLAS tensor cores.
    /// - Ampere+ CUDA (`sm_80+`): keeps `W8T` / `W8A8` packed in VRAM.
    pub fn for_device(device: &candle_core::Device) -> Self {
        if device.is_cpu() {
            if std::env::var("BRAIN_CPU_DEQUANT_ALL").is_ok_and(|v| v == "1") {
                Self::base().dequant_all_once()
            } else {
                Self::base()
            }
        } else if !crate::device::device_supports_sm80_ptx(device) {
            Self::base().dequant_all_once()
        } else {
            Self::base()
        }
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

/// `BRAIN_FAST=1`: the measured fast mode in one switch (Orin Nano Super, `results/gemm_v4_2026-11-12`): int8
/// activations (`BRAIN_W8A8=1`), fused attention (`BRAIN_ATTN=1`), int8 GEMM v4 (`BRAIN_GEMM_V4=1`) and 5 denoising
/// steps (`BRAIN_DENOISE_STEPS=5`, lossy). A switch already set in the environment wins, so `BRAIN_FAST=1
/// BRAIN_DENOISE_STEPS=10` keeps 10 steps. Unset (or any value but `1`): nothing is set. W8A8 and the fused attention
/// only act in a `cuda` build with `--dtype bf16` (W8A8 also needs a W8T checkpoint); elsewhere they do nothing.
pub const FAST: &[(&str, &str)] = &[("BRAIN_W8A8", "1"), ("BRAIN_ATTN", "1"), ("BRAIN_GEMM_V4", "1"), ("BRAIN_DENOISE_STEPS", "5")];

/// The switches `BRAIN_FAST` would set, given the environment `get`: the `FAST` entries not already set, none unless
/// `BRAIN_FAST=1`.
pub fn fast_env(get: impl Fn(&str) -> Option<String>) -> Vec<(&'static str, &'static str)> {
    if get("BRAIN_FAST").as_deref() != Some("1") {
        return Vec::new();
    }
    FAST.iter().copied().filter(|(k, _)| get(k).is_none()).collect()
}

/// One line naming each `FAST` switch's value and where it came from (`fast`, `env`, or `off` when unset), for
/// `BRAIN_LOG`. `get` is the environment before `fast_env` is applied.
pub fn fast_summary(get: impl Fn(&str) -> Option<String>) -> String {
    let set = fast_env(&get);
    let on = get("BRAIN_FAST").as_deref() == Some("1");
    let mut line = format!("speed: BRAIN_FAST={}", get("BRAIN_FAST").unwrap_or_default());
    for (k, _) in FAST {
        match (set.iter().find(|(s, _)| s == k), get(k)) {
            (Some((_, v)), _) => line += &format!(" {k}={v} (fast)"),
            (None, Some(v)) => line += &format!(" {k}={v} (env)"),
            (None, None) => line += &format!(" {k} unset"),
        }
    }
    if on && !cfg!(feature = "cuda") {
        line += "; not a cuda build: W8A8, fused attention and GEMM v4 do nothing";
    } else if on {
        line += "; W8A8 and fused attention need --dtype bf16";
    }
    line
}

/// The env vars `--fast` and `--rtx-99k` would set, given `get`: only entries not already set in the environment.
pub fn cli_flag_env(fast: bool, rtx_99k: bool, get: impl Fn(&str) -> Option<String>) -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::new();
    if fast {
        if get("BRAIN_FAST").is_none() {
            out.push(("BRAIN_FAST", "1"));
        }
        if get("BRAIN_FUSE_GLUE").is_none() {
            out.push(("BRAIN_FUSE_GLUE", "1"));
        }
    }
    if rtx_99k && get("BRAIN_RTX_99K").is_none() {
        out.push(("BRAIN_RTX_99K", "1"));
    }
    out
}

/// Per-engine runtime options resolved once at load without mutating global process environment variables.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RuntimeOptions {
    pub fast: bool,
    pub fuse_glue: bool,
    pub rtx_99k: Option<bool>,
    pub drift_1step: bool,
    pub w8a8: bool,
    pub attn: bool,
    pub gemm_v4: bool,
    pub denoise_steps: usize,
}

impl RuntimeOptions {
    /// Resolve options purely from explicit flags + an environment getter (explicit env vars override flags).
    pub fn resolve(
        fast: bool,
        rtx_99k: bool,
        drift_1step: bool,
        default_steps: usize,
        get: impl Fn(&str) -> Option<String>,
    ) -> Self {
        let fast_on = match get("BRAIN_FAST").as_deref() {
            Some(v) => v == "1",
            None => fast,
        };
        let fuse_glue = match get("BRAIN_FUSE_GLUE").as_deref() {
            Some(v) => v == "1",
            None => fast,
        };
        let rtx_99k_opt = match get("BRAIN_RTX_99K").as_deref() {
            Some("1") => Some(true),
            Some("0") => Some(false),
            _ if rtx_99k => Some(true),
            _ => None,
        };
        let drift_on = match get("BRAIN_DRIFT_1STEP") {
            Some(ref v) => crate::pi05::OneStepMode::from_raw_or_warn(v) != crate::pi05::OneStepMode::Off,
            None => drift_1step,
        };
        let w8a8 = cfg!(feature = "cuda")
            && match get("BRAIN_W8A8").as_deref() {
                Some(v) => v == "1",
                None => fast_on,
            };
        let attn = cfg!(feature = "cuda")
            && match get("BRAIN_ATTN").as_deref() {
                Some(v) => v == "1",
                None => fast_on,
            };
        let gemm_v4 = match get("BRAIN_GEMM_V4").as_deref() {
            Some(v) => v == "1",
            None => fast_on,
        };
        let denoise_steps = if drift_on {
            1
        } else {
            match get("BRAIN_DENOISE_STEPS").and_then(|v| v.parse::<usize>().ok()) {
                Some(n) => n,
                None if fast_on => 5,
                None => default_steps,
            }
        };
        Self {
            fast: fast_on,
            fuse_glue,
            rtx_99k: rtx_99k_opt,
            drift_1step: drift_on,
            w8a8,
            attn,
            gemm_v4,
            denoise_steps,
        }
    }

    /// Resolve options from the current process environment (CLI / legacy `Pi05::load` path).
    pub fn from_env(default_steps: usize) -> Self {
        Self::resolve(false, false, false, default_steps, |k| {
            std::env::var_os(k).map(|v| v.to_string_lossy().into_owned())
        })
    }
}

thread_local! {
    static ACTIVE_OPTIONS: std::cell::RefCell<Option<RuntimeOptions>> = const { std::cell::RefCell::new(None) };
}

/// Returns the currently scoped per-engine `RuntimeOptions`, if inside a `Pi05` load or inference call.
pub fn active_options() -> Option<RuntimeOptions> {
    ACTIVE_OPTIONS.with(|slot| slot.borrow().clone())
}

/// RAII guard that binds `opts` to the current thread for the duration of an engine load or forward pass.
pub struct OptionsScope {
    prev: Option<RuntimeOptions>,
}

impl OptionsScope {
    pub fn enter(opts: &RuntimeOptions) -> Self {
        let prev = ACTIVE_OPTIONS.with(|slot| slot.borrow_mut().replace(opts.clone()));
        Self { prev }
    }
}

impl Drop for OptionsScope {
    fn drop(&mut self) {
        ACTIVE_OPTIONS.with(|slot| *slot.borrow_mut() = self.prev.take());
    }
}

/// Applies `--fast` / `--rtx-99k` CLI flags before `apply_fast` (explicit environment variables still win).
pub fn apply_cli_flags(fast: bool, rtx_99k: bool) {
    let get = |k: &str| std::env::var_os(k).map(|v| v.to_string_lossy().into_owned());
    for (k, v) in cli_flag_env(fast, rtx_99k, get) {
        std::env::set_var(k, v);
    }
}

/// Applies `BRAIN_FAST` to this process's environment (before any model loads or threads start, before
/// `apply_profile`, so switches set by `BRAIN_FAST` also win over the profile's). Logs the active settings once on
/// stderr when `BRAIN_LOG` and `BRAIN_FAST` are both set.
pub fn apply_fast() {
    let get = |k: &str| std::env::var_os(k).map(|v| v.to_string_lossy().into_owned());
    if std::env::var_os("BRAIN_LOG").is_some() && std::env::var_os("BRAIN_FAST").is_some() {
        eprintln!("{}", fast_summary(get));
    }
    for (k, v) in fast_env(get) {
        std::env::set_var(k, v);
    }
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

#[cfg(test)]
mod fast_tests {
    use super::{fast_env, fast_summary, FAST};
    use std::collections::HashMap;

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        let m: HashMap<&str, &str> = pairs.iter().copied().collect();
        move |k| m.get(k).map(|v| v.to_string())
    }

    #[test]
    fn fast_sets_all_four_switches() {
        let got = fast_env(env(&[("BRAIN_FAST", "1")]));
        assert_eq!(got, vec![("BRAIN_W8A8", "1"), ("BRAIN_ATTN", "1"), ("BRAIN_GEMM_V4", "1"), ("BRAIN_DENOISE_STEPS", "5")]);
    }

    #[test]
    fn each_switch_set_in_the_environment_wins() {
        let got = fast_env(env(&[("BRAIN_FAST", "1"), ("BRAIN_DENOISE_STEPS", "10")]));
        assert_eq!(got, vec![("BRAIN_W8A8", "1"), ("BRAIN_ATTN", "1"), ("BRAIN_GEMM_V4", "1")]);
        for (k, _) in FAST {
            for v in ["0", "1", "", "7"] {
                let got = fast_env(env(&[("BRAIN_FAST", "1"), (k, v)]));
                assert!(!got.iter().any(|(s, _)| s == k), "{k}={v:?} must win over BRAIN_FAST");
                assert_eq!(got.len(), FAST.len() - 1);
            }
        }
        let all: Vec<(&str, &str)> = std::iter::once(("BRAIN_FAST", "1")).chain(FAST.iter().map(|(k, _)| (*k, "0"))).collect();
        assert!(fast_env(env(&all)).is_empty());
    }

    #[test]
    fn without_brain_fast_1_nothing_is_set() {
        // Every combination of the four switches set / unset, with BRAIN_FAST unset or not "1".
        for fast in [None, Some(""), Some("0"), Some("true"), Some("2")] {
            for mask in 0..1u32 << FAST.len() {
                let mut pairs: Vec<(&str, &str)> = FAST.iter().enumerate().filter(|(i, _)| mask >> i & 1 == 1).map(|(_, kv)| *kv).collect();
                pairs.extend(fast.map(|v| ("BRAIN_FAST", v)));
                assert!(fast_env(env(&pairs)).is_empty(), "BRAIN_FAST={fast:?} mask {mask:#b}");
            }
        }
    }

    #[test]
    fn summary_names_each_source() {
        let s = fast_summary(env(&[("BRAIN_FAST", "1"), ("BRAIN_DENOISE_STEPS", "10")]));
        assert!(s.starts_with("speed: BRAIN_FAST=1 BRAIN_W8A8=1 (fast) BRAIN_ATTN=1 (fast) BRAIN_GEMM_V4=1 (fast) BRAIN_DENOISE_STEPS=10 (env)"), "{s}");
        let s = fast_summary(env(&[("BRAIN_FAST", "0"), ("BRAIN_ATTN", "1")]));
        assert_eq!(s, "speed: BRAIN_FAST=0 BRAIN_W8A8 unset BRAIN_ATTN=1 (env) BRAIN_GEMM_V4 unset BRAIN_DENOISE_STEPS unset");
    }

    #[test]
    fn cli_flags_fill_unset_vars_and_yield_to_env_overrides() {
        use super::cli_flag_env;
        assert!(cli_flag_env(false, false, env(&[])).is_empty());
        assert_eq!(cli_flag_env(true, true, env(&[])), vec![("BRAIN_FAST", "1"), ("BRAIN_FUSE_GLUE", "1"), ("BRAIN_RTX_99K", "1")]);
        assert_eq!(cli_flag_env(true, true, env(&[("BRAIN_FUSE_GLUE", "0"), ("BRAIN_RTX_99K", "0")])), vec![("BRAIN_FAST", "1")]);
        assert!(cli_flag_env(true, false, env(&[("BRAIN_FAST", "0"), ("BRAIN_FUSE_GLUE", "0")])).is_empty());
    }
}
