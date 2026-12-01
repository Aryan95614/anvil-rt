//! Plain pi0.5 inference (LeRobot `PI05Pytorch.sample_actions`): one prefix pass that caches each layer's K/V, then
//! `steps` Euler steps of the action expert over the cached prefix.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Module;

use crate::qlinear::QLinear;

use crate::config::Pi05Config;
use crate::gemma::{attention, AdaRmsNorm, Rope};
use crate::joint::{make_att_2d_masks, JointLayer};
use crate::siglip::Siglip;
use crate::weights::Weights;

const ROOT: &str = "paligemma_with_expert";
const MIN_PERIOD: f64 = 4e-3;
const MAX_PERIOD: f64 = 4.0;

/// 1-step Drift / distilled flow-matching mode (#553, parent #544; e.g. `zuoxingdong/pi05_drift_libero`).
/// Off by default (`BRAIN_DRIFT_1STEP` unset -> bit-identical to multi-step Euler).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OneStepMode {
    /// Standard multi-step Euler integration (`x_t += v * dt`).
    Off,
    /// 1-NFE velocity prediction at t=1.0 (`x_0 = x_1 - v`).
    Velocity,
    /// 1-NFE direct action mapping at t=1.0 (`x_0 = f_theta(x_1, t=1.0)`, DBPO/Drift).
    Direct,
}

impl OneStepMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "false" => Some(Self::Off),
            "1" | "true" | "direct" | "drift" => Some(Self::Direct),
            "velocity" | "vel" => Some(Self::Velocity),
            _ => None,
        }
    }

    /// Parse a raw `BRAIN_DRIFT_1STEP` value, emitting a loud warning on unknown/typo values
    /// while falling back to `Off` (multi-step Euler) for backwards compatibility.
    pub fn from_raw_or_warn(raw: &str) -> Self {
        match Self::parse(raw) {
            Some(mode) => mode,
            None => {
                eprintln!(
                    "brain-rt WARNING: unknown BRAIN_DRIFT_1STEP={raw:?}; expected one of \
                     off|0|false|direct|drift|1|true|velocity|vel — falling back to Off (multi-step Euler)"
                );
                Self::Off
            }
        }
    }

    pub fn from_env() -> Self {
        match std::env::var("BRAIN_DRIFT_1STEP") {
            Ok(v) => Self::from_raw_or_warn(&v),
            Err(_) => Self::Off,
        }
    }
}

/// Apply one denoising step update according to `OneStepMode`.
pub fn apply_denoise_step(x_t: &Tensor, v: &Tensor, dt: f64, mode: OneStepMode) -> Result<Tensor> {
    match mode {
        // Materialize an owned device-side copy rather than returning `v.clone()` (which is a
        // zero-copy alias to `v`'s storage and could be overwritten by a subsequent CUDA-graph
        // scratch/pool replay while an overlapped RTC chunk is still reading the actions).
        // Invariant: `apply_denoise_step` runs outside CUDA-graph capture (pool 0), so `copy()`
        // always allocates outside graph-owned scratch memory.
        OneStepMode::Direct => v.contiguous()?.copy(),
        OneStepMode::Off | OneStepMode::Velocity => x_t + (v * dt)?,
    }
}

/// Real-time chunking (RTC): the first `d` actions of the next chunk are already committed (they play on the robot
/// while this chunk is computed), so they are given, frozen, and the rest is denoised to continue them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtcMode {
    /// Training-time RTC (Physical Intelligence, arXiv 2512.05964; LeRobot `rtc_training_max_delay`, RTC mode
    /// "trained"): the prefix is clean and its tokens sit at timestep 0 (per-token time), the rest follow the schedule.
    /// Needs a checkpoint fine-tuned that way; on stock weights the per-token time is out of distribution.
    Trained,
    /// No training (stock weights): before and after every step the prefix is replaced by its own noisy version at
    /// that time, `t * noise + (1 - t) * prefix` (RePaint-style inpainting), with one shared timestep as in training.
    Inpaint,
}

/// The committed actions for RTC: (1, d, A) in the model's normalized space, A <= 32 (missing action dims are zero,
/// as LeRobot `_prepare_trained_rtc_prefix` pads them). d = 0 (an episode's first chunk) freezes nothing.
pub struct RtcPrefix {
    pub actions: Tensor,
    pub mode: RtcMode,
}

/// One inference input, already preprocessed: images (1,3,224,224) in [-1,1] (missing cameras all -1 with a false
/// mask), prompt token ids (1,L) and their mask (1,L).
pub struct Observation {
    pub images: Vec<Tensor>,
    pub image_mask: Vec<bool>,
    pub ids: Tensor,
    pub id_mask: Tensor,
}

impl Observation {
    /// From `image_0..image_N`, `image_mask`, `ids`, `id_mask` (the `brain-rt run --obs` file layout).
    /// Errors (never panics) on a missing key, 0 or more than 3 cameras, or an image that is not (1,3,224,224).
    pub fn from_tensors(t: &HashMap<String, Tensor>) -> Result<Self> {
        let get = |k: &str| t.get(k).ok_or_else(|| candle_core::Error::Msg(format!("observation lacks `{k}`")));
        let image_mask: Vec<bool> = get("image_mask")?.flatten_all()?.to_vec1::<f32>()?.into_iter().map(|m| m > 0.5).collect();
        if !(1..=3).contains(&image_mask.len()) {
            candle_core::bail!("expected 1 to 3 cameras, got {}", image_mask.len());
        }
        let mut images = Vec::with_capacity(image_mask.len());
        for i in 0..image_mask.len() {
            let img = get(&format!("image_{i}"))?;
            let want = [1, 3, crate::siglip::IMAGE, crate::siglip::IMAGE];
            if img.dims() != want {
                candle_core::bail!("image_{i} has shape {:?}, expected {want:?}", img.dims());
            }
            images.push(img.clone());
        }
        Ok(Self { images, image_mask, ids: get("ids")?.to_dtype(DType::U32)?, id_mask: get("id_mask")?.clone() })
    }
}

/// Wall time of one `sample_actions`, split at the end of the prefix pass (device synchronized).
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct StepTimes {
    /// SigLIP over the real cameras (part of `prefix_ms`).
    pub images_ms: f64,
    pub prefix_ms: f64,
    pub denoise_ms: f64,
}

/// One captured denoising step (CUDA only): inputs are copied into its fixed buffers, then it is replayed.
#[cfg(feature = "cuda-graphs")]
struct DenoiseGraph {
    graph: candle_core::cuda_backend::cudarc::driver::CudaGraph,
    /// The fused attention's real-key count baked into the captured launches (None: the masked path).
    kv_real: Option<usize>,
    x_in: Tensor,
    temb_in: Tensor,
    cache: Vec<(Tensor, Tensor)>,
    cos: Tensor,
    sin: Tensor,
    mask: Tensor,
    out: Tensor,
}

/// `BRAIN_SKIP_LAYERS`: VLM layers whose attention and MLP are skipped (comma list; ablation study), empty if unset.
fn skip_layers() -> Vec<usize> {
    std::env::var("BRAIN_SKIP_LAYERS").map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default()
}

/// `BRAIN_VLM_DEQUANT_ONCE` (number of leading VLM layers to keep dequantized), 0 if unset.
/// `BRAIN_VISION_DEQUANT_ONCE=1`: SigLIP + projector keep their weights dequantized (memory for speed, same math).
fn vision_dequant_once() -> bool {
    std::env::var("BRAIN_VISION_DEQUANT_ONCE").is_ok_and(|v| v == "1")
}

fn vlm_dequant_once_layers() -> usize {
    std::env::var("BRAIN_VLM_DEQUANT_ONCE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

pub struct Pi05 {
    cfg: Pi05Config,
    opts: crate::config::RuntimeOptions,
    one_step: OneStepMode,
    device: Device,
    dtype: DType,
    use_graph: std::cell::Cell<bool>,
    #[cfg(feature = "cuda-graphs")]
    graph: std::cell::RefCell<Option<DenoiseGraph>>,
    /// Ours, or None when the TensorRT engines (`trt`) do SigLIP.
    siglip: Option<Siglip>,
    #[cfg(feature = "trt")]
    trt_siglip: Option<crate::trt::TrtSiglip>,
    embed_tokens: crate::embedding::EmbeddingRows,
    layers: Vec<JointLayer>,
    expert_norm: AdaRmsNorm,
    action_in_proj: QLinear,
    action_out_proj: QLinear,
    time_mlp_in: QLinear,
    time_mlp_out: QLinear,
}

impl Pi05 {
    /// Loads the f32 checkpoint or its W8 conversion (`brain_ref.w8`) onto `device`, activations in `dtype`.
    /// The token embedding is never loaded: the prompt's rows are read from the mmapped file and moved to `device`.
    pub fn load(dir: &Path, cfg: &Pi05Config, dtype: DType, device: &Device) -> crate::weights::anyhow_like::Result<Self> {
        let opts = crate::config::RuntimeOptions::from_env(cfg.steps);
        Self::load_with_options(dir, cfg, dtype, device, opts)
    }

    /// Loads the checkpoint with explicit per-engine `RuntimeOptions` (no global env-var mutation).
    pub fn load_with_options(
        dir: &Path,
        cfg: &Pi05Config,
        dtype: DType,
        device: &Device,
        opts: crate::config::RuntimeOptions,
    ) -> crate::weights::anyhow_like::Result<Self> {
        #[cfg(not(feature = "trt"))]
        if std::env::var_os("BRAIN_TRT_SIGLIP").is_some_and(|v| !v.is_empty()) {
            return Err("BRAIN_TRT_SIGLIP is set, but this binary was built without the `trt` feature: rebuild with --features cuda,trt (TensorRT 10 SigLIP engine), or unset it to run the Rust W8 SigLIP".into());
        }
        let _scope = crate::config::OptionsScope::enter(&opts);
        let weights = Weights::open(dir)?;
        if weights.total_params() >= 1_000_000_000 {
            crate::device::preflight_vram(device)?;
        }
        let vb = weights.var_builder(dtype, device)?;
        let log = |what: &str| {
            if std::env::var_os("BRAIN_LOG").is_some() {
                let free = std::fs::read_to_string("/proc/meminfo").ok().and_then(|m| {
                    Some(m.lines().filter(|l| ["MemFree", "MemAvailable", "Cached:", "NvMapMemUsed"].iter().any(|k| l.starts_with(k))).map(|l| l.split_whitespace().take(2).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join(", "))
                });
                eprintln!("load: {what}; {}", free.unwrap_or_else(|| "?".into()));
            }
        };
        let pg = vb.pp(ROOT).pp("paligemma");
        let ex = vb.pp(ROOT).pp("gemma_expert").pp("model");
        let (e, a) = (cfg.expert.width, cfg.max_action_dim);
        let one_step = if opts.drift_1step {
            let env_mode = OneStepMode::from_env();
            if env_mode != OneStepMode::Off { env_mode } else { OneStepMode::Direct }
        } else {
            OneStepMode::Off
        };
        let steps = if one_step != OneStepMode::Off { 1 } else { opts.denoise_steps };
        Ok(Self {
            // BRAIN_DENOISE_STEPS=n: fewer (or more) flow-matching steps than pi0.5's 10; BRAIN_DRIFT_1STEP forces 1.
            cfg: Pi05Config { steps, ..*cfg },
            opts,
            one_step,
            device: device.clone(),
            dtype,
            use_graph: std::cell::Cell::new(cfg!(feature = "cuda-graphs") && device.is_cuda() && std::env::var_os("BRAIN_NO_GRAPH").is_none()),
            #[cfg(feature = "cuda-graphs")]
            graph: std::cell::RefCell::new(None),
            #[cfg(feature = "trt")]
            trt_siglip: match std::env::var_os("BRAIN_TRT_SIGLIP").filter(|v| !v.is_empty()) {
                Some(dir) => {
                    log("before tensorrt");
                    let t = crate::trt::TrtSiglip::load(std::path::Path::new(&dir))?;
                    log("tensorrt siglip");
                    Some(t)
                }
                None => None,
            },
            siglip: if cfg!(feature = "trt") && std::env::var_os("BRAIN_TRT_SIGLIP").is_some_and(|v| !v.is_empty()) {
                None
            } else {
                let s = Siglip::new(pg.pp("model.vision_tower.vision_model"), pg.pp("model.multi_modal_projector.linear"), cfg.vision_dequant_once || vision_dequant_once())?;
                log("siglip");
                Some(s)
            },
            // Tied embedding: stored once as lm_head (see test_reference_model_matches_inventory).
            embed_tokens: crate::embedding::EmbeddingRows::open(&weights.file, &format!("{ROOT}.paligemma.lm_head.weight"))?,
            layers: (0..cfg.vlm.depth)
                .map(|i| {
                    // BRAIN_VLM_DEQUANT_ONCE=N: the first N VLM layers keep their weights dequantized (bf16, +110 MB
                    // each) instead of dequantizing on every chunk: memory for speed, same arithmetic, same actions.
                    let mut c = *cfg;
                    c.vlm.dequant_once |= i < vlm_dequant_once_layers();
                    // BRAIN_EXPERT_DEQUANT_ONCE=0: a quantized expert (`w8 --study expert8`) stays 8-bit in memory
                    // and is dequantized on every call (180 per chunk): half the expert's RAM, at a speed cost.
                    c.expert.dequant_once &= std::env::var("BRAIN_EXPERT_DEQUANT_ONCE").map_or(true, |v| v != "0");
                    let l = JointLayer::new(&c, pg.pp(format!("model.language_model.layers.{i}")), ex.pp(format!("layers.{i}")));
                    log(&format!("layer {i}"));
                    l
                })
                .collect::<Result<_>>()?,
            expert_norm: AdaRmsNorm::new(e, e, 1e-6, ex.pp("norm"))?,
            action_in_proj: QLinear::load(a, e, true, vb.pp("action_in_proj"), true)?,
            action_out_proj: QLinear::load(e, a, true, vb.pp("action_out_proj"), true)?,
            time_mlp_in: QLinear::load(e, e, true, vb.pp("time_mlp_in"), true)?,
            time_mlp_out: QLinear::load(e, e, true, vb.pp("time_mlp_out"), true)?,
        })
    }

    /// Which SigLIP vision backend this loaded engine actually executes (`"tensorrt-fp16"` or `"rust-w8"`).
    pub fn siglip_backend(&self) -> &'static str {
        if self.siglip.is_none() { "tensorrt-fp16" } else { "rust-w8" }
    }

    /// Resolved per-engine runtime options.
    pub fn options(&self) -> &crate::config::RuntimeOptions {
        &self.opts
    }

    /// SigLIP over the real cameras: our kernels, or the TensorRT engine (`trt`, `BRAIN_TRT_SIGLIP`).
    fn embed_images(&self, images: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "trt")]
        if let Some(t) = &self.trt_siglip {
            return t.embed(images)?.to_dtype(self.dtype);
        }
        match &self.siglip {
            Some(s) => s.embed(images),
            None => candle_core::bail!("no SigLIP loaded"),
        }
    }

    /// Image tokens, then language tokens scaled by sqrt(width) (Gemma's scaled word embedding). Returns the prefix
    /// embeddings (1,P,W), its pad mask (1,P) as 0/1, and, when every pad token is at the end (the trimmed layout),
    /// how many tokens come before them (for the FlashInfer attention, which then needs no mask).
    fn embed_prefix(&self, obs: &Observation) -> Result<(Tensor, Tensor, Option<usize>)> {
        let (dev, dt) = (&self.device, self.dtype);
        // All real cameras go through SigLIP as one batch (weights dequantized once, bigger matmuls); a masked
        // camera's tokens get exactly zero attention, so it gets zeros instead of 27 SigLIP layers.
        let real: Vec<Tensor> = obs.images.iter().zip(&obs.image_mask).filter(|(_, &r)| r).map(|(i, _)| i.clone()).collect();
        let tokens = if real.is_empty() {
            None
        } else {
            Some(self.embed_images(&Tensor::cat(&real, 0)?.to_device(dev)?.to_dtype(dt)?)?)
        };
        let mut embs = Vec::new();
        let mut pads = Vec::new();
        let mut next = 0;
        // Masked cameras and prompt padding are dropped from the prefix (unless BRAIN_KEEP_PADDING is set): no token
        // may attend to them, and they do not advance the RoPE positions (cumsum of the pad mask), so the real tokens
        // see exactly the same keys and positions. Saves their trip through all 18 VLM layers (LIBERO: 968 -> ~560).
        let keep_padding = std::env::var_os("BRAIN_KEEP_PADDING").is_some();
        for &is_real in &obs.image_mask {
            let t = match (&tokens, is_real) {
                (Some(all), true) => {
                    next += 1;
                    all.narrow(0, next - 1, 1)?
                }
                _ if !keep_padding => continue,
                _ => Tensor::zeros((1, crate::siglip::PATCHES, crate::siglip::OUT), dt, dev)?,
            };
            pads.push(Tensor::full(if is_real { 1f32 } else { 0f32 }, (1, t.dim(1)?), dev)?);
            embs.push(t);
        }
        let (ids, id_mask) = if keep_padding { (obs.ids.clone(), obs.id_mask.clone()) } else { trim_right_padding(&obs.ids, &obs.id_mask)? };
        // Real tokens before any padding: all image tokens (masked cameras were dropped) plus the prompt's leading
        // run of ones, if the prompt's padding is all at its end.
        let real_prefix = if keep_padding {
            None
        } else {
            let m: Vec<f32> = id_mask.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
            let n = m.iter().take_while(|&&v| v > 0.5).count();
            let images: usize = embs.iter().map(|e| e.dim(1)).sum::<Result<usize>>()?;
            m[n..].iter().all(|&v| v < 0.5).then_some(images + n)
        };
        let lang = self.embed_tokens.gather(&ids)?.unsqueeze(0)?.to_device(dev)?.to_dtype(dt)?;
        embs.push((lang * (self.cfg.vlm.width as f64).sqrt())?);
        pads.push(id_mask.to_device(dev)?.to_dtype(DType::F32)?);
        Ok((Tensor::cat(&embs, 1)?, Tensor::cat(&pads, 1)?, real_prefix))
    }

    /// Sinusoidal time embedding (openpi `create_sinusoidal_pos_embedding`), computed in f64 then cast to f32.
    fn time_embedding(&self, t: f32, device: &Device) -> Result<Tensor> {
        let half = self.cfg.expert.width / 2;
        let scale = |i: usize| {
            let frac = i as f64 / (half - 1) as f64;
            2.0 * std::f64::consts::PI / (MIN_PERIOD * (MAX_PERIOD / MIN_PERIOD).powf(frac))
        };
        let (sin, cos): (Vec<f32>, Vec<f32>) =
            (0..half).map(|i| ((t as f64 * scale(i)).sin() as f32, (t as f64 * scale(i)).cos() as f32)).unzip();
        Tensor::from_vec([sin, cos].concat(), (1, 2 * half), device)?.to_dtype(self.dtype)
    }

    /// The (1,50,32) action chunk in the model's normalized space, as f32 on the CPU.
    pub fn sample_actions(&self, obs: &Observation, noise: &Tensor) -> Result<Tensor> {
        self.sample_actions_timed(obs, noise).map(|(a, _)| a)
    }

    pub fn sample_actions_timed(&self, obs: &Observation, noise: &Tensor) -> Result<(Tensor, StepTimes)> {
        self.sample(obs, noise, false, None).map(|(a, t, _)| (a, t))
    }

    /// Real-time chunking: the chunk continues `rtc.actions`, which come back unchanged as its first d actions.
    pub fn sample_actions_rtc(&self, obs: &Observation, noise: &Tensor, rtc: &RtcPrefix) -> Result<(Tensor, StepTimes)> {
        let (out, times, _) = self.sample(obs, noise, false, Some(rtc))?;
        // The committed actions exactly as given (in bf16 they went through a rounding on the device).
        let (_, d, a) = rtc.actions.dims3()?;
        let given = rtc.actions.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let head = Tensor::cat(&[&given, &out.narrow(1, 0, d)?.narrow(2, a, out.dim(2)? - a)?], 2)?;
        Ok((Tensor::cat(&[&head, &out.narrow(1, d, out.dim(1)? - d)?], 1)?, times))
    }

    /// Also returns Anvil's prefix memory for the C2C link (issue #33): per VLM layer the keys before RoPE (so a
    /// receiver can apply its own positions) and the values, (1, 1, prefix, 256) each, plus the prefix pad mask.
    pub fn sample_actions_with_memory(&self, obs: &Observation, noise: &Tensor) -> Result<(Tensor, PrefixMemory)> {
        self.sample(obs, noise, true, None).map(|(a, _, m)| (a, m.expect("requested")))
    }

    fn sample(
        &self,
        obs: &Observation,
        noise: &Tensor,
        keep_memory: bool,
        rtc: Option<&RtcPrefix>,
    ) -> Result<(Tensor, StepTimes, Option<PrefixMemory>)> {
        let _scope = crate::config::OptionsScope::enter(&self.opts);
        let device = &self.device;
        let t0 = std::time::Instant::now();
        let (mut x, prefix_pad, real_prefix) = self.embed_prefix(obs)?;
        // FlashInfer attention for the prefix (`flashinfer` feature, BRAIN_FLASHINFER=1): keys limited to the real
        // tokens, so no mask is needed; the padding rows' outputs are never read by a real token or the action expert.
        let fi_real = real_prefix.filter(|_| crate::fi::enabled() && matches!(self.dtype, DType::BF16 | DType::F16));
        // Our fused attention (`BRAIN_ATTN=1`, kernels/attn.cu): same condition, bf16 on sm_80+ only.
        let own_real = real_prefix.filter(|_| crate::attn::enabled() && self.dtype == DType::BF16 && crate::device::device_supports_sm80_ptx(device));
        device.synchronize()?;
        let images_ms = t0.elapsed().as_secs_f64() * 1e3;
        let n_prefix = x.dim(1)?;
        let prefix_mask = make_att_2d_masks(&prefix_pad, &prefix_pad.zeros_like()?)?;
        let prefix_pos = (prefix_pad.cumsum(1)? - 1.0)?;
        let (cos, sin) = self.layers[0].vlm.rope.cos_sin(&prefix_pos)?;
        let scale = (self.cfg.vlm.head_dim as f64).powf(-0.5);

        let mut cache: Vec<(Tensor, Tensor)> = Vec::with_capacity(self.layers.len());
        let mut memory = keep_memory.then(|| PrefixMemory { layers: Vec::new(), pad: prefix_pad.clone() });
        let last = self.layers.len() - 1;
        let skip = skip_layers();
        for (i, layer) in self.layers.iter().enumerate() {
            // Ablation study (BRAIN_SKIP_LAYERS=3,7): a skipped layer still gives the action expert its keys/values
            // (it reads every layer's), but its attention and MLP are not run: the hidden state passes through it.
            // Lossy; for measuring which layers matter (GOAL-0.1S.md).
            if (i == last && std::env::var_os("BRAIN_FULL_LAST_LAYER").is_none()) || skip.contains(&i) {
                // The action expert reads only this layer's keys and values; its attention output and MLP feed
                // nothing (pi0.5 never uses the VLM's final hidden state), so they are not computed. Exact.
                let (k, v) = layer.vlm.project_kv(&x)?;
                if let Some(m) = memory.as_mut() {
                    m.layers.push((k.clone(), v.clone()));
                }
                cache.push((Rope::apply(&k, &cos, &sin)?, v));
                if i == last {
                    break;
                }
                continue;
            }
            let p = layer.vlm.project(&x, None)?;
            if let Some(m) = memory.as_mut() {
                m.layers.push((p.k.clone(), p.v.clone()));
            }
            let k = Rope::apply(&p.k, &cos, &sin)?;
            let att = match (own_real, fi_real) {
                (Some(n), _) => crate::attn::attention(&Rope::apply_token_major(&p.q, &cos, &sin)?, &k, &p.v, n, scale)?,
                (None, Some(n)) => crate::fi::prefill(&Rope::apply_token_major(&p.q, &cos, &sin)?, &k, &p.v, n, scale)?,
                (None, None) => attend(&p.q, &k, &p.v, (&cos, &sin), &prefix_mask, scale, None)?,
            };
            x = layer.vlm.finish(&x, &att, p.gate.as_ref(), None)?;
            cache.push((k, p.v));
        }

        device.synchronize()?;
        let prefix_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = std::time::Instant::now();
        let chunk = self.cfg.chunk;
        let n_real = prefix_pad.sum_all()?.to_scalar::<f32>()?;
        let suffix_pos = (Tensor::arange(0f32, chunk as f32, device)? + n_real as f64)?.unsqueeze(0)?;
        let (s_cos, s_sin) = self.layers[0].vlm.rope.cos_sin(&suffix_pos)?;
        // Keys/values of every layer live in one buffer per layer: the prefix, then a 64-row tail (the 50 action tokens
        // + masked padding). Each denoising step writes only its 50 rows instead of re-concatenating the whole prefix,
        // and the attention length becomes a multiple of 64 (n_prefix is a multiple of 32), which cuBLAS handles with
        // its fast kernels (882 keys fell back to slow ones). BRAIN_KV_CONCAT=1 restores the per-step concatenation.
        let tail = if std::env::var_os("BRAIN_KV_CONCAT").is_some() { chunk } else { chunk.div_ceil(64) * 64 };
        // Fused attention for the expert too: with every prefix token real the suffix mask is [ones | zero tail], so
        // the kernel's `kv_real` = prefix + chunk says it all (and the keys stay row-major, the kernel's layout).
        let expert_real = own_real.filter(|&n| n == n_prefix && tail != chunk).map(|n| n + chunk);
        if tail != chunk {
            cache = cache
                .into_iter()
                .map(|(k, v)| {
                    let full = |x: &Tensor| -> Result<Tensor> {
                        let (b, h, _, d) = x.dims4()?;
                        let buf = Tensor::zeros((b, h, n_prefix + tail, d), x.dtype(), x.device())?;
                        buf.slice_set(&x.contiguous()?, 2, 0)?;
                        Ok(buf)
                    };
                    let k = full(&k)?;
                    // Keys kept transposed, (1, 1, D, S), so a denoising step writes only its new columns instead of
                    // every step re-transposing the whole key buffer (183 copies per chunk; denoise -3 ms on the 3060,
                    // same actions). BRAIN_EXPERT_KT=0 restores the copy.
                    let k = if expert_kt() && crate::fused::half16(&k) && expert_real.is_none() { k.transpose(2, 3)?.contiguous()? } else { k };
                    Ok((k, full(&v)?))
                })
                .collect::<Result<_>>()?;
        }
        let mut mask_parts = vec![prefix_pad.unsqueeze(1)?.broadcast_as((1, chunk, n_prefix))?, Tensor::ones((1, chunk, chunk), DType::F32, device)?];
        if tail > chunk {
            mask_parts.push(Tensor::zeros((1, chunk, tail - chunk), DType::F32, device)?);
        }
        let suffix_mask = Tensor::cat(&mask_parts, 2)?;

        let dt = -1.0 / self.cfg.steps as f64;
        let noise = noise.to_device(device)?.to_dtype(self.dtype)?;
        let rtc = rtc.map(|r| self.rtc_prefix(r, &noise)).transpose()?;
        let mut x_t = noise.clone();
        for step in 0..self.cfg.steps {
            let t = (1.0 + step as f64 * dt) as f32;
            let temb = match &rtc {
                Some(r) => {
                    x_t = r.clamp(&x_t, &noise, t as f64)?;
                    r.time_embedding(self, t, device)?
                }
                None => self.time_embedding(t, device)?,
            };
            let v = if self.use_graph.get() {
                self.velocity_graph(&x_t, &temb, &cache, &s_cos, &s_sin, &suffix_mask, scale, expert_real, step == 0)?
            } else {
                self.velocity(&x_t, &temb, &cache, &s_cos, &s_sin, &suffix_mask, scale, expert_real)?
            };
            x_t = apply_denoise_step(&x_t, &v, dt, self.one_step)?;
            if let Some(r) = &rtc {
                let t_next = if step + 1 == self.cfg.steps { 0.0 } else { 1.0 + (step + 1) as f64 * dt };
                x_t = r.clamp(&x_t, &noise, t_next)?;
            }
        }
        let out = x_t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        device.synchronize()?;
        Ok((out, StepTimes { images_ms, prefix_ms, denoise_ms: t1.elapsed().as_secs_f64() * 1e3 }, memory))
    }
}

/// An RTC prefix on the device: the committed actions padded to the chunk, and where they apply.
struct RtcState {
    prefix: Tensor,
    keep: Tensor,
    d: usize,
    mode: RtcMode,
}

impl Pi05 {
    fn rtc_prefix(&self, r: &RtcPrefix, noise: &Tensor) -> Result<RtcState> {
        let (b, h, a_full) = noise.dims3()?;
        let (rb, d, a) = r.actions.dims3()?;
        if rb != b || d >= h || a > a_full {
            candle_core::bail!("rtc prefix {:?} does not fit a chunk {:?} (needs d < {h})", r.actions.dims(), noise.dims());
        }
        let prefix = r.actions.to_device(noise.device())?.to_dtype(noise.dtype())?;
        let prefix = prefix.pad_with_zeros(2, 0, a_full - a)?.pad_with_zeros(1, 0, h - d)?;
        let keep: Vec<u8> = (0..h).flat_map(|i| std::iter::repeat_n((i < d) as u8, a_full)).collect();
        let keep = Tensor::from_vec(keep, (1, h, a_full), noise.device())?.broadcast_as((b, h, a_full))?.contiguous()?;
        Ok(RtcState { prefix, keep, d, mode: r.mode })
    }
}

impl RtcState {
    /// x with its first d actions replaced: by the prefix (trained), or by the prefix noised to time t (inpaint).
    fn clamp(&self, x: &Tensor, noise: &Tensor, t: f64) -> Result<Tensor> {
        let target = match self.mode {
            RtcMode::Trained => self.prefix.clone(),
            RtcMode::Inpaint => ((noise * t)? + (&self.prefix * (1.0 - t))?)?,
        };
        self.keep.where_cond(&target, x)
    }

    /// Trained mode: per-token time embedding (1, H, W), the prefix at t = 0. Inpaint: the shared one.
    fn time_embedding(&self, m: &Pi05, t: f32, device: &Device) -> Result<Tensor> {
        let e_t = m.time_embedding(t, device)?;
        if self.mode == RtcMode::Inpaint {
            return Ok(e_t);
        }
        let (h, w) = (self.keep.dim(1)?, e_t.dim(1)?);
        // Always per-token in trained mode, also for d = 0: the denoising CUDA graph keeps one shape.
        let rest = e_t.broadcast_as((h - self.d, w))?;
        let all = if self.d == 0 { rest.contiguous()? } else { Tensor::cat(&[&m.time_embedding(0.0, device)?.broadcast_as((self.d, w))?, &rest], 0)? };
        all.unsqueeze(0)
    }
}

/// RoPE on q then one-KV-head attention: in bf16 token-major (no transpose of the result back to (B, T, H*D);
/// `BRAIN_HEAD_MAJOR=1` restores the head-major path), else the reference path.
/// The action expert's key buffers are stored transposed (see `sample`; off with `BRAIN_EXPERT_KT=0`).
fn expert_kt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BRAIN_EXPERT_KT").map_or(true, |v| v != "0") && std::env::var_os("BRAIN_KV_CONCAT").is_none())
}

fn attend(q: &Tensor, k: &Tensor, v: &Tensor, (cos, sin): (&Tensor, &Tensor), mask: &Tensor, scale: f64, kv_real: Option<usize>) -> Result<Tensor> {
    if let Some(n) = kv_real.filter(|_| {
        crate::attn::enabled()
            && q.dtype() == DType::BF16
            && crate::device::device_supports_sm80_ptx(q.device())
            && k.dim(1).is_ok_and(|h| h == 1)
    }) {
        // Fused: keys [0, n) are the real ones, the mask is implied (see `sample`).
        return crate::attn::attention(&Rope::apply_token_major(q, cos, sin)?, k, v, n, scale);
    }
    if crate::fused::half16(&q) && k.dim(1)? == 1 && std::env::var_os("BRAIN_HEAD_MAJOR").is_none() {
        return crate::gemma::attention_token_major(&Rope::apply_token_major(q, cos, sin)?, k, v, mask, scale);
    }
    attention(&Rope::apply(q, cos, sin)?, k, v, mask, scale)
}

/// Anvil's prefix memory: per VLM layer (keys before RoPE, values), and the prefix pad mask (1, prefix).
pub struct PrefixMemory {
    pub layers: Vec<(Tensor, Tensor)>,
    pub pad: Tensor,
}

/// Right padding of the prompt, cut to the next multiple of 32 real tokens (a few prefix lengths, so the denoising CUDA
/// graph is rarely re-captured). Masks that are not a run of ones then zeros are left as they are.
fn trim_right_padding(ids: &Tensor, mask: &Tensor) -> Result<(Tensor, Tensor)> {
    let m: Vec<f32> = mask.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let n = m.iter().take_while(|&&v| v > 0.5).count();
    if m[n..].iter().any(|&v| v > 0.5) {
        return Ok((ids.clone(), mask.clone()));
    }
    let keep = n.div_ceil(32).max(1) * 32;
    let keep = keep.min(m.len());
    let last = ids.rank() - 1;
    Ok((ids.narrow(last, 0, keep)?, mask.narrow(mask.rank() - 1, 0, keep)?))
}

impl Pi05 {
    /// CUDA Graph replay of the denoising step on/off (default on for CUDA; `BRAIN_NO_GRAPH=1` turns it off).
    pub fn set_cuda_graph(&self, on: bool) {
        self.use_graph.set(on && self.device.is_cuda());
    }

    /// The flow-matching velocity for one denoising step: time MLP, 18 expert layers over the cached prefix, final
    /// adaptive norm, output projection.
    #[allow(clippy::too_many_arguments)]
    fn velocity(
        &self,
        x_t: &Tensor,
        temb: &Tensor,
        cache: &[(Tensor, Tensor)],
        cos: &Tensor,
        sin: &Tensor,
        mask: &Tensor,
        scale: f64,
        kv_real: Option<usize>,
    ) -> Result<Tensor> {
        let cond = self.time_mlp_out.forward(&self.time_mlp_in.forward(temb)?.silu()?)?.silu()?;
        let mut h = self.action_in_proj.forward(x_t)?;
        for (layer, (k_prefix, v_prefix)) in self.layers.iter().zip(cache) {
            h = expert_step(&layer.expert, &h, &cond, k_prefix, v_prefix, (cos, sin), mask, scale, kv_real)?;
        }
        let (h, _) = self.expert_norm.forward(&h, &cond)?;
        self.action_out_proj.forward(&h)
    }

    /// `velocity` through a CUDA Graph: the ~1,000 small kernel launches of one step become one graph launch (the
    /// step was CPU-launch bound: 2.19 of 2.52 ms enqueueing, `examples/launch_bound.rs`). Captured on first use;
    /// later calls copy their inputs into the graph's fixed buffers (`new_prefix`: also this chunk's prefix K/V,
    /// positions and mask) and replay. Same kernels, same inputs: bit-identical (`cuda_graph_is_bit_identical`).
    #[allow(clippy::too_many_arguments)]
    fn velocity_graph(
        &self,
        x_t: &Tensor,
        temb: &Tensor,
        cache: &[(Tensor, Tensor)],
        cos: &Tensor,
        sin: &Tensor,
        mask: &Tensor,
        scale: f64,
        kv_real: Option<usize>,
        new_prefix: bool,
    ) -> Result<Tensor> {
        #[cfg(not(feature = "cuda-graphs"))]
        {
            let _ = new_prefix;
            self.velocity(x_t, temb, cache, cos, sin, mask, scale, kv_real)
        }
        #[cfg(feature = "cuda-graphs")]
        {
            use candle_core::cuda_backend::cudarc::driver::{result::set_block_pool, sys};
            let Device::Cuda(dev) = &self.device else { return self.velocity(x_t, temb, cache, cos, sin, mask, scale, kv_real) };
            let mut slot = self.graph.borrow_mut();
            // Also the time embedding's shape: per-token (RTC, trained mode) or one row.
            let fits = slot.as_ref().is_some_and(|g| {
                g.cache.first().map(|c| c.0.dims()) == cache.first().map(|c| c.0.dims()) && g.temb_in.dims() == temb.dims() && g.kv_real == kv_real
            });
            if !fits {
                static GRAPH_CAPTURE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
                struct BlockPoolGuard;
                impl BlockPoolGuard {
                    fn enter_pool_1() -> Self {
                        set_block_pool(1);
                        Self
                    }
                }
                impl Drop for BlockPoolGuard {
                    fn drop(&mut self) {
                        set_block_pool(0);
                    }
                }
                let _capture_serial = GRAPH_CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                // Graph buffers: own, contiguous storage (refilled in place with slice_set on later calls).
                let own = |t: &Tensor| t.contiguous()?.copy();
                let g_cache: Vec<(Tensor, Tensor)> = cache.iter().map(|(k, v)| Ok((own(k)?, own(v)?))).collect::<Result<_>>()?;
                let (x_in, temb_in, g_cos, g_sin, g_mask) = (own(x_t)?, own(temb)?, own(cos)?, own(sin)?, own(mask)?);
                let stream = dev.cuda_stream();
                // candle uploads small shape/stride arrays from host memory; captured as-is they would point at freed
                // host buffers. With this guard candle keeps device copies of them, filled by one warm-up run, and the
                // capture reuses those (candle errors instead of capturing a host copy).
                let _htod = dev.enable_cuda_graph_htod_cache();
                self.velocity(&x_in, &temb_in, &g_cache, &g_cos, &g_sin, &g_mask, scale, kv_real)?;
                self.device.synchronize()?;
                // Single stream: cudarc's cross-stream event tracking would record waits on pre-capture events.
                // SAFETY: brain-rt uses one stream per device.
                unsafe { stream.context().disable_event_tracking() };
                // Everything allocated during capture goes to pool 1 and stays the graph's (see jetson-sync-alloc.sh).
                // `BlockPoolGuard` guarantees `set_block_pool(0)` on any error or unwind path.
                let (graph, out) = {
                    let _pool_guard = BlockPoolGuard::enter_pool_1();
                    stream
                        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                        .map_err(|e| candle_core::Error::Msg(format!("{e:?}")))?;
                    let out = self.velocity(&x_in, &temb_in, &g_cache, &g_cos, &g_sin, &g_mask, scale, kv_real);
                    let end = stream.end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
                    let out = out?;
                    let graph = end
                        .map_err(|e| candle_core::Error::Msg(format!("{e:?}")))?
                        .ok_or_else(|| candle_core::Error::Msg("empty CUDA graph".into()))?;
                    (graph, out)
                };
                *slot = Some(DenoiseGraph { graph, kv_real, x_in, temb_in, cache: g_cache, cos: g_cos, sin: g_sin, mask: g_mask, out });
            } else {
                let g = slot.as_ref().unwrap();
                g.x_in.slice_set(&x_t.contiguous()?, 0, 0)?;
                g.temb_in.slice_set(&temb.contiguous()?, 0, 0)?;
                if new_prefix {
                    for ((gk, gv), (k, v)) in g.cache.iter().zip(cache) {
                        gk.slice_set(&k.contiguous()?, 0, 0)?;
                        gv.slice_set(&v.contiguous()?, 0, 0)?;
                    }
                    g.cos.slice_set(&cos.contiguous()?, 0, 0)?;
                    g.sin.slice_set(&sin.contiguous()?, 0, 0)?;
                    g.mask.slice_set(&mask.contiguous()?, 0, 0)?;
                }
            }
            let g = slot.as_ref().unwrap();
            g.graph.launch().map_err(|e| candle_core::Error::Msg(format!("{e:?}")))?;
            // `out` is overwritten by the next launch; hand back a copy.
            let out = g.out.copy()?;
            if std::env::var_os("BRAIN_GRAPH_CHECK").is_some() {
                let eager = self.velocity(x_t, temb, cache, cos, sin, mask, scale, kv_real)?;
                let stat = |t: &Tensor| -> Result<f32> { t.to_dtype(DType::F32)?.abs()?.flatten_all()?.max(0)?.to_scalar() };
                eprintln!(
                    "graph check: |graph| {} |eager| {} |diff| {}",
                    stat(&out)?,
                    stat(&eager)?,
                    stat(&(out.to_dtype(DType::F32)? - eager.to_dtype(DType::F32)?)?)?
                );
            }
            Ok(out)
        }
    }
}

/// One action-expert layer during denoising: the suffix attends to the cached prefix K/V plus itself.
/// Shared by `Pi05::sample_actions` and `brain-rt bench`.
#[allow(clippy::too_many_arguments)]
pub fn expert_step(
    expert: &crate::gemma::GemmaDecoderLayer,
    h: &Tensor,
    cond: &Tensor,
    k_prefix: &Tensor,
    v_prefix: &Tensor,
    (cos, sin): (&Tensor, &Tensor),
    mask: &Tensor,
    scale: f64,
    kv_real: Option<usize>,
) -> Result<Tensor> {
    let p = expert.project(h, Some(cond))?;
    let k_new = Rope::apply(&p.k, cos, sin)?;
    let (s_all, t) = (mask.dim(2)?, h.dim(1)?);
    if expert_kt() && crate::fused::half16(&p.q) && k_prefix.dim(3)? == s_all {
        // Transposed key buffer (1, 1, D, S): write this step's keys as columns, attend with K^T as it is.
        let n_prefix = s_all - t.div_ceil(64) * 64;
        k_prefix.slice_set(&k_new.transpose(2, 3)?.contiguous()?, 3, n_prefix)?;
        v_prefix.slice_set(&p.v.contiguous()?, 2, n_prefix)?;
        let att = crate::gemma::attention_token_major_kt(&Rope::apply_token_major(&p.q, cos, sin)?, &k_prefix.squeeze(1)?, v_prefix, mask, scale)?;
        return expert.finish(h, &att, p.gate.as_ref(), Some(cond));
    }
    let (k, v) = if k_prefix.dim(2)? == s_all {
        // Preallocated [prefix | tail] buffers (see sample): write this step's rows in place, right after the prefix.
        let n_prefix = s_all - t.div_ceil(64) * 64;
        k_prefix.slice_set(&k_new.contiguous()?, 2, n_prefix)?;
        v_prefix.slice_set(&p.v.contiguous()?, 2, n_prefix)?;
        (k_prefix.clone(), v_prefix.clone())
    } else {
        (Tensor::cat(&[k_prefix, &k_new], 2)?, Tensor::cat(&[v_prefix, &p.v], 2)?)
    };
    let prealloc = k_prefix.dim(2)? == s_all;
    let att = attend(&p.q, &k, &v, (cos, sin), mask, scale, kv_real.filter(|_| prealloc))?;
    expert.finish(h, &att, p.gate.as_ref(), Some(cond))
}

#[cfg(test)]
mod drift_1step_tests {
    use super::*;

    fn cpu_f32_ptr(t: &Tensor) -> *const f32 {
        let (storage, _) = t.storage_and_layout();
        match &*storage {
            candle_core::Storage::Cpu(candle_core::CpuStorage::F32(buf)) => buf.as_ptr(),
            _ => panic!("expected CPU f32 tensor storage"),
        }
    }

    #[test]
    fn parse_one_step_mode_variants() {
        assert_eq!(OneStepMode::parse(""), Some(OneStepMode::Off));
        assert_eq!(OneStepMode::parse("0"), Some(OneStepMode::Off));
        assert_eq!(OneStepMode::parse("off"), Some(OneStepMode::Off));
        assert_eq!(OneStepMode::parse("false"), Some(OneStepMode::Off));
        assert_eq!(OneStepMode::parse("  OFF "), Some(OneStepMode::Off));
        assert_eq!(OneStepMode::parse("1"), Some(OneStepMode::Direct));
        assert_eq!(OneStepMode::parse("true"), Some(OneStepMode::Direct));
        assert_eq!(OneStepMode::parse("  TRUE "), Some(OneStepMode::Direct));
        assert_eq!(OneStepMode::parse("direct"), Some(OneStepMode::Direct));
        assert_eq!(OneStepMode::parse("drift"), Some(OneStepMode::Direct));
        assert_eq!(OneStepMode::parse("velocity"), Some(OneStepMode::Velocity));
        assert_eq!(OneStepMode::parse("vel"), Some(OneStepMode::Velocity));
        assert_eq!(OneStepMode::parse("bogus"), None);
        assert_eq!(OneStepMode::parse("dirct"), None);
    }

    #[test]
    fn from_raw_or_warn_accepts_aliases_and_falls_back_on_typo() {
        assert_eq!(OneStepMode::from_raw_or_warn("true"), OneStepMode::Direct);
        assert_eq!(OneStepMode::from_raw_or_warn("1"), OneStepMode::Direct);
        assert_eq!(OneStepMode::from_raw_or_warn("direct"), OneStepMode::Direct);
        assert_eq!(OneStepMode::from_raw_or_warn("velocity"), OneStepMode::Velocity);
        assert_eq!(OneStepMode::from_raw_or_warn("off"), OneStepMode::Off);
        // Unknown typo logs a warning to stderr and safely falls back to Off.
        assert_eq!(OneStepMode::from_raw_or_warn("dirct_typo"), OneStepMode::Off);
    }

    #[test]
    fn apply_denoise_step_direct_vs_velocity_vs_euler() {
        let x1 = Tensor::new(&[[[1.5f32, -2.0]]], &Device::Cpu).unwrap();
        let v = Tensor::new(&[[[0.4f32, 0.5]]], &Device::Cpu).unwrap();

        // Direct DBPO/Drift: x_0 = v directly
        let d = apply_denoise_step(&x1, &v, -1.0, OneStepMode::Direct).unwrap().to_vec3::<f32>().unwrap();
        assert!((d[0][0][0] - 0.4).abs() < 1e-6);
        assert!((d[0][0][1] - 0.5).abs() < 1e-6);

        // Velocity 1-step (dt = -1.0): x_0 = x_1 - v = [1.1, -2.5]
        let vel = apply_denoise_step(&x1, &v, -1.0, OneStepMode::Velocity).unwrap().to_vec3::<f32>().unwrap();
        assert!((vel[0][0][0] - 1.1).abs() < 1e-6);
        assert!((vel[0][0][1] - (-2.5)).abs() < 1e-6);

        // Multi-step Euler (5 steps, dt = -0.2): x_t + (-0.2)*v = [1.42, -2.1]
        let eu = apply_denoise_step(&x1, &v, -0.2, OneStepMode::Off).unwrap().to_vec3::<f32>().unwrap();
        assert!((eu[0][0][0] - 1.42).abs() < 1e-6);
        assert!((eu[0][0][1] - (-2.1)).abs() < 1e-6);
    }

    #[test]
    fn apply_denoise_step_direct_materializes_distinct_storage_not_aliasing_v() {
        let x1 = Tensor::new(&[[[1.5f32, -2.0]]], &Device::Cpu).unwrap();
        let v = Tensor::new(&[[[0.4f32, 0.5]]], &Device::Cpu).unwrap();

        let out = apply_denoise_step(&x1, &v, -1.0, OneStepMode::Direct).unwrap();
        assert_ne!(
            cpu_f32_ptr(&out),
            cpu_f32_ptr(&v),
            "OneStepMode::Direct must allocate fresh owned storage instead of aliasing v"
        );

        // Simulate a subsequent CUDA-graph replay overwriting `v`'s scratch buffer in place.
        let clobber = Tensor::new(&[[[-99.0f32, 123.0]]], &Device::Cpu).unwrap();
        v.slice_set(&clobber, 0, 0).unwrap();

        let vals = out.to_vec3::<f32>().unwrap();
        assert!((vals[0][0][0] - 0.4).abs() < 1e-6, "out was clobbered when v was reused");
        assert!((vals[0][0][1] - 0.5).abs() < 1e-6, "out was clobbered when v was reused");

        // Also verify non-contiguous (transposed) input `v` produces a contiguous owned copy.
        let base = Tensor::new(&[[[1.0f32, 2.0], [3.0, 4.0]]], &Device::Cpu).unwrap();
        let v_noncontig = base.transpose(1, 2).unwrap();
        assert!(!v_noncontig.is_contiguous());
        let out_nc = apply_denoise_step(&base, &v_noncontig, -1.0, OneStepMode::Direct).unwrap();
        assert!(out_nc.is_contiguous());
        assert_ne!(cpu_f32_ptr(&out_nc), cpu_f32_ptr(&base));
        assert_eq!(out_nc.to_vec3::<f32>().unwrap(), vec![vec![vec![1.0, 3.0], vec![2.0, 4.0]]]);
    }
}
