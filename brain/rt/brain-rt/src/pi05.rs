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

pub struct Pi05 {
    cfg: Pi05Config,
    device: Device,
    dtype: DType,
    siglip: Siglip,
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
        let weights = Weights::open(dir)?;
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
        Ok(Self {
            cfg: *cfg,
            device: device.clone(),
            dtype,
            siglip: {
                let s = Siglip::new(pg.pp("model.vision_tower.vision_model"), pg.pp("model.multi_modal_projector.linear"))?;
                log("siglip");
                s
            },
            // Tied embedding: stored once as lm_head (see test_reference_model_matches_inventory).
            embed_tokens: crate::embedding::EmbeddingRows::open(&weights.file, &format!("{ROOT}.paligemma.lm_head.weight"))?,
            layers: (0..cfg.vlm.depth)
                .map(|i| {
                    let l = JointLayer::new(cfg, pg.pp(format!("model.language_model.layers.{i}")), ex.pp(format!("layers.{i}")));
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

    /// Image tokens, then language tokens scaled by sqrt(width) (Gemma's scaled word embedding). Returns the prefix
    /// embeddings (1,P,W) and its pad mask (1,P) as 0/1.
    fn embed_prefix(&self, obs: &Observation) -> Result<(Tensor, Tensor)> {
        let (dev, dt) = (&self.device, self.dtype);
        // All real cameras go through SigLIP as one batch (weights dequantized once, bigger matmuls); a masked
        // camera's tokens get exactly zero attention, so it gets zeros instead of 27 SigLIP layers.
        let real: Vec<Tensor> = obs.images.iter().zip(&obs.image_mask).filter(|(_, &r)| r).map(|(i, _)| i.clone()).collect();
        let tokens = if real.is_empty() {
            None
        } else {
            Some(self.siglip.embed(&Tensor::cat(&real, 0)?.to_device(dev)?.to_dtype(dt)?)?)
        };
        let mut embs = Vec::new();
        let mut pads = Vec::new();
        let mut next = 0;
        for &is_real in &obs.image_mask {
            let t = match (&tokens, is_real) {
                (Some(all), true) => {
                    next += 1;
                    all.narrow(0, next - 1, 1)?
                }
                _ => Tensor::zeros((1, crate::siglip::PATCHES, crate::siglip::OUT), dt, dev)?,
            };
            pads.push(Tensor::full(if is_real { 1f32 } else { 0f32 }, (1, t.dim(1)?), dev)?);
            embs.push(t);
        }
        let lang = self.embed_tokens.gather(&obs.ids)?.unsqueeze(0)?.to_device(dev)?.to_dtype(dt)?;
        embs.push((lang * (self.cfg.vlm.width as f64).sqrt())?);
        pads.push(obs.id_mask.to_device(dev)?.to_dtype(DType::F32)?);
        Ok((Tensor::cat(&embs, 1)?, Tensor::cat(&pads, 1)?))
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
        let device = &self.device;
        let t0 = std::time::Instant::now();
        let (mut x, prefix_pad) = self.embed_prefix(obs)?;
        device.synchronize()?;
        let images_ms = t0.elapsed().as_secs_f64() * 1e3;
        let n_prefix = x.dim(1)?;
        let prefix_mask = make_att_2d_masks(&prefix_pad, &prefix_pad.zeros_like()?)?;
        let prefix_pos = (prefix_pad.cumsum(1)? - 1.0)?;
        let (cos, sin) = self.layers[0].vlm.rope.cos_sin(&prefix_pos)?;
        let scale = (self.cfg.vlm.head_dim as f64).powf(-0.5);

        let mut cache = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let p = layer.vlm.project(&x, None)?;
            let (q, k) = (Rope::apply(&p.q, &cos, &sin)?, Rope::apply(&p.k, &cos, &sin)?);
            let att = attention(&q, &k, &p.v, &prefix_mask, scale)?;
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
        let suffix_mask = Tensor::cat(
            &[&prefix_pad.unsqueeze(1)?.broadcast_as((1, chunk, n_prefix))?, &Tensor::ones((1, chunk, chunk), DType::F32, device)?],
            2,
        )?;

        let dt = -1.0 / self.cfg.steps as f64;
        let mut x_t = noise.to_device(device)?.to_dtype(self.dtype)?;
        for step in 0..self.cfg.steps {
            let t = (1.0 + step as f64 * dt) as f32;
            let cond = self.time_mlp_out.forward(&self.time_mlp_in.forward(&self.time_embedding(t, device)?)?.silu()?)?.silu()?;
            let mut h = self.action_in_proj.forward(&x_t)?;
            for (layer, (k_prefix, v_prefix)) in self.layers.iter().zip(&cache) {
                h = expert_step(&layer.expert, &h, &cond, k_prefix, v_prefix, (&s_cos, &s_sin), &suffix_mask, scale)?;
            }
            let (h, _) = self.expert_norm.forward(&h, &cond)?;
            x_t = (x_t + (self.action_out_proj.forward(&h)? * dt)?)?;
        }
        let out = x_t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        device.synchronize()?;
        Ok((out, StepTimes { images_ms, prefix_ms, denoise_ms: t1.elapsed().as_secs_f64() * 1e3 }))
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
) -> Result<Tensor> {
    let p = expert.project(h, Some(cond))?;
    let q = Rope::apply(&p.q, cos, sin)?;
    let k = Tensor::cat(&[k_prefix, &Rope::apply(&p.k, cos, sin)?], 2)?;
    let v = Tensor::cat(&[v_prefix, &p.v], 2)?;
    let att = attention(&q, &k, &v, mask, scale)?;
    expert.finish(h, &att, p.gate.as_ref(), Some(cond))
}
