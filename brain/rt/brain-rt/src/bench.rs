//! Per-component timing of pi0.5 on one device and dtype (`brain-rt bench`), mirroring `brain_ref/bench_jetson.py`.

use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor};
use serde::Serialize;

use crate::config::Pi05Config;
use crate::gemma::GemmaDecoderLayer;
use crate::pi05::expert_step;
use crate::siglip::Siglip;

pub const VISION: &str = "paligemma_with_expert.paligemma.model.vision_tower.vision_model";
pub const PROJECTOR: &str = "paligemma_with_expert.paligemma.model.multi_modal_projector.linear";
pub const VLM_LAYER: &str = "paligemma_with_expert.paligemma.model.language_model.layers.0";
pub const EXPERT_LAYER: &str = "paligemma_with_expert.gemma_expert.model.layers.0";

#[derive(Serialize)]
pub struct Timing {
    pub part: &'static str,
    pub median_ms: f64,
    pub min_ms: f64,
}

fn time(device: &Device, warmup: usize, iters: usize, mut f: impl FnMut() -> Result<Tensor>) -> Result<(f64, f64)> {
    for _ in 0..warmup {
        f()?;
    }
    device.synchronize()?;
    let mut ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        f()?;
        device.synchronize()?;
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok((ms[ms.len() / 2], ms[0]))
}

/// Times one image through SigLIP, one VLM layer over a `prefix`-token prefix, and one action-expert layer step
/// (50 action tokens over the cached prefix), with random inputs and real weights from `vb`.
pub fn run(vb: candle_nn::VarBuilder, device: &Device, dtype: DType, prefix: usize, iters: usize) -> Result<Vec<Timing>> {
    let cfg = Pi05Config::base();
    let chunk = cfg.chunk;
    let rnd = |s: &[usize]| Tensor::randn(0f32, 1f32, s, device)?.to_dtype(dtype);
    let mut out = Vec::new();

    let siglip = Siglip::new(vb.pp(VISION), vb.pp(PROJECTOR), false)?;
    let img = rnd(&[1, 3, 224, 224])?;
    let (median_ms, min_ms) = time(device, 2, iters, || siglip.embed(&img))?;
    out.push(Timing { part: "siglip_1_image", median_ms, min_ms });
    let imgs = rnd(&[3, 3, 224, 224])?;
    let (median_ms, min_ms) = time(device, 2, iters, || siglip.embed(&imgs))?;
    out.push(Timing { part: "siglip_3_images", median_ms, min_ms });
    // The TensorRT engine for the same 3 images (`trt`, BRAIN_TRT_SIGLIP=<engine dir>), and how far its tokens are
    // from ours (relative L2, to stderr). Images in [-1, 1] like real camera input.
    #[cfg(feature = "trt")]
    if let Some(dir) = std::env::var_os("BRAIN_TRT_SIGLIP").filter(|v| !v.is_empty()) {
        let trt = crate::trt::TrtSiglip::load(std::path::Path::new(&dir))?;
        let imgs = ((Tensor::rand(0f32, 1f32, (3, 3, 224, 224), device)? * 2.0)? - 1.0)?.to_dtype(dtype)?;
        let (a, b) = (siglip.embed(&imgs)?.to_dtype(DType::F32)?, trt.embed(&imgs)?.to_dtype(DType::F32)?);
        let rel = ((&a - &b)?.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()? / a.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?) as f64;
        eprintln!("{{\"trt_vs_ours_siglip_rel_l2\": {rel:.5}}}");
        let (median_ms, min_ms) = time(device, 2, iters, || trt.embed(&imgs))?;
        out.push(Timing { part: "siglip_3_images_trt", median_ms, min_ms });
    }

    let vlm = GemmaDecoderLayer::new(&cfg.vlm, vb.pp(VLM_LAYER))?;
    let x = rnd(&[1, prefix, cfg.vlm.width])?;
    let pos = Tensor::arange(0u32, prefix as u32, device)?.unsqueeze(0)?;
    let mask = Tensor::ones((1, prefix, prefix), DType::F32, device)?;
    let (median_ms, min_ms) = time(device, 2, iters, || vlm.forward(&x, &pos, &mask))?;
    out.push(Timing { part: "vlm_layer_prefix", median_ms, min_ms });

    let expert = GemmaDecoderLayer::new(&cfg.expert, vb.pp(EXPERT_LAYER))?;
    let h = rnd(&[1, chunk, cfg.expert.width])?;
    let cond = rnd(&[1, cfg.expert.width])?;
    let k_prefix = rnd(&[1, 1, prefix, cfg.expert.head_dim])?;
    let v_prefix = rnd(&[1, 1, prefix, cfg.expert.head_dim])?;
    let s_pos = Tensor::arange(prefix as u32, (prefix + chunk) as u32, device)?.unsqueeze(0)?;
    let (cos, sin) = vlm.rope.cos_sin(&s_pos)?;
    let s_mask = Tensor::ones((1, chunk, prefix + chunk), DType::F32, device)?;
    let scale = (cfg.expert.head_dim as f64).powf(-0.5);
    let (median_ms, min_ms) = time(device, 2, iters, || {
        expert_step(&expert, &h, &cond, &k_prefix, &v_prefix, (&cos, &sin), &s_mask, scale, None)
    })?;
    out.push(Timing { part: "expert_layer_step", median_ms, min_ms });
    // The production path (`Pi05::sample`): keys/values in a preallocated [prefix | 64-row tail] buffer.
    let tail = chunk.div_ceil(64) * 64;
    let (kf, vf) = (rnd(&[1, 1, prefix + tail, cfg.expert.head_dim])?, rnd(&[1, 1, prefix + tail, cfg.expert.head_dim])?);
    let pad_mask = Tensor::cat(&[&s_mask, &Tensor::zeros((1, chunk, tail - chunk), DType::F32, device)?], 2)?;
    let (median_ms, min_ms) = time(device, 2, iters, || expert_step(&expert, &h, &cond, &kf, &vf, (&cos, &sin), &pad_mask, scale, None))?;
    out.push(Timing { part: "expert_layer_step_prealloc", median_ms, min_ms });
    Ok(out)
}

/// pi0.5's per-chunk cost from the parts: 3 images, 18 VLM layers, 10 denoising steps x 18 expert layers.
pub fn chunk_estimate_ms(t: &[Timing]) -> f64 {
    let get = |p: &str| t.iter().find(|x| x.part == p).map(|x| x.median_ms).unwrap_or(f64::NAN);
    3.0 * get("siglip_1_image") + 18.0 * get("vlm_layer_prefix") + 10.0 * 18.0 * get("expert_layer_step")
}
