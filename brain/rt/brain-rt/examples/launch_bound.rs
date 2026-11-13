//! Is the denoise step bound by CPU kernel launches? Times 100 expert steps: CPU time to enqueue vs total with the GPU.
use std::time::Instant;

use brain_rt::bench::{EXPERT_LAYER, VLM_LAYER};
use brain_rt::config::Pi05Config;
use brain_rt::gemma::GemmaDecoderLayer;
use brain_rt::pi05::expert_step;
use brain_rt::weights::Weights;
use candle_core::{DType, Result, Tensor};

fn main() -> Result<()> {
    let dir = std::env::args().nth(1).expect("slice dir");
    let dev = brain_rt::device::cuda(0)?;
    let cfg = Pi05Config::base();
    let vb = Weights::open(dir.as_ref()).map_err(|e| candle_core::Error::Msg(e.to_string()))?.var_builder(DType::BF16, &dev)?;
    let vlm = GemmaDecoderLayer::new(&cfg.vlm, vb.pp(VLM_LAYER))?;
    let expert = GemmaDecoderLayer::new(&cfg.expert, vb.pp(EXPERT_LAYER))?;
    let (p, c) = (968, 50);
    let rnd = |s: &[usize]| Tensor::randn(0f32, 1f32, s, &dev)?.to_dtype(DType::BF16);
    let (h, cond, kp, vp) = (rnd(&[1, c, 1024])?, rnd(&[1, 1024])?, rnd(&[1, 1, p, 256])?, rnd(&[1, 1, p, 256])?);
    let pos = Tensor::arange(p as u32, (p + c) as u32, &dev)?.unsqueeze(0)?;
    let (cos, sin) = vlm.rope.cos_sin(&pos)?;
    let mask = Tensor::ones((1, c, p + c), DType::F32, &dev)?;
    let step = || expert_step(&expert, &h, &cond, &kp, &vp, (&cos, &sin), &mask, 1.0 / 16.0, None);
    for _ in 0..5 {
        step()?;
    }
    dev.synchronize()?;
    let t = Instant::now();
    for _ in 0..100 {
        step()?;
    }
    let enqueue = t.elapsed().as_secs_f64() * 10.0;
    dev.synchronize()?;
    let total = t.elapsed().as_secs_f64() * 10.0;
    println!("per expert step: CPU enqueue {enqueue:.2} ms, total {total:.2} ms (GPU idle share ~{:.0}%)", 100.0 * (1.0 - (total - enqueue).max(0.0) / total));
    Ok(())
}
