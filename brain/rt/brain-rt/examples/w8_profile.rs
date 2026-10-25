//! Where does a W8 VLM layer's time go? `w8_profile <w8_dir>` (bf16, 968-token prefix): dequantize vs matmul vs
//! attention, for one PaliGemma layer of the real W8 checkpoint.
use std::time::Instant;

use brain_rt::config::Pi05Config;
use brain_rt::gemma::{attention, GemmaDecoderLayer, Rope};
use brain_rt::qlinear::{dequant_bf16_t, dequant_t_bf16, QLinear};
use brain_rt::weights::Weights;
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Module;

fn time(dev: &Device, label: &str, mut f: impl FnMut() -> Result<Tensor>) -> Result<Tensor> {
    let mut out = f()?;
    dev.synchronize()?;
    let t = Instant::now();
    for _ in 0..10 {
        out = f()?;
    }
    dev.synchronize()?;
    println!("{label:>36}: {:7.2} ms", t.elapsed().as_secs_f64() * 100.0);
    Ok(out)
}

const LAYER: &str = "paligemma_with_expert.paligemma.model.language_model.layers.0";

fn main() -> Result<()> {
    let dir = std::env::args().nth(1).expect("w8 dir");
    let dev = brain_rt::device::cuda(0)?;
    let cfg = Pi05Config::base();
    let vb = Weights::open(dir.as_ref()).map_err(|e| candle_core::Error::Msg(e.to_string()))?.var_builder(DType::BF16, &dev)?;
    let layer = GemmaDecoderLayer::new(&cfg.vlm, vb.pp(LAYER))?;
    let n = 968;
    let x = Tensor::randn(0f32, 1f32, (1, n, 2048), &dev)?.to_dtype(DType::BF16)?;
    let pos = Tensor::arange(0u32, n as u32, &dev)?.unsqueeze(0)?;
    let mask = Tensor::ones((1, n, n), DType::F32, &dev)?;

    time(&dev, "whole layer", || layer.forward(&x, &pos, &mask))?;
    let p = layer.project(&x, None)?;
    let (cos, sin) = layer.rope.cos_sin(&pos)?;
    let q = Rope::apply(&p.q, &cos, &sin)?;
    let k = Rope::apply(&p.k, &cos, &sin)?;
    time(&dev, "attention (968 x 968, MQA)", || attention(&q, &k, &p.v, &mask, 256f64.powf(-0.5)))?;

    // SigLIP attention, as `siglip.rs` runs it: 3 images x 16 heads x 256 tokens x 72 dims, per layer (27 layers).
    let sq = Tensor::randn(0f32, 1f32, (3, 16, 256, 72), &dev)?.to_dtype(DType::BF16)?;
    time(&dev, "siglip attention, one layer (3 images)", || {
        let probs = candle_nn::ops::softmax_last_dim(&(sq.matmul(&sq.t()?)? * 72f64.powf(-0.5))?)?;
        probs.matmul(&sq)?.transpose(1, 2)?.reshape((3, 256, 1152))
    })?;

    for (name, i, o) in [("mlp.gate_proj", 2048, 16384), ("mlp.down_proj", 16384, 2048), ("self_attn.q_proj", 2048, 2048)] {
        let w = vb.pp(LAYER).pp(name);
        let lin = QLinear::load(i, o, false, w.clone(), false)?;
        let xi = Tensor::randn(0f32, 1f32, (n, i), &dev)?.to_dtype(DType::BF16)?;
        time(&dev, &format!("{name}: W8 forward"), || lin.forward(&xi))?;
        let u8_ = |k: &str, s: (usize, usize)| w.get_with_hints_dtype(s, k, candle_nn::Init::Const(0.), DType::U8);
        let f32_ = |k: &str, s: (usize, usize)| w.get_with_hints_dtype(s, k, candle_nn::Init::Const(0.), DType::F32);
        let wt = if w.contains_tensor("weight.qt") {
            let (qt, st) = (u8_("weight.qt", (i, o))?, f32_("weight.scale_t", (i / 128, o))?);
            time(&dev, &format!("{name}: dequant only (pre-transposed)"), || dequant_t_bf16(&qt, &st))?
        } else {
            let (q8, s) = (u8_("weight.q", (o, i))?, f32_("weight.scale", (o, i / 128))?);
            time(&dev, &format!("{name}: dequant only"), || dequant_bf16_t(&q8, &s))?
        };
        time(&dev, &format!("{name}: bf16 matmul only"), || xi.matmul(&wt))?;
        time(&dev, &format!("{name}: plain copy of W^T (bandwidth)"), || wt.copy())?;
    }
    Ok(())
}
