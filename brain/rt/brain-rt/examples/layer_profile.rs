//! Where does one VLM layer's time go on the GPU? `layer_profile <slice_dir>` (bf16, 968-token prefix).
use std::time::Instant;

use brain_rt::bench::VLM_LAYER;
use brain_rt::config::Pi05Config;
use brain_rt::gemma::{attention, GemmaDecoderLayer, Rope};
use brain_rt::weights::Weights;
use candle_core::{DType, Device, Result, Tensor};

fn time(dev: &Device, label: &str, mut f: impl FnMut() -> Result<Tensor>) -> Result<Tensor> {
    let mut out = f()?;
    dev.synchronize()?;
    let t = Instant::now();
    for _ in 0..10 {
        out = f()?;
    }
    dev.synchronize()?;
    println!("{label:>28}: {:7.2} ms", t.elapsed().as_secs_f64() * 100.0);
    Ok(out)
}

fn main() -> Result<()> {
    let dir = std::env::args().nth(1).expect("slice dir");
    let dev = brain_rt::device::cuda(0)?;
    let cfg = Pi05Config::base();
    let vb = Weights::open(dir.as_ref()).map_err(|e| candle_core::Error::Msg(e.to_string()))?.var_builder(DType::BF16, &dev)?;
    let layer = GemmaDecoderLayer::new(&cfg.vlm, vb.pp(VLM_LAYER))?;
    let n = 968;
    let x = Tensor::randn(0f32, 1f32, (1, n, 2048), &dev)?.to_dtype(DType::BF16)?;
    let pos = Tensor::arange(0u32, n as u32, &dev)?.unsqueeze(0)?;
    let mask = Tensor::ones((1, n, n), DType::F32, &dev)?;
    let scale = 256f64.powf(-0.5);

    time(&dev, "whole layer", || layer.forward(&x, &pos, &mask))?;
    let p = layer.project(&x, None)?;
    time(&dev, "norm + q/k/v projections", || layer.project(&x, None).map(|p| p.q))?;
    let (cos, sin) = layer.rope.cos_sin(&pos)?;
    time(&dev, "rope cos/sin", || layer.rope.cos_sin(&pos).map(|c| c.0))?;
    let q = time(&dev, "rope apply q", || Rope::apply(&p.q, &cos, &sin))?;
    let k = Rope::apply(&p.k, &cos, &sin)?;
    let att = time(&dev, "attention (968 x 968)", || attention(&q, &k, &p.v, &mask, scale))?;
    time(&dev, "o_proj + norm + MLP", || layer.finish(&x, &att, None, None))?;

    use brain_rt::qlinear::QLinear;
    use candle_nn::Module;
    let mlp = vb.pp(VLM_LAYER).pp("mlp");
    let gate = QLinear::load(2048, 16384, false, mlp.pp("gate_proj"), false)?;
    let up = QLinear::load(2048, 16384, false, mlp.pp("up_proj"), false)?;
    let down = QLinear::load(16384, 2048, false, mlp.pp("down_proj"), false)?;
    let g = time(&dev, "mlp gate matmul", || gate.forward(&x))?;
    let u = time(&dev, "mlp up matmul", || up.forward(&x))?;
    let a = time(&dev, "gelu (968 x 16384)", || g.gelu())?;
    let m = time(&dev, "gelu * up", || &a * &u)?;
    time(&dev, "mlp down matmul", || down.forward(&m))?;
    let x2 = x.reshape((n, 2048))?;
    let w = vb.pp(VLM_LAYER).pp("mlp.gate_proj").get((16384, 2048), "weight")?;
    time(&dev, "raw 2D matmul x @ w.T", || x2.matmul(&w.t()?))?;
    let wt = w.t()?.contiguous()?;
    time(&dev, "raw 2D matmul, w.T contiguous", || x2.matmul(&wt))?;
    time(&dev, "rmsnorm (968 x 2048)", || brain_rt::gemma::RmsNorm::new(2048, 1e-6, vb.pp(VLM_LAYER).pp("input_layernorm"))?.forward(&x))?;
    Ok(())
}
