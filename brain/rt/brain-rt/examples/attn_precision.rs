//! bf16 precision of the attention paths vs an f32 reference on the same inputs (debugging tool).
use brain_rt::gemma::{attention, Rope};
use candle_core::{DType, Device, Result, Tensor};

fn err(a: &Tensor, b: &Tensor) -> Result<(f32, f32)> {
    let d = (a.to_dtype(DType::F32)?.to_device(&Device::Cpu)? - b.to_device(&Device::Cpu)?)?.abs()?;
    Ok((d.flatten_all()?.max(0)?.to_scalar()?, d.mean_all()?.to_scalar()?))
}

fn main() -> Result<()> {
    let dev = brain_rt::device::cuda(0)?;
    let (t, h, d) = (16, 8, 256);
    let q = (Tensor::randn(0f32, 3f32, (1, t, h, d), &dev)?).transpose(1, 2)?;
    let k = Tensor::randn(0f32, 3f32, (1, 1, t, d), &dev)?;
    let v = Tensor::randn(0f32, 1f32, (1, 1, t, d), &dev)?;
    let mask = Tensor::tril2(t, DType::F32, &dev)?.unsqueeze(0)?;
    let pos = Tensor::arange(0u32, t as u32, &dev)?.unsqueeze(0)?;
    let (cos, sin) = Rope::new(d, 10_000.0, &dev)?.cos_sin(&pos)?;
    let scale = (d as f64).powf(-0.5);

    // f32 reference: rope + attention computed entirely in f32 (the unfused path).
    let r32 = attention(&Rope::apply(&q, &cos, &sin)?, &Rope::apply(&k, &cos, &sin)?, &v, &mask, scale)?;
    let (qb, kb, vb) = (q.to_dtype(DType::BF16)?, k.to_dtype(DType::BF16)?, v.to_dtype(DType::BF16)?);
    let rq = Rope::apply(&qb, &cos, &sin)?; // fused rope in bf16
    let rk = Rope::apply(&kb, &cos, &sin)?;
    println!("rope q bf16 vs f32 (max, mean): {:?}", err(&rq, &Rope::apply(&q, &cos, &sin)?)?);
    println!("attention bf16 (new) vs f32:    {:?}", err(&attention(&rq, &rk, &vb, &mask, scale)?, &r32)?);
    // old path: scores in bf16, scaled in bf16, bias added, softmax in f32, probs back to bf16
    let kh = rk.broadcast_as((1, h, t, d))?.contiguous()?;
    let vh = vb.broadcast_as((1, h, t, d))?.contiguous()?;
    let scores = (rq.matmul(&kh.t()?)? * scale)?;
    let bias = ((mask.affine(-1.0, 1.0)? * brain_rt::gemma::MASK_VALUE)?.unsqueeze(1)?).to_dtype(DType::BF16)?;
    let probs = candle_nn::ops::softmax_last_dim(&scores.broadcast_add(&bias)?.to_dtype(DType::F32)?)?.to_dtype(DType::BF16)?;
    let old = probs.matmul(&vh)?.transpose(1, 2)?.reshape((1, t, h * d))?;
    println!("attention bf16 (old) vs f32:    {:?}", err(&old, &r32)?);
    Ok(())
}
