use brain_rt::fused::{geglu_bf16, rms_norm_bf16};
use candle_core::{DType, Device, Tensor};

fn max_rel_diff(a: &Tensor, b: &Tensor) -> f32 {
    let a = a.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap();
    let b = b.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap();
    let scale = b.abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap().max(1.0);
    (a - b).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap() / scale
}

fn inputs() -> (Tensor, Tensor, Tensor) {
    let x = (Tensor::randn(0f32, 3f32, (2, 37, 2048), &Device::Cpu).unwrap()).to_dtype(DType::BF16).unwrap();
    let w = (Tensor::randn(0f32, 0.2f32, 2048, &Device::Cpu).unwrap()).to_dtype(DType::BF16).unwrap();
    let u = (Tensor::randn(0f32, 1f32, (2, 37, 2048), &Device::Cpu).unwrap()).to_dtype(DType::BF16).unwrap();
    (x, w, u)
}

/// The unfused f32 reference: x * rsqrt(mean(x^2) + eps) * (1 + w), rounded once to bf16.
fn rms_ref(x: &Tensor, w: &Tensor) -> Tensor {
    let x = x.to_dtype(DType::F32).unwrap();
    let r = (x.sqr().unwrap().mean_keepdim(2).unwrap() + 1e-6).unwrap().sqrt().unwrap();
    let w1 = (w.to_dtype(DType::F32).unwrap() + 1.0).unwrap();
    x.broadcast_div(&r).unwrap().broadcast_mul(&w1).unwrap().to_dtype(DType::BF16).unwrap()
}

/// gelu_tanh(g) * u in f32, rounded once to bf16.
fn geglu_ref(g: &Tensor, u: &Tensor) -> Tensor {
    (g.to_dtype(DType::F32).unwrap().gelu().unwrap() * u.to_dtype(DType::F32).unwrap()).unwrap().to_dtype(DType::BF16).unwrap()
}

#[test]
fn rms_norm_cpu_matches_reference() {
    let (x, w, _) = inputs();
    let d = max_rel_diff(&rms_norm_bf16(&x, &w, 1e-6).unwrap(), &rms_ref(&x, &w));
    assert!(d <= 8e-3, "{d}"); // one bf16 step (2^-8 relative) at most
}

#[test]
fn geglu_cpu_matches_reference() {
    let (g, _, u) = inputs();
    let d = max_rel_diff(&geglu_bf16(&g, &u).unwrap(), &geglu_ref(&g, &u));
    assert!(d <= 8e-3, "{d}");
}

#[cfg(feature = "cuda")]
#[test]
fn kernels_match_cpu() {
    let dev = brain_rt::device::cuda(0).unwrap();
    let (x, w, u) = inputs();
    let (xg, wg, ug) = (x.to_device(&dev).unwrap(), w.to_device(&dev).unwrap(), u.to_device(&dev).unwrap());

    let d_rms = max_rel_diff(&rms_norm_bf16(&xg, &wg, 1e-6).unwrap(), &rms_norm_bf16(&x, &w, 1e-6).unwrap());
    let d_glu = max_rel_diff(&geglu_bf16(&xg, &ug).unwrap(), &geglu_bf16(&x, &u).unwrap());

    println!("rmsnorm gpu vs cpu {d_rms:e}, geglu gpu vs cpu {d_glu:e}");
    assert!(d_rms <= 8e-3 && d_glu <= 8e-3);
}

use brain_rt::fused::{masked_softmax_bf16, rope_bf16};
use brain_rt::gemma::{Rope, MASK_VALUE};

fn rope_inputs() -> (Tensor, Tensor, Tensor) {
    // q laid out (B, T, H, D) then viewed as (B, H, T, D): the strided view a projection produces.
    let q = Tensor::randn(0f32, 1f32, (1, 37, 8, 256), &Device::Cpu).unwrap().transpose(1, 2).unwrap();
    let pos = Tensor::arange(5u32, 42, &Device::Cpu).unwrap().unsqueeze(0).unwrap();
    let (cos, sin) = Rope::new(256, 10_000.0, &Device::Cpu).unwrap().cos_sin(&pos).unwrap();
    (q, cos, sin)
}

#[test]
fn rope_cpu_matches_reference() {
    let (q, cos, sin) = rope_inputs();
    let want = Rope::apply(&q, &cos, &sin).unwrap().to_dtype(DType::BF16).unwrap();

    let got = rope_bf16(&q.to_dtype(DType::BF16).unwrap(), &cos, &sin).unwrap();

    assert!(got.is_contiguous());
    let d = max_rel_diff(&got, &want);
    assert!(d <= 8e-3, "{d}");
}

/// softmax(raw * scale + (mask ? 0 : MASK_VALUE)) per row in f32, rounded once. raw (B, H*T, S), mask (B, T, S).
fn softmax_ref(raw: &Tensor, mask: &Tensor, scale: f64, heads: usize) -> Tensor {
    let (b, ht, s) = raw.dims3().unwrap();
    let bias = ((mask.affine(-1.0, 1.0).unwrap()) * MASK_VALUE).unwrap().unsqueeze(1).unwrap()
        .broadcast_as((b, heads, ht / heads, s)).unwrap().reshape((b, ht, s)).unwrap();
    let x = ((raw.to_dtype(DType::F32).unwrap() * scale).unwrap() + bias).unwrap();
    candle_nn::ops::softmax_last_dim(&x).unwrap().to_dtype(DType::BF16).unwrap()
}

fn softmax_inputs() -> (Tensor, Tensor) {
    let raw = (Tensor::randn(0f32, 20f32, (1, 8 * 37, 90), &Device::Cpu).unwrap()).to_dtype(DType::BF16).unwrap();
    let mask = Tensor::rand(0f32, 1f32, (1, 37, 90), &Device::Cpu).unwrap().ge(0.3).unwrap().to_dtype(DType::F32).unwrap();
    (raw, mask)
}

#[test]
fn masked_softmax_cpu_matches_reference() {
    let (raw, mask) = softmax_inputs();
    let d = max_rel_diff(&masked_softmax_bf16(&raw, &mask, 0.0625, 8).unwrap(), &softmax_ref(&raw, &mask, 0.0625, 8));
    assert!(d <= 8e-3, "{d}");
}

#[cfg(feature = "cuda")]
#[test]
fn attention_kernels_match_cpu() {
    let dev = brain_rt::device::cuda(0).unwrap();
    let (q, cos, sin) = rope_inputs();
    let q = q.to_dtype(DType::BF16).unwrap();
    let (raw, mask) = softmax_inputs();
    let on = |t: &Tensor| t.to_device(&dev).unwrap();

    let d_rope = max_rel_diff(&rope_bf16(&on(&q), &on(&cos), &on(&sin)).unwrap(), &rope_bf16(&q, &cos, &sin).unwrap());
    let d_sm = max_rel_diff(
        &masked_softmax_bf16(&on(&raw), &on(&mask), 0.0625, 8).unwrap(),
        &masked_softmax_bf16(&raw, &mask, 0.0625, 8).unwrap(),
    );

    println!("rope gpu vs cpu {d_rope:e}, softmax gpu vs cpu {d_sm:e}");
    assert!(d_rope <= 8e-3 && d_sm <= 8e-3);
}
