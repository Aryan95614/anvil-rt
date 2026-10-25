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
