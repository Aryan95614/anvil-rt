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

/// The 8-wide rotary kernel (the default) and the one-element kernel (`BRAIN_ROPE1=1`) are bit-identical, in both
/// output layouts.
#[cfg(feature = "cuda")]
#[test]
fn rope8_is_bit_identical_to_rope1() {
    let dev = brain_rt::device::cuda(0).unwrap();
    let (q, cos, sin) = rope_inputs();
    let on = |t: &Tensor| t.to_device(&dev).unwrap();
    let q = on(&q.to_dtype(DType::BF16).unwrap());
    let (cos, sin) = (on(&cos), on(&sin));
    let fast = (rope_bf16(&q, &cos, &sin).unwrap(), brain_rt::fused::rope_bf16_token_major(&q, &cos, &sin).unwrap());
    std::env::set_var("BRAIN_ROPE1", "1");
    let slow = (rope_bf16(&q, &cos, &sin).unwrap(), brain_rt::fused::rope_bf16_token_major(&q, &cos, &sin).unwrap());
    std::env::remove_var("BRAIN_ROPE1");
    assert_eq!(to_vec(&fast.0), to_vec(&slow.0));
    assert_eq!(to_vec(&fast.1), to_vec(&slow.1));
    assert_eq!(fast.1.dims(), &[1, 37, 8, 256]);
}

fn rand_bf16(shape: (usize, usize), dev: &candle_core::Device) -> candle_core::Tensor {
    candle_core::Tensor::randn(0f32, 2f32, shape, &candle_core::Device::Cpu).unwrap().to_dtype(candle_core::DType::BF16).unwrap().to_device(dev).unwrap()
}

fn to_vec(t: &candle_core::Tensor) -> Vec<f32> {
    t.to_dtype(candle_core::DType::F32).unwrap().to_device(&candle_core::Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap()
}

/// The GPU's bf16 add: exact f32 sum, rounded once to nearest even.
fn add_rne(a: &candle_core::Tensor, b: &candle_core::Tensor) -> candle_core::Tensor {
    a.to_dtype(candle_core::DType::F32).unwrap().broadcast_add(&b.to_dtype(candle_core::DType::F32).unwrap()).unwrap()
        .to_dtype(candle_core::DType::BF16).unwrap()
}

#[test]
fn bias_epilogues_round_like_the_gpu_cpu() {
    let dev = candle_core::Device::Cpu;
    let (y, b, r) = (rand_bf16((7, 1152), &dev), rand_bf16((1, 1152), &dev).squeeze(0).unwrap(), rand_bf16((7, 1152), &dev));

    let plain = brain_rt::fused::bias_act_bf16(&y, &b, false).unwrap();
    let res = brain_rt::fused::bias_residual_bf16(&y, &b, &r).unwrap();

    assert_eq!(to_vec(&plain), to_vec(&add_rne(&y, &b)));
    assert_eq!(to_vec(&res), to_vec(&add_rne(&r, &add_rne(&y, &b))));
}

#[cfg(feature = "cuda")]
#[test]
fn bias_epilogue_kernels_are_bit_identical_to_candle_cuda() {
    let dev = brain_rt::device::cuda(0).unwrap();
    let (y, b, r) = (rand_bf16((768, 4304), &dev), rand_bf16((1, 4304), &dev).squeeze(0).unwrap(), rand_bf16((768, 4304), &dev));

    let gelu = brain_rt::fused::bias_act_bf16(&y, &b, true).unwrap();
    let plain = brain_rt::fused::bias_act_bf16(&y, &b, false).unwrap();
    let res = brain_rt::fused::bias_residual_bf16(&y, &b, &r).unwrap();

    assert_eq!(to_vec(&gelu), to_vec(&y.broadcast_add(&b).unwrap().gelu().unwrap()), "bias + gelu");
    assert_eq!(to_vec(&plain), to_vec(&y.broadcast_add(&b).unwrap()), "bias");
    assert_eq!(to_vec(&res), to_vec(&(&r + y.broadcast_add(&b).unwrap()).unwrap()), "bias + residual");
    let cpu = |t: &candle_core::Tensor| t.to_device(&candle_core::Device::Cpu).unwrap();
    assert_eq!(to_vec(&gelu), to_vec(&brain_rt::fused::bias_act_bf16(&cpu(&y), &cpu(&b), true).unwrap()), "CPU twin");
}

#[test]
fn siglip_attention_cpu_twin_matches_reference() {
    let dev = candle_core::Device::Cpu;
    let (b, t, h) = (2, 20, 3);
    let mk = || rand_bf16((b * t, h * 72), &dev).reshape((b, t, h * 72)).unwrap();
    let (q, k, v) = (mk(), mk(), mk());

    let out = brain_rt::fused::siglip_attention_bf16(&q, &k, &v, h, 72f32.powf(-0.5)).unwrap();

    let f = |x: &candle_core::Tensor| x.to_dtype(candle_core::DType::F32).unwrap().reshape((b, t, h, 72)).unwrap().transpose(1, 2).unwrap().contiguous().unwrap();
    let probs = candle_nn::ops::softmax_last_dim(&(f(&q).matmul(&f(&k).t().unwrap()).unwrap() * 72f64.powf(-0.5)).unwrap()).unwrap();
    let want = probs.matmul(&f(&v)).unwrap().transpose(1, 2).unwrap().reshape((b, t, h * 72)).unwrap();
    assert!(max_rel_diff(&out, &want) < 1e-2, "{}", max_rel_diff(&out, &want));
}

#[cfg(feature = "cuda")]
#[test]
fn siglip_attention_kernel_matches_cpu_twin() {
    let dev = brain_rt::device::cuda(0).unwrap();
    let (b, t, h) = (3, 256, 16);
    let mk = || rand_bf16((b * t, h * 72), &candle_core::Device::Cpu).reshape((b, t, h * 72)).unwrap();
    let (q, k, v) = (mk(), mk(), mk());
    let g = |x: &candle_core::Tensor| x.to_device(&dev).unwrap();

    let gpu = brain_rt::fused::siglip_attention_bf16(&g(&q), &g(&k), &g(&v), h, 72f32.powf(-0.5)).unwrap();
    let cpu = brain_rt::fused::siglip_attention_bf16(&q, &k, &v, h, 72f32.powf(-0.5)).unwrap();

    // Same f32 math, different summation order: at most a bf16 rounding step apart.
    assert!(max_rel_diff(&gpu, &cpu) < 1e-2, "{}", max_rel_diff(&gpu, &cpu));
}

#[test]
fn token_major_rope_and_softmax_are_reorderings() {
    let dev = candle_core::Device::Cpu;
    let (b, t, h, d, s) = (1, 6, 4, 8, 10);
    let x = rand_bf16((b * t, h * d), &dev).reshape((b, t, h, d)).unwrap().transpose(1, 2).unwrap(); // (B,H,T,D) view
    let cos = candle_core::Tensor::randn(0f32, 1f32, (b, t, d), &dev).unwrap();
    let sin = candle_core::Tensor::randn(0f32, 1f32, (b, t, d), &dev).unwrap();

    let hm = brain_rt::fused::rope_bf16(&x, &cos, &sin).unwrap();
    let tm = brain_rt::fused::rope_bf16_token_major(&x, &cos, &sin).unwrap();
    assert_eq!(to_vec(&tm), to_vec(&hm.transpose(1, 2).unwrap().contiguous().unwrap()));

    let raw_hm = rand_bf16((h * t, s), &dev).reshape((b, h * t, s)).unwrap();
    let raw_tm = raw_hm.reshape((b, h, t, s)).unwrap().transpose(1, 2).unwrap().contiguous().unwrap().reshape((b, t * h, s)).unwrap();
    let mask = candle_core::Tensor::rand(0f32, 1f32, (b, t, s), &dev).unwrap().ge(0.3).unwrap().to_dtype(candle_core::DType::F32).unwrap();
    let p_hm = brain_rt::fused::masked_softmax_bf16(&raw_hm, &mask, 0.3, h).unwrap();
    let p_tm = brain_rt::fused::masked_softmax_bf16_token_major(&raw_tm, &mask, 0.3, h).unwrap();
    let back = p_hm.reshape((b, h, t, s)).unwrap().transpose(1, 2).unwrap().contiguous().unwrap().reshape((b, t * h, s)).unwrap();
    assert_eq!(to_vec(&p_tm), to_vec(&back));
}

#[cfg(feature = "cuda")]
#[test]
fn gated_residual_bit_identical_and_ada_rms_close() {
    let dev = brain_rt::device::cuda(0).unwrap();
    let (b, t, w) = (1, 50, 1024);
    let x = rand_bf16((b * t, w), &dev).reshape((b, t, w)).unwrap();
    let y = rand_bf16((b * t, w), &dev).reshape((b, t, w)).unwrap();
    let g = rand_bf16((b, w), &dev).reshape((b, 1, w)).unwrap();

    let fused = brain_rt::fused::gated_residual_bf16(&x, &y, &g).unwrap();
    assert_eq!(to_vec(&fused), to_vec(&(&x + y.broadcast_mul(&g).unwrap()).unwrap()));

    let m = rand_bf16((b, 3 * w), &dev);
    let ada = brain_rt::fused::ada_rms_norm_bf16(&x, &m, 1e-6).unwrap();
    let xf = x.to_dtype(DType::F32).unwrap();
    let rms = (xf.sqr().unwrap().mean_keepdim(2).unwrap() + 1e-6).unwrap().sqrt().unwrap();
    let mf = m.to_dtype(DType::F32).unwrap().unsqueeze(1).unwrap();
    let (sc, sh) = (mf.narrow(2, 0, w).unwrap(), mf.narrow(2, w, w).unwrap());
    let want = xf.broadcast_div(&rms).unwrap().broadcast_mul(&(sc + 1.0).unwrap()).unwrap().broadcast_add(&sh).unwrap();
    assert!(max_rel_diff(&ada, &want) < 8e-3, "{}", max_rel_diff(&ada, &want));
}

#[cfg(feature = "cuda")]
#[test]
fn add8_is_bit_identical_to_candle() {
    let dev = brain_rt::device::cuda(0).unwrap();
    let (x, y) = (rand_bf16((832, 2048), &dev), rand_bf16((832, 2048), &dev));

    let fused = brain_rt::fused::add_bf16(&x, &y).unwrap();

    assert_eq!(to_vec(&fused), to_vec(&(&x + &y).unwrap()));
}

/// cuBLASLt bias / bias+GELU / bias+residual epilogues vs the same math in f32 rounded once: within one bf16 step.
#[cfg(feature = "cuda")]
#[test]
fn lt_epilogues_match_f32_reference() {
    use brain_rt::lt::{linear_bf16, Epi};
    let dev = brain_rt::device::cuda(0).unwrap();
    let (x, wt) = (rand_bf16((768, 1152), &dev), (rand_bf16((1152, 4304), &dev) * 0.03).unwrap());
    let (b, r) = (rand_bf16((1, 4304), &dev).squeeze(0).unwrap(), rand_bf16((768, 4304), &dev));
    let f = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
    let y = f(&x).matmul(&f(&wt)).unwrap().broadcast_add(&f(&b)).unwrap();
    let cases = [
        (linear_bf16(&x, &wt, &b, Epi::Bias).unwrap(), y.clone()),
        (linear_bf16(&x, &wt, &b, Epi::BiasGelu).unwrap(), y.gelu().unwrap()),
        (linear_bf16(&x, &wt, &b, Epi::BiasResidual(&r)).unwrap(), (&y + f(&r)).unwrap()),
    ];
    for (i, (got, want)) in cases.iter().enumerate() {
        let d = max_rel_diff(got, &want.to_dtype(DType::BF16).unwrap());
        assert!(d <= 8e-3, "case {i}: {d}");
    }
}

/// LayerNorm in f32 (variance around the mean), rounded once.
fn layer_norm_ref(x: &Tensor, w: &Tensor, b: &Tensor) -> Tensor {
    let x = x.to_dtype(DType::F32).unwrap();
    let c = x.broadcast_sub(&x.mean_keepdim(2).unwrap()).unwrap();
    let r = (c.sqr().unwrap().mean_keepdim(2).unwrap() + 1e-6).unwrap().sqrt().unwrap();
    let f = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
    c.broadcast_div(&r).unwrap().broadcast_mul(&f(w)).unwrap().broadcast_add(&f(b)).unwrap().to_dtype(DType::BF16).unwrap()
}

fn layer_norm_inputs() -> (Tensor, Tensor, Tensor) {
    let x = (Tensor::randn(0.5f32, 3f32, (3, 256, 1152), &Device::Cpu).unwrap()).to_dtype(DType::BF16).unwrap();
    let w = (Tensor::randn(1f32, 0.2f32, 1152, &Device::Cpu).unwrap()).to_dtype(DType::BF16).unwrap();
    let b = (Tensor::randn(0f32, 0.2f32, 1152, &Device::Cpu).unwrap()).to_dtype(DType::BF16).unwrap();
    (x, w, b)
}

#[test]
fn layer_norm_cpu_matches_reference() {
    let (x, w, b) = layer_norm_inputs();
    let d = max_rel_diff(&brain_rt::fused::layer_norm_bf16(&x, &w, &b, 1e-6).unwrap(), &layer_norm_ref(&x, &w, &b));
    assert!(d <= 8e-3, "{d}");
}

#[cfg(feature = "cuda")]
#[test]
fn layer_norm_gpu_matches_reference() {
    let dev = brain_rt::device::cuda(0).unwrap();
    let (x, w, b) = layer_norm_inputs();
    let on = |t: &Tensor| t.to_device(&dev).unwrap();
    let d = max_rel_diff(&brain_rt::fused::layer_norm_bf16(&on(&x), &on(&w), &on(&b), 1e-6).unwrap(), &layer_norm_ref(&x, &w, &b));
    assert!(d <= 8e-3, "{d}");
}
