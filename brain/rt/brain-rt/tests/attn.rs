//! The fused attention (`src/attn.rs`, kernels/attn.cu): the CPU twin against plain candle attention, and (with
//! `cuda`) the kernel against the twin at the prefix, expert and odd shapes.
use brain_rt::attn;
use brain_rt::golden::assert_close;
#[cfg(feature = "cuda")]
use candle_core::DType;
use candle_core::{Device, Tensor};

/// q (1, T, H, 256), k / v (1, 1, S, 256), f32 on the CPU.
fn inputs(t: usize, h: usize, s: usize) -> (Tensor, Tensor, Tensor) {
    let dev = Device::Cpu;
    (
        Tensor::randn(0f32, 2f32, (1, t, h, 256), &dev).unwrap(),
        Tensor::randn(0f32, 2f32, (1, 1, s, 256), &dev).unwrap(),
        Tensor::randn(0f32, 1f32, (1, 1, s, 256), &dev).unwrap(),
    )
}

/// softmax(q k^T * scale) v over the first `kv_real` keys with plain candle ops in f32: (1, T, H * 256).
fn reference(q: &Tensor, k: &Tensor, v: &Tensor, kv_real: usize, scale: f64) -> Tensor {
    let (_, t, h, d) = q.dims4().unwrap();
    let k = k.narrow(2, 0, kv_real).unwrap().squeeze(0).unwrap().squeeze(0).unwrap();
    let v = v.narrow(2, 0, kv_real).unwrap().squeeze(0).unwrap().squeeze(0).unwrap();
    let scores = (q.reshape((t * h, d)).unwrap().matmul(&k.t().unwrap()).unwrap() * scale).unwrap();
    let probs = candle_nn::ops::softmax_last_dim(&scores).unwrap();
    probs.matmul(&v).unwrap().reshape((1, t, h * d)).unwrap()
}

#[test]
fn cpu_twin_matches_plain_attention() {
    let (t, h, s, kv_real) = (5, 8, 24, 20);
    let (q, k, v) = inputs(t, h, s);
    let scale = 1.0 / 16.0;
    let ours = attn::attention(&q, &k, &v, kv_real, scale).unwrap();
    let want = reference(&q, &k, &v, kv_real, scale);
    // The twin rounds the probabilities to bf16 (as the kernel does): ~1e-2 relative on outputs of size ~1.
    assert_close(&ours, &want, 2e-2).unwrap();
}

#[test]
fn cpu_twin_rejects_bad_shapes() {
    let (q, k, v) = inputs(2, 8, 16);
    assert!(attn::attention(&q, &k, &v, 0, 0.0625).is_err());
    assert!(attn::attention(&q, &k, &v, 17, 0.0625).is_err());
    let (q, k, v) = inputs(2, 8, 12);
    assert!(attn::attention(&q, &k, &v, 12, 0.0625).is_ok(), "non-multiple-of-8 S must succeed");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_kernel_matches_cpu_twin() {
    let orig_99k = std::env::var("BRAIN_RTX_99K").ok();
    let dev = Device::new_cuda(0).unwrap();
    let scale = 1.0 / 16.0;
    for (t, h, s, kv_real) in [
        (832usize, 8usize, 832usize, 832usize),
        (50, 8, 896, 882),
        (525, 8, 525, 525),
        (50, 8, 562, 552),
        (7, 8, 13, 13),
        (7, 8, 72, 70),
        (5, 8, 40, 35),
        (2, 8, 8, 5),
    ] {
        let (q, k, v) = inputs(t, h, s);
        let (qb, kb, vb) = (q.to_dtype(DType::BF16).unwrap(), k.to_dtype(DType::BF16).unwrap(), v.to_dtype(DType::BF16).unwrap());
        let want = attn::attention(&qb, &kb, &vb, kv_real, scale).unwrap();
        let (qg, kg, vg) = (qb.to_device(&dev).unwrap(), kb.to_device(&dev).unwrap(), vb.to_device(&dev).unwrap());
        std::env::set_var("BRAIN_RTX_99K", "0");
        let got64 = attn::attention(&qg, &kg, &vg, kv_real, scale).unwrap().to_device(&Device::Cpu).unwrap();
        std::env::set_var("BRAIN_RTX_99K", "1");
        let got32 = attn::attention(&qg, &kg, &vg, kv_real, scale).unwrap().to_device(&Device::Cpu).unwrap();
        // bf16 output vs the f32 twin: one bf16 ulp of outputs ~1 plus accumulation-order noise.
        let diff64 = assert_close(&got64, &want, 2e-2).unwrap();
        let diff32 = assert_close(&got32, &want, 2e-2).unwrap();
        let diff_pair = assert_close(&got32, &got64, 2e-2).unwrap();
        eprintln!("t {t} h {h} s {s} kv_real {kv_real}: bn64|cpu {diff64:.2e}  bn32|cpu {diff32:.2e}  bn32|bn64 {diff_pair:.2e}");
    }
    match orig_99k {
        Some(v) => std::env::set_var("BRAIN_RTX_99K", v),
        None => std::env::remove_var("BRAIN_RTX_99K"),
    }
}
