//! `BRAIN_FUSE_GLUE=1` (`brain_rt::glue`): the fused gated residual + adaptive RMSNorm is byte-identical to the
//! unfused pair. CPU tests run without a GPU; the CUDA test compares the two kernels on the device.

use brain_rt::{fused, glue};
use candle_core::{DType, Device, Tensor};

fn rand(shape: &[usize], scale: f64, dev: &Device) -> Tensor {
    (Tensor::randn(0f32, 1f32, shape, &Device::Cpu).unwrap() * scale).unwrap().to_dtype(DType::BF16).unwrap().to_device(dev).unwrap()
}

fn bits(t: &Tensor) -> Vec<u16> {
    t.flatten_all().unwrap().to_device(&Device::Cpu).unwrap().to_vec1::<half::bf16>().unwrap().iter().map(|v| v.to_bits()).collect()
}

/// The op against the unfused pair `fused::gated_residual_bf16` -> `fused::ada_rms_norm_bf16`, raw bf16 bits.
fn compare_op(b: usize, t: usize, w: usize, dev: &Device) {
    let (x, y, gate, m) = (rand(&[b, t, w], 2.0, dev), rand(&[b, t, w], 1.0, dev), rand(&[b, 1, w], 0.7, dev), rand(&[b, 3 * w], 0.5, dev));
    let sum = fused::gated_residual_bf16(&x, &y, &gate).unwrap();
    let normed = fused::ada_rms_norm_bf16(&sum, &m, 1e-6).unwrap();
    let (fsum, fnormed) = glue::gated_residual_ada_rms_norm_bf16(&x, &y, &gate, &m, 1e-6).unwrap();
    assert_eq!(fsum.dims(), sum.dims());
    assert_eq!(fnormed.dims(), normed.dims());
    assert_eq!(bits(&fsum), bits(&sum), "sum ({b},{t},{w})");
    assert_eq!(bits(&fnormed), bits(&normed), "normed ({b},{t},{w})");
}

/// The layer hook `AdaRmsNorm::forward_residual` against `gated_residual` -> `AdaRmsNorm::forward` (bf16 dense
/// matmul: CUDA only, candle's CPU matmul has no bf16).
#[cfg(feature = "cuda")]
fn compare_layer(b: usize, t: usize, w: usize, dev: &Device) {
    use brain_rt::gemma::{gated_residual, AdaRmsNorm};
    use candle_nn::VarBuilder;
    let mut ts = std::collections::HashMap::new();
    ts.insert("dense.weight".to_string(), rand(&[3 * w, w], 0.05, dev));
    ts.insert("dense.bias".to_string(), rand(&[3 * w], 0.5, dev));
    let norm = AdaRmsNorm::new(w, w, 1e-6, VarBuilder::from_tensors(ts, DType::BF16, dev)).unwrap();
    let (x, y, cond, gate) = (rand(&[b, t, w], 2.0, dev), rand(&[b, t, w], 1.0, dev), rand(&[b, w], 1.0, dev), rand(&[b, 1, w], 0.7, dev));
    let sum = gated_residual(&x, &y, Some(&gate)).unwrap();
    let (normed, next_gate) = norm.forward(&sum, &cond).unwrap();
    let (fsum, fnormed, fgate) = norm.forward_residual(&x, &y, &gate, &cond).unwrap().expect("fused path applies");
    assert_eq!(bits(&fsum), bits(&sum), "sum ({b},{t},{w})");
    assert_eq!(bits(&fnormed), bits(&normed), "normed ({b},{t},{w})");
    assert_eq!(bits(&fgate), bits(&next_gate), "next gate ({b},{t},{w})");
}

#[test]
fn fused_glue_cpu_is_byte_identical_to_unfused_pair() {
    for (b, t, w) in [(1, 50, 1024), (2, 3, 64), (3, 1, 258)] {
        compare_op(b, t, w, &Device::Cpu);
    }
}

#[test]
fn fused_glue_declines_what_it_does_not_cover() {
    let dev = Device::Cpu;
    let (x, y) = (rand(&[1, 4, 64], 1.0, &dev), rand(&[1, 4, 64], 1.0, &dev));
    assert!(glue::fits(&x, &y, &rand(&[1, 1, 64], 1.0, &dev)));
    // Per-token gate (real-time chunking), f32, odd width, too wide: left to the unfused pair.
    assert!(!glue::fits(&x, &y, &rand(&[1, 4, 64], 1.0, &dev)));
    let f = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
    assert!(!glue::fits(&f(&x), &f(&y), &f(&rand(&[1, 1, 64], 1.0, &dev))));
    let (xo, yo) = (rand(&[1, 2, 63], 1.0, &dev), rand(&[1, 2, 63], 1.0, &dev));
    assert!(!glue::fits(&xo, &yo, &rand(&[1, 1, 63], 1.0, &dev)));
    let (xw, yw) = (rand(&[1, 1, 2050], 1.0, &dev), rand(&[1, 1, 2050], 1.0, &dev));
    assert!(!glue::fits(&xw, &yw, &rand(&[1, 1, 2050], 1.0, &dev)));
}

#[test]
fn fused_glue_is_off_by_default() {
    if std::env::var_os("BRAIN_FUSE_GLUE").is_none() {
        assert!(!glue::enabled());
    }
}

#[cfg(feature = "cuda")]
#[test]
fn fused_glue_cuda_is_byte_identical_to_unfused_pair() {
    let dev = Device::new_cuda(0).unwrap();
    for (b, t, w) in [(1, 50, 1024), (2, 3, 64), (3, 1, 258), (1, 7, 2048)] {
        compare_op(b, t, w, &dev);
        compare_layer(b, t, w, &dev);
    }
}
