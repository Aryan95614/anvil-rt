//! `BRAIN_UNFUSED_ADARMS` turns the fused residual + norm off too. Its own test binary: setting the variable in
//! `tests/glue.rs` would race the tests there that expect the fused path.

use candle_core::{DType, Device, Tensor};

// Catches `forward_residual` ignoring the BRAIN_UNFUSED_ADARMS kill switch: without it this input (bf16, gate
// (B,1,W), cond (B,W)) goes on to the fused kernel, which on the CPU fails at the bf16 dense matmul.
#[test]
fn brain_unfused_adarms_turns_the_fused_residual_norm_off() {
    std::env::set_var("BRAIN_UNFUSED_ADARMS", "1");
    let dev = Device::Cpu;
    let r = |s: &[usize]| Tensor::randn(0f32, 1f32, s, &dev).unwrap().to_dtype(DType::BF16).unwrap();
    let mut ts = std::collections::HashMap::new();
    ts.insert("dense.weight".to_string(), r(&[3 * 64, 64]));
    ts.insert("dense.bias".to_string(), r(&[3 * 64]));
    let norm = brain_rt::gemma::AdaRmsNorm::new(64, 64, 1e-6, candle_nn::VarBuilder::from_tensors(ts, DType::BF16, &dev)).unwrap();
    assert!(brain_rt::glue::fits(&r(&[1, 4, 64]), &r(&[1, 4, 64]), &r(&[1, 1, 64])));
    assert!(norm.forward_residual(&r(&[1, 4, 64]), &r(&[1, 4, 64]), &r(&[1, 1, 64]), &r(&[1, 64])).unwrap().is_none());
}
