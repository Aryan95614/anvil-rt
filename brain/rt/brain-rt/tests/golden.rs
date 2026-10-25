use std::path::PathBuf;

use brain_rt::gemma::{GemmaMlp, RmsNorm};
use brain_rt::golden::{assert_close, load_golden};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;

fn golden(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden").join(name)
}

fn meta_usize(g: &brain_rt::golden::Golden, key: &str) -> usize {
    g.meta[key].parse().unwrap()
}

#[test]
fn rmsnorm_matches_pytorch() {
    let g = load_golden(&golden("gemma_rmsnorm.safetensors")).unwrap();
    let vb = VarBuilder::from_tensors(g.tensors.clone(), DType::F32, &Device::Cpu);
    let eps: f64 = g.meta["eps"].parse().unwrap();
    let norm = RmsNorm::new(meta_usize(&g, "dim"), eps, vb).unwrap();

    let out = norm.forward(&g.tensors["input"]).unwrap();

    let diff = assert_close(&out, &g.tensors["output"], 1e-4).unwrap();
    println!("rmsnorm max abs diff {diff:e}");
}

#[test]
fn mlp_matches_pytorch() {
    let g = load_golden(&golden("gemma_mlp.safetensors")).unwrap();
    let vb = VarBuilder::from_tensors(g.tensors.clone(), DType::F32, &Device::Cpu);
    let mlp = GemmaMlp::new(meta_usize(&g, "dim"), meta_usize(&g, "hidden"), vb).unwrap();

    let out = mlp.forward(&g.tensors["input"]).unwrap();

    let diff = assert_close(&out, &g.tensors["output"], 1e-4).unwrap();
    println!("mlp max abs diff {diff:e}");
}

#[test]
fn golden_shape_mismatch_is_error() {
    let g = load_golden(&golden("gemma_rmsnorm.safetensors")).unwrap();
    let x = g.tensors["input"].reshape((16, 256)).unwrap();
    let vb = VarBuilder::zeros(DType::F32, &Device::Cpu);

    let result = RmsNorm::new(128, 1e-6, vb).and_then(|n| n.forward(&x));

    assert!(result.is_err());
}

#[test]
fn assert_close_reports_shapes() {
    let a = Tensor::zeros((2, 3), DType::F32, &Device::Cpu).unwrap();
    let b = Tensor::zeros((3, 2), DType::F32, &Device::Cpu).unwrap();

    let err = assert_close(&a, &b, 1e-4).unwrap_err().to_string();

    assert!(err.contains("[2, 3]") && err.contains("[3, 2]"), "{err}");
}

#[test]
fn assert_close_rel_scales_with_magnitude() {
    let a = Tensor::new(&[1000.0f32, -2.0], &Device::Cpu).unwrap();
    let near = Tensor::new(&[1000.005f32, -2.0], &Device::Cpu).unwrap();
    let far = Tensor::new(&[1000.5f32, -2.0], &Device::Cpu).unwrap();

    assert!(brain_rt::golden::assert_close_rel(&near, &a, 1e-5).is_ok());
    assert!(brain_rt::golden::assert_close_rel(&far, &a, 1e-5).is_err());
}
