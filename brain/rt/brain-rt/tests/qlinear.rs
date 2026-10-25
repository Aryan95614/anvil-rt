use std::path::PathBuf;

use brain_rt::golden::{assert_close_rel, load_golden};
use brain_rt::qlinear::QLinear;
use candle_core::{DType, Device};
use candle_nn::{Module, VarBuilder};

#[test]
fn w8_linear_matches_pytorch() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden/w8_linear.safetensors");
    let tensors = candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
    let g = load_golden(&path).unwrap();
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);

    let lin = QLinear::load(256, 96, false, vb, false).unwrap();

    assert!(lin.is_w8());
    let diff = assert_close_rel(&lin.forward(&g.tensors["input"]).unwrap(), &g.tensors["output"], 1e-5).unwrap();
    println!("w8 linear max abs diff {diff:e}");
}

#[test]
fn dequant_once_gives_the_same_answer() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden/w8_linear.safetensors");
    let tensors = candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
    let g = load_golden(&path).unwrap();
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);

    let lin = QLinear::load(256, 96, false, vb, true).unwrap();

    assert_close_rel(&lin.forward(&g.tensors["input"]).unwrap(), &g.tensors["output"], 1e-5).unwrap();
}

#[test]
fn load_rejects_wrong_format() {
    // A dense (f32) model asked to load as W8 where the shapes disagree must error, not panic.
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden/w8_linear.safetensors");
    let tensors = candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);

    let err = QLinear::load(128, 96, false, vb, false).err().expect("in=128 must not match a 96x256 weight").to_string();

    assert!(err.contains("96") && err.contains("256"), "{err}");
}
