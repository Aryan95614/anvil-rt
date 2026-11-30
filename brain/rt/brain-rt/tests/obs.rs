use std::collections::HashMap;

use brain_rt::pi05::Observation;
use candle_core::{DType, Device, Tensor};

fn obs(image_hw: usize) -> HashMap<String, Tensor> {
    let z = |s: &[usize]| Tensor::zeros(s, DType::F32, &Device::Cpu).unwrap();
    HashMap::from([
        ("image_0".to_string(), z(&[1, 3, image_hw, image_hw])),
        ("image_mask".to_string(), Tensor::ones(1, DType::F32, &Device::Cpu).unwrap()),
        ("ids".to_string(), z(&[1, 200])),
        ("id_mask".to_string(), z(&[1, 200])),
    ])
}

#[test]
fn from_tensors_accepts_a_valid_observation() {
    assert!(Observation::from_tensors(&obs(224)).is_ok());
}

#[test]
fn from_tensors_reports_missing_keys() {
    let mut t = obs(224);
    t.remove("ids");

    let err = Observation::from_tensors(&t).err().expect("missing ids must be an error").to_string();

    assert!(err.contains("`ids`"), "{err}");
}

#[test]
fn from_tensors_reports_wrong_image_shape() {
    let err = Observation::from_tensors(&obs(256)).err().expect("256px must be an error").to_string();

    assert!(err.contains("[1, 3, 256, 256]") && err.contains("224"), "{err}");
}

#[test]
fn sample_obs_asset_loads_cleanly() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../assets/sample_obs.safetensors");
    let meta = std::fs::metadata(path).expect("assets/sample_obs.safetensors must exist");
    assert!(meta.len() < 2 * 1024 * 1024, "sample_obs.safetensors too large: {} bytes", meta.len());

    let tensors = candle_core::safetensors::load(path, &Device::Cpu).unwrap();
    let obs = Observation::from_tensors(&tensors).unwrap();
    assert_eq!(obs.images.len(), 2);
    assert_eq!(obs.image_mask, vec![true, true]);
    assert_eq!(obs.ids.dims(), [1, 200]);
    assert_eq!(obs.id_mask.dims(), [1, 200]);
    assert_eq!(tensors["noise"].dims(), [1, 50, 32]);
    assert_eq!(tensors["state"].dims(), [8]);
    assert_eq!(tensors["state_q01"].dims(), [8]);
    assert_eq!(tensors["state_q99"].dims(), [8]);
}
