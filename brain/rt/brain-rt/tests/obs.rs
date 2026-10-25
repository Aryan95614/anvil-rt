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
