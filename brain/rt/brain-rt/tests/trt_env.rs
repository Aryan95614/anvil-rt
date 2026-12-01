#![cfg(not(feature = "trt"))]
use brain_rt::config::Pi05Config;
use brain_rt::pi05::Pi05;
use candle_core::{DType, Device};

#[test]
fn trt_siglip_without_the_trt_feature_is_refused() {
    std::env::set_var("BRAIN_TRT_SIGLIP", "/nonexistent/engines");
    let err = match Pi05::load(std::path::Path::new("/nonexistent/weights"), &Pi05Config::base(), DType::F32, &Device::Cpu) {
        Ok(_) => panic!("loaded with BRAIN_TRT_SIGLIP set and no trt feature"),
        Err(e) => e.to_string(),
    };
    std::env::remove_var("BRAIN_TRT_SIGLIP");
    assert!(err.contains("BRAIN_TRT_SIGLIP") && err.contains("--features cuda,trt"), "{err}");
}
