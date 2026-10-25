use std::path::PathBuf;

use brain_rt::config::Pi05Config;
use brain_rt::gemma::GemmaDecoderLayer;
use brain_rt::golden::{assert_close_rel, load_golden};
use brain_rt::weights::{default_checkpoint_dir, Weights};
use candle_core::{DType, Device};

fn golden(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden").join(name)
}

#[test]
fn vlm_layer0_matches_pytorch() {
    let Some(dir) = default_checkpoint_dir() else {
        eprintln!("skipped: lerobot/pi05_base not downloaded");
        return;
    };
    let g = load_golden(&golden("vlm_layer0.safetensors")).unwrap();
    let vb = Weights::open(&dir).unwrap().var_builder(DType::F32, &Device::Cpu).unwrap();
    let cfg = Pi05Config::base();
    let layer = GemmaDecoderLayer::new(&cfg.vlm, vb.pp(&g.meta["weights"])).unwrap();
    let pos = g.tensors["positions"].to_dtype(DType::U32).unwrap();

    let out = layer.forward(&g.tensors["input"], &pos, &g.tensors["mask"]).unwrap();

    let diff = assert_close_rel(&out, &g.tensors["output"], 1e-5).unwrap();
    println!("vlm layer 0 max abs diff {diff:e}");
}
