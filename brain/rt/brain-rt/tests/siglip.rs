use std::path::PathBuf;

use brain_rt::golden::{assert_close_rel, load_golden};
use brain_rt::siglip::Siglip;
use brain_rt::weights::{default_checkpoint_dir, Weights};
use candle_core::{DType, Device};

#[test]
fn siglip_matches_pytorch() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden/local/siglip.safetensors");
    let (Some(dir), true) = (default_checkpoint_dir(), path.exists()) else {
        eprintln!("skipped: needs the checkpoint and golden/local/siglip.safetensors (make golden)");
        return;
    };
    let g = load_golden(&path).unwrap();
    let vb = Weights::open(&dir).unwrap().var_builder(DType::F32, &Device::Cpu).unwrap();
    let siglip = Siglip::new(vb.pp(&g.meta["vision_weights"]), vb.pp(&g.meta["projector_weights"]), false).unwrap();

    let out = siglip.embed(&g.tensors["image"]).unwrap();

    let diff = assert_close_rel(&out, &g.tensors["output"], 1e-4).unwrap();
    println!("siglip max abs diff {diff:e}");
}
