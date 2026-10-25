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

#[test]
fn att_mask_matches_lerobot() {
    let g = load_golden(&golden("joint_layer0.safetensors")).unwrap();

    let mask = brain_rt::joint::make_att_2d_masks(&g.tensors["pad"], &g.tensors["att"]).unwrap();

    assert_close_rel(&mask, &g.tensors["mask"], 0.0).unwrap();
}

#[test]
fn joint_layer0_matches_pytorch() {
    let Some(dir) = default_checkpoint_dir() else {
        eprintln!("skipped: lerobot/pi05_base not downloaded");
        return;
    };
    let g = load_golden(&golden("joint_layer0.safetensors")).unwrap();
    let vb = Weights::open(&dir).unwrap().var_builder(DType::F32, &Device::Cpu).unwrap();
    let cfg = Pi05Config::base();
    let layer = brain_rt::joint::JointLayer::new(
        &cfg,
        vb.pp(&g.meta["vlm_weights"]),
        vb.pp(&g.meta["expert_weights"]),
    )
    .unwrap();
    let pos = g.tensors["positions"].to_dtype(DType::U32).unwrap();

    let (p, s) = layer
        .forward(&g.tensors["prefix"], &g.tensors["suffix"], &g.tensors["cond"], &pos, &g.tensors["mask"])
        .unwrap();

    let dp = assert_close_rel(&p, &g.tensors["prefix_out"], 1e-5).unwrap();
    let ds = assert_close_rel(&s, &g.tensors["suffix_out"], 1e-5).unwrap();
    println!("joint layer 0 max abs diff: prefix {dp:e}, suffix {ds:e}");
}

// candle's CPU backend has no bf16 matmul, so this runs on the Jetson (`cargo test --features cuda`).
#[cfg(feature = "cuda")]
#[test]
fn vlm_layer0_runs_in_bf16() {
    let device = Device::new_cuda(0).unwrap();
    let Some(dir) = default_checkpoint_dir() else {
        eprintln!("skipped: lerobot/pi05_base not downloaded");
        return;
    };
    let g = load_golden(&golden("vlm_layer0.safetensors")).unwrap();
    let vb = Weights::open(&dir).unwrap().var_builder(DType::BF16, &device).unwrap();
    let layer = GemmaDecoderLayer::new(&Pi05Config::base().vlm, vb.pp(&g.meta["weights"])).unwrap();
    let pos = g.tensors["positions"].to_dtype(DType::U32).unwrap().to_device(&device).unwrap();
    let x = g.tensors["input"].to_dtype(DType::BF16).unwrap().to_device(&device).unwrap();
    let mask = g.tensors["mask"].to_device(&device).unwrap();

    let out = layer.forward(&x, &pos, &mask).unwrap().to_device(&Device::Cpu).unwrap();

    assert_eq!(out.dtype(), DType::BF16);
    let d = (out.to_dtype(DType::F32).unwrap() - &g.tensors["output"]).unwrap().abs().unwrap();
    let (max, mean) = (d.flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap(), d.mean_all().unwrap().to_scalar::<f32>().unwrap());
    println!("vlm layer 0 bf16 vs f32 golden: max {max}, mean {mean}");
    // Stock PyTorch in bf16 on the same layer (Jetson, Oct 24): max 23.30, mean 0.6377. Our fused kernels round once in
    // f32 where PyTorch rounds per bf16 op, so the single worst element moves; the mean must not be worse.
    assert!(mean <= 0.6377 * 1.05, "mean {mean} vs PyTorch bf16 0.6377");
    assert!(max <= 3e-2 * 1209.53, "max {max}");
}
