use std::path::PathBuf;
use std::time::Instant;

use brain_rt::config::Pi05Config;
use brain_rt::golden::{assert_close, load_golden};
use brain_rt::pi05::{Observation, Pi05};
use brain_rt::weights::default_checkpoint_dir;
use candle_core::{DType, Device};

fn run_case(name: &str) {
    run_case_with(name, None, 1e-3);
}

/// `weights`: a checkpoint dir to use instead of the f32 one (e.g. the W8 conversion).
fn run_case_with(name: &str, weights: Option<PathBuf>, tol: f32) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../../golden/local/{name}.safetensors"));
    let (Some(dir), true) = (weights.or_else(default_checkpoint_dir), path.exists()) else {
        eprintln!("skipped: needs the checkpoint and golden/local/{name}.safetensors (python -m brain_ref.dump_e2e)");
        return;
    };
    let g = load_golden(&path).unwrap();
    let t0 = Instant::now();
    let model = Pi05::load(&dir, &Pi05Config::base(), DType::F32, &Device::Cpu).unwrap();
    let load_s = t0.elapsed().as_secs_f32();
    let obs = Observation::from_tensors(&g.tensors).unwrap();

    let t1 = Instant::now();
    let actions = model.sample_actions(&obs, &g.tensors["noise"]).unwrap();
    let run_s = t1.elapsed().as_secs_f32();

    let diff = assert_close(&actions, &g.tensors["output"], tol).unwrap();
    println!("{name}: max abs diff {diff:e}; load {load_s:.1}s, sample_actions {run_s:.1}s (Mac CPU, f32)");
}

// One test runs both cases: the model is ~14.5 GB in f32 and must not be loaded twice in parallel.
#[test]
fn sample_actions_matches_pytorch_three_and_one_camera() {
    run_case("e2e_three_cameras");
    run_case("e2e_one_camera");
}

fn w8_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var("HOME").ok()?).join(".cache/brain/pi05_w8");
    dir.join("model.safetensors").exists().then_some(dir)
}

// W8 weights vs stock f32 pi0.5: the chunk's |max| is ~0.9; quantization error must stay under 0.05.
#[test]
fn w8_sample_actions_vs_stock() {
    let Some(dir) = w8_dir() else {
        eprintln!("skipped: run `make w8` first");
        return;
    };
    run_case_with("e2e_three_cameras", Some(dir.clone()), 0.05);
    run_case_with("e2e_one_camera", Some(dir), 0.05);
}
