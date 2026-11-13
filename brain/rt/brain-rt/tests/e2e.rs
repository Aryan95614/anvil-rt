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

// A real prompt end to end: the task string and robot state go through brain-rt's own normalization, state bins and
// tokenizer; the actions must match stock LeRobot fed with ids from Google's SentencePiece (brain_ref.prompt).
#[test]
fn task_prompt_end_to_end() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden/local/e2e_task_prompt.safetensors");
    let (Some(dir), true, Ok(tok)) =
        (default_checkpoint_dir(), path.exists(), brain_rt::prompt::PromptTokenizer::from_default_dir())
    else {
        eprintln!("skipped: needs the checkpoint, `make tokenizer` and dump_e2e");
        return;
    };
    let mut g = load_golden(&path).unwrap();
    let v = |k: &str| g.tensors[k].to_dtype(DType::F64).unwrap().to_vec1::<f64>().unwrap();
    let (ids, mask) = brain_rt::prompt::prompt_tensors(&tok, &g.meta["task"], &v("state"), &v("state_q01"), &v("state_q99")).unwrap();
    assert_eq!(ids.to_dtype(DType::F32).unwrap().to_vec2::<f32>().unwrap(), g.tensors["ids"].to_vec2::<f32>().unwrap());
    g.tensors.insert("ids".into(), ids);
    g.tensors.insert("id_mask".into(), mask);
    let model = Pi05::load(&dir, &Pi05Config::base(), DType::F32, &Device::Cpu).unwrap();

    let actions = model.sample_actions(&Observation::from_tensors(&g.tensors).unwrap(), &g.tensors["noise"]).unwrap();

    let diff = assert_close(&actions, &g.tensors["output"], 1e-3).unwrap();
    println!("task prompt end to end: max abs diff {diff:e}");
}

// CUDA Graphs must not change a single bit: eager vs first graph call (capture) vs a later call (replay with a
// refreshed prefix). Runs on the Jetson with the W8 weights ($BRAIN_W8_DIR or ~/.cache/brain/pi05_w8).
#[cfg(feature = "cuda-graphs")]
#[test]
fn cuda_graph_is_bit_identical() {
    let dir = std::env::var_os("BRAIN_W8_DIR").map(PathBuf::from).or_else(w8_dir);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden/local/e2e_three_cameras.safetensors");
    let (Some(dir), true) = (dir, path.exists()) else {
        eprintln!("skipped: needs W8 weights and the e2e golden");
        return;
    };
    let g = load_golden(&path).unwrap();
    let dev = brain_rt::device::cuda(0).unwrap();
    let model = Pi05::load(&dir, &Pi05Config::base(), DType::BF16, &dev).unwrap();
    let obs = Observation::from_tensors(&g.tensors).unwrap();
    let bits = |t: candle_core::Tensor| t.to_vec3::<f32>().unwrap();

    model.set_cuda_graph(false);
    let eager = bits(model.sample_actions(&obs, &g.tensors["noise"]).unwrap());
    model.set_cuda_graph(true);
    let captured = bits(model.sample_actions(&obs, &g.tensors["noise"]).unwrap());
    let replayed = bits(model.sample_actions(&obs, &g.tensors["noise"]).unwrap());

    assert_eq!(captured, eager, "capture changed the result");
    assert_eq!(replayed, eager, "replay changed the result");
}

// Real-time chunking against LeRobot (python -m brain_ref.dump_rtc): the trained mode is LeRobot's own training-time RTC
// path (per-token timesteps); inpainting is written on LeRobot's denoise_step. The committed prefix must come back
// bit-exact; the rest within the f32 tolerance of the plain e2e test.
#[test]
fn rtc_matches_pytorch_trained_and_inpaint() {
    use brain_rt::pi05::{RtcMode, RtcPrefix};
    let golden = |name: &str| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../../golden/local/{name}.safetensors"));
    let (Some(dir), true) = (default_checkpoint_dir(), golden("rtc_trained").exists() && golden("rtc_inpaint").exists()) else {
        eprintln!("skipped: needs the checkpoint and golden/local/rtc_*.safetensors (python -m brain_ref.dump_rtc)");
        return;
    };
    let model = Pi05::load(&dir, &Pi05Config::base(), DType::F32, &Device::Cpu).unwrap();
    for (name, mode) in [("rtc_trained", RtcMode::Trained), ("rtc_inpaint", RtcMode::Inpaint)] {
        let g = load_golden(&golden(name)).unwrap();
        let prefix = g.tensors["rtc_prefix"].clone();
        let d = prefix.dim(1).unwrap();
        let rtc = RtcPrefix { actions: prefix.clone(), mode };
        let (actions, _) = model.sample_actions_rtc(&Observation::from_tensors(&g.tensors).unwrap(), &g.tensors["noise"], &rtc).unwrap();
        let head = actions.narrow(1, 0, d).unwrap().to_vec3::<f32>().unwrap();
        assert_eq!(head, prefix.to_vec3::<f32>().unwrap(), "{name}: the committed prefix must come back unchanged");
        let diff = assert_close(&actions, &g.tensors["output"], 1e-3).unwrap();
        println!("{name}: max abs diff {diff:e}");
    }
}
