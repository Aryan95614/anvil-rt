use std::path::PathBuf;
use std::process::ExitCode;

use brain_rt::config::Pi05Config;
use brain_rt::pi05::{Observation, Pi05};
use brain_rt::weights::{Inventory, Weights};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "brain-rt", about = "anvil brain runtime (pi0.5 in Rust + candle)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Check a checkpoint directory against the pi0.5 inventory.
    Inspect {
        dir: PathBuf,
        #[arg(long, default_value = concat!(env!("CARGO_MANIFEST_DIR"), "/../../golden/pi05_inventory.json"))]
        inventory: PathBuf,
    },
    /// Time pi0.5 per part (SigLIP, one VLM layer, one expert step) on a device and dtype; prints JSON.
    Bench {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value = "f32")]
        dtype: String,
        /// prefix length: 3 x 256 image tokens + 200 prompt tokens
        #[arg(long, default_value_t = 968)]
        prefix: usize,
        #[arg(long, default_value_t = 10)]
        iters: usize,
    },
    /// Good enough vs stock? Runs brain-rt on `brain_ref.good_enough` files and prints its error next to stock's own
    /// seed-to-seed spread and bf16 error (JSON).
    Eval {
        #[arg(long)]
        weights: PathBuf,
        /// directory of frame_*.safetensors
        #[arg(long)]
        dir: PathBuf,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value = "f32")]
        dtype: String,
        /// real action dimensions to score (LIBERO: 7; the model pads to 32)
        #[arg(long, default_value_t = 7)]
        action_dims: usize,
        /// run brain-rt on only the first N seeds (the stock bars still use all of them)
        #[arg(long)]
        seeds: Option<usize>,
        /// W8A8 study: round every W8 layer's input to int8 per token (see `qlinear::set_a8`)
        #[arg(long)]
        a8: bool,
    },
    /// Run pi0.5 once: observation file in, 50x32 normalized action chunk out (JSON).
    Run {
        #[arg(long)]
        weights: PathBuf,
        /// safetensors with image_0..image_N, image_mask, ids, id_mask (and optionally noise)
        #[arg(long)]
        obs: PathBuf,
        /// safetensors with `noise` (1,50,32); defaults to the obs file's `noise`, else N(0,1)
        #[arg(long)]
        noise: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value = "f32")]
        dtype: String,
        /// timed repeats after one warm-up; timings go to stderr as JSON
        #[arg(long, default_value_t = 0)]
        repeat: usize,
        /// Build the prompt from this task and the obs file's `state`, `state_q01`, `state_q99` (1-D) instead of
        /// using its `ids`/`id_mask` (needs `make tokenizer`).
        #[arg(long)]
        task: Option<String>,
    },
    /// Keep the model loaded and answer requests: each stdin line is the path of an obs file (the `run --obs` format,
    /// with `noise`); writes `<path>.out.safetensors` with `actions` (1,50,32) and prints `ok` (or `err <why>`).
    /// With BRAIN_DUMP_MEMORY set it also writes Anvil's prefix memory there (`k_LL` before RoPE, `v_LL`, bf16;
    /// `prefix_pad`), for the C2C link (issue #33). Real-time chunking: an obs file with `rtc_prefix` (1,d,A) (and
    /// `rtc_trained` = 1 for a training-time-RTC checkpoint) gets a chunk that continues those committed actions.
    Serve {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value = "f32")]
        dtype: String,
    },
}

fn serve(weights: PathBuf, device: &str, dtype: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::io::{BufRead, Write};
    let device = parse_device(device)?;
    let model = Pi05::load(&weights, &config_for(&device), parse_dtype(dtype)?, &device)?;
    let dump_memory = std::env::var("BRAIN_DUMP_MEMORY").is_ok_and(|v| !v.is_empty());
    // Meta pack: BRAIN_VJEPA=<safetensors> loads V-JEPA 2.1 ViT-B and adds the stuck check (`vjepa.rs`) to every
    // answer; BRAIN_VJEPA_TAU is its threshold: a number, or the json of addons/vjepa_done/calibrate_stuck.py (tau and
    // center). Unset: nothing is loaded.
    let vjepa = match std::env::var_os("BRAIN_VJEPA") {
        Some(p) => Some(brain_rt::vjepa::Vjepa::load(std::path::Path::new(&p), parse_dtype(dtype)?, &device)?),
        None => None,
    };
    // The threshold is read only when the Rust V-JEPA is on: the Python sim path (brain_ref.vjepa_retry) uses the same
    // variable, including the value `record`, for its own detector.
    let mut stuck = match (&vjepa, std::env::var("BRAIN_VJEPA_TAU")) {
        (Some(_), Ok(spec)) => brain_rt::vjepa::StuckDetector::from_spec(&spec)?,
        _ => brain_rt::vjepa::StuckDetector::new(f32::INFINITY), // no threshold: embeddings and cosines only
    };
    let (mut chunks, mut last_step): (i64, i64) = (0, -1);
    let mut answer = |path: &str| -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let inputs = candle_core::safetensors::load(path, &candle_core::Device::Cpu)?;
        let noise = inputs.get("noise").ok_or("obs file lacks `noise`")?;
        let obs = Observation::from_tensors(&inputs)?;
        let cpu = |t: &candle_core::Tensor| t.to_dtype(candle_core::DType::F32)?.to_device(&candle_core::Device::Cpu);
        let mut out = std::collections::HashMap::new();
        if let Some(v) = &vjepa {
            // The agent camera (image_0) through the simulator's frame path; `step` (control steps into the episode)
            // may come in the obs file, else chunks are counted at 50 steps each. A `step` that goes backwards
            // starts a new episode.
            let z = v.embed_sim_frame(&obs.images[0].to_device(&device)?)?;
            let step = match inputs.get("step") {
                Some(t) => t.flatten_all()?.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()?[0] as i64,
                None => chunks * 50,
            };
            if step < last_step {
                stuck.reset();
            }
            (chunks, last_step) = (chunks + 1, step);
            let fire = stuck.update(&z.flatten_all()?.to_vec1::<f32>()?, step);
            out.insert("vjepa_embedding".to_string(), cpu(&z)?);
            out.insert("vjepa_cos".to_string(), candle_core::Tensor::new(&[stuck.last_cos.unwrap_or(f32::NAN)], &candle_core::Device::Cpu)?);
            out.insert("vjepa_stuck".to_string(), candle_core::Tensor::new(&[fire as u8 as f32], &candle_core::Device::Cpu)?);
        }
        if dump_memory {
            // Issue #33: Anvil's prefix memory next to the actions, for training the C2C link.
            let (actions, memory) = model.sample_actions_with_memory(&obs, noise)?;
            out.insert("actions".to_string(), cpu(&actions)?);
            out.insert("prefix_pad".to_string(), cpu(&memory.pad)?);
            for (i, (k, v)) in memory.layers.iter().enumerate() {
                out.insert(format!("k_{i:02}"), k.to_dtype(candle_core::DType::BF16)?.to_device(&candle_core::Device::Cpu)?);
                out.insert(format!("v_{i:02}"), v.to_dtype(candle_core::DType::BF16)?.to_device(&candle_core::Device::Cpu)?);
            }
        } else if let Some(prefix) = inputs.get("rtc_prefix") {
            // Real-time chunking: `rtc_prefix` (1,d,A) committed actions; `rtc_trained` = 1 for a checkpoint fine-tuned
            // with training-time RTC, else stock-weight inpainting (`pi05::RtcMode`).
            let trained = match inputs.get("rtc_trained") {
                Some(t) => t.flatten_all()?.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()?.first().is_some_and(|&v| v > 0.5),
                None => false,
            };
            let mode = if trained { brain_rt::pi05::RtcMode::Trained } else { brain_rt::pi05::RtcMode::Inpaint };
            let rtc = brain_rt::pi05::RtcPrefix { actions: prefix.to_dtype(candle_core::DType::F32)?, mode };
            out.insert("actions".to_string(), cpu(&model.sample_actions_rtc(&obs, noise, &rtc)?.0)?);
        } else {
            out.insert("actions".to_string(), cpu(&model.sample_actions(&obs, noise)?)?);
        }
        candle_core::safetensors::save(&out, format!("{path}.out.safetensors"))?;
        Ok(())
    };
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "ready")?;
    stdout.flush()?;
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        match answer(line.trim()) {
            Ok(()) => writeln!(stdout, "ok")?,
            Err(e) => writeln!(stdout, "err {}", e.to_string().replace('\n', " "))?,
        }
        stdout.flush()?;
    }
    Ok(())
}

fn parse_device(d: &str) -> Result<candle_core::Device, Box<dyn std::error::Error + Send + Sync>> {
    Ok(match d {
        "cpu" => candle_core::Device::Cpu,
        "cuda" => brain_rt::device::cuda(0)?,
        d => return Err(format!("unknown device {d}").into()),
    })
}

/// pi0.5 sizes for a device: on the CPU, W8 weights are dequantized once at load (see `Pi05Config::dequant_all_once`).
fn config_for(device: &candle_core::Device) -> Pi05Config {
    if device.is_cpu() { Pi05Config::base().dequant_all_once() } else { Pi05Config::base() }
}

fn parse_dtype(d: &str) -> Result<candle_core::DType, Box<dyn std::error::Error + Send + Sync>> {
    Ok(match d {
        "f32" => candle_core::DType::F32,
        "bf16" => candle_core::DType::BF16,
        "f16" => candle_core::DType::F16,
        d => return Err(format!("unknown dtype {d}").into()),
    })
}

#[allow(clippy::too_many_arguments)]
fn eval(weights: PathBuf, dir: PathBuf, device: &str, dtype: &str, dims: usize, seeds: Option<usize>, a8: bool) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    brain_rt::qlinear::set_a8(a8);
    let dev = parse_device(device)?;
    let model = Pi05::load(&weights, &config_for(&dev), parse_dtype(dtype)?, &dev)?;
    let mut files: Vec<_> = std::fs::read_dir(&dir)?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
    files.sort();
    let mut frames = Vec::new();
    for f in &files {
        let g = brain_rt::golden::load_golden(f)?;
        let obs = Observation::from_tensors(&g.tensors)?;
        let k = g.meta["seeds"].parse::<usize>()?;
        let mut ours = Vec::new();
        for s in 0..seeds.unwrap_or(k).min(k) {
            ours.push(model.sample_actions(&obs, &g.tensors[&format!("noise_{s}")])?);
        }
        let stock: Vec<_> = (0..k).map(|s| g.tensors[&format!("f32_{s}")].clone()).collect();
        let bf16: Vec<_> = (0..k).filter_map(|s| g.tensors.get(&format!("bf16_{s}")).cloned()).collect();
        let c = brain_rt::eval::compare(&ours, &stock, (bf16.len() == k).then_some(bf16.as_slice()), dims)?;
        eprintln!("{}: ours {:.5}/{:.4}  stock-bf16 {:?}/{:?}  seed spread {:.4}/{:.3}", f.display(), c.ours_mean, c.ours_max, c.bf16_mean, c.bf16_max, c.spread_mean, c.spread_max);
        frames.push(serde_json::json!({ "file": f.file_name().map(|n| n.to_string_lossy().to_string()), "frame": g.meta.get("frame"), "comparison": c }));
    }
    println!("{}", serde_json::json!({ "device": device, "dtype": dtype, "weights": weights, "action_dims": dims, "a8": a8, "frames": frames }));
    Ok(())
}

fn bench(weights: PathBuf, device: &str, dtype: &str, prefix: usize, iters: usize) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let (device, dtype) = (parse_device(device)?, parse_dtype(dtype)?);
    let vb = Weights::open(&weights)?.var_builder(dtype, &device)?;
    let timings = brain_rt::bench::run(vb, &device, dtype, prefix, iters)?;
    let chunk = brain_rt::bench::chunk_estimate_ms(&timings);
    println!("{}", serde_json::json!({ "runtime": "brain-rt", "dtype": format!("{dtype:?}"), "prefix": prefix, "parts": timings, "chunk_estimate_ms": chunk }));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run(
    weights: PathBuf,
    obs: PathBuf,
    noise: Option<PathBuf>,
    out: PathBuf,
    device: &str,
    dtype: &str,
    repeat: usize,
    task: Option<String>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let (run_device, run_dtype) = (parse_device(device)?, parse_dtype(dtype)?);
    let cfg = config_for(&run_device);
    let device = candle_core::Device::Cpu;
    let mut inputs = candle_core::safetensors::load(&obs, &device)?;
    if let Some(task) = task {
        let vec = |k: &str| -> Result<Vec<f64>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(inputs.get(k).ok_or(format!("obs file lacks `{k}`"))?.to_dtype(candle_core::DType::F64)?.flatten_all()?.to_vec1()?)
        };
        let tok = brain_rt::prompt::PromptTokenizer::from_default_dir()?;
        let (ids, mask) = brain_rt::prompt::prompt_tensors(&tok, &task, &vec("state")?, &vec("state_q01")?, &vec("state_q99")?)?;
        inputs.insert("ids".into(), ids);
        inputs.insert("id_mask".into(), mask);
    }
    let noise = match noise {
        Some(path) => candle_core::safetensors::load(&path, &device)?.remove("noise").ok_or("no `noise` tensor")?,
        None => match inputs.get("noise") {
            Some(n) => n.clone(),
            None => candle_core::Tensor::randn(0f32, 1f32, (1, cfg.chunk, cfg.max_action_dim), &device)?,
        },
    };
    let t0 = std::time::Instant::now();
    let model = Pi05::load(&weights, &cfg, run_dtype, &run_device)?;
    let load_s = t0.elapsed().as_secs_f64();
    eprintln!("loaded in {load_s:.1}s");
    let observation = Observation::from_tensors(&inputs)?;
    let (actions, first) = model.sample_actions_timed(&observation, &noise)?;
    let mut timed = Vec::new();
    for _ in 0..repeat {
        timed.push(model.sample_actions_timed(&observation, &noise)?.1);
    }
    eprintln!("{}", serde_json::json!({ "load_s": load_s, "first": first, "timed": timed }));
    let rows: Vec<Vec<f32>> = actions.squeeze(0)?.to_vec2()?;
    std::fs::write(&out, serde_json::json!({ "actions": rows }).to_string())?;
    println!("wrote {} x {} actions to {}", rows.len(), rows[0].len(), out.display());
    Ok(())
}

fn main() -> ExitCode {
    // Before anything reads the switches (single-threaded here). BRAIN_FAST first: its switches win over the profile's.
    brain_rt::config::apply_fast();
    if let Err(e) = brain_rt::config::apply_profile() {
        eprintln!("error: {e}");
        return ExitCode::from(2);
    }
    // f16 matmuls accumulate in f16 (cuBLAS CUBLAS_COMPUTE_16F), as TensorRT does: 1.83x on a VLM layer's matmuls on
    // the 3060 (results/nsys_rtx3060_2026-10-26). Only affects --dtype f16. BRAIN_F16_ACC32=1 keeps f32 accumulation.
    candle_core::cuda::set_gemm_reduced_precision_f16(std::env::var("BRAIN_F16_ACC32").map_or(true, |v| v != "1"));
    match Cli::parse().cmd {
        Cmd::Inspect { dir, inventory } => {
            let (w, inv) = match (Weights::open(&dir), Inventory::load(&inventory)) {
                (Ok(w), Ok(inv)) => (w, inv),
                (Err(e), _) | (_, Err(e)) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            };
            let problems = w.check(&inv);
            println!("{} tensors, {} params, {} problems", w.header.len(), w.total_params(), problems.len());
            for p in &problems {
                println!("  {p}");
            }
            if problems.is_empty() { ExitCode::SUCCESS } else { ExitCode::from(1) }
        }
        Cmd::Bench { weights, device, dtype, prefix, iters } => match bench(weights, &device, &dtype, prefix, iters) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        },
        Cmd::Eval { weights, dir, device, dtype, action_dims, seeds, a8 } => match eval(weights, dir, &device, &dtype, action_dims, seeds, a8) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        },
        Cmd::Serve { weights, device, dtype } => match serve(weights, &device, &dtype) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        },
        Cmd::Run { weights, obs, noise, out, device, dtype, repeat, task } => match run(weights, obs, noise, out, &device, &dtype, repeat, task) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        },
    }
}
