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
    },
}

fn bench(weights: PathBuf, device: &str, dtype: &str, prefix: usize, iters: usize) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let device = match device {
        "cpu" => candle_core::Device::Cpu,
        "cuda" => candle_core::Device::new_cuda(0)?,
        d => return Err(format!("unknown device {d}").into()),
    };
    let dtype = match dtype {
        "f32" => candle_core::DType::F32,
        "bf16" => candle_core::DType::BF16,
        "f16" => candle_core::DType::F16,
        d => return Err(format!("unknown dtype {d}").into()),
    };
    let vb = Weights::open(&weights)?.var_builder(dtype, &device)?;
    let timings = brain_rt::bench::run(vb, &device, dtype, prefix, iters)?;
    let chunk = brain_rt::bench::chunk_estimate_ms(&timings);
    println!("{}", serde_json::json!({ "runtime": "brain-rt", "dtype": format!("{dtype:?}"), "prefix": prefix, "parts": timings, "chunk_estimate_ms": chunk }));
    Ok(())
}

fn run(weights: PathBuf, obs: PathBuf, noise: Option<PathBuf>, out: PathBuf) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let cfg = Pi05Config::base();
    let device = candle_core::Device::Cpu;
    let inputs = candle_core::safetensors::load(&obs, &device)?;
    let noise = match noise {
        Some(path) => candle_core::safetensors::load(&path, &device)?.remove("noise").ok_or("no `noise` tensor")?,
        None => match inputs.get("noise") {
            Some(n) => n.clone(),
            None => candle_core::Tensor::randn(0f32, 1f32, (1, cfg.chunk, cfg.max_action_dim), &device)?,
        },
    };
    let model = Pi05::load(&weights, &cfg)?;
    let actions = model.sample_actions(&Observation::from_tensors(&inputs)?, &noise)?;
    let rows: Vec<Vec<f32>> = actions.squeeze(0)?.to_vec2()?;
    std::fs::write(&out, serde_json::json!({ "actions": rows }).to_string())?;
    println!("wrote {} x {} actions to {}", rows.len(), rows[0].len(), out.display());
    Ok(())
}

fn main() -> ExitCode {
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
        Cmd::Run { weights, obs, noise, out } => match run(weights, obs, noise, out) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        },
    }
}
