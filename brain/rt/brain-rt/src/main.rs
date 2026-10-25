use std::path::PathBuf;
use std::process::ExitCode;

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
    }
}
