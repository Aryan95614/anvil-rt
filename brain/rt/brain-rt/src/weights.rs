//! The pi0.5 checkpoint on disk: its header (names, shapes, dtypes) and an mmapped VarBuilder.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use serde::Deserialize;

pub const CHECKPOINT_FILE: &str = "model.safetensors";

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TensorInfo {
    pub shape: Vec<usize>,
    pub dtype: String,
}

#[derive(Debug, Deserialize)]
pub struct Inventory {
    pub tensors: BTreeMap<String, TensorInfo>,
    pub total_params: u64,
}

impl Inventory {
    pub fn load(path: &Path) -> anyhow_like::Result<Self> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }
}

pub struct Weights {
    pub file: PathBuf,
    pub header: BTreeMap<String, TensorInfo>,
}

impl Weights {
    /// Reads only the safetensors header; tensors stay on disk until `var_builder`.
    pub fn open(dir: &Path) -> anyhow_like::Result<Self> {
        let file = dir.join(CHECKPOINT_FILE);
        let mut f = std::fs::File::open(&file)?;
        let mut len = [0u8; 8];
        f.read_exact(&mut len)?;
        let header_len = u64::from_le_bytes(len);
        // safetensors caps headers at 100 MB; anything larger is not a safetensors file.
        if header_len > 100_000_000 {
            return Err(format!("{} is not a safetensors file (header length {header_len})", file.display()).into());
        }
        let mut buf = vec![0u8; header_len as usize];
        f.read_exact(&mut buf)?;
        let raw: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&buf)
            .map_err(|e| format!("{} is not a safetensors file ({e})", file.display()))?;
        let header = raw
            .into_iter()
            .filter(|(k, _)| k != "__metadata__")
            .map(|(k, v)| Ok((k, serde_json::from_value(v)?)))
            .collect::<Result<_, serde_json::Error>>()?;
        Ok(Self { file, header })
    }

    /// Every inventory entry that is missing or differs (shape, dtype) in this checkpoint.
    pub fn check(&self, inv: &Inventory) -> Vec<String> {
        inv.tensors
            .iter()
            .filter_map(|(name, want)| match self.header.get(name) {
                None => Some(format!("{name}: missing")),
                Some(got) if got.shape != want.shape => {
                    Some(format!("{name}: shape {:?} != inventory {:?}", got.shape, want.shape))
                }
                Some(got) if got.dtype != want.dtype => {
                    Some(format!("{name}: dtype {} != inventory {}", got.dtype, want.dtype))
                }
                Some(_) => None,
            })
            .collect()
    }

    pub fn total_params(&self) -> u64 {
        self.header.values().map(|t| t.shape.iter().product::<usize>() as u64).sum()
    }

    pub fn var_builder(&self, dtype: DType, device: &Device) -> candle_core::Result<VarBuilder<'static>> {
        // SAFETY: the checkpoint is a read-only file nobody writes while the runtime runs.
        unsafe { VarBuilder::from_mmaped_safetensors(&[&self.file], dtype, device) }
    }
}

/// `$BRAIN_PI05_DIR`, else the Hugging Face cache snapshot of lerobot/pi05_base, if it holds the checkpoint.
pub fn default_checkpoint_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("BRAIN_PI05_DIR") {
        return Some(PathBuf::from(dir));
    }
    let snaps = PathBuf::from(std::env::var("HOME").ok()?)
        .join(".cache/huggingface/hub/models--lerobot--pi05_base/snapshots");
    std::fs::read_dir(snaps).ok()?.flatten().map(|e| e.path()).find(|p| p.join(CHECKPOINT_FILE).exists())
}

/// Boxed error for loading code paths that mix io and json errors.
pub mod anyhow_like {
    pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
}
