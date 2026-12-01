//! pi0.5's own input path, matching LeRobot and `brain_ref.prompt`: quantile state normalization, 256 state bins written
//! into the prompt, PaliGemma tokenization to 200 ids with right padding.

use std::path::{Path, PathBuf};

use crate::weights::anyhow_like::Result;

pub const MAX_TOKENS: usize = 200;

/// LeRobot QUANTILES: `2 (x - q01) / (q99 - q01) - 1`, with 1e-8 where q99 == q01. No clamping.
pub fn normalize_state(state: &[f64], q01: &[f64], q99: &[f64]) -> Vec<f64> {
    state
        .iter()
        .zip(q01.iter().zip(q99))
        .map(|(x, (lo, hi))| {
            let denom = if hi - lo == 0.0 { 1e-8 } else { hi - lo };
            2.0 * (x - lo) / denom - 1.0
        })
        .collect()
}

/// `np.digitize(s, np.linspace(-1, 1, 257)[:-1]) - 1`: -1 below -1, 255 at or above 1 - 2/256.
pub fn discretize_state(s: &[f64]) -> Vec<i32> {
    s.iter().map(|&x| (0..256).filter(|&i| -1.0 + 2.0 * i as f64 / 256.0 <= x).count() as i32 - 1).collect()
}

/// `"Task: {task}, State: {bins};\nAction: "` with LeRobot's cleaning (strip, `_` and newlines to spaces).
pub fn build_prompt(task: &str, bins: &[i32]) -> String {
    let cleaned = task.trim().replace('_', " ").replace('\n', " ");
    let state: Vec<String> = bins.iter().map(i32::to_string).collect();
    format!("Task: {cleaned}, State: {};\nAction: ", state.join(" "))
}

/// The PaliGemma tokenizer (`tokenizer.json` from `make tokenizer`).
pub struct PromptTokenizer {
    tok: tokenizers::Tokenizer,
}

impl PromptTokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        Ok(Self { tok: tokenizers::Tokenizer::from_file(path)? })
    }

    /// `$BRAIN_TOKENIZER`, else `<weights_dir>/tokenizer.json` if bundled, else `~/.cache/brain/tokenizer/tokenizer.json`.
    pub fn for_checkpoint(weights_dir: &Path) -> Result<Self> {
        if let Some(p) = std::env::var_os("BRAIN_TOKENIZER").filter(|v| !v.is_empty()) {
            return Self::from_file(Path::new(&p));
        }
        let bundled = weights_dir.join("tokenizer.json");
        if bundled.is_file() {
            return Self::from_file(&bundled);
        }
        Self::from_default_dir()
    }

    /// `$BRAIN_TOKENIZER`, else `~/.cache/brain/tokenizer/tokenizer.json`.
    pub fn from_default_dir() -> Result<Self> {
        let path = match std::env::var_os("BRAIN_TOKENIZER").filter(|v| !v.is_empty()) {
            Some(p) => PathBuf::from(p),
            None => crate::weights::user_home_dir()
                .ok_or("neither HOME nor USERPROFILE is set")?
                .join(".cache/brain/tokenizer/tokenizer.json"),
        };
        Self::from_file(&path)
    }

    /// `<bos>` + tokens, truncated to 200, right-padded with id 0; the mask marks real tokens.
    pub fn encode(&self, prompt: &str) -> Result<(Vec<u32>, Vec<bool>)> {
        let mut ids = self.tok.encode(prompt, true)?.get_ids().to_vec();
        ids.truncate(MAX_TOKENS);
        let n = ids.len();
        ids.resize(MAX_TOKENS, 0);
        Ok((ids, (0..MAX_TOKENS).map(|i| i < n).collect()))
    }
}

/// Model inputs from a task and the robot's raw state: ids (1, 200) u32 and mask (1, 200) f32, on the CPU.
pub fn prompt_tensors(
    tok: &PromptTokenizer,
    task: &str,
    state: &[f64],
    q01: &[f64],
    q99: &[f64],
) -> Result<(candle_core::Tensor, candle_core::Tensor)> {
    let prompt = build_prompt(task, &discretize_state(&normalize_state(state, q01, q99)));
    let (ids, mask) = tok.encode(&prompt)?;
    let dev = candle_core::Device::Cpu;
    let mask: Vec<f32> = mask.into_iter().map(|m| if m { 1.0 } else { 0.0 }).collect();
    Ok((candle_core::Tensor::from_vec(ids, (1, MAX_TOKENS), &dev)?, candle_core::Tensor::from_vec(mask, (1, MAX_TOKENS), &dev)?))
}
