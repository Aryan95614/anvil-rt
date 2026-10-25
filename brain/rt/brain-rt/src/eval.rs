//! "Good enough vs stock PyTorch": brain-rt's error next to two bars stock pi0.5 sets itself. Golden files come from
//! `brain_ref.good_enough` (real LIBERO frames, K noise seeds, stock f32 and stock bf16 outputs).

use candle_core::{DType, Result, Tensor};
use serde::Serialize;

/// All in normalized action units (actions are about [-1, 1]), over the first `dims` action dimensions.
#[derive(Debug, Serialize)]
pub struct Comparison {
    /// mean over seeds of mean |ours - stock f32| (same noise)
    pub ours_mean: f32,
    /// max over seeds of max |ours - stock f32|
    pub ours_max: f32,
    /// the same for stock run in LeRobot's bf16 mode
    pub bf16_mean: Option<f32>,
    pub bf16_max: Option<f32>,
    /// mean / max |stock seed i - stock seed j| over seed pairs: how far the policy's own randomness moves the actions
    pub spread_mean: f32,
    pub spread_max: f32,
}

fn abs_diff(a: &Tensor, b: &Tensor, dims: usize) -> Result<Tensor> {
    let n = |t: &Tensor| t.to_dtype(DType::F32)?.to_device(&candle_core::Device::Cpu)?.narrow(2, 0, dims);
    (n(a)? - n(b)?)?.abs()
}

fn mean_max(t: &Tensor) -> Result<(f32, f32)> {
    Ok((t.mean_all()?.to_scalar()?, t.flatten_all()?.max(0)?.to_scalar()?))
}

/// `ours[k]`, `stock[k]`, `bf16[k]`: action chunks (1, 50, D) for noise seed k.
pub fn compare(ours: &[Tensor], stock: &[Tensor], bf16: Option<&[Tensor]>, dims: usize) -> Result<Comparison> {
    let per_seed = |xs: &[Tensor]| -> Result<(f32, f32)> {
        let mut means = Vec::new();
        let mut max = 0f32;
        for (x, s) in xs.iter().zip(stock) {
            let (m, mx) = mean_max(&abs_diff(x, s, dims)?)?;
            means.push(m);
            max = max.max(mx);
        }
        Ok((means.iter().sum::<f32>() / means.len() as f32, max))
    };
    let (ours_mean, ours_max) = per_seed(ours)?;
    let (bf16_mean, bf16_max) = match bf16 {
        Some(b) => per_seed(b).map(|(m, x)| (Some(m), Some(x)))?,
        None => (None, None),
    };
    let mut pair_means = Vec::new();
    let mut spread_max = 0f32;
    for i in 0..stock.len() {
        for j in i + 1..stock.len() {
            let (m, mx) = mean_max(&abs_diff(&stock[i], &stock[j], dims)?)?;
            pair_means.push(m);
            spread_max = spread_max.max(mx);
        }
    }
    let spread_mean = pair_means.iter().sum::<f32>() / pair_means.len().max(1) as f32;
    Ok(Comparison { ours_mean, ours_max, bf16_mean, bf16_max, spread_mean, spread_max })
}
