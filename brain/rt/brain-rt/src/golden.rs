//! Golden files written by `brain_ref.golden`: a layer's input, output and weights, plus string metadata.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Tensor};

#[derive(Debug, thiserror::Error)]
pub enum GoldenError {
    #[error("reading {path}: {source}")]
    Read { path: String, source: std::io::Error },
    #[error("parsing {path}: {msg}")]
    Parse { path: String, msg: String },
    #[error("shape mismatch: got {got:?}, expected {expected:?}")]
    Shape { got: Vec<usize>, expected: Vec<usize> },
    #[error("max abs diff {diff:e} > tolerance {tol:e} (shape {shape:?})")]
    TooFar { diff: f32, tol: f32, shape: Vec<usize> },
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
}

pub struct Golden {
    pub tensors: HashMap<String, Tensor>,
    pub meta: HashMap<String, String>,
}

pub fn load_golden(path: &Path) -> Result<Golden, GoldenError> {
    let shown = path.display().to_string();
    let bytes = std::fs::read(path).map_err(|source| GoldenError::Read { path: shown.clone(), source })?;
    let parse = |msg: String| GoldenError::Parse { path: shown.clone(), msg };
    let (_, header) = safetensors::SafeTensors::read_metadata(&bytes).map_err(|e| parse(e.to_string()))?;
    let meta = header.metadata().clone().unwrap_or_default();
    let tensors = candle_core::safetensors::load_buffer(&bytes, &Device::Cpu)?
        .into_iter()
        .map(|(k, v)| Ok((k, v.to_dtype(DType::F32)?)))
        .collect::<Result<_, candle_core::Error>>()?;
    Ok(Golden { tensors, meta })
}

/// Max absolute difference between `a` and `b`; an error if shapes differ or the diff exceeds `tol`.
pub fn assert_close(a: &Tensor, b: &Tensor, tol: f32) -> Result<f32, GoldenError> {
    if a.dims() != b.dims() {
        return Err(GoldenError::Shape { got: a.dims().to_vec(), expected: b.dims().to_vec() });
    }
    let diff = (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()?;
    if diff > tol {
        return Err(GoldenError::TooFar { diff, tol, shape: a.dims().to_vec() });
    }
    Ok(diff)
}

/// Like [`assert_close`] with tolerance `rel * max|expected|`: for real-weight layers whose outputs reach the
/// hundreds, where float32 rounding alone exceeds a fixed 1e-4.
pub fn assert_close_rel(a: &Tensor, expected: &Tensor, rel: f32) -> Result<f32, GoldenError> {
    let scale = expected.to_dtype(DType::F32)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
    assert_close(a, expected, rel * scale.max(1.0))
}
