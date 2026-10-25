//! A linear layer that is either dense or W8 (int8 stored as u8 = value + 128, see `brain_ref.w8`): one scale per 128
//! inputs of each output row, or per row when 128 does not divide the input size.

/// Must match `brain_ref.w8.GROUP`.
pub const GROUP: usize = 128;

use candle_core::{DType, Module, Result, Tensor};
use candle_nn::{Init, Linear, VarBuilder};

pub enum QLinear {
    Dense(Linear),
    W8 { q: Tensor, scale: Tensor, bias: Option<Tensor> },
}

impl QLinear {
    /// W8 when `weight.q` exists under `vb`, dense otherwise. `dequant_once` keeps a dequantized copy in the
    /// VarBuilder's dtype (for layers that run many times per chunk); otherwise each call dequantizes.
    pub fn load(in_dim: usize, out_dim: usize, bias: bool, vb: VarBuilder, dequant_once: bool) -> Result<Self> {
        if !vb.contains_tensor("weight.q") {
            return Ok(QLinear::Dense(if bias {
                candle_nn::linear(in_dim, out_dim, vb)?
            } else {
                candle_nn::linear_no_bias(in_dim, out_dim, vb)?
            }));
        }
        let q = vb.get_with_hints_dtype((out_dim, in_dim), "weight.q", Init::Const(0.), DType::U8)?;
        let scale = if in_dim % GROUP == 0 {
            vb.get_with_hints_dtype((out_dim, in_dim / GROUP), "weight.scale", Init::Const(0.), DType::F32)?
        } else {
            vb.get_with_hints_dtype((out_dim, 1), "weight.scale", Init::Const(0.), DType::F32)
                .or_else(|_| vb.get_with_hints_dtype(out_dim, "weight.scale", Init::Const(0.), DType::F32)?.unsqueeze(1))?
        };
        let bias = if bias { Some(vb.get(out_dim, "bias")?) } else { None };
        if dequant_once {
            // Keep only the dequantized copy: holding the int8 one too would cost another 0.43 GB for the expert.
            return Ok(QLinear::Dense(Linear::new(dequantize(&q, &scale, vb.dtype())?, bias)));
        }
        Ok(QLinear::W8 { q, scale, bias })
    }

    pub fn is_w8(&self) -> bool {
        matches!(self, QLinear::W8 { .. })
    }
}

/// `(q - 128) * scale`, scale (out, groups) applied to equal input slices; computed in f32, returned in `dtype`.
fn dequantize(q: &Tensor, scale: &Tensor, dtype: DType) -> Result<Tensor> {
    let (out_dim, in_dim) = q.dims2()?;
    let groups = scale.dim(1)?;
    let q = (q.to_dtype(DType::F32)? - 128.0)?.reshape((out_dim, groups, in_dim / groups))?;
    q.broadcast_mul(&scale.unsqueeze(2)?)?.reshape((out_dim, in_dim))?.to_dtype(dtype)
}

impl Module for QLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            QLinear::Dense(l) => l.forward(x),
            QLinear::W8 { q, scale, bias } => {
                let w = dequantize(q, scale, x.dtype())?;
                let y = x.broadcast_matmul(&w.t()?)?;
                match bias {
                    Some(b) => y.broadcast_add(&b.to_dtype(y.dtype())?),
                    None => Ok(y),
                }
            }
        }
    }
}
