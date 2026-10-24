//! Gemma blocks as pi0.5 uses them (PaliGemma's Gemma 2B and the 300M action expert).

use candle_core::{Result, Tensor, D};
use candle_nn::{linear_no_bias, Linear, Module, VarBuilder};

/// Gemma RMSNorm: `x * rsqrt(mean(x^2) + eps) * (1 + weight)`, computed in f32.
pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    pub fn new(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self { weight: vb.get(dim, "weight")?, eps })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let x = x.to_dtype(candle_core::DType::F32)?;
        let rms = (x.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?;
        let scale = (self.weight.to_dtype(candle_core::DType::F32)? + 1.0)?;
        x.broadcast_div(&rms)?.broadcast_mul(&scale)?.to_dtype(dtype)
    }
}

/// Gemma MLP: `down(gelu_tanh(gate(x)) * up(x))`, no biases.
pub struct GemmaMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl GemmaMlp {
    pub fn new(dim: usize, hidden: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(dim, hidden, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(dim, hidden, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(hidden, dim, vb.pp("down_proj"))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(x)?.gelu()?;
        self.down_proj.forward(&(gate * self.up_proj.forward(x)?)?)
    }
}
