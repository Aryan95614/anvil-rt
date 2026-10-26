//! Gemma blocks as pi0.5 uses them (PaliGemma's Gemma 2B and the 300M action expert).

use candle_core::{Result, Tensor, D};
use candle_nn::{Module, VarBuilder};

use crate::qlinear::QLinear;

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
        if dtype == candle_core::DType::BF16 {
            // One fused pass instead of five (crate::fused, kernels/fused.cu).
            return crate::fused::rms_norm_bf16(&x.contiguous()?, &self.weight.to_dtype(dtype)?, self.eps as f32);
        }
        let x = x.to_dtype(candle_core::DType::F32)?;
        let rms = (x.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?;
        let scale = (self.weight.to_dtype(candle_core::DType::F32)? + 1.0)?;
        x.broadcast_div(&rms)?.broadcast_mul(&scale)?.to_dtype(dtype)
    }
}

/// Gemma MLP: `down(gelu_tanh(gate(x)) * up(x))`, no biases.
pub struct GemmaMlp {
    gate_proj: QLinear,
    up_proj: QLinear,
    down_proj: QLinear,
}

impl GemmaMlp {
    pub fn new(dim: usize, hidden: usize, vb: VarBuilder) -> Result<Self> {
        Self::load(dim, hidden, vb, false)
    }

    pub fn load(dim: usize, hidden: usize, vb: VarBuilder, dequant_once: bool) -> Result<Self> {
        Ok(Self {
            gate_proj: QLinear::load(dim, hidden, false, vb.pp("gate_proj"), dequant_once)?,
            up_proj: QLinear::load(dim, hidden, false, vb.pp("up_proj"), dequant_once)?,
            down_proj: QLinear::load(hidden, dim, false, vb.pp("down_proj"), dequant_once)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with(x, None)
    }

    /// `forward` with pre-dequantized [gate, up, down] weights (see `prefetch`).
    pub fn forward_with(&self, x: &Tensor, w: Option<[&Tensor; 3]>) -> Result<Tensor> {
        let (g, u, d) = match w {
            Some([g, u, d]) => (Some(g), Some(u), Some(d)),
            None => (None, None, None),
        };
        let (gate, up) = (self.gate_proj.forward_with(x, g)?, self.up_proj.forward_with(x, u)?);
        let h = if gate.dtype() == candle_core::DType::BF16 {
            crate::fused::geglu_bf16(&gate, &up)? // one pass instead of gelu then multiply
        } else {
            (gate.gelu()? * up)?
        };
        self.down_proj.forward_with(&h, d)
    }
}

/// openpi's mask value for blocked positions (LeRobot `OPENPI_ATTENTION_MASK_VALUE`).
pub const MASK_VALUE: f64 = -2.3819763e38;

/// Gemma rotary embedding (HF `GemmaRotaryEmbedding`, rotate-half layout), computed from explicit positions.
pub struct Rope {
    inv_freq: Tensor,
}

impl Rope {
    pub fn new(head_dim: usize, theta: f64, device: &candle_core::Device) -> Result<Self> {
        let inv: Vec<f32> = (0..head_dim / 2)
            .map(|i| (1.0 / theta.powf((2 * i) as f64 / head_dim as f64)) as f32)
            .collect();
        Ok(Self { inv_freq: Tensor::from_vec(inv, head_dim / 2, device)? })
    }

    /// `pos`: (B, T) positions. Returns `(cos, sin)`, each (B, T, head_dim).
    pub fn cos_sin(&self, pos: &Tensor) -> Result<(Tensor, Tensor)> {
        let freqs = pos.to_dtype(candle_core::DType::F32)?.unsqueeze(D::Minus1)?.broadcast_mul(&self.inv_freq)?;
        let emb = Tensor::cat(&[&freqs, &freqs], D::Minus1)?;
        Ok((emb.cos()?, emb.sin()?))
    }

    /// Applies the rotation to `x` of shape (B, H, T, head_dim).
    /// [`Rope::apply`] returning (B,T,H,D) contiguous, for [`attention_token_major`].
    pub fn apply_token_major(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        if x.dtype() == candle_core::DType::BF16 {
            return crate::fused::rope_bf16_token_major(x, cos, sin);
        }
        Self::apply(x, cos, sin)?.transpose(1, 2)?.contiguous()
    }

    pub fn apply(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        if x.dtype() == candle_core::DType::BF16 {
            return crate::fused::rope_bf16(x, cos, sin); // one pass, writes (B,H,T,D) contiguous
        }
        let half = x.dim(D::Minus1)? / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let rotated = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
        let (cos, sin) = (cos.to_dtype(x.dtype())?.unsqueeze(1)?, sin.to_dtype(x.dtype())?.unsqueeze(1)?);
        x.broadcast_mul(&cos)? + rotated.broadcast_mul(&sin)?
    }
}

/// One-KV-head attention with q token-major (B, T, H, D) contiguous (`Rope::apply_token_major`): the stacked rows are
/// (token, head) pairs, so `probs @ v` is already (B, T, H*D) and no transpose back is needed. bf16 only; same math
/// as [`attention`]'s one-KV-head path.
pub fn attention_token_major(q: &Tensor, k: &Tensor, v: &Tensor, mask: &Tensor, scale: f64) -> Result<Tensor> {
    let (b, t, h, d) = q.dims4()?;
    let raw = q.reshape((b, t * h, d))?.matmul(&k.squeeze(1)?.t()?.contiguous()?)?;
    let probs = crate::fused::masked_softmax_bf16_token_major(&raw, mask, scale, h)?;
    probs.matmul(&v.squeeze(1)?.contiguous()?)?.reshape((b, t, h * d))
}

/// Eager attention as LeRobot runs it: q (B,H,T,D), k/v (B,KV,S,D) shared across heads, mask (B,T,S) with 1 = may
/// attend. Returns (B, T, H*D).
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, mask: &Tensor, scale: f64) -> Result<Tensor> {
    let (b, h, t, d) = q.dims4()?;
    let s = k.dim(2)?;
    if k.dim(1)? == 1 {
        // pi0.5 has one KV head: stack the H query heads into one (B, H*T, D) @ (B, D, S) matmul. No per-head copies
        // of K/V and a contiguous right-hand side (candle's matmul on a transposed view is ~1.8x slower).
        let q = q.contiguous()?.reshape((b, h * t, d))?;
        let raw = q.matmul(&k.squeeze(1)?.t()?.contiguous()?)?;
        let probs = if raw.dtype() == candle_core::DType::BF16 {
            crate::fused::masked_softmax_bf16(&raw, mask, scale, h)?
        } else {
            let bias = ((mask.to_dtype(candle_core::DType::F32)?.affine(-1.0, 1.0))? * MASK_VALUE)?
                .unsqueeze(1)?
                .broadcast_as((b, h, t, s))?
                .reshape((b, h * t, s))?;
            candle_nn::ops::softmax_last_dim(&((raw.to_dtype(candle_core::DType::F32)? * scale)? + bias)?)?.to_dtype(q.dtype())?
        };
        let out = probs.matmul(&v.squeeze(1)?.contiguous()?)?;
        return out.reshape((b, h, t, d))?.transpose(1, 2)?.reshape((b, t, h * d));
    }
    let k = k.broadcast_as((b, h, s, d))?.contiguous()?;
    let v = v.broadcast_as((b, h, s, d))?.contiguous()?;
    let scores = (q.contiguous()?.matmul(&k.t()?)? * scale)?;
    let bias = ((mask.to_dtype(candle_core::DType::F32)?.affine(-1.0, 1.0))? * MASK_VALUE)?
        .unsqueeze(1)?
        .to_dtype(scores.dtype())?;
    // Like HF eager attention: softmax in f32, then back to the activation dtype.
    let probs = candle_nn::ops::softmax_last_dim(&scores.broadcast_add(&bias)?.to_dtype(candle_core::DType::F32)?)?
        .to_dtype(q.dtype())?;
    probs.matmul(&v)?.transpose(1, 2)?.reshape((b, t, h * d))
}

/// Adaptive RMSNorm (pi0.5's action expert): `cond` drives scale, shift and a residual gate (LeRobot `PiGemmaRMSNorm`).
pub struct AdaRmsNorm {
    dense: QLinear,
    dim: usize,
    eps: f64,
}

impl AdaRmsNorm {
    pub fn new(dim: usize, cond_dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self { dense: QLinear::load(cond_dim, 3 * dim, true, vb.pp("dense"), true)?, dim, eps })
    }

    /// x (B,T,W), cond (B,cond_dim) -> (normed, gate (B,1,W)).
    pub fn forward(&self, x: &Tensor, cond: &Tensor) -> Result<(Tensor, Tensor)> {
        if x.dtype() == candle_core::DType::BF16 && std::env::var_os("BRAIN_UNFUSED_ADARMS").is_none() {
            // One fused pass (`fused::ada_rms_norm_bf16`) instead of ~8 small f32 kernels; same f32 math.
            let m = self.dense.forward(cond)?.contiguous()?;
            let gate = m.narrow(D::Minus1, 2 * self.dim, self.dim)?.unsqueeze(1)?.contiguous()?;
            return Ok((crate::fused::ada_rms_norm_bf16(&x.contiguous()?, &m, self.eps as f32)?, gate));
        }
        // Variance and modulation in f32, like LeRobot `PiGemmaRMSNorm`; output back in x's dtype.
        let dtype = x.dtype();
        let x = x.to_dtype(candle_core::DType::F32)?;
        let rms = (x.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?;
        let m = self.dense.forward(cond)?.to_dtype(candle_core::DType::F32)?.unsqueeze(1)?;
        let (scale, shift, gate) =
            (m.narrow(D::Minus1, 0, self.dim)?, m.narrow(D::Minus1, self.dim, self.dim)?, m.narrow(D::Minus1, 2 * self.dim, self.dim)?);
        let normed = x.broadcast_div(&rms)?.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(&shift)?;
        Ok((normed.to_dtype(dtype)?, gate.to_dtype(dtype)?))
    }
}

/// A Gemma norm, plain (PaliGemma) or adaptive (action expert).
pub enum Norm {
    Plain(RmsNorm),
    Ada(AdaRmsNorm),
}

impl Norm {
    fn new(cfg: &crate::config::GemmaConfig, vb: VarBuilder) -> Result<Self> {
        Ok(if cfg.adarms {
            Norm::Ada(AdaRmsNorm::new(cfg.width, cfg.width, 1e-6, vb)?)
        } else {
            Norm::Plain(RmsNorm::new(cfg.width, 1e-6, vb)?)
        })
    }

    /// Returns the normed input and, for adaptive norms, the residual gate.
    pub fn forward(&self, x: &Tensor, cond: Option<&Tensor>) -> Result<(Tensor, Option<Tensor>)> {
        match (self, cond) {
            (Norm::Plain(n), _) => Ok((n.forward(x)?, None)),
            (Norm::Ada(n), Some(c)) => n.forward(x, c).map(|(y, g)| (y, Some(g))),
            (Norm::Ada(_), None) => candle_core::bail!("adaptive norm needs a condition"),
        }
    }
}

/// `x + y * gate`, or `x + y` without a gate (LeRobot `_gated_residual`).
pub fn gated_residual(x: &Tensor, y: &Tensor, gate: Option<&Tensor>) -> Result<Tensor> {
    match gate {
        Some(g) if x.dtype() == candle_core::DType::BF16 && g.dtype() == candle_core::DType::BF16 && x.rank() == 3 => {
            crate::fused::gated_residual_bf16(&x.contiguous()?, &y.contiguous()?, &g.contiguous()?)
        }
        Some(g) => x + y.broadcast_mul(g)?,
        None if x.dtype() == candle_core::DType::BF16 && x.dims() == y.dims() && x.elem_count() % 8 == 0 && x.device().is_cuda() => {
            crate::fused::add_bf16(&x.contiguous()?, &y.contiguous()?)
        }
        None => x + y,
    }
}

/// One Gemma decoder layer as pi0.5 uses it, with plain or adaptive norms.
pub struct GemmaDecoderLayer {
    input_layernorm: Norm,
    post_attention_layernorm: Norm,
    q_proj: QLinear,
    k_proj: QLinear,
    v_proj: QLinear,
    o_proj: QLinear,
    mlp: GemmaMlp,
    pub rope: Rope,
    heads: usize,
    kv_heads: usize,
    pub head_dim: usize,
}

/// A layer's attention inputs before RoPE: q (B,H,T,D), k and v (B,KV,T,D), plus the input-norm gate.
pub struct Projected {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub gate: Option<Tensor>,
}

impl GemmaDecoderLayer {
    pub fn new(cfg: &crate::config::GemmaConfig, vb: VarBuilder) -> Result<Self> {
        let (w, hd) = (cfg.width, cfg.head_dim);
        let attn = vb.pp("self_attn");
        Ok(Self {
            input_layernorm: Norm::new(cfg, vb.pp("input_layernorm"))?,
            post_attention_layernorm: Norm::new(cfg, vb.pp("post_attention_layernorm"))?,
            q_proj: QLinear::load(w, cfg.heads * hd, false, attn.pp("q_proj"), cfg.dequant_once)?,
            k_proj: QLinear::load(w, cfg.kv_heads * hd, false, attn.pp("k_proj"), cfg.dequant_once)?,
            v_proj: QLinear::load(w, cfg.kv_heads * hd, false, attn.pp("v_proj"), cfg.dequant_once)?,
            o_proj: QLinear::load(cfg.heads * hd, w, false, attn.pp("o_proj"), cfg.dequant_once)?,
            mlp: GemmaMlp::load(w, cfg.mlp, vb.pp("mlp"), cfg.dequant_once)?,
            rope: Rope::new(hd, 10_000.0, vb.device())?,
            heads: cfg.heads,
            kv_heads: cfg.kv_heads,
            head_dim: hd,
        })
    }

    pub fn project(&self, x: &Tensor, cond: Option<&Tensor>) -> Result<Projected> {
        self.project_with(x, cond, None)
    }

    /// `project` with pre-dequantized weights (see `prefetch`).
    pub fn project_with(&self, x: &Tensor, cond: Option<&Tensor>, w: Option<&crate::prefetch::LayerWeights>) -> Result<Projected> {
        let (b, t, _) = x.dims3()?;
        let (h, gate) = self.input_layernorm.forward(x, cond)?;
        let split = |y: Tensor, n: usize| y.reshape((b, t, n, self.head_dim))?.transpose(1, 2);
        Ok(Projected {
            q: split(self.q_proj.forward_with(&h, w.map(|w| &w.0[0]))?, self.heads)?,
            k: split(self.k_proj.forward_with(&h, w.map(|w| &w.0[1]))?, self.kv_heads)?,
            v: split(self.v_proj.forward_with(&h, w.map(|w| &w.0[2]))?, self.kv_heads)?,
            gate,
        })
    }

    /// The seven 8-bit linears in `prefetch::LayerWeights` order (q, k, v, o, gate, up, down), if all are W8.
    pub fn w8_linears(&self) -> Option<[(&Tensor, &Tensor); 7]> {
        let l = [&self.q_proj, &self.k_proj, &self.v_proj, &self.o_proj, &self.mlp.gate_proj, &self.mlp.up_proj, &self.mlp.down_proj];
        let parts: Vec<_> = l.iter().filter_map(|q| q.w8t_parts()).collect();
        parts.try_into().ok()
    }

    /// Keys and values only (before RoPE): what later layers' readers need from a layer whose own output is unused.
    pub fn project_kv(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, t, _) = x.dims3()?;
        let (h, _) = self.input_layernorm.forward(x, None)?;
        let split = |y: Tensor, n: usize| y.reshape((b, t, n, self.head_dim))?.transpose(1, 2);
        Ok((split(self.k_proj.forward(&h)?, self.kv_heads)?, split(self.v_proj.forward(&h)?, self.kv_heads)?))
    }

    /// Output projection, gated residual, post-attention norm, MLP, gated residual.
    pub fn finish(&self, x: &Tensor, att: &Tensor, gate: Option<&Tensor>, cond: Option<&Tensor>) -> Result<Tensor> {
        self.finish_with(x, att, gate, cond, None)
    }

    /// `finish` with pre-dequantized weights (see `prefetch`).
    pub fn finish_with(&self, x: &Tensor, att: &Tensor, gate: Option<&Tensor>, cond: Option<&Tensor>, w: Option<&crate::prefetch::LayerWeights>) -> Result<Tensor> {
        let x = gated_residual(x, &self.o_proj.forward_with(att, w.map(|w| &w.0[3]))?, gate)?;
        let (h, gate) = self.post_attention_layernorm.forward(&x, cond)?;
        let mlp_w = w.map(|w| [&w.0[4], &w.0[5], &w.0[6]]);
        gated_residual(&x, &self.mlp.forward_with(&h, mlp_w)?, gate.as_ref())
    }

    /// `project_kv` with pre-dequantized weights.
    pub fn project_kv_with(&self, x: &Tensor, w: Option<&crate::prefetch::LayerWeights>) -> Result<(Tensor, Tensor)> {
        let (b, t, _) = x.dims3()?;
        let (h, _) = self.input_layernorm.forward(x, None)?;
        let split = |y: Tensor, n: usize| y.reshape((b, t, n, self.head_dim))?.transpose(1, 2);
        Ok((
            split(self.k_proj.forward_with(&h, w.map(|w| &w.0[1]))?, self.kv_heads)?,
            split(self.v_proj.forward_with(&h, w.map(|w| &w.0[2]))?, self.kv_heads)?,
        ))
    }

    /// Self-attention over `x` alone: x (B,T,W), pos (B,T), mask (B,T,T) -> (B,T,W).
    pub fn forward(&self, x: &Tensor, pos: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let p = self.project(x, None)?;
        let (cos, sin) = self.rope.cos_sin(pos)?;
        let q = Rope::apply(&p.q, &cos, &sin)?;
        let k = Rope::apply(&p.k, &cos, &sin)?;
        let att = attention(&q, &k, &p.v, mask, (self.head_dim as f64).powf(-0.5))?;
        self.finish(x, &att, p.gate.as_ref(), None)
    }
}
