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
    pub fn apply(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let half = x.dim(D::Minus1)? / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let rotated = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
        x.broadcast_mul(&cos.unsqueeze(1)?)? + rotated.broadcast_mul(&sin.unsqueeze(1)?)?
    }
}

/// Eager attention as LeRobot runs it: q (B,H,T,D), k/v (B,KV,S,D) shared across heads, mask (B,T,S) with 1 = may
/// attend. Returns (B, T, H*D).
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, mask: &Tensor, scale: f64) -> Result<Tensor> {
    let (b, h, t, d) = q.dims4()?;
    let s = k.dim(2)?;
    let k = k.broadcast_as((b, h, s, d))?.contiguous()?;
    let v = v.broadcast_as((b, h, s, d))?.contiguous()?;
    let scores = (q.contiguous()?.matmul(&k.t()?)? * scale)?;
    let bias = ((mask.to_dtype(candle_core::DType::F32)?.affine(-1.0, 1.0))? * MASK_VALUE)?.unsqueeze(1)?;
    let probs = candle_nn::ops::softmax_last_dim(&scores.broadcast_add(&bias)?)?;
    probs.matmul(&v)?.transpose(1, 2)?.reshape((b, t, h * d))
}

/// One Gemma decoder layer without adaptive norms (the PaliGemma side of pi0.5).
pub struct GemmaDecoderLayer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    mlp: GemmaMlp,
    rope: Rope,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl GemmaDecoderLayer {
    pub fn new(cfg: &crate::config::GemmaConfig, vb: VarBuilder) -> Result<Self> {
        let (w, hd) = (cfg.width, cfg.head_dim);
        let attn = vb.pp("self_attn");
        Ok(Self {
            input_layernorm: RmsNorm::new(w, 1e-6, vb.pp("input_layernorm"))?,
            post_attention_layernorm: RmsNorm::new(w, 1e-6, vb.pp("post_attention_layernorm"))?,
            q_proj: linear_no_bias(w, cfg.heads * hd, attn.pp("q_proj"))?,
            k_proj: linear_no_bias(w, cfg.kv_heads * hd, attn.pp("k_proj"))?,
            v_proj: linear_no_bias(w, cfg.kv_heads * hd, attn.pp("v_proj"))?,
            o_proj: linear_no_bias(cfg.heads * hd, w, attn.pp("o_proj"))?,
            mlp: GemmaMlp::new(w, cfg.mlp, vb.pp("mlp"))?,
            rope: Rope::new(hd, 10_000.0, vb.device())?,
            heads: cfg.heads,
            kv_heads: cfg.kv_heads,
            head_dim: hd,
        })
    }

    /// x (B,T,W), pos (B,T), mask (B,T,T) -> (B,T,W).
    pub fn forward(&self, x: &Tensor, pos: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let h = self.input_layernorm.forward(x)?;
        let split = |y: Tensor, n: usize| y.reshape((b, t, n, self.head_dim))?.transpose(1, 2);
        let (cos, sin) = self.rope.cos_sin(pos)?;
        let q = Rope::apply(&split(self.q_proj.forward(&h)?, self.heads)?, &cos, &sin)?;
        let k = Rope::apply(&split(self.k_proj.forward(&h)?, self.kv_heads)?, &cos, &sin)?;
        let v = split(self.v_proj.forward(&h)?, self.kv_heads)?;
        let att = attention(&q, &k, &v, mask, (self.head_dim as f64).powf(-0.5))?;
        let x = (x + self.o_proj.forward(&att)?)?;
        let h = self.post_attention_layernorm.forward(&x)?;
        x + self.mlp.forward(&h)?
    }
}
