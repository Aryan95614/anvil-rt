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
        if crate::fused::half16(x) {
            // One fused pass instead of five (crate::fused, kernels/fused.cu).
            return crate::fused::rms_norm_bf16(&x.contiguous()?, &self.weight.to_dtype(dtype)?, self.eps as f32);
        }
        let x = x.to_dtype(candle_core::DType::F32)?;
        let rms = (x.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?;
        let scale = (self.weight.to_dtype(candle_core::DType::F32)? + 1.0)?;
        x.broadcast_div(&rms)?.broadcast_mul(&scale)?.to_dtype(dtype)
    }

    /// The norm packed straight into int8 codes + scales for a W8A8 layer (`w8a8::rms_norm_quant`).
    pub fn forward_quant(&self, x: &Tensor, rot: bool) -> Result<Tensor> {
        crate::w8a8::rms_norm_quant(&x.contiguous()?, &self.weight.to_dtype(x.dtype())?, self.eps as f32, rot)
    }
}

/// `BRAIN_FUSE_PROJ=1`: each layer's q/k/v projections run as one matmul, and gate/up as one (concatenated weights,
/// same memory): fewer, larger matmuls (CUDA, bf16/f16).
pub fn fuse_projections() -> bool {
    std::env::var("BRAIN_FUSE_PROJ").is_ok_and(|v| v == "1")
}

/// Several projections of the same input: separate, or one concatenated layer whose output is split by width.
enum Proj {
    Split(Vec<QLinear>),
    Fused(QLinear, Vec<usize>),
}

impl Proj {
    fn new(parts: Vec<QLinear>, widths: Vec<usize>, vb: &VarBuilder) -> Result<Self> {
        let can_fuse = !vb.device().is_cuda() || matches!(vb.dtype(), candle_core::DType::BF16 | candle_core::DType::F16);
        if fuse_projections() && can_fuse {
            if let Some(f) = QLinear::cat(&parts.iter().collect::<Vec<_>>())? {
                return Ok(Proj::Fused(f, widths));
            }
        }
        Ok(Proj::Split(parts))
    }

    /// `Some(rot)` when every part is a W8A8 layer with the same input rotation: the input can be packed once.
    fn w8a8_rot(&self) -> Option<bool> {
        match self {
            Proj::Split(p) => {
                let r = p.first()?.w8a8_rot()?;
                p.iter().all(|l| l.w8a8_rot() == Some(r)).then_some(r)
            }
            Proj::Fused(l, _) => l.w8a8_rot(),
        }
    }

    /// `forward` on a packed input (see `QLinear::forward_packed`).
    fn forward_packed(&self, packed: &Tensor, lead: &[usize]) -> Result<Vec<Tensor>> {
        match self {
            Proj::Split(p) => p.iter().map(|l| l.forward_packed(packed, lead)).collect(),
            Proj::Fused(l, widths) => {
                let y = l.forward_packed(packed, lead)?;
                let mut at = 0;
                widths
                    .iter()
                    .map(|&w| {
                        let part = y.narrow(candle_core::D::Minus1, at, w);
                        at += w;
                        part
                    })
                    .collect()
            }
        }
    }

    /// The parts' outputs, in order (views into one buffer when fused).
    fn forward(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        match self {
            Proj::Split(p) => p.iter().map(|l| l.forward(x)).collect(),
            Proj::Fused(l, widths) => {
                let y = l.forward(x)?;
                let mut at = 0;
                widths
                    .iter()
                    .map(|&w| {
                        let part = y.narrow(candle_core::D::Minus1, at, w);
                        at += w;
                        part
                    })
                    .collect()
            }
        }
    }
}

/// Gemma MLP: `down(gelu_tanh(gate(x)) * up(x))`, no biases.
pub struct GemmaMlp {
    gate_up: Proj,
    down_proj: QLinear,
}

impl GemmaMlp {
    pub fn new(dim: usize, hidden: usize, vb: VarBuilder) -> Result<Self> {
        Self::load(dim, hidden, vb, false)
    }

    pub fn load(dim: usize, hidden: usize, vb: VarBuilder, dequant_once: bool) -> Result<Self> {
        let gate = QLinear::load(dim, hidden, false, vb.pp("gate_proj"), dequant_once)?;
        let up = QLinear::load(dim, hidden, false, vb.pp("up_proj"), dequant_once)?;
        Ok(Self {
            gate_up: Proj::new(vec![gate, up], vec![hidden, hidden], &vb)?,
            down_proj: QLinear::load(hidden, dim, false, vb.pp("down_proj"), dequant_once)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if let Proj::Fused(l, _) = &self.gate_up {
            if crate::fused::half16(x) {
                // One [gate | up] matmul, then gelu(gate) * up straight from it (no split copies).
                return self.down_proj.forward(&crate::fused::geglu_split(&l.forward(x)?)?);
            }
        }
        let mut gu = self.gate_up.forward(x)?;
        let (up, gate) = (gu.pop().unwrap(), gu.pop().unwrap());
        let h = if crate::fused::half16(&gate) {
            crate::fused::geglu_bf16(&gate, &up)? // one pass instead of gelu then multiply
        } else {
            (gate.gelu()? * up)?
        };
        self.down_proj.forward(&h)
    }

    /// `Some(rot)` when gate and up are W8A8 layers: the normed input can arrive packed.
    fn w8a8_rot(&self) -> Option<bool> {
        self.gate_up.w8a8_rot()
    }

    /// The MLP on a packed, normed input: gate/up on the int8 tensor cores, then gelu * up packed straight into
    /// down_proj's input when that is W8A8 too (one fused pass each, no bf16 activations between the three).
    fn forward_packed(&self, packed: &Tensor, lead: &[usize]) -> Result<Tensor> {
        match (&self.gate_up, self.down_proj.w8a8_rot()) {
            (Proj::Fused(l, _), Some(rot)) => {
                let y = l.forward_packed(packed, lead)?;
                self.down_proj.forward_packed(&crate::w8a8::geglu_split_quant(&y, rot)?, lead)
            }
            (Proj::Fused(l, _), None) => self.down_proj.forward(&crate::fused::geglu_split(&l.forward_packed(packed, lead)?)?),
            (gu, down) => {
                let mut parts = gu.forward_packed(packed, lead)?;
                let (up, gate) = (parts.pop().unwrap(), parts.pop().unwrap());
                match down {
                    Some(rot) => self.down_proj.forward_packed(&crate::w8a8::geglu_quant(&gate, &up, rot)?, lead),
                    None => self.down_proj.forward(&crate::fused::geglu_bf16(&gate, &up)?),
                }
            }
        }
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
        if crate::fused::half16(&x) {
            return crate::fused::rope_bf16_token_major(x, cos, sin);
        }
        Self::apply(x, cos, sin)?.transpose(1, 2)?.contiguous()
    }

    pub fn apply(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        if crate::fused::half16(&x) {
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
/// K^T (B, D, S) for q @ K^T from k (B, 1, S, D): a transposed copy, or with `BRAIN_KT_VIEW=1` the transposed view
/// itself (cuBLAS reads it with a transpose flag; saves copying the whole key cache on every denoising step).
fn key_t(k: &Tensor) -> Result<Tensor> {
    let kt = k.squeeze(1)?.t()?;
    if std::env::var("BRAIN_KT_VIEW").is_ok_and(|v| v == "1") {
        return Ok(kt);
    }
    kt.contiguous()
}

/// [`attention_token_major`] with the keys given transposed: kt (B, D, S), contiguous.
pub fn attention_token_major_kt(q: &Tensor, kt: &Tensor, v: &Tensor, mask: &Tensor, scale: f64) -> Result<Tensor> {
    let (b, t, h, d) = q.dims4()?;
    let raw = q.reshape((b, t * h, d))?.matmul(kt)?;
    let probs = crate::fused::masked_softmax_bf16_token_major(&raw, mask, scale, h)?;
    probs.matmul(&v.squeeze(1)?.contiguous()?)?.reshape((b, t, h * d))
}

pub fn attention_token_major(q: &Tensor, k: &Tensor, v: &Tensor, mask: &Tensor, scale: f64) -> Result<Tensor> {
    let (b, t, h, d) = q.dims4()?;
    let raw = q.reshape((b, t * h, d))?.matmul(&key_t(k)?)?;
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
        let raw = q.matmul(&key_t(k)?)?;
        let probs = if crate::fused::half16(&raw) {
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

    /// x (B,T,W), cond (B,cond_dim) -> (normed, gate (B,1,W)); or a per-token cond (B,T,cond_dim) -> gate (B,T,W)
    /// (real-time chunking: the frozen prefix actions sit at another timestep than the rest).
    pub fn forward(&self, x: &Tensor, cond: &Tensor) -> Result<(Tensor, Tensor)> {
        if cond.rank() == 3 {
            // Per-token: rows become batches of one token, so the fused kernels (modulation per `row / T`) apply as is.
            let (b, t, w) = x.dims3()?;
            let (normed, gate) = self.forward(&x.reshape((b * t, 1, w))?, &cond.reshape((b * t, cond.dim(2)?))?)?;
            return Ok((normed.reshape((b, t, w))?, gate.reshape((b, t, w))?));
        }
        if crate::fused::half16(&x) && std::env::var_os("BRAIN_UNFUSED_ADARMS").is_none() {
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

    /// `gated_residual(x, y, Some(gate))` then `forward` of the sum, as one kernel (`crate::glue`): (sum, normed, gate),
    /// meant to be byte-identical to the pair on the GPU (CUDA test); None where the fused kernel does not apply, and
    /// then the caller runs the pair, whatever it does with the input.
    pub fn forward_residual(&self, x: &Tensor, y: &Tensor, gate: &Tensor, cond: &Tensor) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        if cond.rank() != 2
            || !crate::glue::fits(x, y, gate)
            || cond.dim(0)? != x.dim(0)?
            || std::env::var_os("BRAIN_UNFUSED_ADARMS").is_some()
        {
            return Ok(None);
        }
        let m = self.dense.forward(cond)?.contiguous()?;
        let next_gate = m.narrow(D::Minus1, 2 * self.dim, self.dim)?.unsqueeze(1)?.contiguous()?;
        let (sum, normed) = crate::glue::gated_residual_ada_rms_norm_bf16(x, y, gate, &m, self.eps as f32)?;
        Ok(Some((sum, normed, next_gate)))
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
        Some(g) if g.rank() == 3 && g.dim(1)? > 1 && g.dims() == x.dims() && crate::fused::half16(&x) => {
            // Per-token gate (real-time chunking): one token per row, as for `AdaRmsNorm::forward`.
            let (b, t, w) = x.dims3()?;
            let r = |a: &Tensor| a.contiguous()?.reshape((b * t, 1, w));
            crate::fused::gated_residual_bf16(&r(x)?, &r(y)?, &r(g)?)?.reshape((b, t, w))
        }
        Some(g) if crate::fused::half16(&x) && g.dtype() == x.dtype() && x.rank() == 3 => {
            crate::fused::gated_residual_bf16(&x.contiguous()?, &y.contiguous()?, &g.contiguous()?)
        }
        Some(g) => x + y.broadcast_mul(g)?,
        None if crate::fused::half16(&x)
            && x.dims() == y.dims()
            && x.elem_count() % 8 == 0
            && x.device().is_cuda()
            && std::env::var_os("BRAIN_UNFUSED_ADD").is_none() =>
        {
            crate::fused::add_bf16(&x.contiguous()?, &y.contiguous()?)
        }
        None => x + y,
    }
}

/// One Gemma decoder layer as pi0.5 uses it, with plain or adaptive norms.
pub struct GemmaDecoderLayer {
    input_layernorm: Norm,
    post_attention_layernorm: Norm,
    qkv: Proj,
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
            qkv: Proj::new(
                vec![
                    QLinear::load(w, cfg.heads * hd, false, attn.pp("q_proj"), cfg.dequant_once)?,
                    QLinear::load(w, cfg.kv_heads * hd, false, attn.pp("k_proj"), cfg.dequant_once)?,
                    QLinear::load(w, cfg.kv_heads * hd, false, attn.pp("v_proj"), cfg.dequant_once)?,
                ],
                vec![cfg.heads * hd, cfg.kv_heads * hd, cfg.kv_heads * hd],
                &attn,
            )?,
            o_proj: QLinear::load(cfg.heads * hd, w, false, attn.pp("o_proj"), cfg.dequant_once)?,
            mlp: GemmaMlp::load(w, cfg.mlp, vb.pp("mlp"), cfg.dequant_once)?,
            rope: Rope::new(hd, 10_000.0, vb.device())?,
            heads: cfg.heads,
            kv_heads: cfg.kv_heads,
            head_dim: hd,
        })
    }

    pub fn project(&self, x: &Tensor, cond: Option<&Tensor>) -> Result<Projected> {
        let (b, t, _) = x.dims3()?;
        let split = |y: Tensor, n: usize| y.reshape((b, t, n, self.head_dim))?.transpose(1, 2);
        let (mut qkv, gate) = match (&self.input_layernorm, cond, self.qkv.w8a8_rot()) {
            // W8A8: the norm packs its output straight into the int8 codes the projections take.
            (Norm::Plain(n), None, Some(rot)) if crate::fused::half16(x) => (self.qkv.forward_packed(&n.forward_quant(x, rot)?, &[b, t])?, None),
            _ => {
                let (h, gate) = self.input_layernorm.forward(x, cond)?;
                (self.qkv.forward(&h)?, gate)
            }
        };
        let (v, k, q) = (qkv.pop().unwrap(), qkv.pop().unwrap(), qkv.pop().unwrap());
        Ok(Projected { q: split(q, self.heads)?, k: split(k, self.kv_heads)?, v: split(v, self.kv_heads)?, gate })
    }

    /// Keys and values only (before RoPE): what later layers' readers need from a layer whose own output is unused.
    pub fn project_kv(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, t, _) = x.dims3()?;
        let split = |y: Tensor, n: usize| y.reshape((b, t, n, self.head_dim))?.transpose(1, 2);
        let kv = match (&self.input_layernorm, &self.qkv, self.qkv.w8a8_rot()) {
            (Norm::Plain(n), Proj::Split(p), Some(rot)) if crate::fused::half16(x) => {
                let packed = n.forward_quant(x, rot)?;
                vec![p[1].forward_packed(&packed, &[b, t])?, p[2].forward_packed(&packed, &[b, t])?]
            }
            (Norm::Plain(n), fused, Some(rot)) if crate::fused::half16(x) => fused.forward_packed(&n.forward_quant(x, rot)?, &[b, t])?.split_off(1),
            _ => {
                let (h, _) = self.input_layernorm.forward(x, None)?;
                match &self.qkv {
                    // Separate layers: skip q. Fused: q comes along (one layer per prefix; its K/V only are kept).
                    Proj::Split(p) => vec![p[1].forward(&h)?, p[2].forward(&h)?],
                    fused => fused.forward(&h)?.split_off(1),
                }
            }
        };
        Ok((split(kv[0].clone(), self.kv_heads)?, split(kv[1].clone(), self.kv_heads)?))
    }

    /// Output projection, gated residual, post-attention norm, MLP, gated residual.
    pub fn finish(&self, x: &Tensor, att: &Tensor, gate: Option<&Tensor>, cond: Option<&Tensor>) -> Result<Tensor> {
        self.finish_with(x, att, gate, cond, crate::glue::enabled())
    }

    /// `finish` with the glue fusion (`crate::glue`, `BRAIN_FUSE_GLUE`) on or off as `glue` says, so one process can
    /// run both (the flag itself is read once per process).
    pub fn finish_with(&self, x: &Tensor, att: &Tensor, gate: Option<&Tensor>, cond: Option<&Tensor>, glue: bool) -> Result<Tensor> {
        let y = self.o_proj.forward(att)?;
        // Glue only for a dense MLP. A W8A8 MLP (#98's `BRAIN_EXPERT_A8=1`; or `BRAIN_EXPERT_DEQUANT_ONCE=0` with
        // `BRAIN_W8A8=1`) is left to the unfused path, where #98's norm packs its int8 input: that path wins, whichever
        // PR merges first.
        if let (true, Norm::Ada(n), Some(g), Some(c), None) = (glue, &self.post_attention_layernorm, gate, cond, self.mlp.w8a8_rot()) {
            if let Some((x, h, g)) = n.forward_residual(x, &y, g, c)? {
                return gated_residual(&x, &self.mlp.forward(&h)?, Some(&g));
            }
        }
        let x = gated_residual(x, &y, gate)?;
        if let (Norm::Plain(n), None, Some(rot)) = (&self.post_attention_layernorm, cond, self.mlp.w8a8_rot()) {
            if crate::fused::half16(&x) {
                let (b, t, _) = x.dims3()?;
                let y = self.mlp.forward_packed(&n.forward_quant(&x, rot)?, &[b, t])?;
                return gated_residual(&x, &y, None);
            }
        }
        let (h, gate) = self.post_attention_layernorm.forward(&x, cond)?;
        gated_residual(&x, &self.mlp.forward(&h)?, gate.as_ref())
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
