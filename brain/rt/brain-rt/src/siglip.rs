//! SigLIP So400m/14 vision tower + PaliGemma projector, as pi0.5 uses them (HF `SiglipVisionModel`, no pooling head).

use candle_core::{Result, Tensor};
use candle_nn::{conv2d, layer_norm, Conv2d, Conv2dConfig, LayerNorm, Module, VarBuilder};

use crate::qlinear::{Epilogue, QLinear};

fn linear(i: usize, o: usize, vb: VarBuilder, dequant_once: bool) -> Result<QLinear> {
    QLinear::load(i, o, true, vb, dequant_once)
}

pub const HIDDEN: usize = 1152;
pub const LAYERS: usize = 27;
pub const HEADS: usize = 16;
pub const MLP: usize = 4304;
pub const PATCH: usize = 14;
pub const IMAGE: usize = 224;
pub const PATCHES: usize = (IMAGE / PATCH) * (IMAGE / PATCH);
pub const OUT: usize = 2048;
const EPS: f64 = 1e-6;

struct EncoderLayer {
    layer_norm1: LayerNorm,
    layer_norm2: LayerNorm,
    q_proj: QLinear,
    k_proj: QLinear,
    v_proj: QLinear,
    out_proj: QLinear,
    fc1: QLinear,
    fc2: QLinear,
}

impl EncoderLayer {
    fn new(vb: VarBuilder, dq: bool) -> Result<Self> {
        let attn = vb.pp("self_attn");
        Ok(Self {
            layer_norm1: layer_norm(HIDDEN, EPS, vb.pp("layer_norm1"))?,
            layer_norm2: layer_norm(HIDDEN, EPS, vb.pp("layer_norm2"))?,
            q_proj: linear(HIDDEN, HIDDEN, attn.pp("q_proj"), dq)?,
            k_proj: linear(HIDDEN, HIDDEN, attn.pp("k_proj"), dq)?,
            v_proj: linear(HIDDEN, HIDDEN, attn.pp("v_proj"), dq)?,
            out_proj: linear(HIDDEN, HIDDEN, attn.pp("out_proj"), dq)?,
            fc1: linear(HIDDEN, MLP, vb.pp("mlp").pp("fc1"), dq)?,
            fc2: linear(MLP, HIDDEN, vb.pp("mlp").pp("fc2"), dq)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let hd = HIDDEN / HEADS;
        let h = norm(&self.layer_norm1, x)?;
        let att = if h.dtype() == candle_core::DType::BF16 && std::env::var_os("BRAIN_UNFUSED_SIGLIP_ATTN").is_none() {
            // Fused kernel on the projections' own layout: no head split/merge copies (`fused::siglip_attention_bf16`).
            let (q, k, v) = (self.q_proj.forward(&h)?, self.k_proj.forward(&h)?, self.v_proj.forward(&h)?);
            crate::fused::siglip_attention_bf16(&q, &k, &v, HEADS, (hd as f32).powf(-0.5))?
        } else {
            let split = |y: Tensor| y.reshape((b, t, HEADS, hd))?.transpose(1, 2)?.contiguous();
            let q = split(self.q_proj.forward(&h)?)?;
            let k = split(self.k_proj.forward(&h)?)?;
            let v = split(self.v_proj.forward(&h)?)?;
            let probs = candle_nn::ops::softmax_last_dim(&(q.matmul(&k.t()?)? * (hd as f64).powf(-0.5))?)?;
            probs.matmul(&v)?.transpose(1, 2)?.reshape((b, t, HIDDEN))?
        };
        let x = self.out_proj.forward_epilogue(&att, Epilogue::Residual(x))?;
        let h = norm(&self.layer_norm2, &x)?;
        self.fc2.forward_epilogue(&self.fc1.forward_epilogue(&h, Epilogue::Gelu)?, Epilogue::Residual(&x))
    }
}

/// LayerNorm: candle's, or with `BRAIN_FAST_LAYERNORM=1` (bf16, CUDA) our one-read kernel (`fused::layer_norm_bf16`):
/// ~13 ms faster per chunk on the Orin, but its different f32 sum order moves the error vs stock on LIBERO frames
/// 0.0046 / 0.047 -> 0.0052 / 0.057, past stock bf16's own worst case (0.052), so it is opt-in.
fn norm(ln: &LayerNorm, x: &Tensor) -> Result<Tensor> {
    if let Some(b) = ln.bias() {
        if x.dtype() == candle_core::DType::BF16 && x.device().is_cuda() && std::env::var("BRAIN_FAST_LAYERNORM").is_ok_and(|v| v == "1") {
            return crate::fused::layer_norm_bf16(&x.contiguous()?, ln.weight(), b, EPS as f32);
        }
    }
    ln.forward(x)
}

pub struct Siglip {
    patch_embedding: Conv2d,
    position_embedding: Tensor,
    layers: Vec<EncoderLayer>,
    post_layernorm: LayerNorm,
    projector: QLinear,
}

impl Siglip {
    /// `vision`: `...vision_tower.vision_model`; `projector`: `...multi_modal_projector.linear`.
    /// `dequant_once`: W8 weights are dequantized at load and kept (see `GemmaConfig::dequant_once`).
    pub fn new(vision: VarBuilder, projector: VarBuilder, dequant_once: bool) -> Result<Self> {
        let emb = vision.pp("embeddings");
        let cfg = Conv2dConfig { stride: PATCH, ..Default::default() };
        Ok(Self {
            patch_embedding: conv2d(3, HIDDEN, PATCH, cfg, emb.pp("patch_embedding"))?,
            position_embedding: emb.pp("position_embedding").get((PATCHES, HIDDEN), "weight")?,
            layers: (0..LAYERS).map(|i| EncoderLayer::new(vision.pp(format!("encoder.layers.{i}")), dequant_once)).collect::<Result<_>>()?,
            post_layernorm: layer_norm(HIDDEN, EPS, vision.pp("post_layernorm"))?,
            projector: linear(HIDDEN, OUT, projector, dequant_once)?,
        })
    }

    /// image (B,3,224,224) in [-1,1] -> image tokens (B,256,2048).
    pub fn embed(&self, image: &Tensor) -> Result<Tensor> {
        let patches = self.patch_embedding.forward(image)?.flatten_from(2)?.transpose(1, 2)?;
        let mut x = patches.broadcast_add(&self.position_embedding)?;
        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        self.projector.forward(&norm(&self.post_layernorm, &x)?)
    }

}

