//! pi0.5's joint layer: the PaliGemma prefix and the action-expert suffix attend together, each with its own weights.

use candle_core::{DType, Result, Tensor};
use candle_nn::VarBuilder;

use crate::config::Pi05Config;
use crate::gemma::{attention, GemmaDecoderLayer, Rope};

/// big_vision / openpi `make_att_2d_masks`: token i may attend to j when cumsum(att)[j] <= cumsum(att)[i] and both
/// are real (pad = 1). pad, att: (B, N) as 0/1 floats. Returns (B, N, N) as 0/1 f32.
pub fn make_att_2d_masks(pad: &Tensor, att: &Tensor) -> Result<Tensor> {
    let cum = att.to_dtype(DType::F32)?.cumsum(1)?;
    let allowed = cum.unsqueeze(1)?.broadcast_le(&cum.unsqueeze(2)?)?.to_dtype(DType::F32)?;
    let pad = pad.to_dtype(DType::F32)?;
    allowed.broadcast_mul(&pad.unsqueeze(1)?)?.broadcast_mul(&pad.unsqueeze(2)?)
}

pub struct JointLayer {
    pub vlm: GemmaDecoderLayer,
    pub expert: GemmaDecoderLayer,
}

impl JointLayer {
    pub fn new(cfg: &Pi05Config, vlm: VarBuilder, expert: VarBuilder) -> Result<Self> {
        Ok(Self { vlm: GemmaDecoderLayer::new(&cfg.vlm, vlm)?, expert: GemmaDecoderLayer::new(&cfg.expert, expert)? })
    }

    /// prefix (B,P,2048), suffix (B,S,1024), cond (B,1024), pos (B,P+S), mask (B,P+S,P+S) -> (prefix', suffix').
    /// LeRobot `compute_layer_complete`: one attention over the concatenated sequence, rotary from the VLM.
    pub fn forward(
        &self,
        prefix: &Tensor,
        suffix: &Tensor,
        cond: &Tensor,
        pos: &Tensor,
        mask: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let n_prefix = prefix.dim(1)?;
        let n_suffix = suffix.dim(1)?;
        let a = self.vlm.project(prefix, None)?;
        let b = self.expert.project(suffix, Some(cond))?;
        let (cos, sin) = self.vlm.rope.cos_sin(pos)?;
        let q = Rope::apply(&Tensor::cat(&[&a.q, &b.q], 2)?, &cos, &sin)?;
        let k = Rope::apply(&Tensor::cat(&[&a.k, &b.k], 2)?, &cos, &sin)?;
        let v = Tensor::cat(&[&a.v, &b.v], 2)?;
        let att = attention(&q, &k, &v, mask, (self.vlm.head_dim as f64).powf(-0.5))?;
        let prefix_out = self.vlm.finish(prefix, &att.narrow(1, 0, n_prefix)?, a.gate.as_ref(), None)?;
        let suffix_out =
            self.expert.finish(suffix, &att.narrow(1, n_prefix, n_suffix)?, b.gate.as_ref(), Some(cond))?;
        Ok((prefix_out, suffix_out))
    }
}
