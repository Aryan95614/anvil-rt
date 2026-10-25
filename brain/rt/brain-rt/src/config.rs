//! pi0.5 sizes, copied from LeRobot `get_gemma_config` and `PI05Config`.

#[derive(Debug, Clone, Copy)]
pub struct GemmaConfig {
    pub width: usize,
    pub depth: usize,
    pub mlp: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Adaptive RMSNorm conditioned on the flow-matching time (action expert only).
    pub adarms: bool,
    /// W8 weights: dequantize once at load and keep them (the expert runs 180 times per chunk) instead of per call.
    pub dequant_once: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Pi05Config {
    pub vlm: GemmaConfig,
    pub expert: GemmaConfig,
    pub chunk: usize,
    pub max_state_dim: usize,
    pub max_action_dim: usize,
    pub steps: usize,
    pub image_size: usize,
    pub max_tokens: usize,
    /// W8 SigLIP + projector: dequantize once at load (see `GemmaConfig::dequant_once`).
    pub vision_dequant_once: bool,
}

impl Pi05Config {
    pub fn base() -> Self {
        Self {
            vlm: GemmaConfig { width: 2048, depth: 18, mlp: 16_384, heads: 8, kv_heads: 1, head_dim: 256, adarms: false, dequant_once: false },
            expert: GemmaConfig { width: 1024, depth: 18, mlp: 4096, heads: 8, kv_heads: 1, head_dim: 256, adarms: true, dequant_once: true },
            chunk: 50,
            max_state_dim: 32,
            max_action_dim: 32,
            steps: 10,
            image_size: 224,
            max_tokens: 200,
            vision_dequant_once: false,
        }
    }

    /// Every W8 layer dequantized once at load: same numbers, no per-call dequantize. For the CPU, where memory is
    /// plentiful and per-call dequantizing (single-threaded elementwise ops) dominates; f32 costs 4 bytes per weight.
    pub fn dequant_all_once(mut self) -> Self {
        self.vlm.dequant_once = true;
        self.vision_dequant_once = true;
        self
    }
}
