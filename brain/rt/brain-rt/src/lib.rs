//! anvil brain runtime: plain pi0.5 rebuilt in candle, checked against the PyTorch reference (`brain_ref`).
pub mod gemma;
pub mod golden;
pub mod config;
pub mod weights;
pub mod joint;
pub mod siglip;
pub mod pi05;
pub mod bench;
pub mod qlinear;
pub mod embedding;
pub mod device;
pub mod fused;
pub mod lt;
#[cfg(feature = "trt")]
pub mod trt;
pub mod prompt;
pub mod eval;
