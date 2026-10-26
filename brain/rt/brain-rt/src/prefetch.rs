//! Dequantize the next Gemma layer's 8-bit weights on a side CUDA stream while the current layer's matmuls run.
//!
//! The matmuls are compute-bound and the dequantize is memory-bound, so they overlap instead of queueing. Two buffer
//! sets of bf16 W^T (one layer each, ~220 MB per set) alternate between layers. Order, per layer i: the side stream
//! waits for the main stream's work queued so far (which ends with layer i-1, the last user of slot (i+1) % 2), writes
//! layer i+1 into that slot and records an event; the main stream waits on that event before layer i+1. Same kernel
//! and arithmetic as the per-call dequantize, so results are bit-identical. Opt-in: `BRAIN_PREFETCH=1`.

use candle_core::Tensor;
#[cfg(feature = "cuda")]
use candle_core::Result;

/// W^T (in, out) bf16 for q, k, v, o, gate, up, down.
pub struct LayerWeights(pub [Tensor; 7]);

#[cfg(feature = "cuda")]
pub struct Prefetch {
    main: std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
    side: std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
    sets: [LayerWeights; 2],
    ready: std::cell::RefCell<[Option<candle_core::cuda_backend::cudarc::driver::CudaEvent>; 2]>,
}

#[cfg(feature = "cuda")]
impl Prefetch {
    /// Buffers shaped like `layer`'s weights; None when the layer is not fully W8 or the device is not CUDA.
    pub fn new(device: &candle_core::Device, layer: &crate::gemma::GemmaDecoderLayer) -> Result<Option<Self>> {
        use candle_core::cuda_backend::WrapErr;
        let (candle_core::Device::Cuda(dev), Some(parts)) = (device, layer.w8_linears()) else { return Ok(None) };
        if !std::env::var("BRAIN_PREFETCH").is_ok_and(|v| !v.is_empty() && v != "0") {
            return Ok(None);
        }
        let set = || -> Result<LayerWeights> {
            let v: Vec<Tensor> = parts.iter().map(|(qt, _)| Tensor::zeros(qt.dims2()?, candle_core::DType::BF16, device)).collect::<Result<_>>()?;
            Ok(LayerWeights(v.try_into().map_err(|_| candle_core::Error::Msg("seven weights".into()))?))
        };
        let main = dev.cuda_stream();
        let side = main.context().new_stream().w()?;
        Ok(Some(Self { main, side, sets: [set()?, set()?], ready: std::cell::RefCell::new([None, None]) }))
    }

    /// Queue `layer`'s dequantize into `slot` on the side stream; with `kv_only`, just k and v (the last layer).
    pub fn issue(&self, slot: usize, layer: &crate::gemma::GemmaDecoderLayer, kv_only: bool) -> Result<()> {
        use candle_core::cuda_backend::WrapErr;
        let parts = layer.w8_linears().ok_or_else(|| candle_core::Error::Msg("prefetch: layer is not W8".into()))?;
        self.side.join(&self.main).w()?;
        for (j, ((qt, st), dst)) in parts.iter().zip(&self.sets[slot].0).enumerate() {
            if kv_only && !(1..=2).contains(&j) {
                continue;
            }
            crate::qlinear::dequant_t_bf16_into(qt, st, dst, &self.side)?;
        }
        self.ready.borrow_mut()[slot] = Some(self.side.record_event(None).w()?);
        Ok(())
    }

    /// The main stream waits for `slot`'s dequantize; returns its weights.
    pub fn acquire(&self, slot: usize) -> Result<&LayerWeights> {
        use candle_core::cuda_backend::WrapErr;
        if let Some(ev) = self.ready.borrow_mut()[slot].take() {
            self.main.wait(&ev).w()?;
        }
        Ok(&self.sets[slot])
    }
}
