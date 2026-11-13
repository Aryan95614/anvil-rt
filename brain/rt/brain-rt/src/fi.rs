//! FlashInfer's prefill attention for the VLM prefix (feature `flashinfer`, opt-in with `BRAIN_FLASHINFER=1`;
//! `kernels/fi_attn.cu`, FlashInfer v0.7.2.post1). One kernel per layer instead of q k^T, the masked softmax and the
//! probs @ v matmul: the scores stay in registers (online softmax, f32). Off the feature, `enabled()` is false.

use candle_core::{CpuStorage, CustomOp3, Layout, Result, Shape, Tensor};

/// Whether the FlashInfer prefix attention is on (built with `flashinfer` and `BRAIN_FLASHINFER=1`).
pub fn enabled() -> bool {
    cfg!(feature = "flashinfer") && std::env::var("BRAIN_FLASHINFER").is_ok_and(|v| v == "1")
}

/// q (1, T, H, 256) token-major after RoPE, k (1, 1, S, 256) after RoPE, v (1, 1, S, 256), bf16; only the first
/// `kv_real` keys are attended (the rest are padding). Returns (1, T, H * 256).
pub fn prefill(q: &Tensor, k: &Tensor, v: &Tensor, kv_real: usize, scale: f64) -> Result<Tensor> {
    let (b, t, h, d) = q.dims4()?;
    if b != 1 || d != 256 || k.dims4()? != (1, 1, k.dim(2)?, 256) || kv_real > k.dim(2)? {
        candle_core::bail!("flashinfer prefill: q {:?} k {:?} kv_real {kv_real}", q.dims(), k.dims());
    }
    q.contiguous()?
        .apply_op3_no_bwd(&k.contiguous()?, &v.contiguous()?, &FiPrefill { kv_real, scale: scale as f32 })?
        .reshape((1, t, h * d))
}

#[cfg_attr(not(feature = "flashinfer"), allow(dead_code))]
struct FiPrefill {
    kv_real: usize,
    scale: f32,
}

#[cfg(feature = "flashinfer")]
extern "C" {
    fn brain_fi_prefill_bf16(q: *const std::ffi::c_void, k: *const std::ffi::c_void, v: *const std::ffi::c_void, o: *mut std::ffi::c_void,
                             qo_len: u32, kv_len: u32, num_qo_heads: u32, sm_scale: f32, stream: *mut std::ffi::c_void) -> i32;
    fn brain_fi_prefill_f16(q: *const std::ffi::c_void, k: *const std::ffi::c_void, v: *const std::ffi::c_void, o: *mut std::ffi::c_void,
                            qo_len: u32, kv_len: u32, num_qo_heads: u32, sm_scale: f32, stream: *mut std::ffi::c_void) -> i32;
}

impl CustomOp3 for FiPrefill {
    fn name(&self) -> &'static str {
        "brain-flashinfer-prefill"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("flashinfer prefill: CUDA only")
    }

    #[cfg(feature = "flashinfer")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<half::bf16>(s1, l1, s2, l2, s3, l3, brain_fi_prefill_bf16),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1, s2, l2, s3, l3, brain_fi_prefill_f16),
            d => candle_core::bail!("flashinfer prefill: bf16 or f16, got {d:?}"),
        }
    }
}

#[cfg(feature = "flashinfer")]
type FiFn = unsafe extern "C" fn(*const std::ffi::c_void, *const std::ffi::c_void, *const std::ffi::c_void, *mut std::ffi::c_void, u32, u32, u32, f32, *mut std::ffi::c_void) -> i32;

#[cfg(feature = "flashinfer")]
impl FiPrefill {
    #[allow(clippy::too_many_arguments)]
    fn cuda<T: crate::fused::Half16>(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        s3: &candle_core::CudaStorage,
        l3: &Layout,
        kernel: FiFn,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        let (_, t, h, d) = l1.shape().dims4()?;
        let dev = &s1.device;
        let stream = dev.cuda_stream();
        let q = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        let k = s2.as_cuda_slice::<T>()?.slice(l2.start_offset()..);
        let v = s3.as_cuda_slice::<T>()?.slice(l3.start_offset()..);
        // SAFETY: the kernel writes every element of the output.
        let out = unsafe { dev.alloc::<T>(t * h * d)? };
        let rc = {
            let ((qp, _a), (kp, _b), (vp, _c), (op, _d)) = (q.device_ptr(&stream), k.device_ptr(&stream), v.device_ptr(&stream), out.device_ptr(&stream));
            // SAFETY: q (T, H, 256), k and v (>= kv_real, 1, 256), out (T, H, 256), all contiguous bf16 (checked in
            // `prefill`); queued on candle's stream after the ops that wrote q, k, v.
            unsafe {
                kernel(qp as _, kp as _, vp as _, op as _, t as u32, self.kv_real as u32, h as u32, self.scale, stream.cu_stream() as _)
            }
        };
        if rc != 0 {
            candle_core::bail!("flashinfer prefill failed: cuda error {rc}");
        }
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), l1.shape().clone()))
    }
}
