//! Matmuls through cuBLASLt with the kernel picked by timing, and bias / GELU / residual inside the matmul (feature
//! `ltune`, opt-in with `BRAIN_LTUNE=1`; `kernels/ltune.cu`). bf16 or f16 (f16 accumulates in f16, like the rest of
//! Anvil's f16 path). Off the feature, `enabled()` is false and nothing here runs.

use candle_core::{CpuStorage, CustomOp2, Layout, Result, Shape, Tensor};

/// Whether the tuned cuBLASLt matmul is on (built with `ltune` and `BRAIN_LTUNE=1`).
pub fn enabled() -> bool {
    cfg!(feature = "ltune") && std::env::var("BRAIN_LTUNE").is_ok_and(|v| v == "1")
}

#[cfg(feature = "ltune")]
extern "C" {
    fn brain_lt_gemm(x: *const std::ffi::c_void, wt: *const std::ffi::c_void, bias: *const std::ffi::c_void, res: *const std::ffi::c_void,
                     out: *mut std::ffi::c_void, m: i32, n: i32, k: i32, epi: i32, f16: i32, stream: *mut std::ffi::c_void) -> i32;
}

/// `x (M, K) @ wt (K, N)`, then `+ res (M, N)` and `+ bias (N)` when given, then GELU (tanh) when `gelu` (needs a
/// bias). All the same dtype (bf16 or f16), contiguous, on CUDA. Returns (M, N).
pub fn linear(x: &Tensor, wt: &Tensor, bias: Option<&Tensor>, res: Option<&Tensor>, gelu: bool) -> Result<Tensor> {
    if gelu && bias.is_none() {
        candle_core::bail!("ltune: GELU epilogue needs a bias");
    }
    let op = LtGemm { bias: bias.map(|b| b.contiguous()).transpose()?, res: res.map(|r| r.contiguous()).transpose()?, gelu };
    x.contiguous()?.apply_op2_no_bwd(&wt.contiguous()?, &op)
}

#[cfg_attr(not(feature = "ltune"), allow(dead_code))]
struct LtGemm {
    bias: Option<Tensor>,
    res: Option<Tensor>,
    gelu: bool,
}

impl CustomOp2 for LtGemm {
    fn name(&self) -> &'static str {
        "brain-ltune-gemm"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("ltune: CUDA only")
    }

    #[cfg(feature = "ltune")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<half::bf16>(s1, l1, s2, l2, 0),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1, s2, l2, 1),
            d => candle_core::bail!("ltune: bf16 or f16, got {d:?}"),
        }
    }
}

#[cfg(feature = "ltune")]
impl LtGemm {
    fn cuda<T: crate::fused::Half16>(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        f16: i32,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        let ((m, k), (k2, n)) = (l1.shape().dims2()?, l2.shape().dims2()?);
        if k != k2 {
            candle_core::bail!("ltune: x {:?} @ wt {:?}", l1.dims(), l2.dims());
        }
        let dev = &s1.device;
        let stream = dev.cuda_stream();
        let x = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        let wt = s2.as_cuda_slice::<T>()?.slice(l2.start_offset()..);
        // SAFETY: the matmul writes every element of the output.
        let out = unsafe { dev.alloc::<T>(m * n)? };
        // Bias and residual: their storage stays alive (held by self) for the call; pointers taken on this stream.
        fn side(t: &Option<Tensor>, want: usize) -> Result<Option<(std::sync::RwLockReadGuard<'_, candle_core::Storage>, usize)>> {
            let Some(t) = t else { return Ok(None) };
            if t.elem_count() != want {
                candle_core::bail!("ltune: side input {:?}, wanted {want} elements", t.dims());
            }
            let (s, l) = t.storage_and_layout();
            let off = l.start_offset();
            Ok(Some((s, off)))
        }
        let (bias, res) = (side(&self.bias, n)?, side(&self.res, m * n)?);
        let ptr = |g: &Option<(std::sync::RwLockReadGuard<'_, candle_core::Storage>, usize)>| -> Result<u64> {
            match g {
                None => Ok(0),
                Some((s, off)) => match &**s {
                    candle_core::Storage::Cuda(c) => {
                        let v = c.as_cuda_slice::<T>()?.slice(*off..);
                        let (p, _sync) = v.device_ptr(&stream);
                        Ok(p)
                    }
                    _ => candle_core::bail!("ltune: side input not on CUDA"),
                },
            }
        };
        let (bp, rp) = (ptr(&bias)?, ptr(&res)?);
        let epi = if self.gelu { 2 } else if self.bias.is_some() { 1 } else { 0 };
        let rc = {
            let ((xp, _a), (wp, _b), (op, _c)) = (x.device_ptr(&stream), wt.device_ptr(&stream), out.device_ptr(&stream));
            // SAFETY: shapes checked above; every buffer lives on candle's stream, which the matmul runs on.
            unsafe {
                brain_lt_gemm(xp as _, wp as _, bp as _, rp as _, op as _, m as i32, n as i32, k as i32, epi, f16, stream.cu_stream() as _)
            }
        };
        if rc != 0 {
            candle_core::bail!("ltune gemm failed ({rc})");
        }
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from((m, n))))
    }
}
