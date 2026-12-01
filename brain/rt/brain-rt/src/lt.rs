//! Linear layers with the bias, GELU and residual add done inside the matmul (cuBLASLt epilogues), as TensorRT does:
//! one write of the output instead of a matmul write plus a separate read-modify-write pass. The epilogue works on the
//! f32 accumulator and rounds to bf16 once. CUDA, bf16 only. Opt-in (`BRAIN_LT=1`): on the Orin it saves ~16 ms per
//! chunk (SigLIP 160 -> 143 ms), but on LIBERO frames the error vs stock moves 0.0046 / 0.047 -> 0.0050 / 0.049
//! (different rounding, not a bug: within one bf16 step of f32 in `tests/fused.rs`), so it is not lossless.

use candle_core::{CpuStorage, CustomOp3, Layout, Result, Shape, Tensor};

/// What the matmul's epilogue adds after x @ W^T.
pub enum Epi<'a> {
    Bias,
    BiasGelu,
    BiasResidual(&'a Tensor),
}

/// Whether the cuBLASLt epilogue path is on (CUDA builds with `BRAIN_LT=1`).
pub fn enabled() -> bool {
    cfg!(feature = "cuda") && std::env::var("BRAIN_LT").is_ok_and(|v| v == "1")
}

/// `epi(x @ wt + bias)`: x (rows, in), wt (in, out), bias (out), all bf16 contiguous on CUDA; returns (rows, out).
pub fn linear_bf16(x: &Tensor, wt: &Tensor, bias: &Tensor, epi: Epi) -> Result<Tensor> {
    let (gelu, res) = match epi {
        Epi::Bias => (false, None),
        Epi::BiasGelu => (true, None),
        Epi::BiasResidual(r) => (false, Some(r.contiguous()?)),
    };
    x.apply_op3_no_bwd(wt, bias, &LtLinear { gelu, res })
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct LtLinear {
    gelu: bool,
    res: Option<Tensor>,
}

impl CustomOp3 for LtLinear {
    fn name(&self) -> &'static str {
        "brain-lt-linear-bf16"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("lt linear: CUDA only")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::cublaslt::{Activation, CudaBlasLT, Matmul, MatmulConfig};
        use candle_core::cuda_backend::WrapErr;
        use half::bf16;
        let ((rows, k), (k2, n)) = (l1.shape().dims2()?, l2.shape().dims2()?);
        if rows == 0 || k == 0 || n == 0 || k != k2 || l3.dims() != [n] || !(l1.is_contiguous() && l2.is_contiguous() && l3.is_contiguous()) {
            candle_core::bail!("lt linear: x {:?}, wt {:?}, bias {:?}", l1.dims(), l2.dims(), l3.dims());
        }
        let dev = &s1.device;
        let stream = dev.cuda_stream();
        let ordinal = stream.context().ordinal();
        static LT: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<usize, std::sync::Arc<CudaBlasLT>>>> =
            std::sync::OnceLock::new();
        let lt = {
            let map_mutex = LT.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
            let mut map = map_mutex.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&ordinal) {
                existing.clone()
            } else {
                let created = std::sync::Arc::new(
                    CudaBlasLT::new(stream.clone()).map_err(|e| candle_core::Error::Msg(format!("cublasLt: {e:?}")))?,
                );
                map.insert(ordinal, created.clone());
                created
            }
        };
        let x = s1.as_cuda_slice::<bf16>()?.slice(l1.start_offset()..);
        let wt = s2.as_cuda_slice::<bf16>()?.slice(l2.start_offset()..);
        let b = s3.as_cuda_slice::<bf16>()?.slice(l3.start_offset()..);
        // SAFETY: with beta = 0 cuBLASLt does not read C, and every element of D is written.
        let mut out = unsafe { dev.alloc::<bf16>(rows * n)? };
        let beta = match &self.res {
            Some(r) => {
                let (rs, rl) = r.storage_and_layout();
                let candle_core::Storage::Cuda(rs) = &*rs else { candle_core::bail!("lt linear: residual not on CUDA") };
                if rl.dims().iter().product::<usize>() != rows * n {
                    candle_core::bail!("lt linear: residual {:?} vs output ({rows}, {n})", rl.dims());
                }
                let rv = rs.as_cuda_slice::<bf16>()?.slice(rl.start_offset()..rl.start_offset() + rows * n);
                stream.memcpy_dtod(&rv, &mut out).w()?;
                1.0
            }
            None => 0.0,
        };
        // Row-major x (rows, k) @ wt (k, n) = out (rows, n) is, column-major, out^T (n, rows) = wt^T (n, k) @ x^T (k, rows),
        // and those transposes are the row-major buffers as they are: no copies, no transpose flags.
        let cfg = MatmulConfig {
            transa: false,
            transb: false,
            transc: false,
            m: n as u64,
            n: rows as u64,
            k: k as u64,
            alpha: 1.0,
            lda: n as i64,
            ldb: k as i64,
            beta,
            ldc: n as i64,
            stride_a: None,
            stride_b: None,
            stride_c: None,
            stride_bias: None,
            batch_size: None,
        };
        let act = self.gelu.then_some(Activation::Gelu);
        // SAFETY: shapes and leading dimensions above describe the buffers exactly; bias has n = m elements.
        unsafe { lt.matmul(cfg, &wt, &x, &mut out, Some(&b), act.as_ref()) }.map_err(|e| candle_core::Error::Msg(format!("cublasLt matmul: {e:?}")))?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from((rows, n))))
    }
}
