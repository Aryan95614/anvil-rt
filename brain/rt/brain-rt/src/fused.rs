//! Fused bf16 kernels (`kernels/fused.cu`) with CPU twins: RMSNorm and gelu_tanh(gate) * up. f32 math, one rounding.

use candle_core::{CpuStorage, CustomOp2, Layout, Result, Shape, Tensor};
use half::bf16;

#[cfg(feature = "cuda")]
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/fused.ptx"));

/// Gemma RMSNorm over the last dim: `x * rsqrt(mean(x^2) + eps) * (1 + w)`. x, w bf16 and contiguous.
pub fn rms_norm_bf16(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    x.apply_op2_no_bwd(w, &RmsNorm { eps })
}

/// `gelu_tanh(gate) * up`, elementwise. Both bf16, same shape, contiguous.
pub fn geglu_bf16(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    gate.apply_op2_no_bwd(up, &GeGlu)
}

fn bf16s<'a>(s: &'a CpuStorage, l: &Layout, what: &str) -> Result<&'a [bf16]> {
    match s {
        CpuStorage::BF16(v) if l.is_contiguous() => Ok(&v[l.start_offset()..l.start_offset() + l.shape().elem_count()]),
        _ => candle_core::bail!("{what}: expects contiguous bf16"),
    }
}

struct RmsNorm {
    eps: f32,
}

impl CustomOp2 for RmsNorm {
    fn name(&self) -> &'static str {
        "brain-rmsnorm-bf16"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let (x, w) = (bf16s(s1, l1, "rmsnorm x")?, bf16s(s2, l2, "rmsnorm w")?);
        let cols = w.len();
        if cols == 0 || l1.dims().last() != Some(&cols) {
            candle_core::bail!("rmsnorm: x {:?} vs w {:?}", l1.dims(), l2.dims());
        }
        let mut out = Vec::with_capacity(x.len());
        for row in x.chunks(cols) {
            let ss: f32 = row.iter().map(|v| v.to_f32() * v.to_f32()).sum();
            let r = 1.0 / (ss / cols as f32 + self.eps).sqrt();
            out.extend(row.iter().zip(w).map(|(v, w)| bf16::from_f32(v.to_f32() * r * (1.0 + w.to_f32()))));
        }
        Ok((CpuStorage::BF16(out), l1.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let cols = l2.shape().elem_count();
        if !l1.is_contiguous() || !l2.is_contiguous() || l1.dims().last() != Some(&cols) {
            candle_core::bail!("rmsnorm: x {:?} vs w {:?} (contiguous bf16 required)", l1.dims(), l2.dims());
        }
        let rows = l1.shape().elem_count() / cols;
        let dev = &s1.device;
        let x = s1.as_cuda_slice::<bf16>()?.slice(l1.start_offset()..);
        let w = s2.as_cuda_slice::<bf16>()?.slice(l2.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<bf16>(rows * cols)? };
        let func = dev.get_or_load_custom_func("rmsnorm_bf16", "brain_fused", PTX)?;
        let (c, eps) = (cols as u32, self.eps);
        let mut b = func.builder();
        b.arg(&x).arg(&w).arg(&out).arg(&c).arg(&eps);
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: argument types and order match the kernel signature.
        unsafe { b.launch(cfg) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), l1.shape().clone()))
    }
}

struct GeGlu;

impl CustomOp2 for GeGlu {
    fn name(&self) -> &'static str {
        "brain-geglu-bf16"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let (g, u) = (bf16s(s1, l1, "geglu gate")?, bf16s(s2, l2, "geglu up")?);
        if l1.dims() != l2.dims() {
            candle_core::bail!("geglu: gate {:?} vs up {:?}", l1.dims(), l2.dims());
        }
        let out = g
            .iter()
            .zip(u)
            .map(|(g, u)| {
                let x = g.to_f32();
                let y = 0.5 * x * (1.0 + (0.797_884_6_f32 * (x + 0.044715 * x * x * x)).tanh());
                bf16::from_f32(y * u.to_f32())
            })
            .collect();
        Ok((CpuStorage::BF16(out), l1.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        if !l1.is_contiguous() || !l2.is_contiguous() || l1.dims() != l2.dims() {
            candle_core::bail!("geglu: gate {:?} vs up {:?} (contiguous bf16 required)", l1.dims(), l2.dims());
        }
        let n = l1.shape().elem_count();
        let dev = &s1.device;
        let g = s1.as_cuda_slice::<bf16>()?.slice(l1.start_offset()..);
        let u = s2.as_cuda_slice::<bf16>()?.slice(l2.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<bf16>(n)? };
        let func = dev.get_or_load_custom_func("geglu_bf16", "brain_fused", PTX)?;
        let n64 = n as u64;
        let mut b = func.builder();
        b.arg(&g).arg(&u).arg(&out).arg(&n64);
        // SAFETY: argument types and order match the kernel signature.
        unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), l1.shape().clone()))
    }
}
