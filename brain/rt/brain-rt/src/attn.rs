//! Our fused attention for the one-KV-head Gemma layers (`kernels/attn.cu`, `BRAIN_ATTN=1`): q k^T, the softmax and
//! probs @ v in one kernel per layer, scores in registers (online softmax, f32), probabilities rounded to bf16 for
//! the p v product as on the unfused path. Replaces the two cuBLAS matmuls and the masked-softmax pass for the VLM
//! prefix and the action expert. Keys from `kv_real` on are padding and get zero weight, which is what the prefix
//! (right-trimmed) and the expert's `[prefix | 50 actions | zero tail]` buffer need; other masks keep the old path.
//!
//! `attention` takes q (1, T, H, 256) token-major after RoPE, k and v (1, 1, S, 256) (keys after RoPE) and returns
//! (1, T, H * 256) in q's dtype (bf16 on CUDA; the CPU twin runs in f32 and rounds like the kernel).

use candle_core::{CpuStorage, CustomOp3, Layout, Result, Shape, Tensor};

/// Head dim the kernel is written for.
pub const HEAD_DIM: usize = 256;
const BM: usize = 64;
/// Dynamic shared memory of `attn_bf16`: the q tile (64 x 264 bf16) and two stages of k and v tiles (64 x 256 bf16).
pub const SMEM: u32 = (BM * (HEAD_DIM + 8) * 2 + 4 * 64 * HEAD_DIM * 2) as u32;
/// Dynamic shared memory of `attn_k32_bf16`: the q tile (64 x 264 bf16) and two stages of 32 x 256 bf16 k/v tiles (99,328 B).
pub const SMEM_32: u32 = (BM * (HEAD_DIM + 8) * 2 + 4 * 32 * HEAD_DIM * 2) as u32;

/// Whether the fused attention is on (`BRAIN_ATTN=1` or per-engine `RuntimeOptions.attn`; CUDA, bf16 only).
pub fn enabled() -> bool {
    if let Some(opts) = crate::config::active_options() {
        return cfg!(feature = "cuda") && opts.attn;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "cuda") && std::env::var("BRAIN_ATTN").is_ok_and(|v| v == "1"))
}

/// softmax(q k^T * scale) v over keys [0, kv_real), fused. q (1, T, H, 256) token-major, k / v (1, 1, S, 256).
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, kv_real: usize, scale: f64) -> Result<Tensor> {
    let (b, t, h, d) = q.dims4()?;
    let s = k.dim(2)?;
    if b != 1 || t == 0 || h == 0 || d != HEAD_DIM || k.dims4()? != (1, 1, s, HEAD_DIM) || v.dims4()? != (1, 1, s, HEAD_DIM) || kv_real == 0 || kv_real > s {
        candle_core::bail!("fused attention: q {:?} k {:?} v {:?} kv_real {kv_real}", q.dims(), k.dims(), v.dims());
    }
    q.contiguous()?
        .apply_op3_no_bwd(&k.contiguous()?, &v.contiguous()?, &Attn { kv_real, scale: scale as f32 })?
        .reshape((1, t, h * d))
}

struct Attn {
    kv_real: usize,
    scale: f32,
}

impl CustomOp3 for Attn {
    fn name(&self) -> &'static str {
        "brain-fused-attention"
    }

    /// The kernel's arithmetic in f32 on the CPU (the twin the CUDA kernel is tested against): scores and softmax in
    /// f32, probabilities rounded to bf16 before the p v sum, output rounded to the input dtype.
    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout, s3: &CpuStorage, l3: &Layout) -> Result<(CpuStorage, Shape)> {
        let (_, t, h, d) = l1.shape().dims4()?;
        let m = t * h;
        let to_f32 = |st: &CpuStorage, l: &Layout, what: &str| -> Result<Vec<f32>> {
            if !l.is_contiguous() {
                candle_core::bail!("fused attention: {what} must be contiguous");
            }
            let r = l.start_offset()..l.start_offset() + l.shape().elem_count();
            Ok(match st {
                CpuStorage::BF16(v) => v[r].iter().map(|x| x.to_f32()).collect(),
                CpuStorage::F16(v) => v[r].iter().map(|x| x.to_f32()).collect(),
                CpuStorage::F32(v) => v[r].to_vec(),
                _ => candle_core::bail!("fused attention: {what} must be bf16 / f16 / f32"),
            })
        };
        let (q, k, v) = (to_f32(s1, l1, "q")?, to_f32(s2, l2, "k")?, to_f32(s3, l3, "v")?);
        let mut out = vec![0f32; m * d];
        let mut p = vec![0f32; self.kv_real];
        for r in 0..m {
            let qr = &q[r * d..(r + 1) * d];
            let mut mx = f32::NEG_INFINITY;
            for (j, pj) in p.iter_mut().enumerate() {
                let kr = &k[j * d..(j + 1) * d];
                *pj = qr.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * self.scale;
                mx = mx.max(*pj);
            }
            let mut l = 0f32;
            for pj in p.iter_mut() {
                *pj = (*pj - mx).exp();
                l += *pj;
                *pj = half::bf16::from_f32(*pj).to_f32();
            }
            let o = &mut out[r * d..(r + 1) * d];
            for (j, pj) in p.iter().enumerate() {
                let vr = &v[j * d..(j + 1) * d];
                for (oi, vi) in o.iter_mut().zip(vr) {
                    *oi += pj * vi;
                }
            }
            for oi in o.iter_mut() {
                *oi /= l;
            }
        }
        let shape = Shape::from((1, t, h, d));
        Ok(match s1 {
            CpuStorage::BF16(_) => (CpuStorage::BF16(out.into_iter().map(half::bf16::from_f32).collect()), shape),
            CpuStorage::F16(_) => (CpuStorage::F16(out.into_iter().map(half::f16::from_f32).collect()), shape),
            _ => (CpuStorage::F32(out), shape),
        })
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
        use candle_core::cuda_backend::cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        if candle_core::backend::BackendStorage::dtype(s1) != candle_core::DType::BF16 {
            candle_core::bail!("fused attention: bf16 only on CUDA");
        }
        if !l1.is_contiguous()
            || !l2.is_contiguous()
            || !l3.is_contiguous()
            || l1.start_offset() % 8 != 0
            || l2.start_offset() % 8 != 0
            || l3.start_offset() % 8 != 0
        {
            candle_core::bail!(
                "fused attention: q/k/v must be contiguous and 8-element (16-byte) aligned, got offsets ({}, {}, {})",
                l1.start_offset(),
                l2.start_offset(),
                l3.start_offset()
            );
        }
        let (_, t, h, d) = l1.shape().dims4()?;
        let s = l2.shape().dims4()?.2;
        let m = t * h;
        if m == 0 || s == 0 {
            candle_core::bail!("fused attention: empty q/k (m={m}, s={s})");
        }
        let dev = &s1.device;
        let q = s1.as_cuda_slice::<half::bf16>()?.slice(l1.start_offset()..);
        let k = s2.as_cuda_slice::<half::bf16>()?.slice(l2.start_offset()..);
        let v = s3.as_cuda_slice::<half::bf16>()?.slice(l3.start_offset()..);
        // SAFETY: the kernel writes every row below M.
        let out = unsafe { dev.alloc::<half::bf16>(m * d)? };
        let (kname, smem) = if crate::device::use_99k_kernel(dev, SMEM) { ("attn_k32_bf16", SMEM_32) } else { ("attn_bf16", SMEM) };
        let func = dev.get_or_load_custom_func(kname, "brain_attn", PTX)?;
        func.set_attribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)
            .map_err(|e| candle_core::Error::Msg(format!("fused attention: shared memory attribute: {e:?}")))?;
        let (mm, ss, kr) = (m as u32, s as u32, self.kv_real as u32);
        let mut b = func.builder();
        b.arg(&q).arg(&k).arg(&v).arg(&out).arg(&mm).arg(&ss).arg(&kr).arg(&self.scale);
        let cfg = LaunchConfig { grid_dim: (mm.div_ceil(BM as u32), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: smem };
        // SAFETY: argument types and order match `attn_bf16`.
        unsafe { b.launch(cfg) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from((1, t, h, d))))
    }
}

#[cfg(feature = "cuda")]
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/attn.ptx"));

#[cfg(test)]
mod tests {
    use super::{SMEM, SMEM_32};
    #[test]
    fn smem_budgets_fit_rtx_99k_cap() {
        assert_eq!((SMEM_32, SMEM), (99_328, 164_864));
        const { assert!(SMEM_32 <= crate::device::RTX_SMEM_CAP_BYTES && SMEM > crate::device::RTX_SMEM_CAP_BYTES) };
    }
}
