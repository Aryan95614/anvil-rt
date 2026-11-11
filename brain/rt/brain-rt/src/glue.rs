//! Glue fusions (`kernels/glue.cu`, issue #71), opt-in with `BRAIN_FUSE_GLUE=1`; off by default, so the default path
//! is untouched. Each fused kernel replaces a pair of neighbouring small kernels and keeps the pair's arithmetic
//! (same roundings, same reduction order), so its output is byte-identical to the unfused pair on the same device.
//!
//! Fused today: the action expert's post-attention `x + y * gate` (`fused::gated_residual_bf16`) and the adaptive
//! RMSNorm right after it (`fused::ada_rms_norm_bf16`): one launch fewer per expert layer per denoising step.

use candle_core::{op::BackpropOp, CpuStorage, DType, Result, Storage, Tensor};
use half::bf16;

#[cfg(feature = "cuda")]
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/glue.ptx"));

/// Threads per row block in `kernels/glue.cu` (`GLUE_THREADS`) times columns per thread (`GLUE_PER`).
const MAX_W: usize = 8 * 256;

/// `BRAIN_FUSE_GLUE=1`.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on(std::env::var_os("BRAIN_FUSE_GLUE").as_deref()))
}

/// Exactly "1" turns the flag on; unset, empty, "0" or anything else leaves the unfused pair.
fn on(v: Option<&std::ffi::OsStr>) -> bool {
    v.is_some_and(|v| v == "1")
}

/// Whether `gated_residual_ada_rms_norm_bf16` takes these: bf16 x, y (B,T,W) and gate (B,1,W), not empty, W even,
/// W <= 2048.
pub fn fits(x: &Tensor, y: &Tensor, gate: &Tensor) -> bool {
    let Ok((b, _, w)) = x.dims3() else { return false };
    [x, y, gate].iter().all(|t| t.dtype() == DType::BF16 && t.device().same_device(x.device()))
        && x.elem_count() > 0
        && y.dims() == x.dims()
        && gate.dims() == [b, 1, w]
        && w % 2 == 0
        && w <= MAX_W
}

/// (x + y * gate, ada_rms_norm(x + y * gate, m)) in one pass, m (B,3W) = [scale | shift | next gate].
/// Byte-identical to `fused::gated_residual_bf16` followed by `fused::ada_rms_norm_bf16`.
pub fn gated_residual_ada_rms_norm_bf16(x: &Tensor, y: &Tensor, gate: &Tensor, m: &Tensor, eps: f32) -> Result<(Tensor, Tensor)> {
    if !fits(x, y, gate) || m.dtype() != DType::BF16 || !m.device().same_device(x.device()) {
        candle_core::bail!("glue: x {:?} y {:?} gate {:?} m {:?} (bf16)", x.dims(), y.dims(), gate.dims(), m.dims());
    }
    let (b, t, w) = x.dims3()?;
    if m.elem_count() != b * 3 * w {
        candle_core::bail!("glue: x {:?} vs m {:?}", x.dims(), m.dims());
    }
    let (x, y, gate, m) = (x.contiguous()?, y.contiguous()?, gate.contiguous()?, m.contiguous()?);
    let n = b * t * w;
    let (sum, out) = {
        let ((sx, lx), (sy, ly), (sg, lg), (sm, lm)) =
            (x.storage_and_layout(), y.storage_and_layout(), gate.storage_and_layout(), m.storage_and_layout());
        match (&*sx, &*sy, &*sg, &*sm) {
            (Storage::Cpu(cx), Storage::Cpu(cy), Storage::Cpu(cg), Storage::Cpu(cm)) => {
                let s = |c: &CpuStorage, o: usize, len: usize| -> Result<Vec<bf16>> {
                    match c {
                        CpuStorage::BF16(v) => Ok(v[o..o + len].to_vec()),
                        _ => candle_core::bail!("glue: bf16 storage expected"),
                    }
                };
                let (sum, out) = gated_residual_ada_rms_norm_cpu(
                    &s(cx, lx.start_offset(), n)?,
                    &s(cy, ly.start_offset(), n)?,
                    &s(cg, lg.start_offset(), b * w)?,
                    &s(cm, lm.start_offset(), b * 3 * w)?,
                    t,
                    w,
                    eps,
                );
                (Storage::Cpu(CpuStorage::BF16(sum)), Storage::Cpu(CpuStorage::BF16(out)))
            }
            #[cfg(feature = "cuda")]
            (Storage::Cuda(cx), Storage::Cuda(cy), Storage::Cuda(cg), Storage::Cuda(cm)) => {
                use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
                use candle_core::cuda_backend::WrapErr;
                let dev = &cx.device;
                let xs = cx.as_cuda_slice::<bf16>()?.slice(lx.start_offset()..);
                let ys = cy.as_cuda_slice::<bf16>()?.slice(ly.start_offset()..);
                let gs = cg.as_cuda_slice::<bf16>()?.slice(lg.start_offset()..);
                let ms = cm.as_cuda_slice::<bf16>()?.slice(lm.start_offset()..);
                // SAFETY: every element of both outputs is written by the kernel.
                let (sum, out) = unsafe { (dev.alloc::<bf16>(n)?, dev.alloc::<bf16>(n)?) };
                let func = dev.get_or_load_custom_func("gated_residual_ada_rms_norm_bf16", "brain_glue", PTX)?;
                let (ww, tt) = (w as u32, t as u32);
                {
                    let mut bl = func.builder();
                    bl.arg(&xs).arg(&ys).arg(&gs).arg(&ms).arg(&sum).arg(&out).arg(&ww).arg(&tt).arg(&eps);
                    let cfg = LaunchConfig { grid_dim: ((b * t) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                    // SAFETY: argument types and order match the kernel signature; W <= 2048 checked by `fits`.
                    unsafe { bl.launch(cfg) }.w()?;
                }
                let wrap = |s| Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(s, dev.clone()));
                (wrap(sum), wrap(out))
            }
            _ => candle_core::bail!("glue: CPU or CUDA tensors on one device"),
        }
    };
    let mk = |s| Tensor::from_storage(s, x.shape().clone(), BackpropOp::none(), false);
    Ok((mk(sum), mk(out)))
}

/// CPU twin: x, y (rows of W, T rows per batch), g (B,W), m (B,3W). The expressions of the CPU twins of the unfused
/// pair (`fused::GatedResidual`, `fused::AdaRms`), in the same order.
pub fn gated_residual_ada_rms_norm_cpu(x: &[bf16], y: &[bf16], g: &[bf16], m: &[bf16], t: usize, w: usize, eps: f32) -> (Vec<bf16>, Vec<bf16>) {
    let r = |v: f32| bf16::from_f32(v);
    let sum: Vec<bf16> = (0..x.len()).map(|e| r(x[e].to_f32() + r(y[e].to_f32() * g[(e / w / t) * w + e % w].to_f32()).to_f32())).collect();
    let mut out = Vec::with_capacity(sum.len());
    for (row_i, row) in sum.chunks(w).enumerate() {
        let mb = &m[(row_i / t) * 3 * w..];
        let ss: f32 = row.iter().map(|v| v.to_f32() * v.to_f32()).sum();
        let rms = (ss / w as f32 + eps).sqrt();
        out.extend((0..w).map(|c| r(row[c].to_f32() / rms * (mb[c].to_f32() + 1.0) + mb[w + c].to_f32())));
    }
    (sum, out)
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    // Catches the flag switching on when unset or set to anything but "1" (e.g. a lapse to the `is_some()` convention
    // of the BRAIN_UNFUSED_* switches, which would turn it on for BRAIN_FUSE_GLUE=0).
    #[test]
    fn only_exactly_1_turns_the_flag_on() {
        assert!(!super::on(None));
        for v in ["", "0", "true", "1 ", "01"] {
            assert!(!super::on(Some(OsStr::new(v))), "{v:?}");
        }
        assert!(super::on(Some(OsStr::new("1"))));
    }
}
