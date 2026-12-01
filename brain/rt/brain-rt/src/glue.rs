//! Glue fusions (`kernels/glue.cu`, issue #71), opt-in with `BRAIN_FUSE_GLUE=1`; off by default, so the default path
//! is untouched. Each fused kernel replaces a pair of neighbouring small CUDA kernels and copies the pair's arithmetic
//! (same roundings, same per-thread order, same warp-shuffle tree), so on the GPU it should give the pair's bytes. That
//! is the claim the CUDA tests in `tests/glue.rs` check; they have not run yet (no GPU where this was written).
//!
//! Fused today: the action expert's post-attention `x + y * gate` (`fused::gated_residual_bf16`) and the adaptive
//! RMSNorm right after it (`fused::ada_rms_norm_bf16`): one launch fewer per expert layer per denoising step.
//!
//! The CPU arm runs [`gated_residual_ada_rms_norm_cpu`], the kernel's arithmetic in the kernel's order. That is not
//! the order of the CPU twins of the unfused pair in `fused.rs` (left-to-right sum of squares, separate multiply and
//! add), so on the CPU the fused op and the unfused pair can differ in the last bit of the norm (`tests/glue.rs`
//! bounds it). The sum `x + y * gate` is the same bits on both.

use candle_core::{op::BackpropOp, CpuStorage, DType, Result, Storage, Tensor};
use half::bf16;

#[cfg(feature = "cuda")]
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/glue.ptx"));

/// Threads per row block in `kernels/glue.cu` (`GLUE_THREADS`).
const THREADS: usize = 256;
/// Widest row the kernel takes: threads times the columns each keeps in registers (`GLUE_PER` = 8).
const MAX_W: usize = 8 * THREADS;

/// `BRAIN_FUSE_GLUE=1` or per-engine `RuntimeOptions.fuse_glue`.
pub fn enabled() -> bool {
    if let Some(opts) = crate::config::active_options() {
        return opts.fuse_glue;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var_os("BRAIN_FUSE_GLUE");
        if let Some(line) = note(v.as_deref()) {
            eprintln!("{line}");
        }
        on(v.as_deref())
    })
}

/// Exactly "1" turns the flag on; unset, empty, "0" or anything else leaves the unfused pair.
fn on(v: Option<&std::ffi::OsStr>) -> bool {
    v.is_some_and(|v| v == "1")
}

/// The stderr line for a set flag: on, or set to something that leaves it off (`true`, `yes`, ...), so a bench run
/// cannot think it measured the fused kernel when it did not. Nothing when unset, empty or "0".
fn note(v: Option<&std::ffi::OsStr>) -> Option<String> {
    match v {
        _ if on(v) => Some("BRAIN_FUSE_GLUE=1: fused gated residual + adaptive norm on (action expert)".into()),
        Some(v) if !v.is_empty() && v != "0" => Some(format!("BRAIN_FUSE_GLUE={v:?} ignored: only 1 turns it on; unfused pair")),
        _ => None,
    }
}

/// Whether `gated_residual_ada_rms_norm_bf16` takes these: bf16 x, y (B,T,W) and gate (B,1,W), not empty, W even,
/// W <= 2048.
pub fn fits(x: &Tensor, y: &Tensor, gate: &Tensor) -> bool {
    let Ok((b, _, w)) = x.dims3() else { return false };
    [x, y, gate].iter().all(|t| t.dtype() == DType::BF16 && t.device().same_device(x.device()))
        && (!x.device().is_cuda() || crate::device::device_supports_sm80_ptx(x.device()))
        && x.elem_count() > 0
        && y.dims() == x.dims()
        && gate.dims() == [b, 1, w]
        && w % 2 == 0
        && w <= MAX_W
}

/// (x + y * gate, ada_rms_norm(x + y * gate, m)) in one pass, m (B,3W) = [scale | shift | next gate].
/// On the GPU: meant to be byte-identical to `fused::gated_residual_bf16` followed by `fused::ada_rms_norm_bf16`
/// (CUDA test, not yet run). On the CPU: the kernel's CPU twin (see the module note).
pub fn gated_residual_ada_rms_norm_bf16(x: &Tensor, y: &Tensor, gate: &Tensor, m: &Tensor, eps: f32) -> Result<(Tensor, Tensor)> {
    if !fits(x, y, gate) || m.dtype() != DType::BF16 || !m.device().same_device(x.device()) {
        candle_core::bail!("glue: x {:?} y {:?} gate {:?} m {:?} (bf16)", x.dims(), y.dims(), gate.dims(), m.dims());
    }
    let (b, t, w) = x.dims3()?;
    if m.dims() != [b, 3 * w] {
        candle_core::bail!("glue: x {:?} vs m {:?} (B, 3W)", x.dims(), m.dims());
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

/// CPU twin of `kernels/glue.cu`: x, y (rows of W, T rows per batch), g (B,W), m (B,3W). Same operations, same order,
/// same roundings as the kernel:
/// - sum: bf16 multiply, then bf16 add, each rounded once (done in f32 and rounded to bf16: f32 has more than
///   2 x 8 + 2 bits, so that equals one rounding of the exact result);
/// - sum of squares: [`row_sum_sq`], the kernel's per-thread partials and shuffle trees;
/// - rms = sqrt(ss / W + eps), IEEE division and square root (nvcc's defaults, no fast math in `build.rs`);
/// - out = fma(s / rms, scale + 1, shift), rounded to bf16 once: nvcc contracts the kernel's `a * b + c` into one
///   fused multiply-add by default (`--fmad=true`). A separate multiply and add would round twice.
pub fn gated_residual_ada_rms_norm_cpu(x: &[bf16], y: &[bf16], g: &[bf16], m: &[bf16], t: usize, w: usize, eps: f32) -> (Vec<bf16>, Vec<bf16>) {
    let r = |v: f32| bf16::from_f32(v);
    let sum: Vec<bf16> = (0..x.len()).map(|e| r(x[e].to_f32() + r(y[e].to_f32() * g[(e / w / t) * w + e % w].to_f32()).to_f32())).collect();
    let mut out = Vec::with_capacity(sum.len());
    for (row_i, row) in sum.chunks(w).enumerate() {
        let mb = &m[(row_i / t) * 3 * w..];
        let s: Vec<f32> = row.iter().map(|v| v.to_f32()).collect();
        let rms = (row_sum_sq(&s) / w as f32 + eps).sqrt();
        out.extend((0..w).map(|c| r((s[c] / rms).mul_add(mb[c].to_f32() + 1.0, mb[w + c].to_f32()))));
    }
    (sum, out)
}

/// One row's sum of squares in the order of `kernels/glue.cu` (and of `fused.cu`'s `ada_rms_norm_impl`, 256 threads):
/// thread i adds columns i, i + 256, i + 512, ... with fused multiply-adds; each warp of 32 threads adds its lanes by
/// the xor-shuffle tree (offsets 16, 8, 4, 2, 1); then warp 0 adds the 8 warp sums by the same tree (lanes 8-31 = 0).
/// In f32 this differs from a left-to-right sum: rounding depends on the order.
fn row_sum_sq(s: &[f32]) -> f32 {
    let mut lane = [0f32; THREADS];
    for (c, v) in s.iter().enumerate() {
        lane[c % THREADS] = v.mul_add(*v, lane[c % THREADS]);
    }
    // `__shfl_xor_sync` tree: after each step lane i holds v[i] + v[i ^ o] (f32 addition commutes bit for bit, so
    // every lane ends with the same value); the block result is lane 0's.
    let warp = |v: &mut [f32]| {
        for o in [16, 8, 4, 2, 1] {
            let prev: Vec<f32> = v.to_vec();
            for (i, x) in v.iter_mut().enumerate() {
                *x = prev[i] + prev[i ^ o];
            }
        }
        v[0]
    };
    let mut red = [0f32; 32];
    for (wi, l) in lane.chunks_mut(32).enumerate() {
        red[wi] = warp(l);
    }
    warp(&mut red)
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

    // Catches a silent flag: BRAIN_FUSE_GLUE=true (off) must say it was ignored, =1 must say it is on, and the
    // default (unset / empty / 0) must print nothing.
    #[test]
    fn a_set_flag_is_reported_once_as_on_or_ignored() {
        let n = |v: Option<&str>| super::note(v.map(OsStr::new));
        assert!(n(Some("1")).is_some_and(|l| l.contains(" on ")));
        for v in ["true", "yes", "1 "] {
            assert!(n(Some(v)).is_some_and(|l| l.contains("ignored")), "{v:?}");
        }
        for v in [None, Some(""), Some("0")] {
            assert_eq!(n(v), None, "{v:?}");
        }
    }

    // Catches the CPU twin's sum of squares drifting from the kernel's order (thread i takes columns i, i + 256, ...;
    // xor-shuffle trees) to a left-to-right sum, an exact (f64) sum, or contiguous columns per thread. Worked by hand,
    // 1024 values, 4096 in column 0 (square 2^24, where f32 steps are 2) and 1 elsewhere except:
    // A: 2 in column 256. Thread 0: 2^24 + 4, then + 1 three times, each a tie that rounds back to 2^24 + 4; threads
    //    1-255: 4. Warp 0: 2^24 + 4 + (4 + 8 + 16 + 32 + 64) = 2^24 + 128; warps 1-7: 128 each; block tree
    //    (+128) + 256 + 512 -> 2^24 + 1024 = 16778240. Exact 16778242; left to right 16777220 (each 1 after 2^24 lost).
    // B: 2 in columns 256, 512, 768. Thread 0: 2^24 + 12, no rounding, so the trees give the exact 2^24 + 1032 =
    //    16778248. Contiguous columns (thread 0 = columns 0-3, whose 1s are lost) give 16778246; left to right 16777228.
    // C: 32 values, 4096 in column 0, 1 in columns 1 and 17, 0 elsewhere. Shuffle offsets 16 first: lane 1 + lane 17
    //    = 2, then 2^24 + 2 = 16777218 at the last step. Offsets 1 first: each 1 meets 2^24 alone and is lost: 2^24.
    #[test]
    fn row_sum_sq_follows_the_kernel_order() {
        let row = |twos: &[usize]| {
            let mut s = vec![1f32; 1024];
            s[0] = 4096.0;
            twos.iter().for_each(|&c| s[c] = 2.0);
            s
        };
        let left_to_right = |s: &[f32]| s.iter().fold(0f32, |a, v| a + v * v);
        let (a, b) = (row(&[256]), row(&[256, 512, 768]));
        assert_eq!(super::row_sum_sq(&a), 16_778_240.0, "A");
        assert_eq!(super::row_sum_sq(&b), 16_778_248.0, "B");
        assert_eq!((left_to_right(&a), left_to_right(&b)), (16_777_220.0, 16_777_228.0), "the rows must tell the orders apart");
        let mut c = vec![0f32; 32];
        (c[0], c[1], c[17]) = (4096.0, 1.0, 1.0);
        assert_eq!(super::row_sum_sq(&c), 16_777_218.0, "C");
    }
}
