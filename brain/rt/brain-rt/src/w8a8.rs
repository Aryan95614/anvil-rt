//! W8A8: int8 weights x int8 activations on the Orin's int8 tensor cores (feature `cuda`, opt-in with `BRAIN_W8A8=1`;
//! `kernels/w8a8.cu`). The configuration the Oct 25 study found closest to stock (BENCH-JETSON-2026-10-24.md, "Int8
//! activations, follow-up"): the layer input is rotated by a block Hadamard of 128, then rounded to int8 with one scale
//! per 128 inputs per token; the weights keep their W8 scales (one per 128 inputs per output). The GEMM sums each
//! 128-group exactly in int32 and folds it into f32 with the two scales, so nothing is dequantized to bf16 any more.
//!
//! Layouts: the weight is stored (N, K) int8 (bytes in a u8 tensor) with scales (N, K / 128) f32, made once at load
//! by [`prepare`] from the W8T file tensors. [`quant`] packs a (M, K) bf16 input into one u8 buffer: M * K int8 codes
//! followed by M * K / 128 f32 scales (little-endian bytes), which [`gemm`] consumes. Every op has a CPU twin with the
//! same arithmetic (tests compare them).
//!
//! Rotation: a file quantized with `brain_ref.w8 --rotate` stores W·H; a plain W8T file is rotated at load
//! ([`prepare`] with `rotate`), which quantizes the weight a second time (W8 -> f32 -> ·H -> W8): a slightly larger
//! weight error than the single-quantized rotated file, and the only way to run rotated on a board without torch.

use candle_core::{CpuStorage, CustomOp1, CustomOp3, DType, Layout, Result, Shape, Tensor};

pub const GROUP: usize = 128;
const BM: usize = 128;
const BN: usize = 128;
/// The GEMM kernel (`kernels/w8a8.cu`, body v3): precomputed addressing, scales staged through shared memory, grouped
/// block order for L2 reuse. Dynamic shared memory: 3 stages x ((128 + 128) rows x (128 + 16) bytes + 256 scales).
/// `BRAIN_GEMM_V4=1` selects body v4 instead (issue #112): the same grid, tiles and shared memory, with a stage's
/// copies spread over the k32 steps so the load queues stop throttling the tensor cores, warps past M skipping the
/// math, and the int-to-float fold folded into the accumulator start value. Opt-in until the whole chunk is measured.
#[cfg(feature = "cuda")]
fn gemm_kernel() -> &'static str {
    let use_v4 = if let Some(opts) = crate::config::active_options() {
        opts.gemm_v4
    } else {
        static V4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V4.get_or_init(|| std::env::var("BRAIN_GEMM_V4").is_ok_and(|v| v == "1"))
    };
    if use_v4 {
        "w8a8_gemm4_bf16"
    } else {
        "w8a8_gemm3_bf16_gm2"
    }
}
pub const GEMM_SMEM_3STAGE: u32 = 3 * ((BM + BN) as u32 * (GROUP + 16) as u32 + (BM + BN) as u32 * 4);
pub const GEMM_SMEM_2STAGE: u32 = 2 * ((BM + BN) as u32 * (GROUP + 16) as u32 + (BM + BN) as u32 * 4);
pub const GEMM_SMEM: u32 = GEMM_SMEM_3STAGE;

/// Whether the W8A8 path is on (built with `cuda` and `BRAIN_W8A8=1` or per-engine `RuntimeOptions.w8a8`).
pub fn enabled() -> bool {
    if let Some(opts) = crate::config::active_options() {
        return cfg!(feature = "cuda") && opts.w8a8;
    }
    cfg!(feature = "cuda") && std::env::var("BRAIN_W8A8").is_ok_and(|v| v == "1")
}

/// Whether a plain (unrotated) W8T file is rotated at load (`BRAIN_W8A8_ROTATE`, default on: unrotated int8
/// activations were 0.0116 / 0.097 against stock in the study, rotated 0.0055 / 0.038).
pub fn rotate_at_load() -> bool {
    std::env::var("BRAIN_W8A8_ROTATE").map_or(true, |v| v != "0")
}

/// Whether the kernel handles this layer: K and N multiples of the tile.
pub fn fits(in_dim: usize, out_dim: usize) -> bool {
    in_dim % GROUP == 0 && out_dim % BN == 0
}

/// (w (N, K) int8 bytes, sw (N, K / 128) f32) from a W8T weight (qt (K, N) u8 = q + 128, st (K / 128, N) f32).
/// `rotate`: requantize W·H first (see the module note); a file that is already rotated passes `false`.
pub fn prepare(qt: &Tensor, st: &Tensor, rotate: bool) -> Result<(Tensor, Tensor)> {
    let (k, n) = qt.dims2()?;
    if k % GROUP != 0 || st.dims() != [k / GROUP, n] {
        candle_core::bail!("w8a8: weight {:?} / scales {:?} do not fit", qt.dims(), st.dims());
    }
    let (qt, st) = if rotate { requantize_rotated(qt, st)? } else { (qt.clone(), st.clone()) };
    let w = qt.apply_op1_no_bwd(&TransposeS8)?;
    let sw = st.t()?.contiguous()?;
    Ok((w, sw))
}

/// W8T -> f32 -> (W·H)^T = H·W^T per 128-block of the input dim -> W8T again (same rounding as `brain_ref.w8.quantize`).
fn requantize_rotated(qt: &Tensor, st: &Tensor) -> Result<(Tensor, Tensor)> {
    let (k, n) = qt.dims2()?;
    let g = k / GROUP;
    let wt = (qt.to_dtype(DType::F32)? - 128.0)?.reshape((g, GROUP, n))?.broadcast_mul(&st.unsqueeze(1)?)?;
    let h = crate::qlinear::hadamard(GROUP, qt.device())?;
    let r = h.broadcast_matmul(&wt)?; // (g, 128, n): each 128-block of W^T rotated by the symmetric H
    let scale = (r.abs()?.max_keepdim(1)? / 127.0)?.maximum(1e-12)?; // (g, 1, n)
    let q = (r.broadcast_div(&scale)?.round()?.clamp(-127f32, 127f32)? + 128.0)?.to_dtype(DType::U8)?.reshape((k, n))?;
    Ok((q, scale.squeeze(1)?))
}

/// x (M, K) bf16 -> packed u8: M * K int8 codes then M * K / 128 f32 scales. `rot`: rotate each 128-block first.
pub fn quant(x: &Tensor, rot: bool) -> Result<Tensor> {
    x.contiguous()?.apply_op1_no_bwd(&Quant { rot })
}

/// Gemma RMSNorm fused with [`quant`]: x (..., K) bf16, w (K) bf16 -> packed (f32 norm straight into the codes, no
/// bf16 round trip). CUDA, or the CPU twin.
pub fn rms_norm_quant(x: &Tensor, w: &Tensor, eps: f32, rot: bool) -> Result<Tensor> {
    x.contiguous()?.apply_op2_no_bwd(&w.contiguous()?, &NormQuant { eps, rot })
}

/// gelu_tanh(gate) * up fused with [`quant`]: gate, up (..., K) bf16 -> packed.
pub fn geglu_quant(gate: &Tensor, up: &Tensor, rot: bool) -> Result<Tensor> {
    gate.contiguous()?.apply_op2_no_bwd(&up.contiguous()?, &GegluQuant { rot, split: false })
}

/// The same on one fused [gate | up] projection y (..., 2 * K) -> packed (..., K).
pub fn geglu_split_quant(y: &Tensor, rot: bool) -> Result<Tensor> {
    let y = y.contiguous()?;
    y.apply_op2_no_bwd(&y, &GegluQuant { rot, split: true })
}

/// Packs f32 rows (M, K) the way the kernels do: codes then scales. The CPU twin of every packing op.
pub fn pack_rows(vals: &[f32], m: usize, k: usize, rot: bool) -> Vec<u8> {
    let g = k / GROUP;
    let mut out = vec![0u8; m * k + 4 * m * g];
    let mut v = [0f32; GROUP];
    for r in 0..m {
        for gi in 0..g {
            let base = r * k + gi * GROUP;
            v.copy_from_slice(&vals[base..base + GROUP]);
            if rot {
                fwht128(&mut v);
            }
            let amax = v.iter().fold(0f32, |a, &b| a.max(b.abs()));
            let sc = (amax / 127.0).max(1e-12);
            let inv = 1.0 / sc;
            for i in 0..GROUP {
                out[base + i] = ((v[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8) as u8;
            }
            out[m * k + 4 * (r * g + gi)..m * k + 4 * (r * g + gi) + 4].copy_from_slice(&sc.to_le_bytes());
        }
    }
    out
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_56_f32 * (x + 0.044715 * x * x * x)).tanh())
}

/// out (M, N) bf16 from the packed input of [`quant`] and the weight of [`prepare`].
pub fn gemm(packed: &Tensor, w: &Tensor, sw: &Tensor) -> Result<Tensor> {
    packed.apply_op3_no_bwd(w, sw, &Gemm)
}

/// The scales of a packed input, as f32 (M, K / 128) (CPU; for tests).
pub fn unpack_scales(packed: &Tensor, m: usize, k: usize) -> Result<Tensor> {
    let bytes: Vec<u8> = packed.to_device(&candle_core::Device::Cpu)?.to_vec1()?;
    let g = k / GROUP;
    let s: Vec<f32> = (0..m * g).map(|i| f32::from_le_bytes(bytes[m * k + 4 * i..m * k + 4 * i + 4].try_into().unwrap())).collect();
    Tensor::from_vec(s, (m, g), &candle_core::Device::Cpu)
}

/// The codes of a packed input, as f32 (M, K) (CPU; for tests).
pub fn unpack_codes(packed: &Tensor, m: usize, k: usize) -> Result<Tensor> {
    let bytes: Vec<u8> = packed.to_device(&candle_core::Device::Cpu)?.to_vec1()?;
    Tensor::from_vec(bytes[..m * k].iter().map(|&b| b as i8 as f32).collect::<Vec<_>>(), (m, k), &candle_core::Device::Cpu)
}

/// Natural-order fast Walsh-Hadamard transform of 128 values, normalized: the same butterflies (and rounding order
/// within a lane) as the kernel, equal to `qlinear::hadamard(128)` as a matrix.
pub fn fwht128(v: &mut [f32; GROUP]) {
    let mut len = 1;
    while len < GROUP {
        let mut i = 0;
        while i < GROUP {
            for j in i..i + len {
                let (a, b) = (v[j], v[j + len]);
                v[j] = a + b;
                v[j + len] = a - b;
            }
            i += 2 * len;
        }
        len *= 2;
    }
    for x in v.iter_mut() {
        *x *= 0.088_388_35_f32; // 1 / sqrt(128), the kernel's constant
    }
}

struct Quant {
    rot: bool,
}

impl CustomOp1 for Quant {
    fn name(&self) -> &'static str {
        "w8a8-quant"
    }

    fn cpu_fwd(&self, s: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let (m, k) = l.shape().dims2()?;
        if m == 0 || k == 0 || k % GROUP != 0 || !l.is_contiguous() {
            candle_core::bail!("w8a8 quant: x {:?} (M > 0, K a positive multiple of 128, contiguous)", l.dims());
        }
        let CpuStorage::BF16(x) = s else { candle_core::bail!("w8a8 quant: expects bf16") };
        let vals: Vec<f32> = x[l.start_offset()..l.start_offset() + m * k].iter().map(|v| v.to_f32()).collect();
        let g = k / GROUP;
        Ok((CpuStorage::U8(pack_rows(&vals, m, k, self.rot)), Shape::from(m * k + 4 * m * g)))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, s: &candle_core::CudaStorage, l: &Layout) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let (m, k) = l.shape().dims2()?;
        if m == 0 || k == 0 || k % GROUP != 0 || !l.is_contiguous() || l.start_offset() % 4 != 0 {
            candle_core::bail!(
                "w8a8 quant: x {:?} offset {} (M > 0, K a positive multiple of 128, contiguous, 4-elem aligned)",
                l.dims(),
                l.start_offset()
            );
        }
        let g = k / GROUP;
        let dev = &s.device;
        let x = s.as_cuda_slice::<half::bf16>()?.slice(l.start_offset()..);
        // SAFETY: every code and every scale is written by the kernel (M * K codes, then the scales at byte M * K, a
        // multiple of 128 so 4-byte aligned).
        let out = unsafe { dev.alloc::<u8>(m * k + 4 * m * g)? };
        let (codes, scales) = (out.slice(..m * k), out.slice(m * k..));
        let func = dev.get_or_load_custom_func("a8_quant_bf16", "brain_w8a8", PTX)?;
        let (mm, kk, rot) = (m as u32, k as u32, self.rot as u32);
        let mut b = func.builder();
        b.arg(&x).arg(&codes).arg(&scales).arg(&mm).arg(&kk).arg(&rot);
        let items = (m * g) as u32;
        let cfg = LaunchConfig { grid_dim: (items.div_ceil(8).min(1024), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: argument types and order match the kernel signature (the scales slice is read as float*).
        unsafe { b.launch(cfg) }.w()?;
        drop((codes, scales));
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from(m * k + 4 * m * g)))
    }
}

/// RMSNorm + pack (CustomOp2: x, w).
struct NormQuant {
    eps: f32,
    rot: bool,
}

/// (rows, cols) of a (..., cols) input against a (cols) weight, both contiguous, cols % 128 == 0.
fn norm_dims(l1: &Layout, l2: &Layout) -> Result<(usize, usize)> {
    let cols = l2.shape().elem_count();
    let rows = if cols > 0 { l1.shape().elem_count() / cols } else { 0 };
    if cols == 0 || rows == 0 || !l1.is_contiguous() || !l2.is_contiguous() || l1.dims().last() != Some(&cols) || cols % GROUP != 0 {
        candle_core::bail!("rmsnorm quant: x {:?} vs w {:?} (non-empty, contiguous, cols a multiple of 128)", l1.dims(), l2.dims());
    }
    Ok((rows, cols))
}

impl candle_core::CustomOp2 for NormQuant {
    fn name(&self) -> &'static str {
        "w8a8-rmsnorm-quant"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let (m, k) = norm_dims(l1, l2)?;
        let (CpuStorage::BF16(x), CpuStorage::BF16(w)) = (s1, s2) else { candle_core::bail!("rmsnorm quant: expects bf16") };
        let (x, w) = (&x[l1.start_offset()..], &w[l2.start_offset()..]);
        let mut vals = vec![0f32; m * k];
        for r in 0..m {
            let row = &x[r * k..(r + 1) * k];
            let ss: f32 = row.iter().map(|v| v.to_f32() * v.to_f32()).sum();
            let inv = 1.0 / (ss / k as f32 + self.eps).sqrt();
            for c in 0..k {
                vals[r * k + c] = row[c].to_f32() * inv * (1.0 + w[c].to_f32());
            }
        }
        let g = k / GROUP;
        Ok((CpuStorage::U8(pack_rows(&vals, m, k, self.rot)), Shape::from(m * k + 4 * m * g)))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, s1: &candle_core::CudaStorage, l1: &Layout, s2: &candle_core::CudaStorage, l2: &Layout) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let (m, k) = norm_dims(l1, l2)?;
        if l1.start_offset() % 4 != 0 || l2.start_offset() % 4 != 0 {
            candle_core::bail!("rmsnorm quant: x/w start_offset ({}, {}) must be 4-element aligned", l1.start_offset(), l2.start_offset());
        }
        let g = k / GROUP;
        let dev = &s1.device;
        let x = s1.as_cuda_slice::<half::bf16>()?.slice(l1.start_offset()..);
        let w = s2.as_cuda_slice::<half::bf16>()?.slice(l2.start_offset()..);
        // SAFETY: every code and scale is written by the kernel.
        let out = unsafe { dev.alloc::<u8>(m * k + 4 * m * g)? };
        let (codes, scales) = (out.slice(..m * k), out.slice(m * k..));
        let func = dev.get_or_load_custom_func("rmsnorm_a8_bf16", "brain_w8a8", PTX)?;
        let (cols, eps, rot) = (k as u32, self.eps, self.rot as u32);
        let mut b = func.builder();
        b.arg(&x).arg(&w).arg(&codes).arg(&scales).arg(&cols).arg(&eps).arg(&rot);
        let cfg = LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: argument types and order match the kernel signature.
        unsafe { b.launch(cfg) }.w()?;
        drop((codes, scales));
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from(m * k + 4 * m * g)))
    }
}

/// gelu_tanh(gate) * up + pack (CustomOp2: gate, up; or y, y with `split`).
struct GegluQuant {
    rot: bool,
    split: bool,
}

impl GegluQuant {
    /// (rows, cols) of the packed output.
    fn dims(&self, l1: &Layout, l2: &Layout) -> Result<(usize, usize)> {
        let last = *l1.dims().last().unwrap_or(&0);
        let cols = if self.split { last / 2 } else { last };
        let rows = if last > 0 { l1.shape().elem_count() / last } else { 0 };
        if cols == 0
            || rows == 0
            || !l1.is_contiguous()
            || !l2.is_contiguous()
            || cols % GROUP != 0
            || (!self.split && l1.dims() != l2.dims())
            || (self.split && last % 2 != 0)
        {
            candle_core::bail!("geglu quant: gate {:?} up {:?} (non-empty, contiguous, cols a multiple of 128)", l1.dims(), l2.dims());
        }
        Ok((rows, cols))
    }
}

impl candle_core::CustomOp2 for GegluQuant {
    fn name(&self) -> &'static str {
        "w8a8-geglu-quant"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let (m, k) = self.dims(l1, l2)?;
        let (CpuStorage::BF16(ga), CpuStorage::BF16(ua)) = (s1, s2) else { candle_core::bail!("geglu quant: expects bf16") };
        let (ga, ua) = (&ga[l1.start_offset()..], &ua[l2.start_offset()..]);
        let mut vals = vec![0f32; m * k];
        for r in 0..m {
            for c in 0..k {
                let (gv, uv) = if self.split { (ga[r * 2 * k + c], ga[r * 2 * k + k + c]) } else { (ga[r * k + c], ua[r * k + c]) };
                vals[r * k + c] = gelu_tanh(gv.to_f32()) * uv.to_f32();
            }
        }
        let g = k / GROUP;
        Ok((CpuStorage::U8(pack_rows(&vals, m, k, self.rot)), Shape::from(m * k + 4 * m * g)))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, s1: &candle_core::CudaStorage, l1: &Layout, s2: &candle_core::CudaStorage, l2: &Layout) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let (m, k) = self.dims(l1, l2)?;
        if l1.start_offset() % 4 != 0 || l2.start_offset() % 4 != 0 {
            candle_core::bail!("geglu quant: gate/up start_offset ({}, {}) must be 4-element aligned", l1.start_offset(), l2.start_offset());
        }
        let g = k / GROUP;
        let dev = &s1.device;
        let gate = s1.as_cuda_slice::<half::bf16>()?.slice(l1.start_offset()..);
        let up = s2.as_cuda_slice::<half::bf16>()?.slice(l2.start_offset()..);
        // SAFETY: every code and scale is written by the kernel.
        let out = unsafe { dev.alloc::<u8>(m * k + 4 * m * g)? };
        let (codes, scales) = (out.slice(..m * k), out.slice(m * k..));
        let func = dev.get_or_load_custom_func("geglu_a8_bf16", "brain_w8a8", PTX)?;
        let (cols, split, rot) = (k as u32, self.split as u32, self.rot as u32);
        let mut b = func.builder();
        b.arg(&gate).arg(&up).arg(&codes).arg(&scales).arg(&cols).arg(&split).arg(&rot);
        let cfg = LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: argument types and order match the kernel signature.
        unsafe { b.launch(cfg) }.w()?;
        drop((codes, scales));
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from(m * k + 4 * m * g)))
    }
}

struct Gemm;

/// (M, N, K) of a gemm call from its three layouts.
fn gemm_dims(lp: &Layout, lw: &Layout, ls: &Layout) -> Result<(usize, usize, usize)> {
    let (n, k) = lw.shape().dims2()?;
    if n == 0 || k == 0 || k % GROUP != 0 || n % BN != 0 {
        candle_core::bail!("w8a8 gemm: packed {:?} w {:?} sw {:?}", lp.dims(), lw.dims(), ls.dims());
    }
    let g = k / GROUP;
    let len = lp.shape().elem_count();
    let m = len / (k + 4 * g);
    if m == 0 || m * (k + 4 * g) != len || ls.dims() != [n, g] || !lp.is_contiguous() || !lw.is_contiguous() || !ls.is_contiguous() {
        candle_core::bail!("w8a8 gemm: packed {:?} w {:?} sw {:?}", lp.dims(), lw.dims(), ls.dims());
    }
    Ok((m, n, k))
}

impl CustomOp3 for Gemm {
    fn name(&self) -> &'static str {
        "w8a8-gemm-bf16"
    }

    fn cpu_fwd(&self, sp: &CpuStorage, lp: &Layout, sw_: &CpuStorage, lw: &Layout, ss: &CpuStorage, ls: &Layout) -> Result<(CpuStorage, Shape)> {
        let (m, n, k) = gemm_dims(lp, lw, ls)?;
        let g = k / GROUP;
        let (CpuStorage::U8(p), CpuStorage::U8(w), CpuStorage::F32(sw)) = (sp, sw_, ss) else { candle_core::bail!("w8a8 gemm: expects u8, u8, f32") };
        let (p, w, sw) = (&p[lp.start_offset()..], &w[lw.start_offset()..], &sw[ls.start_offset()..]);
        let sa = |r: usize, gi: usize| f32::from_le_bytes(p[m * k + 4 * (r * g + gi)..m * k + 4 * (r * g + gi) + 4].try_into().unwrap());
        let mut out = vec![half::bf16::ZERO; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0f32;
                for gi in 0..g {
                    let mut s = 0i64;
                    for i in gi * GROUP..(gi + 1) * GROUP {
                        s += (p[r * k + i] as i8 as i64) * (w[c * k + i] as i8 as i64);
                    }
                    acc += s as f32 * sa(r, gi) * sw[c * g + gi];
                }
                out[r * n + c] = half::bf16::from_f32(acc);
            }
        }
        Ok((CpuStorage::BF16(out), Shape::from((m, n))))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        sp: &candle_core::CudaStorage,
        lp: &Layout,
        sw_: &candle_core::CudaStorage,
        lw: &Layout,
        ss: &candle_core::CudaStorage,
        ls: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let (m, n, k) = gemm_dims(lp, lw, ls)?;
        if lp.start_offset() % 16 != 0 || lw.start_offset() % 16 != 0 {
            candle_core::bail!(
                "w8a8 gemm: packed/w start_offset ({}, {}) must be 16-byte aligned",
                lp.start_offset(),
                lw.start_offset()
            );
        }
        let dev = &sp.device;
        let p = sp.as_cuda_slice::<u8>()?.slice(lp.start_offset()..);
        let (codes, scales) = (p.slice(..m * k), p.slice(m * k..));
        let w = sw_.as_cuda_slice::<u8>()?.slice(lw.start_offset()..);
        let sw = ss.as_cuda_slice::<f32>()?.slice(ls.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<half::bf16>(m * n)? };
        let (kname, smem) = if crate::device::use_99k_kernel(dev, GEMM_SMEM_3STAGE) {
            ("w8a8_gemm4_s2_bf16", GEMM_SMEM_2STAGE)
        } else {
            (gemm_kernel(), GEMM_SMEM_3STAGE)
        };
        let func = dev.get_or_load_custom_func(kname, "brain_w8a8", PTX)?;
        if smem > 49_152 {
            func.set_attribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)
                .map_err(|e| candle_core::Error::Msg(format!("w8a8 gemm: shared memory attribute: {e:?}")))?;
        }
        let (mm, nn, kk) = (m as u32, n as u32, k as u32);
        let mut b = func.builder();
        b.arg(&codes).arg(&scales).arg(&w).arg(&sw).arg(&out).arg(&mm).arg(&nn).arg(&kk);
        // Grid (M blocks, N blocks); the kernel walks it in 2-row groups so resident blocks share tiles through L2.
        let cfg = LaunchConfig { grid_dim: (mm.div_ceil(BM as u32), nn / BN as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
        // SAFETY: argument types and order match the kernel signature.
        unsafe { b.launch(cfg) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from((m, n))))
    }
}

/// qt (K, N) u8 (q + 128) -> (N, K) u8 holding int8 q (two's complement): the GEMM's weight layout.
struct TransposeS8;

impl CustomOp1 for TransposeS8 {
    fn name(&self) -> &'static str {
        "w8t-to-s8"
    }

    fn cpu_fwd(&self, s: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let (k, n) = l.shape().dims2()?;
        let CpuStorage::U8(q) = s else { candle_core::bail!("w8t to s8: expects u8") };
        if k == 0 || n == 0 || !l.is_contiguous() {
            candle_core::bail!("w8t to s8: non-empty contiguous input only");
        }
        let q = &q[l.start_offset()..];
        let mut out = vec![0u8; n * k];
        for kk in 0..k {
            for nn in 0..n {
                out[nn * k + kk] = q[kk * n + nn] ^ 0x80;
            }
        }
        Ok((CpuStorage::U8(out), Shape::from((n, k))))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, s: &candle_core::CudaStorage, l: &Layout) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let (k, n) = l.shape().dims2()?;
        if k == 0 || n == 0 || !l.is_contiguous() {
            candle_core::bail!("w8t to s8: non-empty contiguous input only");
        }
        let dev = &s.device;
        let q = s.as_cuda_slice::<u8>()?.slice(l.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<u8>(n * k)? };
        let func = dev.get_or_load_custom_func("w8t_to_s8", "brain_w8a8", PTX)?;
        let (kk, nn) = (k as u32, n as u32);
        let mut b = func.builder();
        b.arg(&q).arg(&out).arg(&kk).arg(&nn);
        let cfg = LaunchConfig { grid_dim: (nn.div_ceil(32), kk.div_ceil(32), 1), block_dim: (32, 8, 1), shared_mem_bytes: 0 };
        // SAFETY: argument types and order match the kernel signature.
        unsafe { b.launch(cfg) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from((n, k))))
    }
}

#[cfg(feature = "cuda")]
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/w8a8.ptx"));

#[cfg(test)]
mod tests {
    use super::{GEMM_SMEM_2STAGE, GEMM_SMEM_3STAGE};
    #[test]
    fn smem_budgets_fit_rtx_99k_cap() {
        assert_eq!((GEMM_SMEM_2STAGE, GEMM_SMEM_3STAGE), (75_776, 113_664));
        const { assert!(GEMM_SMEM_2STAGE <= crate::device::RTX_SMEM_CAP_BYTES && GEMM_SMEM_3STAGE > crate::device::RTX_SMEM_CAP_BYTES) };
    }
}
