//! A linear layer that is either dense or W8 (int8 stored as u8 = value + 128, see `brain_ref.w8`): one scale per 128
//! inputs of each output row, or per row when 128 does not divide the input size. W8 comes in two storage layouts,
//! told apart by tensor name so a file can never be read in the wrong one: `weight.q` (out, in) + `weight.scale`
//! (out, groups), and the pre-transposed `weight.qt` (in, out) + `weight.scale_t` (groups, out), whose dequantize is a
//! plain streaming pass (no transpose).

/// Must match `brain_ref.w8.GROUP`.
pub const GROUP: usize = 128;

use candle_core::{CpuStorage, CustomOp2, DType, Layout, Module, Result, Shape, Tensor};
use candle_nn::{Init, VarBuilder};

/// Weights are kept transposed, `wt` = W^T (in, out) contiguous: candle multiplies a contiguous right-hand side ~1.8x
/// faster than a transposed view on the Orin (`examples/layer_profile.rs`).
pub enum QLinear {
    /// `w8`: dequantized from W8 at load (counts as a W8 layer for the A8 study).
    /// `rot`: block Hadamard applied to the input first (rotated W8 files, see `hadamard`).
    Dense { wt: Tensor, bias: Option<Tensor>, w8: bool, rot: Option<Tensor> },
    W8 { q: Tensor, scale: Tensor, bias: Option<Tensor> },
    W8T { qt: Tensor, st: Tensor, bias: Option<Tensor>, rot: Option<Tensor> },
}

impl QLinear {
    /// W8 when `weight.q` exists under `vb`, dense otherwise. `dequant_once` keeps a dequantized copy in the
    /// VarBuilder's dtype (for layers that run many times per chunk); otherwise each call dequantizes.
    pub fn load(in_dim: usize, out_dim: usize, bias: bool, vb: VarBuilder, dequant_once: bool) -> Result<Self> {
        // Rotated files store W·H (H = block Hadamard over the input) under their own names, so they can never be
        // read without the matching input rotation.
        let rotated = vb.contains_tensor("weight.rqt");
        if rotated || vb.contains_tensor("weight.qt") {
            let (qk, sk) = if rotated { ("weight.rqt", "weight.rscale_t") } else { ("weight.qt", "weight.scale_t") };
            let qt = vb.get_with_hints_dtype((in_dim, out_dim), qk, Init::Const(0.), DType::U8)?;
            let groups = if in_dim % GROUP == 0 { in_dim / GROUP } else { 1 };
            let st = vb.get_with_hints_dtype((groups, out_dim), sk, Init::Const(0.), DType::F32)?;
            let bias = if bias { Some(vb.get(out_dim, "bias")?) } else { None };
            let rot = if rotated { Some(hadamard(rot_block(in_dim), vb.device())?) } else { None };
            if dequant_once {
                return Ok(QLinear::Dense { wt: dequantize_t(&qt, &st, vb.dtype())?, bias, w8: true, rot });
            }
            return Ok(QLinear::W8T { qt, st, bias, rot });
        }
        if !vb.contains_tensor("weight.q") {
            let wt = vb.get((out_dim, in_dim), "weight")?.t()?.contiguous()?;
            let bias = if bias { Some(vb.get(out_dim, "bias")?) } else { None };
            return Ok(QLinear::Dense { wt, bias, w8: false, rot: None });
        }
        let q = vb.get_with_hints_dtype((out_dim, in_dim), "weight.q", Init::Const(0.), DType::U8)?;
        let scale = if in_dim % GROUP == 0 {
            vb.get_with_hints_dtype((out_dim, in_dim / GROUP), "weight.scale", Init::Const(0.), DType::F32)?
        } else {
            vb.get_with_hints_dtype((out_dim, 1), "weight.scale", Init::Const(0.), DType::F32)
                .or_else(|_| vb.get_with_hints_dtype(out_dim, "weight.scale", Init::Const(0.), DType::F32)?.unsqueeze(1))?
        };
        let bias = if bias { Some(vb.get(out_dim, "bias")?) } else { None };
        if dequant_once {
            // Keep only the dequantized copy: holding the int8 one too would cost another 0.43 GB for the expert.
            return Ok(QLinear::Dense { wt: dequantize(&q, &scale, vb.dtype())?.t()?.contiguous()?, bias, w8: true, rot: None });
        }
        Ok(QLinear::W8 { q, scale, bias })
    }

    pub fn is_w8(&self) -> bool {
        matches!(self, QLinear::W8 { .. } | QLinear::W8T { .. })
    }
}

/// Block size of the input rotation for a layer with `in_dim` inputs: 128 (the W8 group, so each rotation block is one
/// quantization group), else the largest power of two dividing `in_dim`, capped at 128 (SigLIP fc2, 4304 = 16 x 269).
/// Must match `brain_ref.w8.rot_block`.
pub fn rot_block(in_dim: usize) -> usize {
    if in_dim % GROUP == 0 { GROUP } else { (1usize << in_dim.trailing_zeros()).min(GROUP) }
}

/// Normalized Sylvester Hadamard matrix (n x n, n a power of two), f32: symmetric and orthogonal, so H·H = I.
/// Rotating a layer's input by H and storing W·H instead of W leaves x·Wᵀ unchanged while spreading outliers evenly
/// over each block (QuaRot; SpinQuant, Meta, ICLR 2025, learns the rotation instead).
pub fn hadamard(n: usize, device: &candle_core::Device) -> Result<Tensor> {
    assert!(n.is_power_of_two());
    let mut h = vec![1f32];
    let mut k = 1;
    while k < n {
        let mut next = vec![0f32; 4 * k * k];
        for i in 0..k {
            for j in 0..k {
                let v = h[i * k + j];
                next[i * 2 * k + j] = v;
                next[i * 2 * k + j + k] = v;
                next[(i + k) * 2 * k + j] = v;
                next[(i + k) * 2 * k + j + k] = -v;
            }
        }
        h = next;
        k *= 2;
    }
    let norm = (n as f32).sqrt();
    Tensor::from_vec(h.into_iter().map(|v| v / norm).collect::<Vec<_>>(), (n, n), device)
}

/// x·blockdiag(H, H, ...) over the last dimension, computed in f32, returned in `x`'s dtype.
pub fn rotate(x: &Tensor, h: &Tensor) -> Result<Tensor> {
    let b = h.dim(0)?;
    let dims = x.dims().to_vec();
    let xf = x.to_dtype(DType::F32)?.reshape((x.elem_count() / b, b))?;
    xf.matmul(h)?.reshape(dims)?.to_dtype(x.dtype())
}

/// W8A8 study (`set_a8`): every W8 layer's input is rounded to int8 with one scale per token (row), as an int8 tensor
/// core matmul would see it. int8 x int8 -> int32 products are exact, so `round(x / s) * s` followed by the usual matmul
/// is that kernel's result up to f32 rounding; the action expert (unquantized bf16) is left alone.
static A8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_a8(on: bool) {
    A8.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Symmetric per-row int8 fake quantization of the last dimension, computed in f32, returned in `x`'s dtype.
pub fn fake_quant_rows(x: &Tensor) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let s = (xf.abs()?.max_keepdim(candle_core::D::Minus1)? / 127.0)?;
    let s = s.maximum(1e-12)?;
    xf.broadcast_div(&s)?.round()?.clamp(-127f32, 127f32)?.broadcast_mul(&s)?.to_dtype(x.dtype())
}

/// `(q - 128) * scale`, scale (out, groups) applied to equal input slices; computed in f32, returned in `dtype`.
fn dequantize(q: &Tensor, scale: &Tensor, dtype: DType) -> Result<Tensor> {
    let (out_dim, in_dim) = q.dims2()?;
    let groups = scale.dim(1)?;
    let q = (q.to_dtype(DType::F32)? - 128.0)?.reshape((out_dim, groups, in_dim / groups))?;
    q.broadcast_mul(&scale.unsqueeze(2)?)?.reshape((out_dim, in_dim))?.to_dtype(dtype)
}

/// W^T (in, out) from the pre-transposed layout: `(qt - 128) * st`, st (groups, out) applied to equal row slices.
fn dequantize_t(qt: &Tensor, st: &Tensor, dtype: DType) -> Result<Tensor> {
    let (in_dim, out_dim) = qt.dims2()?;
    let groups = st.dim(0)?;
    let q = (qt.to_dtype(DType::F32)? - 128.0)?.reshape((groups, in_dim / groups, out_dim))?;
    q.broadcast_mul(&st.unsqueeze(1)?)?.reshape((in_dim, out_dim))?.to_dtype(dtype)
}

impl QLinear {
    /// x @ Wᵀ (with the input rotation and the A8 study applied), and the bias still to add.
    fn matmul(&self, x: &Tensor) -> Result<(Tensor, Option<&Tensor>)> {
        let (wt, bias) = match self {
            QLinear::Dense { wt, bias, .. } => (wt.to_dtype(x.dtype())?, bias),
            QLinear::W8 { q, scale, bias } => {
                let wt = if x.dtype() == DType::BF16 {
                    dequant_bf16_t(q, scale)?
                } else {
                    dequantize(q, scale, x.dtype())?.t()?.contiguous()?
                };
                (wt, bias)
            }
            QLinear::W8T { qt, st, bias, .. } => {
                let wt = if x.dtype() == DType::BF16 { dequant_t_bf16(qt, st)? } else { dequantize_t(qt, st, x.dtype())? };
                (wt, bias)
            }
        };
        let w8 = matches!(self, QLinear::W8 { .. } | QLinear::W8T { .. } | QLinear::Dense { w8: true, .. });
        let rotated;
        let x = match self {
            QLinear::W8T { rot: Some(h), .. } | QLinear::Dense { rot: Some(h), .. } => {
                rotated = rotate(x, h)?;
                &rotated
            }
            _ => x,
        };
        let a8;
        let x = if w8 && A8.load(std::sync::atomic::Ordering::Relaxed) {
            a8 = fake_quant_rows(x)?;
            &a8
        } else {
            x
        };
        let dims = x.dims().to_vec();
        let (in_dim, out_dim) = wt.dims2()?;
        let rows = x.elem_count() / in_dim;
        let mut out_dims = dims.clone();
        *out_dims.last_mut().unwrap() = out_dim;
        let y = x.reshape((rows, in_dim))?.matmul(&wt)?.reshape(out_dims)?;
        Ok((y, bias.as_ref()))
    }
}

/// What to do right after a linear layer's matmul, fused with its bias add (`fused::bias_act_bf16`,
/// `fused::bias_residual_bf16`): bit-identical to the unfused bf16 ops.
pub enum Epilogue<'a> {
    Gelu,
    Residual(&'a Tensor),
}

impl QLinear {
    /// `epi(self.forward(x))`, with the bias add fused into the epilogue for bf16 (one pass instead of two or three).
    pub fn forward_epilogue(&self, x: &Tensor, epi: Epilogue) -> Result<Tensor> {
        let (y, bias) = self.matmul(x)?;
        let fused = y.dtype() == DType::BF16 && bias.is_some_and(|b| b.dtype() == DType::BF16 && b.elem_count() % 2 == 0);
        match (epi, bias) {
            (Epilogue::Gelu, Some(b)) if fused => crate::fused::bias_act_bf16(&y.contiguous()?, b, true),
            (Epilogue::Residual(r), Some(b)) if fused && r.dtype() == DType::BF16 => {
                crate::fused::bias_residual_bf16(&y.contiguous()?, b, &r.contiguous()?)
            }
            (epi, b) => {
                let y = match b {
                    Some(b) => y.broadcast_add(&b.to_dtype(y.dtype())?)?,
                    None => y,
                };
                match epi {
                    Epilogue::Gelu => y.gelu(),
                    Epilogue::Residual(r) => r + y,
                }
            }
        }
    }
}

impl Module for QLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (y, bias) = self.matmul(x)?;
        match bias {
            Some(b) if y.dtype() == DType::BF16 && b.dtype() == DType::BF16 && b.elem_count() % 2 == 0 => {
                crate::fused::bias_act_bf16(&y.contiguous()?, b, false)
            }
            Some(b) => y.broadcast_add(&b.to_dtype(y.dtype())?),
            None => Ok(y),
        }
    }
}

/// Fused W8 -> bf16 dequantize: one pass over the int8 weight. On CUDA it runs `kernels/w8_dequant.cu`; on the CPU the
/// same arithmetic in Rust. Bit-identical to `dequantize(.., BF16)` (both compute in f32 and round to nearest).
pub fn dequant_bf16(q: &Tensor, scale: &Tensor) -> Result<Tensor> {
    q.apply_op2_no_bwd(scale, &W8Dequant)
}

struct W8Dequant;

/// Like [`dequant_bf16`] but returns W^T, shape (cols, rows), contiguous (CUDA: tiled transpose kernel).
pub fn dequant_bf16_t(q: &Tensor, scale: &Tensor) -> Result<Tensor> {
    q.apply_op2_no_bwd(scale, &W8DequantT)
}

struct W8DequantT;

impl CustomOp2 for W8DequantT {
    fn name(&self) -> &'static str {
        "w8-dequant-bf16-t"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let (CpuStorage::BF16(w), shape) = W8Dequant.cpu_fwd(s1, l1, s2, l2)? else { unreachable!() };
        let (rows, cols) = shape.dims2()?;
        let wt = (0..rows * cols).map(|i| w[(i % rows) * cols + i / rows]).collect();
        Ok((CpuStorage::BF16(wt), Shape::from((cols, rows))))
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
        let (rows, cols, group) = dims(l1, l2)?;
        let dev = &s1.device;
        let q = s1.as_cuda_slice::<u8>()?.slice(l1.start_offset()..);
        let s = s2.as_cuda_slice::<f32>()?.slice(l2.start_offset()..);
        // SAFETY: every element is written by the kernel before anyone reads it.
        let out = unsafe { dev.alloc::<half::bf16>(rows * cols)? };
        let func = dev.get_or_load_custom_func("w8_dequant_bf16_t", "brain_w8_dequant", W8_PTX)?;
        let (r, c, g) = (rows as u32, cols as u32, group as u32);
        let cfg = LaunchConfig { grid_dim: (c.div_ceil(32), r.div_ceil(32), 1), block_dim: (32, 8, 1), shared_mem_bytes: 0 };
        let mut b = func.builder();
        b.arg(&q).arg(&s).arg(&out).arg(&r).arg(&c).arg(&g);
        // SAFETY: argument types and order match the kernel signature.
        unsafe { b.launch(cfg) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from((cols, rows))))
    }
}

/// [`dequant_bf16_t`] for the pre-transposed layout: qt (in, out) u8, st (groups, out) f32 -> W^T (in, out) bf16, a
/// streaming pass on CUDA (`w8t_dequant_bf16`). Bit-identical to `dequant_bf16_t(qt^T, st^T)`.
pub fn dequant_t_bf16(qt: &Tensor, st: &Tensor) -> Result<Tensor> {
    qt.apply_op2_no_bwd(st, &W8TDequant)
}

struct W8TDequant;

/// (rows, cols, group) for a (rows, cols) u8 weight and a (rows / group, cols) f32 scale, both contiguous.
fn dims_t(l1: &Layout, l2: &Layout) -> Result<(usize, usize, usize)> {
    let (rows, cols) = l1.shape().dims2()?;
    let (groups, scols) = l2.shape().dims2()?;
    if scols != cols || groups == 0 || rows % groups != 0 || cols % 8 != 0 {
        candle_core::bail!("w8t dequant: weight {:?} and scale {:?} do not fit", l1.dims(), l2.dims());
    }
    if !l1.is_contiguous() || !l2.is_contiguous() {
        candle_core::bail!("w8t dequant: inputs must be contiguous");
    }
    Ok((rows, cols, rows / groups))
}

impl CustomOp2 for W8TDequant {
    fn name(&self) -> &'static str {
        "w8t-dequant-bf16"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let (rows, cols, group) = dims_t(l1, l2)?;
        let (CpuStorage::U8(q), CpuStorage::F32(s)) = (s1, s2) else { candle_core::bail!("w8t dequant: expects u8 and f32") };
        let (q, s) = (&q[l1.start_offset()..], &s[l2.start_offset()..]);
        let out = (0..rows * cols)
            .map(|i| half::bf16::from_f32((q[i] as f32 - 128.0) * s[(i / cols / group) * cols + i % cols]))
            .collect();
        Ok((CpuStorage::BF16(out), Shape::from((rows, cols))))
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
        let (rows, cols, group) = dims_t(l1, l2)?;
        let dev = &s1.device;
        let q = s1.as_cuda_slice::<u8>()?.slice(l1.start_offset()..);
        let s = s2.as_cuda_slice::<f32>()?.slice(l2.start_offset()..);
        // SAFETY: every element is written by the kernel before anyone reads it.
        let out = unsafe { dev.alloc::<half::bf16>(rows * cols)? };
        // 16 weights per thread when cols allow (every pi0.5 layer), else 8.
        let w16 = cols % 16 == 0 && l1.start_offset() % 16 == 0 && l2.start_offset() % 4 == 0;
        let func = dev.get_or_load_custom_func(if w16 { "w8t_dequant16_bf16" } else { "w8t_dequant_bf16" }, "brain_w8_dequant", W8_PTX)?;
        let (r, c, g) = (rows as u32, cols as u32, group as u32);
        let per = if w16 { 16 } else { 8 };
        let mut b = func.builder();
        b.arg(&q).arg(&s).arg(&out).arg(&r).arg(&c).arg(&g);
        // SAFETY: argument types and order match the kernel signature.
        let cfg = LaunchConfig { grid_dim: ((c / per).div_ceil(256), r, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from((rows, cols))))
    }
}

#[cfg(feature = "cuda")]
const W8_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/w8_dequant.ptx"));

/// (rows, cols, group) for a (rows, cols) u8 weight and a (rows, groups) f32 scale, both contiguous.
fn dims(l1: &Layout, l2: &Layout) -> Result<(usize, usize, usize)> {
    let (rows, cols) = l1.shape().dims2()?;
    let (srows, groups) = l2.shape().dims2()?;
    if srows != rows || groups == 0 || cols % groups != 0 || (cols / groups) % 4 != 0 {
        candle_core::bail!("w8 dequant: weight {:?} and scale {:?} do not fit", l1.dims(), l2.dims());
    }
    if !l1.is_contiguous() || !l2.is_contiguous() {
        candle_core::bail!("w8 dequant: inputs must be contiguous");
    }
    Ok((rows, cols, cols / groups))
}

impl CustomOp2 for W8Dequant {
    fn name(&self) -> &'static str {
        "w8-dequant-bf16"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let (rows, cols, group) = dims(l1, l2)?;
        let (CpuStorage::U8(q), CpuStorage::F32(s)) = (s1, s2) else { candle_core::bail!("w8 dequant: expects u8 and f32") };
        let (q, s) = (&q[l1.start_offset()..], &s[l2.start_offset()..]);
        let groups = cols / group;
        let out = (0..rows * cols)
            .map(|i| half::bf16::from_f32((q[i] as f32 - 128.0) * s[(i / cols) * groups + (i % cols) / group]))
            .collect();
        Ok((CpuStorage::BF16(out), Shape::from((rows, cols))))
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
        let (rows, cols, group) = dims(l1, l2)?;
        let dev = &s1.device;
        let q = s1.as_cuda_slice::<u8>()?.slice(l1.start_offset()..);
        let s = s2.as_cuda_slice::<f32>()?.slice(l2.start_offset()..);
        // SAFETY: every element is written by the kernel before anyone reads it.
        let out = unsafe { dev.alloc::<half::bf16>(rows * cols)? };
        let func = dev.get_or_load_custom_func("w8_dequant_bf16", "brain_w8_dequant", W8_PTX)?;
        let (r, c, g) = (rows as u32, cols as u32, group as u32);
        let mut b = func.builder();
        b.arg(&q).arg(&s).arg(&out).arg(&r).arg(&c).arg(&g);
        // SAFETY: argument types and order match the kernel signature.
        unsafe { b.launch(LaunchConfig::for_num_elems((rows * cols / 4) as u32)) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from((rows, cols))))
    }
}
