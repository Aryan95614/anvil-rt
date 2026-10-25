//! A linear layer that is either dense or W8 (int8 stored as u8 = value + 128, see `brain_ref.w8`): one scale per 128
//! inputs of each output row, or per row when 128 does not divide the input size.

/// Must match `brain_ref.w8.GROUP`.
pub const GROUP: usize = 128;

use candle_core::{CpuStorage, CustomOp2, DType, Layout, Module, Result, Shape, Tensor};
use candle_nn::{Init, VarBuilder};

/// Weights are kept transposed, `wt` = W^T (in, out) contiguous: candle multiplies a contiguous right-hand side ~1.8x
/// faster than a transposed view on the Orin (`examples/layer_profile.rs`).
pub enum QLinear {
    Dense { wt: Tensor, bias: Option<Tensor> },
    W8 { q: Tensor, scale: Tensor, bias: Option<Tensor> },
}

impl QLinear {
    /// W8 when `weight.q` exists under `vb`, dense otherwise. `dequant_once` keeps a dequantized copy in the
    /// VarBuilder's dtype (for layers that run many times per chunk); otherwise each call dequantizes.
    pub fn load(in_dim: usize, out_dim: usize, bias: bool, vb: VarBuilder, dequant_once: bool) -> Result<Self> {
        if !vb.contains_tensor("weight.q") {
            let wt = vb.get((out_dim, in_dim), "weight")?.t()?.contiguous()?;
            let bias = if bias { Some(vb.get(out_dim, "bias")?) } else { None };
            return Ok(QLinear::Dense { wt, bias });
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
            return Ok(QLinear::Dense { wt: dequantize(&q, &scale, vb.dtype())?.t()?.contiguous()?, bias });
        }
        Ok(QLinear::W8 { q, scale, bias })
    }

    pub fn is_w8(&self) -> bool {
        matches!(self, QLinear::W8 { .. })
    }
}

/// `(q - 128) * scale`, scale (out, groups) applied to equal input slices; computed in f32, returned in `dtype`.
fn dequantize(q: &Tensor, scale: &Tensor, dtype: DType) -> Result<Tensor> {
    let (out_dim, in_dim) = q.dims2()?;
    let groups = scale.dim(1)?;
    let q = (q.to_dtype(DType::F32)? - 128.0)?.reshape((out_dim, groups, in_dim / groups))?;
    q.broadcast_mul(&scale.unsqueeze(2)?)?.reshape((out_dim, in_dim))?.to_dtype(dtype)
}

impl Module for QLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (wt, bias) = match self {
            QLinear::Dense { wt, bias } => (wt.to_dtype(x.dtype())?, bias),
            QLinear::W8 { q, scale, bias } => {
                let wt = if x.dtype() == DType::BF16 {
                    dequant_bf16_t(q, scale)?
                } else {
                    dequantize(q, scale, x.dtype())?.t()?.contiguous()?
                };
                (wt, bias)
            }
        };
        let dims = x.dims().to_vec();
        let (in_dim, out_dim) = wt.dims2()?;
        let rows = x.elem_count() / in_dim;
        let mut out_dims = dims.clone();
        *out_dims.last_mut().unwrap() = out_dim;
        let y = x.reshape((rows, in_dim))?.matmul(&wt)?.reshape(out_dims)?;
        match bias {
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
