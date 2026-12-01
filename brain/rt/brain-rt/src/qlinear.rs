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
    /// int8 weights x int8 activations on the int8 tensor cores (`w8a8.rs`): `w` (out, in) int8 bytes, `sw` (out,
    /// in / 128) f32; `rot`: the input is block-Hadamard rotated inside the quantization kernel. VLM layers only.
    W8A8 { w: Tensor, sw: Tensor, rot: bool },
    /// The same 8-bit weight in TensorRT-LLM's interleaved layout, with bf16 scales (`w8tl`, `BRAIN_W8TL=1`).
    W8TL { w: Tensor, sc: Tensor },
    /// Packed 4-bit (`weight.q4t` (in / 2, out), two weights per byte; scales as W8T): half the memory of W8T,
    /// dequantized per call like W8T (`dequant_w4t_bf16`). QUANT-4BIT.md: the language model only.
    W4T { q4t: Tensor, st: Tensor, bias: Option<Tensor> },
}

impl QLinear {
    /// W8 when `weight.q` exists under `vb`, dense otherwise. `dequant_once` keeps a dequantized copy in the
    /// VarBuilder's dtype (for layers that run many times per chunk); otherwise each call dequantizes.
    pub fn load(in_dim: usize, out_dim: usize, bias: bool, vb: VarBuilder, dequant_once: bool) -> Result<Self> {
        // Rotated files store W·H (H = block Hadamard over the input) under their own names, so they can never be
        // read without the matching input rotation.
        if vb.contains_tensor("weight.q4t") {
            if in_dim % 2 != 0 {
                candle_core::bail!("4-bit weight needs an even input size, got {in_dim}");
            }
            let q4t = vb.get_with_hints_dtype((in_dim / 2, out_dim), "weight.q4t", Init::Const(0.), DType::U8)?;
            let groups = if in_dim % GROUP == 0 { in_dim / GROUP } else { 1 };
            let st = vb.get_with_hints_dtype((groups, out_dim), "weight.scale_t", Init::Const(0.), DType::F32)?;
            let bias = if bias { Some(vb.get(out_dim, "bias")?) } else { None };
            if dequant_once {
                return Ok(QLinear::Dense { wt: dequantize_w4t(&q4t, &st, vb.dtype())?, bias, w8: true, rot: None });
            }
            return Ok(QLinear::W4T { q4t, st, bias });
        }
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
            if bias.is_none()
                && vb.dtype() == DType::BF16
                && crate::device::device_supports_sm80_ptx(vb.device())
                && crate::w8a8::enabled()
                && crate::w8a8::fits(in_dim, out_dim)
                && !a8_settings().1.contains(&in_dim)
            {
                // A rotated file stores W·H already; a plain one is rotated (requantized) at load unless told not to.
                let rotate = !rotated && crate::w8a8::rotate_at_load();
                let (w, sw) = crate::w8a8::prepare(&qt, &st, rotate)?;
                return Ok(QLinear::W8A8 { w, sw, rot: rotated || rotate });
            }
            if bias.is_none() && rot.is_none() && vb.dtype() == DType::BF16 && vb.device().is_cuda() && crate::w8tl::enabled() {
                if let Some((w, sc)) = crate::w8tl::prepare(&qt, &st)? {
                    return Ok(QLinear::W8TL { w, sc });
                }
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

    /// One layer computing several layers' outputs side by side (`[a | b | ...]` on the last dim): same input, weights
    /// concatenated on the output dim. Supports dense, W8A8, and W8T layers (including matching input Hadamard `rot`).
    pub fn cat(parts: &[&QLinear]) -> Result<Option<QLinear>> {
        if parts.is_empty() {
            return Ok(None);
        }
        let same_rot = |rots: &[Option<&Tensor>]| -> Option<Option<Tensor>> {
            let first = rots[0];
            match first {
                None => rots.iter().all(Option::is_none).then_some(None),
                Some(h0) => rots
                    .iter()
                    .all(|r| r.is_some_and(|h| h.dims() == h0.dims() && h.dtype() == h0.dtype()))
                    .then(|| Some(h0.clone())),
            }
        };
        let biases: Vec<Option<&Tensor>> = parts.iter().map(|p| p.bias()).collect();
        let bias = if biases.iter().all(|b| b.is_none()) {
            None
        } else if let Some(bs) = biases.iter().copied().collect::<Option<Vec<_>>>() {
            Some(Tensor::cat(&bs, 0)?)
        } else {
            return Ok(None);
        };
        let dense: Option<Vec<(&Tensor, bool, Option<&Tensor>)>> =
            parts.iter().map(|p| match p { QLinear::Dense { wt, w8, rot, .. } => Some((wt, *w8, rot.as_ref())), _ => None }).collect();
        if let Some(d) = dense {
            let rots: Vec<Option<&Tensor>> = d.iter().map(|(_, _, r)| *r).collect();
            if let Some(rot) = same_rot(&rots) {
                let wts: Vec<&Tensor> = d.iter().map(|(w, _, _)| *w).collect();
                return Ok(Some(QLinear::Dense { wt: Tensor::cat(&wts, 1)?, bias, w8: d.iter().any(|(_, w8, _)| *w8), rot }));
            }
            return Ok(None);
        }
        let w8a8: Option<Vec<(&Tensor, &Tensor, bool)>> =
            parts.iter().map(|p| match p { QLinear::W8A8 { w, sw, rot } => Some((w, sw, *rot)), _ => None }).collect();
        if let Some(w) = w8a8 {
            if bias.is_some() || w.iter().any(|(_, sw, rot)| *rot != w[0].2 || sw.dim(1).ok() != w[0].1.dim(1).ok()) {
                return Ok(None);
            }
            let ws: Vec<&Tensor> = w.iter().map(|(w, _, _)| *w).collect();
            let sws: Vec<&Tensor> = w.iter().map(|(_, s, _)| *s).collect();
            return Ok(Some(QLinear::W8A8 { w: Tensor::cat(&ws, 0)?, sw: Tensor::cat(&sws, 0)?, rot: w[0].2 }));
        }
        let w8t: Option<Vec<(&Tensor, &Tensor, Option<&Tensor>)>> =
            parts.iter().map(|p| match p { QLinear::W8T { qt, st, rot, .. } => Some((qt, st, rot.as_ref())), _ => None }).collect();
        if let Some(w) = w8t {
            let rots: Vec<Option<&Tensor>> = w.iter().map(|(_, _, r)| *r).collect();
            if w.iter().any(|(_, st, _)| st.dim(0).ok() != w[0].1.dim(0).ok()) {
                return Ok(None);
            }
            if let Some(rot) = same_rot(&rots) {
                let qts: Vec<&Tensor> = w.iter().map(|(q, _, _)| *q).collect();
                let sts: Vec<&Tensor> = w.iter().map(|(_, s, _)| *s).collect();
                return Ok(Some(QLinear::W8T { qt: Tensor::cat(&qts, 1)?, st: Tensor::cat(&sts, 1)?, bias, rot }));
            }
        }
        Ok(None)
    }

    fn bias(&self) -> Option<&Tensor> {
        match self {
            QLinear::Dense { bias, .. } | QLinear::W8 { bias, .. } | QLinear::W8T { bias, .. } | QLinear::W4T { bias, .. } => {
                bias.as_ref()
            }
            QLinear::W8TL { .. } | QLinear::W8A8 { .. } => None,
        }
    }

    /// `Some(rot)` for a W8A8 layer: it can take a pre-packed input (`forward_packed`), rotated or not as `rot` says.
    pub fn w8a8_rot(&self) -> Option<bool> {
        match self { QLinear::W8A8 { rot, .. } => Some(*rot), _ => None }
    }

    /// A W8A8 layer on an input already packed by `w8a8::quant` (or the fused norm / GELU packers): `lead` are the
    /// input's leading dims (the packed rows = their product); the output is (lead..., out).
    pub fn forward_packed(&self, packed: &Tensor, lead: &[usize]) -> Result<Tensor> {
        let QLinear::W8A8 { w, sw, .. } = self else { candle_core::bail!("forward_packed: not a W8A8 layer") };
        let y = crate::w8a8::gemm(packed, w, sw)?;
        let mut dims = lead.to_vec();
        dims.push(w.dim(0)?);
        y.reshape(dims)
    }

    pub fn is_w8(&self) -> bool {
        matches!(self, QLinear::W8 { .. } | QLinear::W8T { .. } | QLinear::W8TL { .. } | QLinear::W8A8 { .. })
    }

    pub fn is_w4(&self) -> bool {
        matches!(self, QLinear::W4T { .. })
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
    fake_quant(x, 0)
}

/// Symmetric int8 fake quantization of the last dimension with one scale per `group` values of each row (0 = one
/// per row). An int8 tensor-core kernel that already rescales every 128 inputs for the weights can take per-group
/// activation scales at no extra cost.
pub fn fake_quant(x: &Tensor, group: usize) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    let n = *dims.last().unwrap();
    let g = if group == 0 || n % group != 0 { n } else { group };
    let xf = x.to_dtype(DType::F32)?.reshape((x.elem_count() / g, g))?;
    let s = (xf.abs()?.max_keepdim(candle_core::D::Minus1)? / 127.0)?.maximum(1e-12)?;
    xf.broadcast_div(&s)?.round()?.clamp(-127f32, 127f32)?.broadcast_mul(&s)?.reshape(dims)?.to_dtype(x.dtype())
}

/// A8 study knobs: BRAIN_A8_GROUP (activation scale group, 0 = per token) and BRAIN_A8_SKIP_IN (comma-separated input
/// sizes whose layers keep bf16 activations, e.g. 16384 = the VLM down_proj).
fn a8_settings() -> &'static (usize, Vec<usize>) {
    static S: std::sync::OnceLock<(usize, Vec<usize>)> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let group = std::env::var("BRAIN_A8_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let skip = std::env::var("BRAIN_A8_SKIP_IN").map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
        (group, skip)
    })
}

/// `(q - 128) * scale`, scale (out, groups) applied to equal input slices; computed in f32, returned in `dtype`.
fn dequantize(q: &Tensor, scale: &Tensor, dtype: DType) -> Result<Tensor> {
    let (out_dim, in_dim) = q.dims2()?;
    let groups = scale.dim(1)?;
    let q = (q.to_dtype(DType::F32)? - 128.0)?.reshape((out_dim, groups, in_dim / groups))?;
    q.broadcast_mul(&scale.unsqueeze(2)?)?.reshape((out_dim, in_dim))?.to_dtype(dtype)
}

/// Packed 4-bit -> the 8-bit layout it came from: qt (in, out) u8 = 128 + (nibble - 8), row 2p from the low nibble of
/// packed row p, row 2p + 1 from the high one (`brain_ref.w8.pack4`). CPU; for loading and tests.
pub fn unpack_w4t(q4t: &Tensor) -> Result<Tensor> {
    let (p, cols) = q4t.dims2()?;
    let b: Vec<u8> = q4t.to_device(&candle_core::Device::Cpu)?.flatten_all()?.to_vec1()?;
    let mut q = vec![0u8; 2 * p * cols];
    for r in 0..p {
        for c in 0..cols {
            let v = b[r * cols + c];
            q[2 * r * cols + c] = 120 + (v & 0xf);
            q[(2 * r + 1) * cols + c] = 120 + (v >> 4);
        }
    }
    Tensor::from_vec(q, (2 * p, cols), q4t.device())
}

/// W^T (in, out) in `dtype` from packed 4-bit: the CUDA kernel for bf16 / f16, else via [`unpack_w4t`]. Bit-identical
/// either way to dequantizing the unpacked 8-bit weight.
fn dequantize_w4t(q4t: &Tensor, st: &Tensor, dtype: DType) -> Result<Tensor> {
    let sm80 = crate::device::device_supports_sm80_ptx(q4t.device());
    match dtype {
        DType::BF16 if sm80 => dequant_w4t_bf16(q4t, st),
        DType::F16 if sm80 => dequant_w4t_f16(q4t, st),
        DType::BF16 if !q4t.device().is_cuda() => dequant_t_bf16(&unpack_w4t(q4t)?, st),
        d => dequantize_t(&unpack_w4t(q4t)?, st, d),
    }
}

/// Single-pass parallel CPU f32 dequantize for pre-transposed W8T (`(qt - 128) * st`), avoiding 3x intermediate f32 copies.
struct W8TDequantF32;

impl CustomOp2 for W8TDequantF32 {
    fn name(&self) -> &'static str {
        "w8t-dequant-f32"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        use rayon::prelude::*;
        let (rows, cols) = l1.shape().dims2()?;
        let (groups, scols) = l2.shape().dims2()?;
        if scols != cols || groups == 0 || rows % groups != 0 || !l1.is_contiguous() || !l2.is_contiguous() {
            candle_core::bail!("w8t dequant f32: weight {:?} and scale {:?} do not fit", l1.dims(), l2.dims());
        }
        let (CpuStorage::U8(q), CpuStorage::F32(s)) = (s1, s2) else {
            candle_core::bail!("w8t dequant f32: expects u8 and f32");
        };
        let group = rows / groups;
        let q = &q[l1.start_offset()..l1.start_offset() + rows * cols];
        let s = &s[l2.start_offset()..l2.start_offset() + groups * cols];
        let mut out = vec![0f32; rows * cols];
        let rows_per_task = (65_536 / cols.max(1)).clamp(1, 64);
        out.par_chunks_mut(cols * rows_per_task)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let r_base = chunk_idx * rows_per_task;
                for (dr, dst_row) in chunk.chunks_exact_mut(cols).enumerate() {
                    let r = r_base + dr;
                    let q_row = &q[r * cols..(r + 1) * cols];
                    let s_row = &s[(r / group) * cols..(r / group + 1) * cols];
                    for ((dst, &qv), &sv) in dst_row.iter_mut().zip(q_row).zip(s_row) {
                        *dst = (qv as f32 - 128.0) * sv;
                    }
                }
            });
        Ok((CpuStorage::F32(out), Shape::from((rows, cols))))
    }
}

/// W^T (in, out) from the pre-transposed layout: `(qt - 128) * st`, st (groups, out) applied to equal row slices.
fn dequantize_t(qt: &Tensor, st: &Tensor, dtype: DType) -> Result<Tensor> {
    if qt.device().is_cpu() && dtype == DType::F32 && qt.is_contiguous() && st.is_contiguous() {
        return qt.apply_op2_no_bwd(st, &W8TDequantF32);
    }
    let (in_dim, out_dim) = qt.dims2()?;
    let groups = st.dim(0)?;
    let q = (qt.to_dtype(DType::F32)? - 128.0)?.reshape((groups, in_dim / groups, out_dim))?;
    q.broadcast_mul(&st.unsqueeze(1)?)?.reshape((in_dim, out_dim))?.to_dtype(dtype)
}

impl QLinear {
    /// x @ Wᵀ (with the input rotation and the A8 study applied), and the bias still to add.
    fn matmul(&self, x: &Tensor) -> Result<(Tensor, Option<&Tensor>)> {
        let (wt, bias) = match self {
            QLinear::W8TL { w, sc } => {
                // The dequantize happens inside the matmul (kernels/w8tl.cu); no bias on these layers.
                let (in_dim, out_dim) = w.dims2()?;
                let mut out_dims = x.dims().to_vec();
                *out_dims.last_mut().unwrap() = out_dim;
                let y = crate::w8tl::matmul(&x.reshape((x.elem_count() / in_dim, in_dim))?, w, sc)?;
                return Ok((y.reshape(out_dims)?, None));
            }
            QLinear::W8A8 { w, sw, rot } => {
                // Rotation + int8 quantization in one pass, then the int8 tensor-core GEMM (w8a8.rs); no bias on these layers.
                let (out_dim, in_dim) = w.dims2()?;
                let mut out_dims = x.dims().to_vec();
                *out_dims.last_mut().unwrap() = out_dim;
                let packed = crate::w8a8::quant(&x.reshape((x.elem_count() / in_dim, in_dim))?, *rot)?;
                let y = crate::w8a8::gemm(&packed, w, sw)?;
                return Ok((y.reshape(out_dims)?, None));
            }
            QLinear::Dense { wt, bias, .. } => (wt.to_dtype(x.dtype())?, bias),
            QLinear::W8 { q, scale, bias } => {
                let wt = if x.dtype() == DType::BF16 && (!x.device().is_cuda() || crate::device::device_supports_sm80_ptx(x.device())) {
                    dequant_bf16_t(q, scale)?
                } else {
                    dequantize(q, scale, x.dtype())?.t()?.contiguous()?
                };
                (wt, bias)
            }
            QLinear::W8T { qt, st, bias, rot: None }
                if x.dtype() == DType::BF16 && crate::device::device_supports_sm80_ptx(x.device()) && w8_gemm_fits(qt, st)? =>
            {
                // Fused: the int8 tile is dequantized in shared memory inside the matmul (kernels/w8_gemm.cu).
                let (in_dim, out_dim) = qt.dims2()?;
                let mut out_dims = x.dims().to_vec();
                *out_dims.last_mut().unwrap() = out_dim;
                let y = w8_gemm_bf16(&x.reshape((x.elem_count() / in_dim, in_dim))?.contiguous()?, qt, st)?;
                return Ok((y.reshape(out_dims)?, bias.as_ref()));
            }
            QLinear::W8T { qt, st, bias, .. } => {
                let sm80 = crate::device::device_supports_sm80_ptx(x.device());
                let wt = match x.dtype() {
                    DType::BF16 if !x.device().is_cuda() || sm80 => dequant_t_bf16(qt, st)?,
                    DType::F16 if sm80 => dequant_t_f16(qt, st)?,
                    d => dequantize_t(qt, st, d)?,
                };
                (wt, bias)
            }
            QLinear::W4T { q4t, st, bias } => (dequantize_w4t(q4t, st, x.dtype())?, bias),
        };
        let w8 = matches!(self, QLinear::W8 { .. } | QLinear::W8T { .. } | QLinear::W8TL { .. } | QLinear::W8A8 { .. } | QLinear::Dense { w8: true, .. });
        let rotated;
        let x = match self {
            QLinear::W8T { rot: Some(h), .. } | QLinear::Dense { rot: Some(h), .. } => {
                rotated = rotate(x, h)?;
                &rotated
            }
            _ => x,
        };
        let a8;
        let (group, skip) = a8_settings();
        let in_dim = *x.dims().last().unwrap();
        let x = if w8 && A8.load(std::sync::atomic::Ordering::Relaxed) && !skip.contains(&in_dim) {
            a8 = fake_quant(x, *group)?;
            &a8
        } else {
            x
        };
        let dims = x.dims().to_vec();
        let (in_dim, out_dim) = wt.dims2()?;
        let rows = x.elem_count() / in_dim;
        let mut out_dims = dims.clone();
        *out_dims.last_mut().unwrap() = out_dim;
        let x2 = x.reshape((rows, in_dim))?;
        let y = if crate::ltune::enabled() && crate::fused::half16(&x2) && x2.dtype() == wt.dtype() {
            crate::ltune::linear(&x2, &wt, None, None, false)?
        } else {
            x2.matmul(&wt)?
        };
        Ok((y.reshape(out_dims)?, bias.as_ref()))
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
    /// The tuned cuBLASLt path (`ltune`) for dense layers with a bias: matmul, bias and GELU / residual in one call.
    fn ltune_forward(&self, x: &Tensor, epi: &Epilogue) -> Result<Option<Tensor>> {
        let QLinear::Dense { wt, bias: Some(b), rot: None, .. } = self else { return Ok(None) };
        let epi_on = std::env::var("BRAIN_LTUNE_EPI").map_or(true, |v| v != "0");
        if !(epi_on && crate::ltune::enabled() && crate::fused::half16(x) && wt.dtype() == x.dtype() && b.dtype() == x.dtype()) {
            return Ok(None);
        }
        if A8.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(None);
        }
        let (in_dim, out_dim) = wt.dims2()?;
        let rows = x.elem_count() / in_dim;
        let mut out_dims = x.dims().to_vec();
        *out_dims.last_mut().unwrap() = out_dim;
        let x2 = x.reshape((rows, in_dim))?;
        let y = match epi {
            Epilogue::Gelu => crate::ltune::linear(&x2, wt, Some(b), None, true)?,
            Epilogue::Residual(r) => crate::ltune::linear(&x2, wt, Some(b), Some(&r.reshape((rows, out_dim))?), false)?,
        };
        Ok(Some(y.reshape(out_dims)?))
    }

    pub fn forward_epilogue(&self, x: &Tensor, epi: Epilogue) -> Result<Tensor> {
        let lt_epi = match &epi {
            Epilogue::Gelu => crate::lt::Epi::BiasGelu,
            Epilogue::Residual(r) => crate::lt::Epi::BiasResidual(r),
        };
        if let Some(y) = self.lt_forward(x, lt_epi)? {
            return Ok(y);
        }
        if let Some(y) = self.ltune_forward(x, &epi)? {
            return Ok(y);
        }
        let (y, bias) = self.matmul(x)?;
        let fused = crate::fused::half16(&y) && bias.is_some_and(|b| b.dtype() == y.dtype() && b.elem_count() % 2 == 0);
        match (epi, bias) {
            (Epilogue::Gelu, Some(b)) if fused => crate::fused::bias_act_bf16(&y.contiguous()?, b, true),
            (Epilogue::Residual(r), Some(b)) if fused && r.dtype() == y.dtype() => {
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

    /// The cuBLASLt path (`lt`) for 8-bit layers with a bias in bf16 on CUDA: bias, GELU and residual inside the
    /// matmul. None when it does not apply (no bias, rotation, the A8 study, the fused W8 GEMM, or `BRAIN_LT` unset).
    fn lt_forward(&self, x: &Tensor, epi: crate::lt::Epi) -> Result<Option<Tensor>> {
        let QLinear::W8T { qt, st, bias: Some(b), rot: None } = self else { return Ok(None) };
        let applies = x.dtype() == DType::BF16 && b.dtype() == DType::BF16 && x.device().is_cuda() && crate::lt::enabled();
        if !applies || A8.load(std::sync::atomic::Ordering::Relaxed) || w8_gemm_fits(qt, st)? {
            return Ok(None);
        }
        let (in_dim, out_dim) = qt.dims2()?;
        let mut out_dims = x.dims().to_vec();
        *out_dims.last_mut().unwrap() = out_dim;
        let x = x.reshape((x.elem_count() / in_dim, in_dim))?.contiguous()?;
        Ok(Some(crate::lt::linear_bf16(&x, &dequant_t_bf16(qt, st)?, b, epi)?.reshape(out_dims)?))
    }
}

impl Module for QLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if let Some(y) = self.lt_forward(x, crate::lt::Epi::Bias)? {
            return Ok(y);
        }
        let (y, bias) = self.matmul(x)?;
        match bias {
            Some(b) if crate::fused::half16(&y) && b.dtype() == y.dtype() && b.elem_count() % 2 == 0 => {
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
    qt.apply_op2_no_bwd(st, &W8TDequant { f16: false })
}

/// [`dequant_t_bf16`] rounding to f16 instead (`w8t_dequant_f16`), for the f16 path (CUDA only).
pub fn dequant_t_f16(qt: &Tensor, st: &Tensor) -> Result<Tensor> {
    qt.apply_op2_no_bwd(st, &W8TDequant { f16: true })
}

struct W8TDequant {
    f16: bool,
}

/// (rows, cols, group) for a (rows, cols) u8 weight and a (rows / group, cols) f32 scale, both contiguous.
fn dims_t(l1: &Layout, l2: &Layout) -> Result<(usize, usize, usize)> {
    let (rows, cols) = l1.shape().dims2()?;
    let (groups, scols) = l2.shape().dims2()?;
    if rows == 0 || cols == 0 || scols != cols || groups == 0 || rows % groups != 0 || cols % 8 != 0 {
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
        if self.f16 {
            candle_core::bail!("w8t dequant to f16: CUDA only");
        }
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
        if self.f16 {
            self.cuda::<half::f16>(s1, l1, s2, l2)
        } else {
            self.cuda::<half::bf16>(s1, l1, s2, l2)
        }
    }
}

#[cfg(feature = "cuda")]
impl W8TDequant {
    fn cuda<T: crate::fused::Half16>(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let (rows, cols, group) = dims_t(l1, l2)?;
        if l1.start_offset() % 8 != 0 || l2.start_offset() % 4 != 0 {
            candle_core::bail!(
                "w8t dequant: qt/st start_offset ({}, {}) must be (8, 4)-element aligned",
                l1.start_offset(),
                l2.start_offset()
            );
        }
        let dev = &s1.device;
        let q = s1.as_cuda_slice::<u8>()?.slice(l1.start_offset()..);
        let s = s2.as_cuda_slice::<f32>()?.slice(l2.start_offset()..);
        // SAFETY: every element is written by the kernel before anyone reads it.
        let out = unsafe { dev.alloc::<T>(rows * cols)? };
        // 16 weights per thread when cols allow (every pi0.5 layer), else 8.
        let w16 = cols % 16 == 0 && l1.start_offset() % 16 == 0 && l2.start_offset() % 4 == 0;
        let name = format!("{}{}", if w16 { "w8t_dequant16" } else { "w8t_dequant" }, T::SFX);
        let func = dev.get_or_load_custom_func(&name, "brain_w8_dequant", W8_PTX)?;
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

/// Packed 4-bit -> W^T (in, out) bf16 on CUDA (`w4t_dequant_bf16`): one pass, half the bytes read of W8T.
pub fn dequant_w4t_bf16(q4t: &Tensor, st: &Tensor) -> Result<Tensor> {
    q4t.apply_op2_no_bwd(st, &W4TDequant { f16: false })
}

/// [`dequant_w4t_bf16`] rounding to f16 (`w4t_dequant_f16`).
pub fn dequant_w4t_f16(q4t: &Tensor, st: &Tensor) -> Result<Tensor> {
    q4t.apply_op2_no_bwd(st, &W4TDequant { f16: true })
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct W4TDequant {
    f16: bool,
}

impl CustomOp2 for W4TDequant {
    fn name(&self) -> &'static str {
        "w4t-dequant"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("w4t dequant kernel: CUDA only (the CPU path unpacks to 8-bit, see dequantize_w4t)")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        if self.f16 {
            self.cuda::<half::f16>(s1, l1, s2, l2)
        } else {
            self.cuda::<half::bf16>(s1, l1, s2, l2)
        }
    }
}

#[cfg(feature = "cuda")]
impl W4TDequant {
    fn cuda<T: crate::fused::Half16>(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let (p, cols) = l1.shape().dims2()?;
        let (groups, scols) = l2.shape().dims2()?;
        let rows = 2 * p;
        if p == 0 || cols == 0 || scols != cols || groups == 0 || rows % groups != 0 || (rows / groups) % 2 != 0 || cols % 16 != 0 {
            candle_core::bail!("w4t dequant: weight {:?} and scale {:?} do not fit", l1.dims(), l2.dims());
        }
        if !l1.is_contiguous() || !l2.is_contiguous() || l1.start_offset() % 16 != 0 || l2.start_offset() % 4 != 0 {
            candle_core::bail!("w4t dequant: inputs must be contiguous and aligned");
        }
        let dev = &s1.device;
        let q = s1.as_cuda_slice::<u8>()?.slice(l1.start_offset()..);
        let s = s2.as_cuda_slice::<f32>()?.slice(l2.start_offset()..);
        // SAFETY: every element is written by the kernel before anyone reads it.
        let out = unsafe { dev.alloc::<T>(rows * cols)? };
        let func = dev.get_or_load_custom_func(&format!("w4t_dequant{}", T::SFX), "brain_w8_dequant", W8_PTX)?;
        let (r, c, g) = (rows as u32, cols as u32, (rows / groups) as u32);
        let mut b = func.builder();
        b.arg(&q).arg(&s).arg(&out).arg(&r).arg(&c).arg(&g);
        let cfg = LaunchConfig { grid_dim: ((c / 16).div_ceil(256), r / 2, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: argument types and order match the kernel signature.
        unsafe { b.launch(cfg) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from((rows, cols))))
    }
}

/// Whether the fused W8 GEMM handles these weights (N % 128, K % 32, group % 32) and is not switched off
/// (opt-in with BRAIN_W8_GEMM=1, or =2 for version 2).
fn w8_gemm_fits(qt: &Tensor, st: &Tensor) -> Result<bool> {
    let (k, n) = qt.dims2()?;
    let group = k / st.dim(0)?;
    // Off by default: the first version is slower than dequantize + cuBLAS on the Orin (prefix 698 -> 886 ms).
    let on = std::env::var("BRAIN_W8_GEMM").is_ok_and(|v| ["1", "2", "3"].contains(&v.as_str()));
    Ok(on && cfg!(feature = "cuda") && n % 128 == 0 && k % 32 == 0 && group % 32 == 0)
}

/// x (M, K) bf16 @ W (K, N) with W given as qt (K, N) u8 + st (K / group, N) f32: the fused kernel on CUDA; on the CPU
/// the same math (dequantize in f32, multiply in f32, round once). f32 accumulation in both.
pub fn w8_gemm_bf16(x: &Tensor, qt: &Tensor, st: &Tensor) -> Result<Tensor> {
    x.apply_op3_no_bwd(qt, st, &W8Gemm)
}

struct W8Gemm;

impl candle_core::CustomOp3 for W8Gemm {
    fn name(&self) -> &'static str {
        "w8-gemm-bf16"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout, s3: &CpuStorage, l3: &Layout) -> Result<(CpuStorage, Shape)> {
        let (m, k) = l1.shape().dims2()?;
        let (k2, n) = l2.shape().dims2()?;
        let (CpuStorage::BF16(x), CpuStorage::U8(q), CpuStorage::F32(s)) = (s1, s2, s3) else { candle_core::bail!("w8 gemm: expects bf16, u8, f32") };
        if k2 != k || !l1.is_contiguous() || !l2.is_contiguous() || !l3.is_contiguous() {
            candle_core::bail!("w8 gemm: x {:?} qt {:?}", l1.dims(), l2.dims());
        }
        let (x, q, s) = (&x[l1.start_offset()..], &q[l2.start_offset()..], &s[l3.start_offset()..]);
        let group = k / l3.shape().dims2()?.0;
        let mut out = vec![half::bf16::ZERO; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0f32;
                for kk in 0..k {
                    let w = half::bf16::from_f32((q[kk * n + j] as f32 - 128.0) * s[(kk / group) * n + j]).to_f32();
                    acc += x[i * k + kk].to_f32() * w;
                }
                out[i * n + j] = half::bf16::from_f32(acc);
            }
        }
        Ok((CpuStorage::BF16(out), Shape::from((m, n))))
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
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let (m, k) = l1.shape().dims2()?;
        let (k2, n) = l2.shape().dims2()?;
        let (sgroups, sn) = l3.shape().dims2()?;
        if m == 0 || k == 0 || n == 0 || sgroups == 0 || sn != n || k % sgroups != 0 {
            candle_core::bail!("w8 gemm: x {:?} qt {:?} st {:?}", l1.dims(), l2.dims(), l3.dims());
        }
        let group = k / sgroups;
        if k2 != k
            || n % 128 != 0
            || k % 32 != 0
            || group % 32 != 0
            || !l1.is_contiguous()
            || !l2.is_contiguous()
            || !l3.is_contiguous()
            || l1.start_offset() % 8 != 0
            || l2.start_offset() % 16 != 0
            || l3.start_offset() % 4 != 0
        {
            candle_core::bail!(
                "w8 gemm: x {:?} qt {:?} st {:?} offsets ({}, {}, {})",
                l1.dims(),
                l2.dims(),
                l3.dims(),
                l1.start_offset(),
                l2.start_offset(),
                l3.start_offset()
            );
        }
        let dev = &s1.device;
        let x = s1.as_cuda_slice::<half::bf16>()?.slice(l1.start_offset()..);
        let q = s2.as_cuda_slice::<u8>()?.slice(l2.start_offset()..);
        let s = s3.as_cuda_slice::<f32>()?.slice(l3.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<half::bf16>(m * n)? };
        // BRAIN_W8_GEMM=2 / 3: versions 2 and 3 (weights to mma fragments in registers, 3-stage loads; w8_gemm.cu)
        let name = match std::env::var("BRAIN_W8_GEMM").as_deref() {
            Ok("2") => "w8_gemm2_bf16",
            Ok("3") => "w8_gemm3_bf16",
            _ => "w8_gemm_bf16",
        };
        let func = dev.get_or_load_custom_func(name, "brain_w8_gemm", W8_GEMM_PTX)?;
        let (mm, nn, kk, g) = (m as u32, n as u32, k as u32, group as u32);
        let mut b = func.builder();
        b.arg(&x).arg(&q).arg(&s).arg(&out).arg(&mm).arg(&nn).arg(&kk).arg(&g);
        let cfg = LaunchConfig { grid_dim: (nn / 128, mm.div_ceil(128), 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: argument types and order match the kernel signature.
        unsafe { b.launch(cfg) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from((m, n))))
    }
}

#[cfg(feature = "cuda")]
const W8_GEMM_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/w8_gemm.ptx"));

#[cfg(feature = "cuda")]
const W8_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/w8_dequant.ptx"));

/// (rows, cols, group) for a (rows, cols) u8 weight and a (rows, groups) f32 scale, both contiguous.
fn dims(l1: &Layout, l2: &Layout) -> Result<(usize, usize, usize)> {
    let (rows, cols) = l1.shape().dims2()?;
    let (srows, groups) = l2.shape().dims2()?;
    if rows == 0 || cols == 0 || srows != rows || groups == 0 || cols % groups != 0 || (cols / groups) % 4 != 0 {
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
        if l1.start_offset() % 4 != 0 {
            candle_core::bail!("w8 dequant: q start_offset ({}) must be 4-byte aligned", l1.start_offset());
        }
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
