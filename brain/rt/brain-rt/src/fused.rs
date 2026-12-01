//! Fused bf16 kernels (`kernels/fused.cu`) with CPU twins: RMSNorm and gelu_tanh(gate) * up (f32 math, one rounding),
//! and linear-layer epilogues (bias + gelu, bias + residual) that reproduce candle's bf16 arithmetic bit for bit.

use candle_core::{CpuStorage, CustomOp2, CustomOp3, Layout, Result, Shape, Tensor};
use half::bf16;

#[cfg(feature = "cuda")]
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/fused.ptx"));

/// Whether the fused kernels take this tensor: bf16 on CPU, or bf16/f16 on an Ampere+ (`sm_80+`) CUDA GPU.
pub fn half16(t: impl AsRef<Tensor>) -> bool {
    let t = t.as_ref();
    if t.device().is_cuda() {
        crate::device::device_supports_sm80_ptx(t.device()) && matches!(t.dtype(), candle_core::DType::BF16 | candle_core::DType::F16)
    } else {
        t.dtype() == candle_core::DType::BF16
    }
}

/// The 16-bit element types the CUDA kernels are built for (`<kernel>_bf16`, `<kernel>_f16`).
#[cfg(feature = "cuda")]
pub trait Half16: candle_core::cuda_backend::CudaDType + candle_core::cuda_backend::cudarc::driver::DeviceRepr {
    const SFX: &'static str;
}
#[cfg(feature = "cuda")]
impl Half16 for bf16 {
    const SFX: &'static str = "_bf16";
}
#[cfg(feature = "cuda")]
impl Half16 for half::f16 {
    const SFX: &'static str = "_f16";
}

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
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<bf16>(s1, l1, s2, l2),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1, s2, l2),
            d => candle_core::bail!("{}: bf16 or f16 only, got {d:?}", self.name()),
        }
    }
}

#[cfg(feature = "cuda")]
impl RmsNorm {
    fn cuda<T: Half16>(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let cols = l2.shape().elem_count();
        if cols == 0 || !l1.is_contiguous() || !l2.is_contiguous() || l1.dims().last() != Some(&cols) {
            candle_core::bail!("rmsnorm: x {:?} vs w {:?} (contiguous bf16 required)", l1.dims(), l2.dims());
        }
        let rows = l1.shape().elem_count() / cols;
        if rows == 0 {
            candle_core::bail!("rmsnorm: empty x {:?}", l1.dims());
        }
        let dev = &s1.device;
        let x = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        let w = s2.as_cuda_slice::<T>()?.slice(l2.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<T>(rows * cols)? };
        let func = dev.get_or_load_custom_func(&format!("rmsnorm{}", T::SFX), "brain_fused", PTX)?;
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
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<bf16>(s1, l1, s2, l2),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1, s2, l2),
            d => candle_core::bail!("{}: bf16 or f16 only, got {d:?}", self.name()),
        }
    }
}

#[cfg(feature = "cuda")]
impl GeGlu {
    fn cuda<T: Half16>(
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
        if n == 0 {
            candle_core::bail!("geglu: empty input {:?}", l1.dims());
        }
        let dev = &s1.device;
        let g = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        let u = s2.as_cuda_slice::<T>()?.slice(l2.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<T>(n)? };
        // 16-byte vector path when the sizes and offsets allow it (always, for Gemma's MLP); same math either way.
        let vec8 = n % 8 == 0 && l1.start_offset() % 8 == 0 && l2.start_offset() % 8 == 0;
        let func = dev.get_or_load_custom_func(&format!("{}{}", if vec8 { "geglu8" } else { "geglu" }, T::SFX), "brain_fused", PTX)?;
        let n64 = if vec8 { (n / 8) as u64 } else { n as u64 };
        let mut b = func.builder();
        b.arg(&g).arg(&u).arg(&out).arg(&n64);
        // SAFETY: argument types and order match the kernel signature (uint4 = 8 bf16 for geglu8_bf16).
        unsafe { b.launch(LaunchConfig::for_num_elems(n64 as u32)) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), l1.shape().clone()))
    }
}

/// `gelu_tanh(gate) * up` on one fused projection y (..., 2 * cols) = [gate | up]: out (..., cols). CUDA, bf16 or
/// f16, contiguous, cols a multiple of 8 (Gemma's MLP).
pub fn geglu_split(y: &Tensor) -> Result<Tensor> {
    y.contiguous()?.apply_op1_no_bwd(&GegluSplit)
}

struct GegluSplit;

impl candle_core::CustomOp1 for GegluSplit {
    fn name(&self) -> &'static str {
        "brain-geglu-split"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("geglu_split: CUDA only")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, s1: &candle_core::CudaStorage, l1: &Layout) -> Result<(candle_core::CudaStorage, Shape)> {
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<bf16>(s1, l1),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1),
            d => candle_core::bail!("geglu_split: bf16 or f16 only, got {d:?}"),
        }
    }
}

#[cfg(feature = "cuda")]
impl GegluSplit {
    fn cuda<T: Half16>(&self, s1: &candle_core::CudaStorage, l1: &Layout) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let two = *l1.dims().last().unwrap_or(&0);
        let cols = two / 2;
        if cols == 0 || !l1.is_contiguous() || two % 16 != 0 || l1.start_offset() % 8 != 0 {
            candle_core::bail!("geglu_split: y {:?} (contiguous, last dim a multiple of 16)", l1.dims());
        }
        let rows = l1.shape().elem_count() / two;
        if rows == 0 {
            candle_core::bail!("geglu_split: empty y {:?}", l1.dims());
        }
        let dev = &s1.device;
        let y = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<T>(rows * cols)? };
        let func = dev.get_or_load_custom_func(&format!("geglu_split8{}", T::SFX), "brain_fused", PTX)?;
        let (n8, c8) = ((rows * cols / 8) as u64, (cols / 8) as u32);
        let mut b = func.builder();
        b.arg(&y).arg(&out).arg(&n8).arg(&c8);
        // SAFETY: argument types and order match the kernel signature (uint4 = 8 elements).
        unsafe { b.launch(LaunchConfig::for_num_elems(n8 as u32)) }.w()?;
        let mut dims = l1.dims().to_vec();
        *dims.last_mut().unwrap() = cols;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from(dims)))
    }
}

/// Rotary embedding fused with the head transpose: x (B,H,T,D) bf16, any strides; cos/sin (B,T,D) f32.
/// Returns contiguous (B,H,T,D) bf16.
pub fn rope_bf16(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    x.apply_op3_no_bwd(&cos.contiguous()?, &sin.contiguous()?, &RopeOp { token_major: false })
}

/// [`rope_bf16`] writing (B,T,H,D) contiguous instead of (B,H,T,D) (x is still the (B,H,T,D) view).
pub fn rope_bf16_token_major(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    x.apply_op3_no_bwd(&cos.contiguous()?, &sin.contiguous()?, &RopeOp { token_major: true })
}

/// softmax(raw * scale + (mask ? 0 : MASK_VALUE)) per row, f32 math. raw (B, H*T, S) bf16 = q @ k^T with the H query
/// heads stacked (one KV head); mask (B, T, S) f32 0/1.
pub fn masked_softmax_bf16(raw: &Tensor, mask: &Tensor, scale: f64, heads: usize) -> Result<Tensor> {
    raw.apply_op2_no_bwd(&mask.to_dtype(candle_core::DType::F32)?.contiguous()?, &MaskedSoftmax { scale: scale as f32, heads, token_major: false })
}

/// [`masked_softmax_bf16`] for rows in token-major order (row = t * H + h).
pub fn masked_softmax_bf16_token_major(raw: &Tensor, mask: &Tensor, scale: f64, heads: usize) -> Result<Tensor> {
    raw.apply_op2_no_bwd(&mask.to_dtype(candle_core::DType::F32)?.contiguous()?, &MaskedSoftmax { scale: scale as f32, heads, token_major: true })
}

fn f32s<'a>(s: &'a CpuStorage, l: &Layout, what: &str) -> Result<&'a [f32]> {
    match s {
        CpuStorage::F32(v) if l.is_contiguous() => Ok(&v[l.start_offset()..l.start_offset() + l.shape().elem_count()]),
        _ => candle_core::bail!("{what}: expects contiguous f32"),
    }
}

struct RopeOp {
    token_major: bool,
}

impl CustomOp3 for RopeOp {
    fn name(&self) -> &'static str {
        "brain-rope-bf16"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let CpuStorage::BF16(x) = s1 else { candle_core::bail!("rope: x must be bf16") };
        let (cos, sin) = (f32s(s2, l2, "rope cos")?, f32s(s3, l3, "rope sin")?);
        let (b, h, t, d) = l1.shape().dims4()?;
        let st = l1.stride();
        let half = d / 2;
        let mut out = Vec::with_capacity(b * h * t * d);
        let order: Vec<(usize, usize, usize, usize)> = if self.token_major {
            (0..b).flat_map(|bi| (0..t).flat_map(move |ti| (0..h).flat_map(move |hi| (0..d).map(move |di| (bi, hi, ti, di))))).collect()
        } else {
            (0..b).flat_map(|bi| (0..h).flat_map(move |hi| (0..t).flat_map(move |ti| (0..d).map(move |di| (bi, hi, ti, di))))).collect()
        };
        for (bi, hi, ti, di) in order {
            let base = l1.start_offset() + bi * st[0] + hi * st[1] + ti * st[2];
            let xi = x[base + di * st[3]].to_f32();
            let xr = if di < half { -x[base + (di + half) * st[3]].to_f32() } else { x[base + (di - half) * st[3]].to_f32() };
            let cs = (bi * t + ti) * d + di;
            out.push(bf16::from_f32(xi * cos[cs] + xr * sin[cs]));
        }
        let shape = if self.token_major { Shape::from((b, t, h, d)) } else { Shape::from((b, h, t, d)) };
        Ok((CpuStorage::BF16(out), shape))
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
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<bf16>(s1, l1, s2, l2, s3, l3),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1, s2, l2, s3, l3),
            d => candle_core::bail!("{}: bf16 or f16 only, got {d:?}", self.name()),
        }
    }
}

#[cfg(feature = "cuda")]
impl RopeOp {
    fn cuda<T: Half16>(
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
        let (b, h, t, d) = l1.shape().dims4()?;
        let st: Vec<i64> = l1.stride().iter().map(|&s| s as i64).collect();
        let dev = &s1.device;
        let x = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        let cos = s2.as_cuda_slice::<f32>()?.slice(l2.start_offset()..);
        let sin = s3.as_cuda_slice::<f32>()?.slice(l3.start_offset()..);
        let n = b * h * t * d;
        if n == 0 || d == 0 || d > 1024 || d % 2 != 0 || !l2.is_contiguous() || !l3.is_contiguous() {
            candle_core::bail!("rope: invalid shape {:?} or head dim {d}", l1.dims());
        }
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<T>(n)? };
        let (bb, hh, tt, dd) = (b as u32, h as u32, t as u32, d as u32);
        let tm = self.token_major as u32;
        // 8 elements per thread when the rows are contiguous and 16-byte aligned (always for the projections);
        // the one-element kernel otherwise. Same arithmetic, bit-identical.
        let vec8 = d % 16 == 0
            && st[3] == 1
            && st[..3].iter().all(|s| s % 8 == 0)
            && l1.start_offset() % 8 == 0
            && l2.start_offset() % 4 == 0
            && l3.start_offset() % 4 == 0
            && std::env::var_os("BRAIN_ROPE1").is_none();
        if vec8 {
            let func = dev.get_or_load_custom_func(&format!("rope8{}", T::SFX), "brain_fused", PTX)?;
            let mut bl = func.builder();
            bl.arg(&x).arg(&cos).arg(&sin).arg(&out).arg(&bb).arg(&hh).arg(&tt).arg(&dd);
            bl.arg(&st[0]).arg(&st[1]).arg(&st[2]).arg(&tm);
            let threads = (n / 8) as u32;
            // SAFETY: argument types and order match the kernel signature.
            let cfg = LaunchConfig { grid_dim: (threads.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { bl.launch(cfg) }.w()?;
        } else {
            let func = dev.get_or_load_custom_func(&format!("rope{}", T::SFX), "brain_fused", PTX)?;
            let mut bl = func.builder();
            bl.arg(&x).arg(&cos).arg(&sin).arg(&out).arg(&bb).arg(&hh).arg(&tt).arg(&dd);
            bl.arg(&st[0]).arg(&st[1]).arg(&st[2]).arg(&st[3]).arg(&tm);
            // SAFETY: argument types and order match the kernel signature.
            // One block per output row, one thread per element of it (see the kernel).
            let cfg = LaunchConfig { grid_dim: ((b * h * t) as u32, 1, 1), block_dim: (dd, 1, 1), shared_mem_bytes: 0 };
            unsafe { bl.launch(cfg) }.w()?;
        }
        let shape = if self.token_major { Shape::from((b, t, h, d)) } else { Shape::from((b, h, t, d)) };
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), shape))
    }
}

struct MaskedSoftmax {
    scale: f32,
    heads: usize,
    token_major: bool,
}

impl MaskedSoftmax {
    fn dims(&self, l1: &Layout, l2: &Layout) -> Result<(usize, usize, usize, usize)> {
        let (b, ht, s) = l1.shape().dims3()?;
        let (mb, t, ms) = l2.shape().dims3()?;
        if !l1.is_contiguous() || mb != b || ms != s || t * self.heads != ht {
            candle_core::bail!("masked softmax: raw {:?} vs mask {:?} with {} heads", l1.dims(), l2.dims(), self.heads);
        }
        Ok((b, self.heads, t, s))
    }
}

impl CustomOp2 for MaskedSoftmax {
    fn name(&self) -> &'static str {
        "brain-masked-softmax-bf16"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let (_, h, t, s) = self.dims(l1, l2)?;
        let (raw, mask) = (bf16s(s1, l1, "softmax raw")?, f32s(s2, l2, "softmax mask")?);
        let mv = crate::gemma::MASK_VALUE as f32;
        let mut out = Vec::with_capacity(raw.len());
        for (row, r) in raw.chunks(s).enumerate() {
            let ti = if self.token_major { (row % (h * t)) / h } else { (row % (h * t)) % t };
            let bi = row / (h * t);
            let m = &mask[(bi * t + ti) * s..(bi * t + ti + 1) * s];
            let v: Vec<f32> = r.iter().zip(m).map(|(x, m)| x.to_f32() * self.scale + if *m > 0.5 { 0.0 } else { mv }).collect();
            let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = v.iter().map(|x| (x - mx).exp()).sum();
            out.extend(v.iter().map(|x| bf16::from_f32((x - mx).exp() / sum)));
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
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<bf16>(s1, l1, s2, l2),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1, s2, l2),
            d => candle_core::bail!("{}: bf16 or f16 only, got {d:?}", self.name()),
        }
    }
}

#[cfg(feature = "cuda")]
impl MaskedSoftmax {
    fn cuda<T: Half16>(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let (b, h, t, s) = self.dims(l1, l2)?;
        if b * h * t == 0 || s == 0 || !l2.is_contiguous() {
            candle_core::bail!("masked softmax: empty or non-contiguous input {:?} / {:?}", l1.dims(), l2.dims());
        }
        let dev = &s1.device;
        let raw = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        let mask = s2.as_cuda_slice::<f32>()?.slice(l2.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<T>(b * h * t * s)? };
        let func = dev.get_or_load_custom_func(&format!("masked_softmax{}", T::SFX), "brain_fused", PTX)?;
        let (hh, tt, ss, scale, mv) = (h as u32, t as u32, s as u32, self.scale, crate::gemma::MASK_VALUE as f32);
        let mut bl = func.builder();
        let tm = self.token_major as u32;
        bl.arg(&raw).arg(&mask).arg(&out).arg(&hh).arg(&tt).arg(&ss).arg(&scale).arg(&mv).arg(&tm);
        let cfg = LaunchConfig { grid_dim: ((b * h * t) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: argument types and order match the kernel signature.
        unsafe { bl.launch(cfg) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), l1.shape().clone()))
    }
}

/// `y + bias` (bias broadcast over rows), then candle's tanh gelu if `gelu`: bit-identical to
/// `y.broadcast_add(bias)?` / `.gelu()?` in bf16. y (.., cols) and bias (cols) bf16, contiguous, cols even.
pub fn bias_act_bf16(y: &Tensor, bias: &Tensor, gelu: bool) -> Result<Tensor> {
    y.apply_op2_no_bwd(bias, &BiasAct { gelu })
}

/// `res + (y + bias)`: bit-identical to `res + y.broadcast_add(bias)?` in bf16. All contiguous, same shape for y, res.
pub fn bias_residual_bf16(y: &Tensor, bias: &Tensor, res: &Tensor) -> Result<Tensor> {
    y.apply_op3_no_bwd(bias, res, &BiasResidual)
}

/// bf16 a + b as the GPU computes it (__hadd: exact sum rounded to nearest even).
fn add_rne(a: bf16, b: bf16) -> bf16 {
    bf16::from_f32(a.to_f32() + b.to_f32())
}

fn mul_rne(a: bf16, b: bf16) -> bf16 {
    bf16::from_f32(a.to_f32() * b.to_f32())
}

/// candle's CUDA `gelu_fwd::<bf16>`: every intermediate rounded to bf16, tanh in f32.
fn gelu_candle(x: bf16) -> bf16 {
    let x_cube = mul_rne(mul_rne(x, x), x);
    let alpha = add_rne(x, mul_rne(bf16::from_f64(0.044715), x_cube));
    let k = bf16::from_f64(std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2);
    let t = bf16::from_f32(mul_rne(k, alpha).to_f32().tanh());
    mul_rne(mul_rne(bf16::from_f64(0.5), x), add_rne(bf16::from_f64(1.0), t))
}

fn epilogue_dims(ly: &Layout, lb: &Layout) -> Result<(usize, usize)> {
    let cols = lb.shape().elem_count();
    if cols == 0 || cols % 2 != 0 || ly.dims().last() != Some(&cols) || !ly.is_contiguous() || !lb.is_contiguous() {
        candle_core::bail!("bias epilogue: y {:?} vs bias {:?} (contiguous bf16, even cols)", ly.dims(), lb.dims());
    }
    Ok((ly.shape().elem_count(), cols))
}

struct BiasAct {
    gelu: bool,
}

impl CustomOp2 for BiasAct {
    fn name(&self) -> &'static str {
        "brain-bias-act-bf16"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let (n, cols) = epilogue_dims(l1, l2)?;
        let (y, b) = (bf16s(s1, l1, "bias y")?, bf16s(s2, l2, "bias")?);
        let out = (0..n)
            .map(|i| {
                let t = add_rne(y[i], b[i % cols]);
                if self.gelu { gelu_candle(t) } else { t }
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
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<bf16>(s1, l1, s2, l2),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1, s2, l2),
            d => candle_core::bail!("{}: bf16 or f16 only, got {d:?}", self.name()),
        }
    }
}

#[cfg(feature = "cuda")]
impl BiasAct {
    fn cuda<T: Half16>(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let (n, cols) = epilogue_dims(l1, l2)?;
        if n == 0 || l1.start_offset() % 2 != 0 || l2.start_offset() % 2 != 0 {
            candle_core::bail!("bias_act: empty or misaligned inputs {:?} / {:?}", l1.dims(), l2.dims());
        }
        let dev = &s1.device;
        let y = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        let b = s2.as_cuda_slice::<T>()?.slice(l2.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<T>(n)? };
        let func = dev.get_or_load_custom_func(&format!("bias_act{}", T::SFX), "brain_fused", PTX)?;
        let (n64, c, g) = (n as u64, cols as u32, self.gelu as u32);
        let mut bld = func.builder();
        bld.arg(&y).arg(&b).arg(&out).arg(&n64).arg(&c).arg(&g);
        // SAFETY: argument types and order match the kernel signature.
        unsafe { bld.launch(LaunchConfig::for_num_elems((n / 2) as u32)) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), l1.shape().clone()))
    }
}

struct BiasResidual;

impl CustomOp3 for BiasResidual {
    fn name(&self) -> &'static str {
        "brain-bias-residual-bf16"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout, s3: &CpuStorage, l3: &Layout) -> Result<(CpuStorage, Shape)> {
        let (n, cols) = epilogue_dims(l1, l2)?;
        if l3.dims() != l1.dims() {
            candle_core::bail!("bias residual: y {:?} vs res {:?}", l1.dims(), l3.dims());
        }
        let (y, b, r) = (bf16s(s1, l1, "bias y")?, bf16s(s2, l2, "bias")?, bf16s(s3, l3, "residual")?);
        let out = (0..n).map(|i| add_rne(r[i], add_rne(y[i], b[i % cols]))).collect();
        Ok((CpuStorage::BF16(out), l1.shape().clone()))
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
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<bf16>(s1, l1, s2, l2, s3, l3),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1, s2, l2, s3, l3),
            d => candle_core::bail!("{}: bf16 or f16 only, got {d:?}", self.name()),
        }
    }
}

#[cfg(feature = "cuda")]
impl BiasResidual {
    fn cuda<T: Half16>(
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
        let (n, cols) = epilogue_dims(l1, l2)?;
        if n == 0
            || l3.dims() != l1.dims()
            || !l3.is_contiguous()
            || l1.start_offset() % 2 != 0
            || l2.start_offset() % 2 != 0
            || l3.start_offset() % 2 != 0
        {
            candle_core::bail!("bias residual: y {:?} vs res {:?} (non-empty, contiguous, 2-elem aligned)", l1.dims(), l3.dims());
        }
        let dev = &s1.device;
        let y = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        let b = s2.as_cuda_slice::<T>()?.slice(l2.start_offset()..);
        let r = s3.as_cuda_slice::<T>()?.slice(l3.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<T>(n)? };
        let func = dev.get_or_load_custom_func(&format!("bias_residual{}", T::SFX), "brain_fused", PTX)?;
        let (n64, c) = (n as u64, cols as u32);
        let mut bld = func.builder();
        bld.arg(&y).arg(&b).arg(&r).arg(&out).arg(&n64).arg(&c);
        // SAFETY: argument types and order match the kernel signature.
        unsafe { bld.launch(LaunchConfig::for_num_elems((n / 2) as u32)) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), l1.shape().clone()))
    }
}

/// SigLIP attention, fused (`siglip_attn_bf16`): q, k, v (B, T, H*72) bf16 contiguous, the projections' own layout;
/// returns softmax(q k^T * scale) v in the same layout. Tensor cores with f32 accumulation; the probabilities are
/// rounded to bf16 before multiplying V (as in flash attention, and as the unfused bf16 path also does).
pub fn siglip_attention_bf16(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize, scale: f32) -> Result<Tensor> {
    q.apply_op3_no_bwd(k, v, &SiglipAttn { heads, scale })
}

struct SiglipAttn {
    heads: usize,
    scale: f32,
}

const SA_D: usize = 72;

impl SiglipAttn {
    fn dims(&self, l: [&Layout; 3]) -> Result<(usize, usize)> {
        let (b, t, w) = l[0].shape().dims3()?;
        if b == 0 || t == 0 || self.heads == 0 || w != self.heads * SA_D || l.iter().any(|x| x.dims() != l[0].dims() || !x.is_contiguous()) {
            candle_core::bail!("siglip attention: q {:?} k {:?} v {:?}, {} heads of {SA_D}", l[0].dims(), l[1].dims(), l[2].dims(), self.heads);
        }
        Ok((b, t))
    }
}

impl CustomOp3 for SiglipAttn {
    fn name(&self) -> &'static str {
        "brain-siglip-attention-bf16"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout, s3: &CpuStorage, l3: &Layout) -> Result<(CpuStorage, Shape)> {
        let (b, t) = self.dims([l1, l2, l3])?;
        let (q, k, v) = (bf16s(s1, l1, "q")?, bf16s(s2, l2, "k")?, bf16s(s3, l3, "v")?);
        let row = self.heads * SA_D;
        let mut out = vec![bf16::ZERO; q.len()];
        for bi in 0..b {
            for h in 0..self.heads {
                let at = |x: &[bf16], i: usize, d: usize| x[bi * t * row + i * row + h * SA_D + d].to_f32();
                for i in 0..t {
                    let s: Vec<f32> = (0..t).map(|j| (0..SA_D).map(|d| at(q, i, d) * self.scale * at(k, j, d)).sum()).collect();
                    let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let p: Vec<f32> = s.iter().map(|x| (x - m).exp()).collect();
                    let l: f32 = p.iter().sum();
                    for d in 0..SA_D {
                        let o: f32 = (0..t).map(|j| p[j] * at(v, j, d)).sum();
                        out[bi * t * row + i * row + h * SA_D + d] = bf16::from_f32(o / l);
                    }
                }
            }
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
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<bf16>(s1, l1, s2, l2, s3, l3),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1, s2, l2, s3, l3),
            d => candle_core::bail!("{}: bf16 or f16 only, got {d:?}", self.name()),
        }
    }
}

#[cfg(feature = "cuda")]
impl SiglipAttn {
    fn cuda<T: Half16>(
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
        let (b, t) = self.dims([l1, l2, l3])?;
        if l1.start_offset() % 8 != 0 || l2.start_offset() % 8 != 0 || l3.start_offset() % 8 != 0 {
            candle_core::bail!(
                "siglip attention: q/k/v start_offset ({}, {}, {}) must be 8-element (16-byte) aligned",
                l1.start_offset(),
                l2.start_offset(),
                l3.start_offset()
            );
        }
        let dev = &s1.device;
        let q = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        let k = s2.as_cuda_slice::<T>()?.slice(l2.start_offset()..);
        let v = s3.as_cuda_slice::<T>()?.slice(l3.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<T>(l1.shape().elem_count())? };
        // BRAIN_SIGLIP_ATTN2=1: the one-pass kernel (online softmax, 64-key chunks), with dynamic shared memory.
        let v2 = std::env::var("BRAIN_SIGLIP_ATTN2").is_ok_and(|v| v == "1");
        let name = format!("{}{}", if v2 { "siglip_attn2" } else { "siglip_attn" }, T::SFX);
        let func = dev.get_or_load_custom_func(&name, "brain_fused", PTX)?;
        let smem = if v2 {
            const SA2_SMEM: u32 = (64 + 2 * 64) * 88 * 2 + 4 * 16 * 84 * 4 + 4 * 16 * 72 * 2 + 4 * 16 * 80 * 4 + 4 * 16 * 4;
            use candle_core::cuda_backend::cudarc::driver::sys::CUfunction_attribute_enum as A;
            func.set_attribute(A::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, SA2_SMEM as i32)
                .map_err(|e| candle_core::Error::Msg(format!("siglip attn2 smem: {e:?}")))?;
            SA2_SMEM
        } else {
            0
        };
        let (tt, hh, sc) = (t as u32, self.heads as u32, self.scale);
        let mut bld = func.builder();
        bld.arg(&q).arg(&k).arg(&v).arg(&out).arg(&tt).arg(&hh).arg(&sc);
        if t % 64 != 0 {
            candle_core::bail!("siglip attention: {t} tokens, the kernel needs a multiple of 64");
        }
        let cfg = LaunchConfig { grid_dim: (tt / 64, hh, b as u32), block_dim: (128, 1, 1), shared_mem_bytes: smem };
        // SAFETY: argument types and order match the kernel signature.
        unsafe { bld.launch(cfg) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), l1.shape().clone()))
    }
}

/// Adaptive RMSNorm (action expert), one pass: x (B, T, W) bf16, m = dense(cond) (B, 3W) bf16 = [scale, shift,
/// gate] -> x / sqrt(mean(x^2) + eps) * (1 + scale) + shift, f32 math, one rounding.
pub fn ada_rms_norm_bf16(x: &Tensor, m: &Tensor, eps: f32) -> Result<Tensor> {
    x.apply_op2_no_bwd(m, &AdaRms { eps })
}

/// x + y * gate with gate (B, 1, W) broadcast over rows; bit-identical to candle's bf16 ops.
pub fn gated_residual_bf16(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    x.apply_op3_no_bwd(y, gate, &GatedResidual)
}

struct AdaRms {
    eps: f32,
}

impl CustomOp2 for AdaRms {
    fn name(&self) -> &'static str {
        "brain-ada-rms-norm-bf16"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let (b, t, w) = l1.shape().dims3()?;
        let (x, m) = (bf16s(s1, l1, "ada x")?, bf16s(s2, l2, "ada m")?);
        if l2.shape().elem_count() != b * 3 * w {
            candle_core::bail!("ada rms: x {:?} vs m {:?}", l1.dims(), l2.dims());
        }
        let mut out = Vec::with_capacity(x.len());
        for (r, row) in x.chunks(w).enumerate() {
            let mb = &m[(r / t) * 3 * w..];
            let ss: f32 = row.iter().map(|v| v.to_f32() * v.to_f32()).sum();
            let rms = (ss / w as f32 + self.eps).sqrt();
            out.extend((0..w).map(|c| bf16::from_f32(row[c].to_f32() / rms * (mb[c].to_f32() + 1.0) + mb[w + c].to_f32())));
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
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<bf16>(s1, l1, s2, l2),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1, s2, l2),
            d => candle_core::bail!("{}: bf16 or f16 only, got {d:?}", self.name()),
        }
    }
}

#[cfg(feature = "cuda")]
impl AdaRms {
    fn cuda<T: Half16>(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let (b, t, w) = l1.shape().dims3()?;
        if b == 0 || t == 0 || w == 0 || !l1.is_contiguous() || !l2.is_contiguous() || l2.shape().elem_count() != b * 3 * w {
            candle_core::bail!("ada rms: x {:?} vs m {:?} (non-empty contiguous bf16)", l1.dims(), l2.dims());
        }
        let dev = &s1.device;
        let x = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        let m = s2.as_cuda_slice::<T>()?.slice(l2.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<T>(b * t * w)? };
        let func = dev.get_or_load_custom_func(&format!("ada_rms_norm{}", T::SFX), "brain_fused", PTX)?;
        let (ww, tt, eps) = (w as u32, t as u32, self.eps);
        let mut bl = func.builder();
        bl.arg(&x).arg(&m).arg(&out).arg(&ww).arg(&tt).arg(&eps);
        let cfg = LaunchConfig { grid_dim: ((b * t) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: argument types and order match the kernel signature.
        unsafe { bl.launch(cfg) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), l1.shape().clone()))
    }
}

struct GatedResidual;

impl CustomOp3 for GatedResidual {
    fn name(&self) -> &'static str {
        "brain-gated-residual-bf16"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout, s3: &CpuStorage, l3: &Layout) -> Result<(CpuStorage, Shape)> {
        let (b, t, w) = l1.shape().dims3()?;
        let (x, y, g) = (bf16s(s1, l1, "x")?, bf16s(s2, l2, "y")?, bf16s(s3, l3, "gate")?);
        if l2.dims() != l1.dims() || l3.shape().elem_count() != b * w || w % 2 != 0 {
            candle_core::bail!("gated residual: x {:?} y {:?} gate {:?}", l1.dims(), l2.dims(), l3.dims());
        }
        let out = (0..x.len()).map(|e| add_rne(x[e], mul_rne(y[e], g[(e / w / t) * w + e % w]))).collect();
        Ok((CpuStorage::BF16(out), l1.shape().clone()))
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
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<bf16>(s1, l1, s2, l2, s3, l3),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1, s2, l2, s3, l3),
            d => candle_core::bail!("{}: bf16 or f16 only, got {d:?}", self.name()),
        }
    }
}

#[cfg(feature = "cuda")]
impl GatedResidual {
    fn cuda<T: Half16>(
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
        let (b, t, w) = l1.shape().dims3()?;
        if b == 0
            || t == 0
            || w == 0
            || l2.dims() != l1.dims()
            || l3.shape().elem_count() != b * w
            || w % 2 != 0
            || !l1.is_contiguous()
            || !l2.is_contiguous()
            || !l3.is_contiguous()
            || l1.start_offset() % 2 != 0
            || l2.start_offset() % 2 != 0
            || l3.start_offset() % 2 != 0
        {
            candle_core::bail!("gated residual: x {:?} y {:?} gate {:?}", l1.dims(), l2.dims(), l3.dims());
        }
        let n = b * t * w;
        let dev = &s1.device;
        let x = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        let y = s2.as_cuda_slice::<T>()?.slice(l2.start_offset()..);
        let g = s3.as_cuda_slice::<T>()?.slice(l3.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<T>(n)? };
        let func = dev.get_or_load_custom_func(&format!("gated_residual{}", T::SFX), "brain_fused", PTX)?;
        let (n64, ww, tt) = (n as u64, w as u32, t as u32);
        let mut bl = func.builder();
        bl.arg(&x).arg(&y).arg(&g).arg(&out).arg(&n64).arg(&ww).arg(&tt);
        // SAFETY: argument types and order match the kernel signature.
        unsafe { bl.launch(LaunchConfig::for_num_elems((n / 2) as u32)) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), l1.shape().clone()))
    }
}

/// x + y, same shape, contiguous bf16, element count a multiple of 8: one vectorized pass, bit-identical to candle's add.
pub fn add_bf16(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    x.apply_op2_no_bwd(y, &Add8)
}

struct Add8;

impl CustomOp2 for Add8 {
    fn name(&self) -> &'static str {
        "brain-add8-bf16"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        if l1.dims() != l2.dims() {
            candle_core::bail!("add: {:?} vs {:?}", l1.dims(), l2.dims());
        }
        let (x, y) = (bf16s(s1, l1, "add x")?, bf16s(s2, l2, "add y")?);
        Ok((CpuStorage::BF16(x.iter().zip(y).map(|(a, b)| add_rne(*a, *b)).collect()), l1.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<bf16>(s1, l1, s2, l2),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1, s2, l2),
            d => candle_core::bail!("{}: bf16 or f16 only, got {d:?}", self.name()),
        }
    }
}

#[cfg(feature = "cuda")]
impl Add8 {
    fn cuda<T: Half16>(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let n = l1.shape().elem_count();
        if n == 0 || l1.dims() != l2.dims() || n % 8 != 0 || !l1.is_contiguous() || !l2.is_contiguous()
            || l1.start_offset() % 8 != 0 || l2.start_offset() % 8 != 0 {
            candle_core::bail!("add8: {:?} vs {:?} (non-empty contiguous bf16, multiple of 8)", l1.dims(), l2.dims());
        }
        let dev = &s1.device;
        let x = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        let y = s2.as_cuda_slice::<T>()?.slice(l2.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<T>(n)? };
        let func = dev.get_or_load_custom_func(&format!("add8{}", T::SFX), "brain_fused", PTX)?;
        let n8 = (n / 8) as u64;
        let mut bl = func.builder();
        bl.arg(&x).arg(&y).arg(&out).arg(&n8);
        // SAFETY: argument types and order match the kernel signature (uint4 = 8 bf16).
        unsafe { bl.launch(LaunchConfig::for_num_elems(n8 as u32)) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), l1.shape().clone()))
    }
}

/// LayerNorm over the last dim: `(x - mean) * rsqrt(var + eps) * w + b`, f32 math, variance around the mean, one
/// rounding. x (.., cols) bf16 contiguous, w and b (cols) bf16, cols <= 2048 on CUDA.
pub fn layer_norm_bf16(x: &Tensor, w: &Tensor, b: &Tensor, eps: f32) -> Result<Tensor> {
    x.apply_op3_no_bwd(w, b, &LayerNormOp { eps })
}

struct LayerNormOp {
    eps: f32,
}

impl CustomOp3 for LayerNormOp {
    fn name(&self) -> &'static str {
        "brain-layernorm-bf16"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout, s3: &CpuStorage, l3: &Layout) -> Result<(CpuStorage, Shape)> {
        let (x, w, b) = (bf16s(s1, l1, "layernorm x")?, bf16s(s2, l2, "layernorm w")?, bf16s(s3, l3, "layernorm b")?);
        let cols = w.len();
        if cols == 0 || l1.dims().last() != Some(&cols) || b.len() != cols {
            candle_core::bail!("layernorm: x {:?} vs w {:?}, b {:?}", l1.dims(), l2.dims(), l3.dims());
        }
        let mut out = Vec::with_capacity(x.len());
        for row in x.chunks(cols) {
            let mean = row.iter().map(|v| v.to_f32()).sum::<f32>() / cols as f32;
            let var = row.iter().map(|v| (v.to_f32() - mean).powi(2)).sum::<f32>() / cols as f32;
            let inv = 1.0 / (var + self.eps).sqrt();
            out.extend(row.iter().zip(w).zip(b).map(|((v, w), b)| bf16::from_f32((v.to_f32() - mean) * inv * w.to_f32() + b.to_f32())));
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
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        match candle_core::backend::BackendStorage::dtype(s1) {
            candle_core::DType::BF16 => self.cuda::<bf16>(s1, l1, s2, l2, s3, l3),
            candle_core::DType::F16 => self.cuda::<half::f16>(s1, l1, s2, l2, s3, l3),
            d => candle_core::bail!("{}: bf16 or f16 only, got {d:?}", self.name()),
        }
    }
}

#[cfg(feature = "cuda")]
impl LayerNormOp {
    fn cuda<T: Half16>(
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
        let cols = l2.shape().elem_count();
        let n = l1.shape().elem_count();
        if cols == 0
            || n == 0
            || l1.dims().last() != Some(&cols)
            || l3.shape().elem_count() != cols
            || cols > 2048
            || !l1.is_contiguous()
            || !l2.is_contiguous()
            || !l3.is_contiguous()
        {
            candle_core::bail!("layernorm: x {:?} vs w {:?}, b {:?}", l1.dims(), l2.dims(), l3.dims());
        }
        let dev = &s1.device;
        let x = s1.as_cuda_slice::<T>()?.slice(l1.start_offset()..);
        let w = s2.as_cuda_slice::<T>()?.slice(l2.start_offset()..);
        let b = s3.as_cuda_slice::<T>()?.slice(l3.start_offset()..);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<T>(n)? };
        let func = dev.get_or_load_custom_func(&format!("layer_norm{}", T::SFX), "brain_fused", PTX)?;
        let c = cols as u32;
        let mut bl = func.builder();
        bl.arg(&x).arg(&w).arg(&b).arg(&out).arg(&c).arg(&self.eps);
        let cfg = LaunchConfig { grid_dim: ((n / cols) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: argument types and order match the kernel signature.
        unsafe { bl.launch(cfg) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), l1.shape().clone()))
    }
}
