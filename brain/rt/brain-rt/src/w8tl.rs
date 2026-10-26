//! TensorRT-LLM's int8 weight-only matmul for the 8-bit VLM layers (feature `w8tl`, opt-in with `BRAIN_W8TL=1`;
//! `kernels/w8tl.cu`). Same weights, same memory (int8 + one scale per 128 inputs), but no bf16 copy of each weight
//! per call: on the RTX 3060 it runs at cuBLAS-bf16 speed with the dequantize pass gone.

use candle_core::{CpuStorage, CustomOp3, Layout, Result, Shape, Tensor};

/// Whether the TensorRT-LLM int8 matmul is on (built with `w8tl` and `BRAIN_W8TL=1`).
pub fn enabled() -> bool {
    cfg!(feature = "w8tl") && std::env::var("BRAIN_W8TL").is_ok_and(|v| v == "1")
}

#[cfg(feature = "w8tl")]
extern "C" {
    fn brain_w8tl_preprocess(qt: *const u8, k: i32, n: i32, out: *mut i8) -> i32;
    fn brain_w8tl_workspace(m: i32, n: i32, k: i32) -> usize;
    fn brain_w8tl_gemm(x: *const std::ffi::c_void, w: *const std::ffi::c_void, scales: *const std::ffi::c_void, out: *mut std::ffi::c_void,
                       m: i32, n: i32, k: i32, group: i32, ws: *mut std::ffi::c_void, ws_bytes: usize, stream: *mut std::ffi::c_void) -> i32;
}

/// Converts one W8T weight (qt (K, N) u8 = q + 128, st (K / 128, N) f32) to TensorRT-LLM's layout on `qt`'s device:
/// (int8 weight bytes as a (K, N) u8 tensor, scales (K / 128, N) bf16). None if the shape does not fit the kernel.
pub fn prepare(qt: &Tensor, st: &Tensor) -> Result<Option<(Tensor, Tensor)>> {
    let (k, n) = qt.dims2()?;
    if k % 128 != 0 || st.dim(0)? != k / 128 || n % 64 != 0 {
        return Ok(None);
    }
    #[cfg(feature = "w8tl")]
    {
        let host: Vec<u8> = qt.flatten_all()?.to_device(&candle_core::Device::Cpu)?.to_vec1()?;
        let mut out = vec![0i8; k * n];
        // SAFETY: host and out hold exactly k * n bytes.
        if unsafe { brain_w8tl_preprocess(host.as_ptr(), k as i32, n as i32, out.as_mut_ptr()) } != 0 {
            candle_core::bail!("w8tl: weight preprocessing failed");
        }
        let bytes: Vec<u8> = out.into_iter().map(|v| v as u8).collect();
        let w = Tensor::from_vec(bytes, (k, n), qt.device())?;
        return Ok(Some((w, st.to_dtype(candle_core::DType::BF16)?)));
    }
    #[allow(unreachable_code)]
    Ok(None)
}

/// x (M, K) bf16 @ the prepared weight -> (M, N) bf16.
pub fn matmul(x: &Tensor, w: &Tensor, scales: &Tensor) -> Result<Tensor> {
    x.contiguous()?.apply_op3_no_bwd(w, scales, &W8tlGemm)
}

struct W8tlGemm;

impl CustomOp3 for W8tlGemm {
    fn name(&self) -> &'static str {
        "brain-w8tl-gemm"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("w8tl: CUDA only")
    }

    #[cfg(feature = "w8tl")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        use half::bf16;
        let ((m, k), (k2, n)) = (l1.shape().dims2()?, l2.shape().dims2()?);
        if k != k2 || l3.dims() != [k / 128, n] {
            candle_core::bail!("w8tl: x {:?} w {:?} scales {:?}", l1.dims(), l2.dims(), l3.dims());
        }
        let dev = &s1.device;
        let stream = dev.cuda_stream();
        let x = s1.as_cuda_slice::<bf16>()?.slice(l1.start_offset()..);
        let w = s2.as_cuda_slice::<u8>()?.slice(l2.start_offset()..);
        let sc = s3.as_cuda_slice::<bf16>()?.slice(l3.start_offset()..);
        // SAFETY: the kernel writes every element of the output.
        let out = unsafe { dev.alloc::<bf16>(m * n)? };
        // SAFETY: plain size query.
        let ws_bytes = unsafe { brain_w8tl_workspace(m as i32, n as i32, k as i32) };
        let ws = dev.alloc_zeros::<u8>(ws_bytes.max(1))?;
        let rc = {
            let ((xp, _a), (wp, _b), (sp, _c), (op, _d), (wsp, _e)) =
                (x.device_ptr(&stream), w.device_ptr(&stream), sc.device_ptr(&stream), out.device_ptr(&stream), ws.device_ptr(&stream));
            // SAFETY: shapes checked above; all buffers live on candle's stream, which the kernel runs on.
            unsafe {
                brain_w8tl_gemm(xp as _, wp as _, sp as _, op as _, m as i32, n as i32, k as i32, 128, wsp as _, ws_bytes, stream.cu_stream() as _)
            }
        };
        if rc != 0 {
            candle_core::bail!("w8tl gemm failed ({rc})");
        }
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from((m, n))))
    }
}
