//! SigLIP as a TensorRT engine (feature `trt`, opt-in with `BRAIN_TRT_SIGLIP=<dir>`): TensorRT's fp16 kernels run the
//! vision tower about 2x faster than ours on the Orin (75.8 vs 160 ms for 3 cameras, `results/trt_jetson_2026-10-25`).
//! The engines come from `brain_ref.export_trt --siglip-only` and trtexec, one per checkpoint and camera count
//! (`<dir>/siglip_<N>cam.fp16.plan`). They run on candle's own stream with candle's buffers (`trt/shim.cpp`), so
//! nothing changes in how the rest of Anvil-1 orders its work. Only SigLIP: the rest stays in Rust, 8-bit.

use candle_core::{DType, Device, Result, Tensor};
use std::ffi::{c_char, c_int, c_void, CString};

extern "C" {
    fn brain_trt_load(path: *const c_char) -> *mut c_void;
    fn brain_trt_dims(e: *mut c_void, name: *const c_char, dims: *mut i64, max: c_int) -> c_int;
    fn brain_trt_run(e: *mut c_void, in_name: *const c_char, input: *const c_void, out_name: *const c_char, output: *mut c_void, stream: *mut c_void) -> c_int;
    fn brain_trt_free(e: *mut c_void);
}

struct Engine(*mut c_void);

// SAFETY: the engine is used from one thread at a time (Pi05 is driven by one caller); TensorRT allows moving it.
unsafe impl Send for Engine {}
unsafe impl Sync for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: created by brain_trt_load and freed once.
        unsafe { brain_trt_free(self.0) }
    }
}

/// SigLIP + projector as an engine per camera count: images (N,3,224,224) in [-1,1] -> tokens (N,256,2048). Only one
/// engine is resident (each holds its own 806 MB of fp16 weights): the one for `BRAIN_TRT_SIGLIP_CAMERAS` (default 3),
/// loaded with the model, before Anvil's own buffers, because one 828 MB GPU block may not be free later (LIBERO,
/// Oct 25: loading it on the first chunk ran out of memory). A chunk with another camera count swaps engines.
pub struct TrtSiglip {
    dir: std::path::PathBuf,
    current: std::cell::RefCell<Option<(usize, Engine)>>,
}

impl TrtSiglip {
    /// Loads the engine for `BRAIN_TRT_SIGLIP_CAMERAS` (default 3) from `dir` (`siglip_<N>cam.fp16.plan`).
    pub fn load(dir: &std::path::Path) -> Result<Self> {
        let n = match std::env::var("BRAIN_TRT_SIGLIP_CAMERAS") {
            Ok(v) if !v.is_empty() => v.parse().map_err(|_| candle_core::Error::Msg(format!("BRAIN_TRT_SIGLIP_CAMERAS={v}")))?,
            _ => 3,
        };
        let path = dir.join(format!("siglip_{n}cam.fp16.plan"));
        if !path.exists() {
            candle_core::bail!("tensorrt: no {}", path.display());
        }
        let e = Self::engine(n, &path)?;
        Ok(Self { dir: dir.to_path_buf(), current: std::cell::RefCell::new(Some((n, e))) })
    }

    fn engine(n: usize, path: &std::path::Path) -> Result<Engine> {
        let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        // SAFETY: c is a valid NUL-terminated path.
        let e = unsafe { brain_trt_load(c.as_ptr()) };
        if e.is_null() {
            candle_core::bail!("tensorrt: could not load {}", path.display());
        }
        let e = Engine(e);
        let mut dims = [0i64; 4];
        // SAFETY: e is a live engine; dims has room for 4.
        let rank = unsafe { brain_trt_dims(e.0, c"images".as_ptr(), dims.as_mut_ptr(), 4) };
        if rank != 4 || dims != [n as i64, 3, 224, 224] {
            candle_core::bail!("tensorrt: {} takes images {:?}, expected [{n}, 3, 224, 224]", path.display(), &dims[..rank.max(0) as usize]);
        }
        Ok(e)
    }

    /// `Siglip::embed` through the engine for this many images; returns bf16 like the Rust path.
    pub fn embed(&self, images: &Tensor) -> Result<Tensor> {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        use candle_core::Storage;
        let n = images.dim(0)?;
        let mut current = self.current.borrow_mut();
        if current.as_ref().map(|(k, _)| *k) != Some(n) {
            *current = None; // free the old engine first: two at once may not fit
            let path = self.dir.join(format!("siglip_{n}cam.fp16.plan"));
            if !path.exists() {
                candle_core::bail!("tensorrt: no SigLIP engine for {n} cameras ({})", path.display());
            }
            *current = Some((n, Self::engine(n, &path)?));
        }
        let e = &current.as_ref().expect("loaded above").1;
        let Device::Cuda(dev) = images.device() else { candle_core::bail!("tensorrt: images must be on CUDA") };
        let x = images.to_dtype(DType::F16)?.contiguous()?;
        let out = Tensor::zeros((n, crate::siglip::PATCHES, crate::siglip::OUT), DType::F16, images.device())?;
        {
            let stream = dev.cuda_stream();
            let ((xs, xl), (os, ol)) = (x.storage_and_layout(), out.storage_and_layout());
            let (Storage::Cuda(xs), Storage::Cuda(os)) = (&*xs, &*os) else { candle_core::bail!("tensorrt: CUDA tensors expected") };
            let xv = xs.as_cuda_slice::<half::f16>()?.slice(xl.start_offset()..);
            let ov = os.as_cuda_slice::<half::f16>()?.slice(ol.start_offset()..);
            let (xp, _x_sync) = xv.device_ptr(&stream);
            let (op, _o_sync) = ov.device_ptr(&stream);
            // SAFETY: both buffers have exactly the engine's tensor shapes (checked at load). `out` was created just
            // above and nothing else holds it, so the engine may write it. The run is queued on candle's stream: after
            // the cast that wrote `x`, before anything that reads `out`.
            let rc = unsafe {
                brain_trt_run(e.0, c"images".as_ptr(), xp as *const c_void, c"out".as_ptr(), op as *mut c_void, stream.cu_stream() as *mut c_void)
            };
            if rc != 0 {
                candle_core::bail!("tensorrt: enqueue failed ({rc})");
            }
        }
        // f16, as the engine computes it; the caller casts to the model's dtype (no f16 -> bf16 -> f16 round trip).
        Ok(out)
    }
}
