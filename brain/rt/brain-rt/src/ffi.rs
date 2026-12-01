//! Zero-dependency `extern "C"` ABI for C/C++, ROS 2, and Python `ctypes` (`include/anvil_rt.h`).
#![allow(clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, Tensor};

use crate::config::Pi05Config;
use crate::pi05::{Observation, Pi05, StepTimes};
use crate::prompt::{build_prompt, discretize_state, normalize_state, PromptTokenizer, MAX_TOKENS};

pub const ANVIL_RT_FLAG_FAST: u32 = 1 << 0;
pub const ANVIL_RT_FLAG_RTX_99K: u32 = 1 << 1;
pub const ANVIL_RT_FLAG_DRIFT_1STEP: u32 = 1 << 2;
pub const ANVIL_RT_MAX_TOKENS: usize = MAX_TOKENS;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const ACTION_ELEMS: usize = 50 * 32;
const CAM_ELEMS: usize = 3 * crate::siglip::IMAGE * crate::siglip::IMAGE;

pub struct AnvilRtEngine {
    model: Mutex<Pi05>,
    weights_dir: PathBuf,
    tokenizer: Mutex<Option<Arc<PromptTokenizer>>>,
}

#[cfg(not(feature = "cuda-graphs"))]
const _: () = {
    fn assert_send_sync<T: Send + Sync>() {}
    fn check() {
        assert_send_sync::<AnvilRtEngine>();
    }
    let _ = check;
};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_last_error(msg: impl Into<String>) {
    let clean = msg.into().replace('\0', " ");
    let cstr = CString::new(clean).unwrap_or_default();
    LAST_ERROR.with(|slot| *slot.borrow_mut() = cstr);
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| *slot.borrow_mut() = CString::default());
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("panic in anvil-rt FFI: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("panic in anvil-rt FFI: {s}")
    } else {
        "panic in anvil-rt FFI".to_string()
    }
}

unsafe fn read_cstr(ptr: *const c_char, name: &str) -> Result<String, String> {
    if ptr.is_null() {
        return Err(format!("null pointer for `{name}`"));
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(str::to_owned)
        .map_err(|e| format!("invalid UTF-8 in `{name}`: {e}"))
}

fn check_aligned<T>(ptr: *const T, name: &str) -> Result<(), String> {
    if ptr.is_null() {
        return Err(format!("null pointer for `{name}`"));
    }
    let align = std::mem::align_of::<T>();
    if (ptr as usize) % align != 0 {
        return Err(format!("misaligned pointer for `{name}` ({ptr:p} not aligned to {align} bytes)"));
    }
    Ok(())
}

fn check_aligned_mut<T>(ptr: *mut T, name: &str) -> Result<(), String> {
    check_aligned(ptr.cast_const(), name)
}

unsafe fn checked_slice<'a, T>(ptr: *const T, len: usize, name: &str) -> Result<&'a [T], String> {
    check_aligned(ptr, name)?;
    Ok(std::slice::from_raw_parts(ptr, len))
}

unsafe fn checked_slice_mut<'a, T>(ptr: *mut T, len: usize, name: &str) -> Result<&'a mut [T], String> {
    check_aligned_mut(ptr, name)?;
    Ok(std::slice::from_raw_parts_mut(ptr, len))
}

fn lock_model(engine: &AnvilRtEngine) -> Result<std::sync::MutexGuard<'_, Pi05>, String> {
    engine.model.lock().map_err(|_| "engine lock poisoned after prior panic".to_string())
}

fn parse_device(d: &str) -> Result<Device, String> {
    crate::device::parse_spec(d)
}

fn config_for(device: &Device) -> Pi05Config {
    Pi05Config::for_device(device)
}

fn parse_dtype(d: &str, device: &Device) -> Result<DType, String> {
    crate::device::parse_dtype_for_device(d, device)
}

unsafe fn write_outputs(actions: &Tensor, times: StepTimes, out_actions: *mut f32, out_timings: *mut f64) -> Result<(), String> {
    let dst_actions = checked_slice_mut(out_actions, ACTION_ELEMS, "out_actions_50x32")?;
    let mut dst_timings = if out_timings.is_null() {
        None
    } else {
        Some(checked_slice_mut(out_timings, 3, "out_timings_ms_3")?)
    };
    let flat: Vec<f32> = actions
        .to_dtype(DType::F32)
        .and_then(|t| t.to_device(&Device::Cpu))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| e.to_string())?;
    if flat.len() != ACTION_ELEMS {
        return Err(format!("expected {ACTION_ELEMS} action elements, got {}", flat.len()));
    }
    dst_actions.copy_from_slice(&flat);
    if let Some(dst) = dst_timings.as_mut() {
        dst[0] = times.images_ms;
        dst[1] = times.prefix_ms;
        dst[2] = times.denoise_ms;
    }
    Ok(())
}

#[no_mangle]
pub extern "C" fn anvil_rt_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

#[no_mangle]
pub extern "C" fn anvil_rt_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn anvil_rt_has_cuda() -> i32 {
    i32::from(cfg!(feature = "cuda"))
}

#[no_mangle]
pub unsafe extern "C" fn anvil_rt_device_info(device: *const c_char, out_json: *mut c_char, cap: usize) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        let dev_str = read_cstr(device, "device")?;
        check_aligned_mut(out_json, "out_json")?;
        let report = crate::device::doctor(&dev_str)?;
        let json = serde_json::to_string(&report).map_err(|e| e.to_string())?;
        if cap <= json.len() {
            return Err(format!("out_json buffer too small ({cap} <= {})", json.len()));
        }
        let dst = checked_slice_mut(out_json.cast::<u8>(), json.len() + 1, "out_json")?;
        dst[..json.len()].copy_from_slice(json.as_bytes());
        dst[json.len()] = 0;
        clear_last_error();
        Ok(())
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            set_last_error(msg);
            -1
        }
        Err(payload) => {
            set_last_error(panic_message(payload));
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn anvil_rt_load(
    weights_dir: *const c_char,
    device: *const c_char,
    dtype: *const c_char,
    flags: u32,
) -> *mut AnvilRtEngine {
    match catch_unwind(AssertUnwindSafe(|| -> Result<*mut AnvilRtEngine, String> {
        let weights_str = read_cstr(weights_dir, "weights_dir")?;
        let device_str = read_cstr(device, "device")?;
        let dtype_str = read_cstr(dtype, "dtype")?;
        let dev = parse_device(&device_str)?;
        let dt = parse_dtype(&dtype_str, &dev)?;
        let cfg = config_for(&dev);
        let fast = (flags & ANVIL_RT_FLAG_FAST) != 0;
        let rtx_99k = (flags & ANVIL_RT_FLAG_RTX_99K) != 0;
        let drift_1step = (flags & ANVIL_RT_FLAG_DRIFT_1STEP) != 0;
        let opts = crate::config::RuntimeOptions::resolve(fast, rtx_99k, drift_1step, cfg.steps, |k| {
            std::env::var_os(k).map(|v| v.to_string_lossy().into_owned())
        });
        let weights_path = PathBuf::from(&weights_str);
        let model = Pi05::load_with_options(&weights_path, &cfg, dt, &dev, opts).map_err(|e| e.to_string())?;
        clear_last_error();
        Ok(Box::into_raw(Box::new(AnvilRtEngine {
            model: Mutex::new(model),
            weights_dir: weights_path,
            tokenizer: Mutex::new(None),
        })))
    })) {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(msg)) => {
            set_last_error(msg);
            std::ptr::null_mut()
        }
        Err(payload) => {
            set_last_error(panic_message(payload));
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn anvil_rt_engine_info(engine: *mut AnvilRtEngine, out_json: *mut c_char, cap: usize) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        check_aligned(engine.cast_const(), "engine")?;
        check_aligned_mut(out_json, "out_json")?;
        let model = lock_model(&*engine)?;
        let opts = model.options();
        let json = serde_json::json!({
            "fast": opts.fast,
            "fuse_glue": opts.fuse_glue,
            "rtx_99k": opts.rtx_99k,
            "drift_1step": opts.drift_1step,
            "w8a8": opts.w8a8,
            "attn": opts.attn,
            "gemm_v4": opts.gemm_v4,
            "denoise_steps": opts.denoise_steps,
            "siglip_backend": model.siglip_backend(),
        })
        .to_string();
        if cap <= json.len() {
            return Err(format!("out_json buffer too small ({cap} <= {})", json.len()));
        }
        let dst = checked_slice_mut(out_json.cast::<u8>(), json.len() + 1, "out_json")?;
        dst[..json.len()].copy_from_slice(json.as_bytes());
        dst[json.len()] = 0;
        clear_last_error();
        Ok(())
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            set_last_error(msg);
            -1
        }
        Err(payload) => {
            set_last_error(panic_message(payload));
            -1
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn anvil_rt_encode_prompt(
    engine_nullable: *mut AnvilRtEngine,
    tokenizer_json_nullable: *const c_char,
    task: *const c_char,
    state_f64: *const f64,
    state_len: usize,
    q01_f64_nullable: *const f64,
    q99_f64_nullable: *const f64,
    out_ids_200: *mut u32,
    out_mask_200: *mut f32,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        let task_str = read_cstr(task, "task")?;
        if state_len > 256 {
            return Err(format!("state_len {state_len} exceeds max 256"));
        }
        let state: &[f64] = if state_len == 0 {
            &[]
        } else {
            checked_slice(state_f64, state_len, "state_f64")?
        };
        let norm_state: Vec<f64> = match (q01_f64_nullable.is_null(), q99_f64_nullable.is_null()) {
            (true, true) => state.to_vec(),
            (false, false) => {
                let q01 = if state_len == 0 { &[][..] } else { checked_slice(q01_f64_nullable, state_len, "q01_f64")? };
                let q99 = if state_len == 0 { &[][..] } else { checked_slice(q99_f64_nullable, state_len, "q99_f64")? };
                normalize_state(state, q01, q99)
            }
            _ => return Err("q01_f64 and q99_f64 must both be non-NULL or both be NULL".into()),
        };

        let dst_ids = checked_slice_mut(out_ids_200, MAX_TOKENS, "out_ids_200")?;
        let dst_mask = checked_slice_mut(out_mask_200, MAX_TOKENS, "out_mask_200")?;

        let tok: Arc<PromptTokenizer> = if !tokenizer_json_nullable.is_null() {
            let tok_path = read_cstr(tokenizer_json_nullable, "tokenizer_json")?;
            Arc::new(PromptTokenizer::from_file(Path::new(&tok_path)).map_err(|e| e.to_string())?)
        } else if !engine_nullable.is_null() {
            check_aligned(engine_nullable.cast_const(), "engine")?;
            let eng = &*engine_nullable;
            let mut slot = eng.tokenizer.lock().map_err(|_| "tokenizer lock poisoned".to_string())?;
            if let Some(cached) = slot.as_ref() {
                cached.clone()
            } else {
                let loaded = Arc::new(PromptTokenizer::for_checkpoint(&eng.weights_dir).map_err(|e| e.to_string())?);
                *slot = Some(loaded.clone());
                loaded
            }
        } else {
            Arc::new(PromptTokenizer::from_default_dir().map_err(|e| e.to_string())?)
        };

        let prompt = build_prompt(&task_str, &discretize_state(&norm_state));
        let (ids, mask) = tok.encode(&prompt).map_err(|e| e.to_string())?;
        dst_ids.copy_from_slice(&ids);
        for (dst, m) in dst_mask.iter_mut().zip(mask) {
            *dst = if m { 1.0 } else { 0.0 };
        }
        clear_last_error();
        Ok(())
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            set_last_error(msg);
            -1
        }
        Err(payload) => {
            set_last_error(panic_message(payload));
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn anvil_rt_infer_safetensors(
    engine: *mut AnvilRtEngine,
    obs_path: *const c_char,
    out_actions_50x32: *mut f32,
    out_timings_ms_3: *mut f64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        check_aligned(engine.cast_const(), "engine")?;
        check_aligned_mut(out_actions_50x32, "out_actions_50x32")?;
        if !out_timings_ms_3.is_null() {
            check_aligned_mut(out_timings_ms_3, "out_timings_ms_3")?;
        }
        let obs_str = read_cstr(obs_path, "obs_path")?;
        let inputs = candle_core::safetensors::load(Path::new(&obs_str), &Device::Cpu).map_err(|e| e.to_string())?;
        let obs = Observation::from_tensors(&inputs).map_err(|e| e.to_string())?;
        let noise = match inputs.get("noise") {
            Some(n) => n.clone(),
            None => Tensor::randn(0f32, 1f32, (1, 50, 32), &Device::Cpu).map_err(|e| e.to_string())?,
        };
        let (actions, times) = {
            let model = lock_model(&*engine)?;
            model.sample_actions_timed(&obs, &noise).map_err(|e| e.to_string())?
        };
        write_outputs(&actions, times, out_actions_50x32, out_timings_ms_3)?;
        clear_last_error();
        Ok(())
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            set_last_error(msg);
            -1
        }
        Err(payload) => {
            set_last_error(panic_message(payload));
            -1
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn anvil_rt_infer_raw(
    engine: *mut AnvilRtEngine,
    images_f32: *const f32,
    num_cams: usize,
    image_mask: *const u8,
    ids_u32: *const u32,
    id_mask_f32: *const f32,
    seq_len: usize,
    noise_f32_nullable: *const f32,
    out_actions_50x32: *mut f32,
    out_timings_ms_3: *mut f64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        check_aligned(engine.cast_const(), "engine")?;
        check_aligned_mut(out_actions_50x32, "out_actions_50x32")?;
        if !out_timings_ms_3.is_null() {
            check_aligned_mut(out_timings_ms_3, "out_timings_ms_3")?;
        }
        if !(1..=3).contains(&num_cams) {
            // Still report null pointers cleanly before range checks when pointers are null
            check_aligned(images_f32, "images_f32")?;
            return Err(format!("expected 1 to 3 cameras, got {num_cams}"));
        }
        if !(1..=512).contains(&seq_len) {
            return Err(format!("expected seq_len in 1..=512, got {seq_len}"));
        }
        let img_buf = checked_slice(images_f32, num_cams * CAM_ELEMS, "images_f32")?;
        let mask_slice = checked_slice(image_mask, num_cams, "image_mask")?;
        let ids_slice = checked_slice(ids_u32, seq_len, "ids_u32")?;
        let id_mask_slice = checked_slice(id_mask_f32, seq_len, "id_mask_f32")?;
        let noise = if noise_f32_nullable.is_null() {
            Tensor::randn(0f32, 1f32, (1, 50, 32), &Device::Cpu).map_err(|e| e.to_string())?
        } else {
            let noise_slice = checked_slice(noise_f32_nullable, ACTION_ELEMS, "noise_f32")?;
            Tensor::from_slice(noise_slice, (1, 50, 32), &Device::Cpu).map_err(|e| e.to_string())?
        };
        let mut images = Vec::with_capacity(num_cams);
        for c in 0..num_cams {
            let s = &img_buf[c * CAM_ELEMS..(c + 1) * CAM_ELEMS];
            let t = Tensor::from_slice(s, (1, 3, crate::siglip::IMAGE, crate::siglip::IMAGE), &Device::Cpu).map_err(|e| e.to_string())?;
            images.push(t);
        }
        let mask_vec: Vec<bool> = mask_slice.iter().map(|&b| b != 0).collect();
        let ids = Tensor::from_slice(ids_slice, (1, seq_len), &Device::Cpu).map_err(|e| e.to_string())?;
        let id_mask = Tensor::from_slice(id_mask_slice, (1, seq_len), &Device::Cpu).map_err(|e| e.to_string())?;
        let obs = Observation { images, image_mask: mask_vec, ids, id_mask };
        let (actions, times) = {
            let model = lock_model(&*engine)?;
            model.sample_actions_timed(&obs, &noise).map_err(|e| e.to_string())?
        };
        write_outputs(&actions, times, out_actions_50x32, out_timings_ms_3)?;
        clear_last_error();
        Ok(())
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            set_last_error(msg);
            -1
        }
        Err(payload) => {
            set_last_error(panic_message(payload));
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn anvil_rt_free(engine: *mut AnvilRtEngine) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !engine.is_null() {
            drop(Box::from_raw(engine));
        }
    }));
}
