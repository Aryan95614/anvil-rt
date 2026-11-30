//! Zero-dependency `extern "C"` ABI for C/C++, ROS 2, and Python `ctypes` (`include/anvil_rt.h`).
#![allow(clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use candle_core::{DType, Device, Tensor};

use crate::config::Pi05Config;
use crate::pi05::{Observation, Pi05, StepTimes};

pub const ANVIL_RT_FLAG_FAST: u32 = 1 << 0;
pub const ANVIL_RT_FLAG_RTX_99K: u32 = 1 << 1;
pub const ANVIL_RT_FLAG_DRIFT_1STEP: u32 = 1 << 2;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const ACTION_ELEMS: usize = 50 * 32;
const CAM_ELEMS: usize = 3 * crate::siglip::IMAGE * crate::siglip::IMAGE;

pub struct AnvilRtEngine {
    model: Pi05,
}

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

unsafe fn read_cstr<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, String> {
    if ptr.is_null() {
        return Err(format!("null pointer for `{name}`"));
    }
    CStr::from_ptr(ptr).to_str().map_err(|e| format!("invalid UTF-8 in `{name}`: {e}"))
}

fn parse_device(d: &str) -> Result<Device, String> {
    crate::device::parse_spec(d)
}

fn config_for(device: &Device) -> Pi05Config {
    if device.is_cpu() || !crate::device::device_supports_sm80_ptx(device) {
        Pi05Config::base().dequant_all_once()
    } else {
        Pi05Config::base()
    }
}

fn parse_dtype(d: &str) -> Result<DType, String> {
    match d {
        "f32" => Ok(DType::F32),
        "bf16" => Ok(DType::BF16),
        "f16" => Ok(DType::F16),
        _ => Err(format!("unknown dtype {d:?} (expected \"bf16\", \"f16\", or \"f32\")")),
    }
}

unsafe fn write_outputs(actions: &Tensor, times: StepTimes, out_actions: *mut f32, out_timings: *mut f64) -> Result<(), String> {
    let flat: Vec<f32> = actions
        .to_dtype(DType::F32)
        .and_then(|t| t.to_device(&Device::Cpu))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| e.to_string())?;
    if flat.len() != ACTION_ELEMS {
        return Err(format!("expected {ACTION_ELEMS} action elements, got {}", flat.len()));
    }
    std::slice::from_raw_parts_mut(out_actions, ACTION_ELEMS).copy_from_slice(&flat);
    if !out_timings.is_null() {
        let dst = std::slice::from_raw_parts_mut(out_timings, 3);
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
        if out_json.is_null() {
            return Err("null pointer for `out_json`".into());
        }
        let report = crate::device::doctor(dev_str)?;
        let json = serde_json::to_string(&report).map_err(|e| e.to_string())?;
        if cap <= json.len() {
            return Err(format!("out_json buffer too small ({cap} <= {})", json.len()));
        }
        let dst = std::slice::from_raw_parts_mut(out_json.cast::<u8>(), json.len() + 1);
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
        let fast = (flags & ANVIL_RT_FLAG_FAST) != 0;
        let rtx_99k = (flags & ANVIL_RT_FLAG_RTX_99K) != 0;
        crate::config::apply_cli_flags(fast, rtx_99k);
        if (flags & ANVIL_RT_FLAG_DRIFT_1STEP) != 0 && std::env::var_os("BRAIN_DRIFT_1STEP").is_none() {
            std::env::set_var("BRAIN_DRIFT_1STEP", "1");
        }
        crate::config::apply_fast();
        crate::config::apply_profile()?;
        let dev = parse_device(device_str)?;
        let dt = parse_dtype(dtype_str)?;
        let cfg = config_for(&dev);
        let model = Pi05::load(Path::new(weights_str), &cfg, dt, &dev).map_err(|e| e.to_string())?;
        clear_last_error();
        Ok(Box::into_raw(Box::new(AnvilRtEngine { model })))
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
pub unsafe extern "C" fn anvil_rt_infer_safetensors(
    engine: *mut AnvilRtEngine,
    obs_path: *const c_char,
    out_actions_50x32: *mut f32,
    out_timings_ms_3: *mut f64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        if engine.is_null() {
            return Err("null pointer for `engine`".into());
        }
        if out_actions_50x32.is_null() {
            return Err("null pointer for `out_actions_50x32`".into());
        }
        let obs_str = read_cstr(obs_path, "obs_path")?;
        let inputs = candle_core::safetensors::load(Path::new(obs_str), &Device::Cpu).map_err(|e| e.to_string())?;
        let obs = Observation::from_tensors(&inputs).map_err(|e| e.to_string())?;
        let noise = match inputs.get("noise") {
            Some(n) => n.clone(),
            None => Tensor::randn(0f32, 1f32, (1, 50, 32), &Device::Cpu).map_err(|e| e.to_string())?,
        };
        let (actions, times) = (*engine).model.sample_actions_timed(&obs, &noise).map_err(|e| e.to_string())?;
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
        if engine.is_null() {
            return Err("null pointer for `engine`".into());
        }
        if images_f32.is_null() {
            return Err("null pointer for `images_f32`".into());
        }
        if image_mask.is_null() {
            return Err("null pointer for `image_mask`".into());
        }
        if ids_u32.is_null() {
            return Err("null pointer for `ids_u32`".into());
        }
        if id_mask_f32.is_null() {
            return Err("null pointer for `id_mask_f32`".into());
        }
        if out_actions_50x32.is_null() {
            return Err("null pointer for `out_actions_50x32`".into());
        }
        if !(1..=3).contains(&num_cams) {
            return Err(format!("expected 1 to 3 cameras, got {num_cams}"));
        }
        if !(1..=512).contains(&seq_len) {
            return Err(format!("expected seq_len in 1..=512, got {seq_len}"));
        }
        let img_buf = std::slice::from_raw_parts(images_f32, num_cams * CAM_ELEMS);
        let mut images = Vec::with_capacity(num_cams);
        for c in 0..num_cams {
            let s = &img_buf[c * CAM_ELEMS..(c + 1) * CAM_ELEMS];
            let t = Tensor::from_slice(s, (1, 3, crate::siglip::IMAGE, crate::siglip::IMAGE), &Device::Cpu).map_err(|e| e.to_string())?;
            images.push(t);
        }
        let mask_vec: Vec<bool> = std::slice::from_raw_parts(image_mask, num_cams).iter().map(|&b| b != 0).collect();
        let ids = Tensor::from_slice(std::slice::from_raw_parts(ids_u32, seq_len), (1, seq_len), &Device::Cpu).map_err(|e| e.to_string())?;
        let id_mask = Tensor::from_slice(std::slice::from_raw_parts(id_mask_f32, seq_len), (1, seq_len), &Device::Cpu).map_err(|e| e.to_string())?;
        let noise = if noise_f32_nullable.is_null() {
            Tensor::randn(0f32, 1f32, (1, 50, 32), &Device::Cpu).map_err(|e| e.to_string())?
        } else {
            Tensor::from_slice(std::slice::from_raw_parts(noise_f32_nullable, ACTION_ELEMS), (1, 50, 32), &Device::Cpu).map_err(|e| e.to_string())?
        };
        let obs = Observation { images, image_mask: mask_vec, ids, id_mask };
        let (actions, times) = (*engine).model.sample_actions_timed(&obs, &noise).map_err(|e| e.to_string())?;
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
