use std::ffi::{CStr, CString};
use std::ptr;

use brain_rt::ffi::{
    anvil_rt_free, anvil_rt_has_cuda, anvil_rt_infer_raw, anvil_rt_infer_safetensors, anvil_rt_last_error, anvil_rt_load,
    anvil_rt_version, ANVIL_RT_FLAG_FAST,
};

fn last_err() -> String {
    unsafe { CStr::from_ptr(anvil_rt_last_error()).to_string_lossy().into_owned() }
}

#[test]
fn version_and_cuda_probe_match_build() {
    let ver = unsafe { CStr::from_ptr(anvil_rt_version()).to_str().unwrap() };
    assert_eq!(ver, "0.1.0");
    assert_eq!(anvil_rt_has_cuda(), i32::from(cfg!(feature = "cuda")));
}

#[test]
fn null_pointers_and_missing_weights_report_clean_errors_without_crashing() {
    unsafe {
        anvil_rt_free(ptr::null_mut());

        let cpu = CString::new("cpu").unwrap();
        let f32_dt = CString::new("f32").unwrap();
        assert!(anvil_rt_load(ptr::null(), cpu.as_ptr(), f32_dt.as_ptr(), 0).is_null());
        assert!(last_err().contains("weights_dir"), "got: {}", last_err());

        let missing = CString::new("/nonexistent/anvil-rt-missing-checkpoint-dir").unwrap();
        assert!(anvil_rt_load(missing.as_ptr(), cpu.as_ptr(), f32_dt.as_ptr(), ANVIL_RT_FLAG_FAST).is_null());
        assert!(!last_err().is_empty());

        let mut out = [0f32; 1600];
        assert_eq!(anvil_rt_infer_safetensors(ptr::null_mut(), missing.as_ptr(), out.as_mut_ptr(), ptr::null_mut()), -1);
        assert!(last_err().contains("engine"), "got: {}", last_err());

        assert_eq!(
            anvil_rt_infer_raw(
                ptr::null_mut(),
                ptr::null(),
                1,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                1,
                ptr::null(),
                out.as_mut_ptr(),
                ptr::null_mut(),
            ),
            -1
        );
        assert!(last_err().contains("engine"), "got: {}", last_err());
    }
}
