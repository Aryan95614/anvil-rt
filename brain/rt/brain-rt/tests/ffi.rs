use std::ffi::{CStr, CString};
use std::ptr;

use brain_rt::config::{active_options, OptionsScope, RuntimeOptions};
use brain_rt::device::{parse_dtype_for_device, parse_spec};
use brain_rt::ffi::{
    anvil_rt_device_info, anvil_rt_encode_prompt, anvil_rt_engine_info, anvil_rt_free, anvil_rt_has_cuda,
    anvil_rt_infer_raw, anvil_rt_infer_safetensors, anvil_rt_last_error, anvil_rt_load, anvil_rt_version,
    ANVIL_RT_FLAG_DRIFT_1STEP, ANVIL_RT_FLAG_FAST, ANVIL_RT_FLAG_RTX_99K, ANVIL_RT_MAX_TOKENS,
};

fn last_err() -> String {
    unsafe { CStr::from_ptr(anvil_rt_last_error()).to_string_lossy().into_owned() }
}

#[test]
fn version_and_cuda_probe_match_build() {
    let ver = unsafe { CStr::from_ptr(anvil_rt_version()).to_str().unwrap() };
    assert_eq!(ver, "0.1.0");
    assert_eq!(anvil_rt_has_cuda(), i32::from(cfg!(feature = "cuda")));

    let cpu = CString::new("cpu").unwrap();
    let mut buf = [0i8; 1024];
    let rc = unsafe { anvil_rt_device_info(cpu.as_ptr(), buf.as_mut_ptr().cast(), buf.len()) };
    assert_eq!(rc, 0);
    let json_str = unsafe { CStr::from_ptr(buf.as_ptr().cast()).to_str().unwrap() };
    let val: serde_json::Value = serde_json::from_str(json_str).unwrap();
    assert_eq!(val["backend"], "cpu");
    assert_eq!(val["tier"], "cpu_f32");
    assert_eq!(val["recommended_dtype"], "f32");
    assert!(val["total_vram_mib"].is_null());
    assert!(val["fits_pi05_w8t"].is_null());
}

#[test]
fn null_pointers_and_missing_weights_report_clean_errors_without_crashing() {
    unsafe {
        anvil_rt_free(ptr::null_mut());

        let cpu = CString::new("cpu").unwrap();
        let f32_dt = CString::new("f32").unwrap();
        assert!(anvil_rt_load(ptr::null(), cpu.as_ptr(), f32_dt.as_ptr(), 0).is_null());
        assert!(last_err().contains("weights_dir"), "got: {}", last_err());

        let missing_path = std::env::temp_dir().join("anvil-rt-missing-checkpoint-dir");
        let missing = CString::new(missing_path.to_string_lossy().into_owned()).unwrap();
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
        assert_eq!(anvil_rt_engine_info(ptr::null_mut(), ptr::null_mut(), 0), -1);
    }
}

#[test]
fn failed_load_does_not_poison_process_env_and_options_resolve_independently() {
    let vars = ["BRAIN_FAST", "BRAIN_FUSE_GLUE", "BRAIN_RTX_99K", "BRAIN_DRIFT_1STEP", "BRAIN_W8A8", "BRAIN_ATTN", "BRAIN_GEMM_V4", "BRAIN_DENOISE_STEPS"];
    for k in vars {
        assert!(std::env::var_os(k).is_none(), "precondition: {k} unset");
    }
    unsafe {
        let missing = CString::new("/nonexistent/anvil-rt-weights-dir").unwrap();
        let cpu = CString::new("cpu").unwrap();
        let f32_dt = CString::new("f32").unwrap();
        let flags = ANVIL_RT_FLAG_FAST | ANVIL_RT_FLAG_RTX_99K | ANVIL_RT_FLAG_DRIFT_1STEP;
        assert!(anvil_rt_load(missing.as_ptr(), cpu.as_ptr(), f32_dt.as_ptr(), flags).is_null());
    }
    for k in vars {
        assert!(std::env::var_os(k).is_none(), "anvil_rt_load mutated process env var {k}");
    }
    let fast_opts = RuntimeOptions::resolve(true, true, false, 10, |_| None);
    let plain_opts = RuntimeOptions::resolve(false, false, false, 10, |_| None);
    let drift_opts = RuntimeOptions::resolve(false, false, true, 10, |_| None);
    assert_eq!(fast_opts.denoise_steps, 5);
    assert_eq!(plain_opts.denoise_steps, 10);
    assert_eq!(drift_opts.denoise_steps, 1);
    assert!(fast_opts.fast && fast_opts.fuse_glue && fast_opts.rtx_99k == Some(true));
    assert!(!plain_opts.fast && !plain_opts.fuse_glue && plain_opts.rtx_99k.is_none());
}

#[test]
fn auto_device_and_dtype_resolve_cleanly_and_reject_bf16_on_cpu() {
    let dev = parse_spec("auto").unwrap();
    let dt = parse_dtype_for_device("auto", &dev).unwrap();
    if !cfg!(feature = "cuda") {
        assert!(matches!(dev, candle_core::Device::Cpu));
        assert_eq!(dt, candle_core::DType::F32);
        let cuda_err = parse_spec("cuda").unwrap_err();
        assert!(cuda_err.contains("--features cuda"), "got: {cuda_err}");
    }
    let cpu = parse_spec("cpu").unwrap();
    assert_eq!(parse_dtype_for_device("auto", &cpu).unwrap(), candle_core::DType::F32);
    let err = parse_dtype_for_device("bf16", &cpu).unwrap_err();
    assert!(err.contains("--dtype f32"), "got: {err}");
}

#[test]
fn misaligned_pointers_and_concurrent_options_scopes_are_safe() {
    // 1. Misaligned output/input pointers must return -1 cleanly without Rust slice UB panics.
    let mut raw_bytes = vec![0u64; 512];
    let unaligned_u32 = unsafe { raw_bytes.as_mut_ptr().cast::<u8>().add(1).cast::<u32>() };
    let mut mask = [0f32; ANVIL_RT_MAX_TOKENS];
    let task = CString::new("pick up cup").unwrap();
    let rc = unsafe {
        anvil_rt_encode_prompt(
            ptr::null_mut(),
            ptr::null(),
            task.as_ptr(),
            ptr::null(),
            0,
            ptr::null(),
            ptr::null(),
            unaligned_u32,
            mask.as_mut_ptr(),
        )
    };
    assert_eq!(rc, -1);
    assert!(last_err().contains("misaligned"), "got: {}", last_err());

    // 2. Concurrent threads entering fast=true vs fast=false OptionsScopes never cross-contaminate.
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let b1 = barrier.clone();
    let t_fast = std::thread::spawn(move || {
        let opts = RuntimeOptions::resolve(true, true, false, 10, |_| None);
        let _g = OptionsScope::enter(&opts);
        b1.wait();
        assert_eq!(active_options().unwrap().denoise_steps, 5);
        assert!(brain_rt::glue::enabled());
        b1.wait();
    });
    let t_slow = std::thread::spawn(move || {
        let opts = RuntimeOptions::resolve(false, false, false, 10, |_| None);
        let _g = OptionsScope::enter(&opts);
        barrier.wait();
        assert_eq!(active_options().unwrap().denoise_steps, 10);
        assert!(!brain_rt::glue::enabled());
        barrier.wait();
    });
    t_fast.join().unwrap();
    t_slow.join().unwrap();
}

#[test]
fn encode_prompt_ffi_normalizes_discretizes_and_pads_to_200_tokens() {
    let dir = std::env::temp_dir().join(format!("anvil-rt-tok-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tok_path = dir.join("tokenizer.json");
    let minimal_tok = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<bos>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {"<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]}}
        },
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {"<pad>": 0, "<unk>": 1, "<bos>": 2, "Task": 3, ":": 4, "pick": 5, "cup": 6, ",": 7, "State": 8, ";": 9, "Action": 10, "0": 11, "128": 12, "255": 13},
            "unk_token": "<unk>"
        }
    });
    std::fs::write(&tok_path, minimal_tok.to_string()).unwrap();

    let tok_c = CString::new(tok_path.to_str().unwrap()).unwrap();
    let task_c = CString::new("pick_cup").unwrap();
    let state = [-1.0f64, 0.0, 1.0];
    let q01 = [-1.0f64, -1.0, -1.0];
    let q99 = [1.0f64, 1.0, 1.0];
    let mut ids = [999u32; ANVIL_RT_MAX_TOKENS];
    let mut mask = [-1.0f32; ANVIL_RT_MAX_TOKENS];

    let rc = unsafe {
        anvil_rt_encode_prompt(
            ptr::null_mut(),
            tok_c.as_ptr(),
            task_c.as_ptr(),
            state.as_ptr(),
            state.len(),
            q01.as_ptr(),
            q99.as_ptr(),
            ids.as_mut_ptr(),
            mask.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0, "err: {}", last_err());
    assert_eq!(ids[0], 2, "<bos> must lead");
    let real_len = mask.iter().take_while(|&&m| m > 0.5).count();
    assert!(real_len > 5 && real_len < ANVIL_RT_MAX_TOKENS);
    assert!(ids[real_len..].iter().all(|&id| id == 0), "right-padded with 0");
    assert!(mask[real_len..].iter().all(|&m| m == 0.0), "mask tail is 0.0");

    // Half-specified q01/q99 must fail cleanly
    let bad = unsafe {
        anvil_rt_encode_prompt(
            ptr::null_mut(),
            tok_c.as_ptr(),
            task_c.as_ptr(),
            state.as_ptr(),
            state.len(),
            q01.as_ptr(),
            ptr::null(),
            ids.as_mut_ptr(),
            mask.as_mut_ptr(),
        )
    };
    assert_eq!(bad, -1);
    assert!(last_err().contains("q01_f64") || last_err().contains("q99_f64"));
    std::fs::remove_dir_all(&dir).ok();
}
