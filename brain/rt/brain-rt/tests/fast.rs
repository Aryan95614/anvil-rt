//! `BRAIN_FAST` on the real process environment. One test: the environment is process-wide.

use std::ffi::OsString;

fn snapshot() -> Vec<(OsString, OsString)> {
    let mut v: Vec<_> = std::env::vars_os().collect();
    v.sort();
    v
}

#[test]
fn brain_fast_unset_leaves_the_environment_bit_for_bit_and_set_fills_only_unset_switches() {
    let switches = ["BRAIN_FAST", "BRAIN_W8A8", "BRAIN_ATTN", "BRAIN_GEMM_V4", "BRAIN_DENOISE_STEPS"];
    for k in switches {
        std::env::remove_var(k);
    }

    // Unset, and set to anything but "1": the environment every switch reads is unchanged.
    for fast in [None, Some("0"), Some("")] {
        match fast {
            Some(v) => std::env::set_var("BRAIN_FAST", v),
            None => std::env::remove_var("BRAIN_FAST"),
        }
        std::env::set_var("BRAIN_ATTN", "1");
        let before = snapshot();
        brain_rt::config::apply_fast();
        assert_eq!(snapshot(), before, "BRAIN_FAST={fast:?} changed the environment");
        std::env::remove_var("BRAIN_ATTN");
    }

    // BRAIN_FAST=1 BRAIN_DENOISE_STEPS=10 BRAIN_ATTN=0: the two explicit switches win, the other two are filled in.
    std::env::set_var("BRAIN_FAST", "1");
    std::env::set_var("BRAIN_DENOISE_STEPS", "10");
    std::env::set_var("BRAIN_ATTN", "0");
    brain_rt::config::apply_fast();
    let get = |k: &str| std::env::var(k).ok();
    assert_eq!(get("BRAIN_DENOISE_STEPS").as_deref(), Some("10"));
    assert_eq!(get("BRAIN_ATTN").as_deref(), Some("0"));
    assert_eq!(get("BRAIN_W8A8").as_deref(), Some("1"));
    assert_eq!(get("BRAIN_GEMM_V4").as_deref(), Some("1"));
    // Applying twice changes nothing.
    let once = snapshot();
    brain_rt::config::apply_fast();
    assert_eq!(snapshot(), once);
    // The CPU build reads them as before: the fused attention stays off without cuda.
    assert!(!brain_rt::attn::enabled());
    assert_eq!(brain_rt::w8a8::enabled(), cfg!(feature = "cuda"));

    for k in switches {
        std::env::remove_var(k);
    }
}
