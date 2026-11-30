//! Device selection. Note: on the Jetson Orin Nano, CUDA's pooled (async) allocator is capped near 2.5 GB whatever the
//! pool settings (default pool 2,560 MB, custom pool with maxSize 6 GB 1,920 MB; `examples/alloc_probe.rs`), so the
//! Jetson build uses plain cuMemAlloc via `jetson-sync-alloc.sh`.

use candle_core::{Device, Result};

/// GeForce (`sm_86` / `sm_89` / `sm_120`) opt-in dynamic shared memory cap: 99 KB (101,376 B).
pub const RTX_SMEM_CAP_BYTES: u32 = 99 * 1024;

pub fn cuda(ordinal: usize) -> Result<Device> {
    Device::new_cuda(ordinal)
}

/// Parse `nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits` output (`"8.9\n"` -> `Some("89")`).
pub fn parse_compute_cap(raw: &str) -> Option<String> {
    let s: String = raw.lines().map(str::trim).find(|l| !l.is_empty())?.chars().filter(|c| !c.is_whitespace() && *c != '.').collect();
    (s.len() >= 2 && s.bytes().all(|b| b.is_ascii_digit())).then_some(s)
}

/// Whether to select the <=99 KB kernel variant given `BRAIN_RTX_99K`, device opt-in smem, and kernel smem need.
pub fn should_use_99k(env_val: Option<&str>, dev_optin_smem: u32, needed_smem: u32) -> bool {
    match env_val {
        Some("1") => true,
        Some("0") => false,
        _ => dev_optin_smem < needed_smem,
    }
}

#[cfg(feature = "cuda")]
pub fn use_99k_kernel(dev: &candle_core::cuda_backend::CudaDevice, needed_smem: u32) -> bool {
    use candle_core::cuda_backend::cudarc::driver::sys::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN;
    static OPTIN: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let optin = *OPTIN.get_or_init(|| {
        dev.cuda_stream().context().attribute(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN).ok().and_then(|v| u32::try_from(v).ok()).unwrap_or(166_912)
    });
    let env_val = std::env::var("BRAIN_RTX_99K").ok();
    let use_99k = should_use_99k(env_val.as_deref(), optin, needed_smem);
    if use_99k {
        static LOGGED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        LOGGED.get_or_init(|| {
            eprintln!("brain-rt: using <=99 KB shared-memory kernels (max opt-in smem {optin} B, BRAIN_RTX_99K={env_val:?})");
        });
    }
    use_99k
}

#[cfg(test)]
mod tests {
    use super::{parse_compute_cap, should_use_99k, RTX_SMEM_CAP_BYTES};

    #[test]
    fn compute_cap_parser_handles_geforce_blackwell_multi_gpu_and_igpu_na() {
        assert_eq!(parse_compute_cap("8.9\n").as_deref(), Some("89"));
        assert_eq!(parse_compute_cap("8.6\n8.6\n").as_deref(), Some("86"));
        assert_eq!(parse_compute_cap(" 12.0 \n").as_deref(), Some("120"));
        assert_eq!(parse_compute_cap("[N/A]\n"), None);
        assert_eq!(parse_compute_cap("N/A"), None);
        assert_eq!(parse_compute_cap(""), None);
    }

    #[test]
    fn smem_gate_selects_99k_on_geforce_and_honors_env_overrides() {
        assert_eq!(RTX_SMEM_CAP_BYTES, 101_376);
        for needed in [113_664, 164_864] {
            assert!(should_use_99k(None, RTX_SMEM_CAP_BYTES, needed));
            assert!(!should_use_99k(None, 166_912, needed));
            assert!(should_use_99k(Some("1"), 166_912, needed));
            assert!(!should_use_99k(Some("0"), RTX_SMEM_CAP_BYTES, needed));
        }
    }
}
