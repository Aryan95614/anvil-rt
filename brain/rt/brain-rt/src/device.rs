//! Device selection, per-ordinal CUDA hardware capability caching, VRAM preflight, and 4-tier kernel auto-routing.
//!
//! Note: on the Jetson Orin Nano (`integrated = true`), CUDA's pooled (async) allocator is capped near 2.5 GB whatever
//! the pool settings (`examples/alloc_probe.rs`), so Jetson builds use bounded-LRU `cuMemAlloc` (`jetson-sync-alloc.sh`).

use candle_core::{Device, Result};

/// GeForce (`sm_86` / `sm_89` / `sm_120`) & Ada L4 opt-in dynamic shared memory cap: 99 KB (101,376 B).
pub const RTX_SMEM_CAP_BYTES: u32 = 99 * 1024;

/// Minimum total VRAM (MiB) required to host 3.3B `pi0.5` W8T weights + KV cache + scratch (~4.4 GiB).
pub const MIN_TOTAL_VRAM_MIB: u64 = 4_500;

/// Minimum free VRAM (MiB) required on discrete PCIe GPUs (`!integrated`) before loading `pi0.5` W8T.
pub const MIN_DISCRETE_FREE_VRAM_MIB: u64 = 4_300;

/// Pre-Ampere (`< sm_80`) GPUs unpack W8T weights into FP16 at load (`dequant_all_once`), needing ~6.5 GiB.
pub const MIN_PRE_AMPERE_VRAM_MIB: u64 = 6_500;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaCaps {
    pub ordinal: usize,
    pub name: String,
    pub compute_cap: u32,
    pub max_optin_smem: u32,
    pub integrated: bool,
    pub total_vram_mib: u64,
    pub free_vram_mib: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DeviceReport {
    pub backend: &'static str,
    pub device: String,
    pub gpu_name: Option<String>,
    pub compute_cap: Option<u32>,
    pub integrated_memory: bool,
    pub max_optin_smem_bytes: Option<u32>,
    pub total_vram_mib: Option<u64>,
    pub free_vram_mib: Option<u64>,
    pub fits_pi05_w8t: Option<bool>,
    pub tier: &'static str,
    pub recommended_dtype: &'static str,
    pub w8a8_kernel: &'static str,
    pub w8a8_smem_bytes: u32,
    pub attn_kernel: &'static str,
    pub attn_smem_bytes: u32,
}

pub fn cuda(ordinal: usize) -> Result<Device> {
    Device::new_cuda(ordinal)
}

/// Parse `"cpu"`, `"cuda"`, or `"cuda:N"` into a `candle_core::Device`.
pub fn parse_spec(d: &str) -> std::result::Result<Device, String> {
    match d {
        "cpu" => Ok(Device::Cpu),
        "cuda" => cuda(0).map_err(|e| e.to_string()),
        _ if d.starts_with("cuda:") => {
            let ord: usize = d["cuda:".len()..].parse().map_err(|_| format!("invalid cuda ordinal in {d:?}"))?;
            cuda(ord).map_err(|e| e.to_string())
        }
        _ => Err(format!("unknown device {d:?} (expected \"cpu\", \"cuda\", or \"cuda:N\")")),
    }
}

/// Parse `"cpu"`, `"cuda"`, or `"cuda:N"` into `None` (CPU) or `Some(ordinal)` without initializing cuBLAS/cuRAND.
pub fn parse_ordinal(d: &str) -> std::result::Result<Option<usize>, String> {
    match d {
        "cpu" => Ok(None),
        "cuda" => Ok(Some(0)),
        _ if d.starts_with("cuda:") => {
            let ord: usize = d["cuda:".len()..].parse().map_err(|_| format!("invalid cuda ordinal in {d:?}"))?;
            Ok(Some(ord))
        }
        _ => Err(format!("unknown device {d:?} (expected \"cpu\", \"cuda\", or \"cuda:N\")")),
    }
}

/// Parse `nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits` output (`"8.9\n"` -> `Some("89")`).
pub fn parse_compute_cap(raw: &str) -> Option<String> {
    let s: String = raw.lines().map(str::trim).find(|l| !l.is_empty())?.chars().filter(|c| !c.is_whitespace() && *c != '.').collect();
    (s.len() >= 2 && s.bytes().all(|b| b.is_ascii_digit())).then_some(s)
}

/// Clamp `build.rs` PTX compilation target to `>= 80` so pre-Ampere hosts still compile `sm_80` PTX cleanly.
pub fn clamp_ptx_arch(arch: &str) -> String {
    let digits: String = arch.bytes().take_while(u8::is_ascii_digit).map(char::from).collect();
    match digits.parse::<u32>() {
        Ok(cap) if cap < 80 => "80".into(),
        _ => arch.into(),
    }
}

/// Whether to select the <=99 KB kernel variant given `BRAIN_RTX_99K`, device opt-in smem, and kernel smem need.
pub fn should_use_99k(env_val: Option<&str>, dev_optin_smem: u32, needed_smem: u32) -> bool {
    match env_val {
        Some("1") => true,
        Some("0") => false,
        _ => dev_optin_smem < needed_smem,
    }
}

/// Whether `caps` has enough VRAM to load the 3.3B `pi0.5` W8T checkpoint.
/// On Tegra unified memory (`integrated == true`), Linux file page cache sits inside `cuMemGetInfo_v2` until reclaimed
/// via `POSIX_FADV_DONTNEED`, so total unified RAM governs fit; on discrete PCIe GPUs, live free VRAM is checked too.
pub fn fits_pi05_w8t(caps: &CudaCaps) -> bool {
    if caps.compute_cap < 80 {
        return caps.total_vram_mib >= MIN_PRE_AMPERE_VRAM_MIB
            && (caps.integrated || caps.free_vram_mib >= MIN_PRE_AMPERE_VRAM_MIB);
    }
    if caps.total_vram_mib < MIN_TOTAL_VRAM_MIB {
        return false;
    }
    caps.integrated || caps.free_vram_mib >= MIN_DISCRETE_FREE_VRAM_MIB
}

/// Actionable preflight VRAM check before reading 4.1 GiB of tensors (`BRAIN_SKIP_VRAM_CHECK=1` overrides).
pub fn check_vram_budget(caps: &CudaCaps, skip_env: Option<&str>) -> std::result::Result<(), String> {
    if skip_env == Some("1") || fits_pi05_w8t(caps) {
        return Ok(());
    }
    let req = if caps.compute_cap < 80 {
        format!(">= {MIN_PRE_AMPERE_VRAM_MIB} MiB free/total for pre-Ampere FP16 unpack")
    } else {
        format!(">= {MIN_DISCRETE_FREE_VRAM_MIB} MiB free and >= {MIN_TOTAL_VRAM_MIB} MiB total")
    };
    Err(format!(
        "insufficient CUDA memory on cuda:{} ({}, sm_{}): {} MiB free / {} MiB total \
         (3.3B pi0.5 W8T requires {req}). Close GPU apps to free VRAM, run on CPU \
         (`--device cpu --dtype f32`, ~4.5 GB RAM), benchmark on cloud (`modal run examples/modal_bench.py`), \
         or set BRAIN_SKIP_VRAM_CHECK=1 to override.",
        caps.ordinal, caps.name, caps.compute_cap, caps.free_vram_mib, caps.total_vram_mib
    ))
}

/// Pure hardware-tier classifier (unit-tested on CPU across CPU, T4 sm_75, 4/6 GB laptop RTX, Orin Tegra, and H100).
pub fn report_from_caps(device_label: &str, caps: Option<&CudaCaps>, env_99k: Option<&str>, gemm_v4: bool) -> DeviceReport {
    let Some(c) = caps else {
        return DeviceReport {
            backend: "cpu",
            device: device_label.to_string(),
            gpu_name: None,
            compute_cap: None,
            integrated_memory: false,
            max_optin_smem_bytes: None,
            total_vram_mib: None,
            free_vram_mib: None,
            fits_pi05_w8t: None,
            tier: "cpu_f32",
            recommended_dtype: "f32",
            w8a8_kernel: "cpu_twin",
            w8a8_smem_bytes: 0,
            attn_kernel: "cpu_twin",
            attn_smem_bytes: 0,
        };
    };
    let fits = Some(fits_pi05_w8t(c));
    if c.compute_cap < 80 {
        return DeviceReport {
            backend: "cuda",
            device: device_label.to_string(),
            gpu_name: Some(c.name.clone()),
            compute_cap: Some(c.compute_cap),
            integrated_memory: c.integrated,
            max_optin_smem_bytes: Some(c.max_optin_smem),
            total_vram_mib: Some(c.total_vram_mib),
            free_vram_mib: Some(c.free_vram_mib),
            fits_pi05_w8t: fits,
            tier: "cuda_pre_ampere_f16_cublas",
            recommended_dtype: "f16",
            w8a8_kernel: "cublas_f16_dequant_once",
            w8a8_smem_bytes: 0,
            attn_kernel: "candle_cublas_f16",
            attn_smem_bytes: 0,
        };
    }
    let w8a8_99k = should_use_99k(env_99k, c.max_optin_smem, crate::w8a8::GEMM_SMEM_3STAGE);
    let attn_99k = should_use_99k(env_99k, c.max_optin_smem, crate::attn::SMEM);
    let tier = if w8a8_99k || attn_99k {
        "cuda_sm80_plus_99k"
    } else if c.integrated {
        "cuda_tegra_164k"
    } else {
        "cuda_datacenter_164k"
    };
    let (w8a8_kernel, w8a8_smem_bytes) = if w8a8_99k {
        ("w8a8_gemm4_s2_bf16", crate::w8a8::GEMM_SMEM_2STAGE)
    } else if gemm_v4 {
        ("w8a8_gemm4_bf16", crate::w8a8::GEMM_SMEM_3STAGE)
    } else {
        ("w8a8_gemm3_bf16_gm2", crate::w8a8::GEMM_SMEM_3STAGE)
    };
    let (attn_kernel, attn_smem_bytes) = if attn_99k {
        ("attn_k32_bf16", crate::attn::SMEM_32)
    } else {
        ("attn_bf16", crate::attn::SMEM)
    };
    DeviceReport {
        backend: "cuda",
        device: device_label.to_string(),
        gpu_name: Some(c.name.clone()),
        compute_cap: Some(c.compute_cap),
        integrated_memory: c.integrated,
        max_optin_smem_bytes: Some(c.max_optin_smem),
        total_vram_mib: Some(c.total_vram_mib),
        free_vram_mib: Some(c.free_vram_mib),
        fits_pi05_w8t: fits,
        tier,
        recommended_dtype: "bf16",
        w8a8_kernel,
        w8a8_smem_bytes,
        attn_kernel,
        attn_smem_bytes,
    }
}

#[cfg(feature = "cuda")]
fn query_vram_mib(ctx: &candle_core::cuda_backend::cudarc::driver::CudaContext) -> (u64, u64) {
    let (free_b, total_b) = ctx
        .mem_get_info()
        .or_else(|_| ctx.total_mem().map(|t| (t, t)))
        .unwrap_or((0, 0));
    ((free_b as u64) / (1024 * 1024), (total_b as u64) / (1024 * 1024))
}

#[cfg(feature = "cuda")]
fn query_ctx_caps(ctx: &candle_core::cuda_backend::cudarc::driver::CudaContext) -> CudaCaps {
    use candle_core::cuda_backend::cudarc::driver::sys::CUdevice_attribute_enum::{
        CU_DEVICE_ATTRIBUTE_INTEGRATED, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    };
    let ordinal = ctx.ordinal();
    let name = ctx.name().unwrap_or_else(|_| format!("CUDA GPU {ordinal}"));
    let compute_cap = ctx
        .compute_capability()
        .ok()
        .and_then(|(maj, min)| u32::try_from(maj * 10 + min).ok())
        .unwrap_or(80);
    let max_optin_smem = ctx
        .attribute(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
        .ok()
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(166_912);
    let integrated = ctx.attribute(CU_DEVICE_ATTRIBUTE_INTEGRATED).map_or(false, |v| v != 0);
    let (free_vram_mib, total_vram_mib) = query_vram_mib(ctx);
    CudaCaps { ordinal, name, compute_cap, max_optin_smem, integrated, total_vram_mib, free_vram_mib }
}

#[cfg(feature = "cuda")]
fn caps_cache() -> &'static std::sync::Mutex<std::collections::HashMap<usize, CudaCaps>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<usize, CudaCaps>>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

#[cfg(feature = "cuda")]
pub fn cuda_caps(dev: &candle_core::cuda_backend::CudaDevice) -> CudaCaps {
    let stream = dev.cuda_stream();
    let ctx = stream.context();
    let ordinal = ctx.ordinal();
    let mut map = caps_cache().lock().unwrap();
    map.entry(ordinal).or_insert_with(|| query_ctx_caps(ctx)).clone()
}

#[cfg(feature = "cuda")]
pub fn cuda_caps_live(dev: &candle_core::cuda_backend::CudaDevice) -> CudaCaps {
    let stream = dev.cuda_stream();
    let ctx = stream.context();
    let ordinal = ctx.ordinal();
    let (free_mib, total_mib) = query_vram_mib(ctx);
    let mut map = caps_cache().lock().unwrap();
    let entry = map.entry(ordinal).or_insert_with(|| query_ctx_caps(ctx));
    entry.free_vram_mib = free_mib;
    if total_mib > 0 {
        entry.total_vram_mib = total_mib;
    }
    entry.clone()
}

/// Preflight VRAM check before reading multi-GB checkpoint tensors onto `device`.
pub fn preflight_vram(device: &Device) -> std::result::Result<(), String> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = device {
        let caps = cuda_caps_live(dev);
        let skip = std::env::var("BRAIN_SKIP_VRAM_CHECK").ok();
        return check_vram_budget(&caps, skip.as_deref());
    }
    let _ = device;
    Ok(())
}

#[cfg(feature = "cuda")]
pub fn supports_sm80_ptx(dev: &candle_core::cuda_backend::CudaDevice) -> bool {
    cuda_caps(dev).compute_cap >= 80
}

/// Whether `device` is an Ampere-or-newer CUDA GPU (`sm_80+`) capable of executing custom PTX kernels.
pub fn device_supports_sm80_ptx(device: &Device) -> bool {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = device {
        return supports_sm80_ptx(dev);
    }
    let _ = device;
    false
}

#[cfg(feature = "cuda")]
pub fn use_99k_kernel(dev: &candle_core::cuda_backend::CudaDevice, needed_smem: u32) -> bool {
    let caps = cuda_caps(dev);
    let env_val = std::env::var("BRAIN_RTX_99K").ok();
    let use_99k = should_use_99k(env_val.as_deref(), caps.max_optin_smem, needed_smem);
    if use_99k {
        static LOGGED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<usize>>> = std::sync::OnceLock::new();
        let set = LOGGED.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
        if set.lock().unwrap().insert(caps.ordinal) {
            eprintln!(
                "brain-rt: cuda:{} ({}, sm_{}) using <=99 KB shared-memory kernels (max opt-in smem {} B, BRAIN_RTX_99K={:?})",
                caps.ordinal, caps.name, caps.compute_cap, caps.max_optin_smem, env_val
            );
        }
    }
    use_99k
}

/// Fast (<5 ms, zero model weights) hardware capability, VRAM & kernel-routing inspection.
pub fn doctor(device_spec: &str) -> std::result::Result<DeviceReport, String> {
    let env_99k = std::env::var("BRAIN_RTX_99K").ok();
    let gemm_v4 = std::env::var("BRAIN_FAST").is_ok_and(|v| v == "1") || std::env::var("BRAIN_GEMM_V4").is_ok_and(|v| v == "1");
    match parse_ordinal(device_spec)? {
        None => Ok(report_from_caps("cpu", None, env_99k.as_deref(), gemm_v4)),
        #[cfg(feature = "cuda")]
        Some(ordinal) => {
            let ctx = candle_core::cuda_backend::cudarc::driver::CudaContext::new(ordinal).map_err(|e| format!("cuda:{ordinal}: {e:?}"))?;
            let (free_mib, total_mib) = query_vram_mib(&ctx);
            let caps = {
                let mut map = caps_cache().lock().unwrap();
                let entry = map.entry(ordinal).or_insert_with(|| query_ctx_caps(&ctx));
                entry.free_vram_mib = free_mib;
                if total_mib > 0 {
                    entry.total_vram_mib = total_mib;
                }
                entry.clone()
            };
            Ok(report_from_caps(&format!("cuda:{ordinal}"), Some(&caps), env_99k.as_deref(), gemm_v4))
        }
        #[cfg(not(feature = "cuda"))]
        Some(ordinal) => Err(format!("cannot inspect cuda:{ordinal}: brain-rt was built without `--features cuda`")),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        check_vram_budget, clamp_ptx_arch, doctor, fits_pi05_w8t, parse_compute_cap, parse_ordinal, report_from_caps,
        should_use_99k, CudaCaps, RTX_SMEM_CAP_BYTES,
    };

    #[test]
    fn compute_cap_parser_and_ptx_clamp_cover_turing_through_blackwell() {
        assert_eq!(parse_compute_cap("8.9\n").as_deref(), Some("89"));
        assert_eq!(parse_compute_cap("8.6\n8.6\n").as_deref(), Some("86"));
        assert_eq!(parse_compute_cap(" 12.0 \n").as_deref(), Some("120"));
        assert_eq!(parse_compute_cap("7.5\n").as_deref(), Some("75"));
        assert_eq!(parse_compute_cap("[N/A]\n"), None);
        assert_eq!(parse_compute_cap(""), None);

        assert_eq!(clamp_ptx_arch("70"), "80");
        assert_eq!(clamp_ptx_arch("75"), "80");
        assert_eq!(clamp_ptx_arch("80"), "80");
        assert_eq!(clamp_ptx_arch("89"), "89");
        assert_eq!(clamp_ptx_arch("90a"), "90a");
        assert_eq!(clamp_ptx_arch("120"), "120");
    }

    #[test]
    fn smem_gate_and_four_tier_hardware_routing_match_all_gpu_families() {
        assert_eq!(RTX_SMEM_CAP_BYTES, 101_376);
        for needed in [113_664, 164_864] {
            assert!(should_use_99k(None, RTX_SMEM_CAP_BYTES, needed));
            assert!(!should_use_99k(None, 166_912, needed));
            assert!(should_use_99k(Some("1"), 166_912, needed));
            assert!(!should_use_99k(Some("0"), RTX_SMEM_CAP_BYTES, needed));
        }

        // 1. CPU
        let cpu = doctor("cpu").unwrap();
        assert_eq!((cpu.backend, cpu.tier, cpu.recommended_dtype, cpu.fits_pi05_w8t), ("cpu", "cpu_f32", "f32", None));

        // 2. Pre-Ampere (Colab T4 sm_75, 15 GB VRAM)
        let t4 = CudaCaps {
            ordinal: 0,
            name: "Tesla T4".into(),
            compute_cap: 75,
            max_optin_smem: 65_536,
            integrated: false,
            total_vram_mib: 15_360,
            free_vram_mib: 14_900,
        };
        let r_t4 = report_from_caps("cuda:0", Some(&t4), None, true);
        assert_eq!(
            (r_t4.tier, r_t4.recommended_dtype, r_t4.w8a8_kernel, r_t4.fits_pi05_w8t),
            ("cuda_pre_ampere_f16_cublas", "f16", "cublas_f16_dequant_once", Some(true))
        );

        // 3. Consumer GeForce / Ada L4 (sm_89, 99 KB smem, 24 GB)
        let rtx = CudaCaps {
            ordinal: 1,
            name: "NVIDIA GeForce RTX 4090".into(),
            compute_cap: 89,
            max_optin_smem: 101_376,
            integrated: false,
            total_vram_mib: 24_564,
            free_vram_mib: 23_800,
        };
        let r_rtx = report_from_caps("cuda:1", Some(&rtx), None, true);
        assert_eq!(
            (r_rtx.tier, r_rtx.recommended_dtype, r_rtx.w8a8_kernel, r_rtx.attn_kernel, r_rtx.fits_pi05_w8t),
            ("cuda_sm80_plus_99k", "bf16", "w8a8_gemm4_s2_bf16", "attn_k32_bf16", Some(true))
        );

        // 4. Jetson Orin Tegra (sm_87, 164 KB smem, integrated = true, page cache holding RAM -> free = 2100 MiB)
        let orin = CudaCaps {
            ordinal: 0,
            name: "Orin".into(),
            compute_cap: 87,
            max_optin_smem: 166_912,
            integrated: true,
            total_vram_mib: 7_607,
            free_vram_mib: 2_100,
        };
        let r_orin = report_from_caps("cuda:0", Some(&orin), None, true);
        assert_eq!((r_orin.tier, r_orin.w8a8_kernel, r_orin.attn_kernel, r_orin.fits_pi05_w8t), ("cuda_tegra_164k", "w8a8_gemm4_bf16", "attn_bf16", Some(true)));

        // 5. Datacenter Ampere/Hopper/Blackwell (sm_90 H100, 228 KB smem, integrated = false)
        let h100 = CudaCaps {
            ordinal: 2,
            name: "NVIDIA H100".into(),
            compute_cap: 90,
            max_optin_smem: 232_448,
            integrated: false,
            total_vram_mib: 81_559,
            free_vram_mib: 80_900,
        };
        let r_h100 = report_from_caps("cuda:2", Some(&h100), None, true);
        assert_eq!((r_h100.tier, r_h100.w8a8_smem_bytes, r_h100.attn_smem_bytes), ("cuda_datacenter_164k", 113_664, 164_864));

        assert_eq!(parse_ordinal("cuda:3").unwrap(), Some(3));
        assert!(parse_ordinal("cuda:bad").is_err());
    }

    #[test]
    fn vram_preflight_catches_4gb_and_busy_6gb_laptop_gpus_and_allows_override() {
        // Entry-level 4 GB laptop GPU (RTX 3050 4GB)
        let rtx3050_4gb = CudaCaps {
            ordinal: 0,
            name: "NVIDIA GeForce RTX 3050 Laptop GPU".into(),
            compute_cap: 86,
            max_optin_smem: 101_376,
            integrated: false,
            total_vram_mib: 4_096,
            free_vram_mib: 3_500,
        };
        assert!(!fits_pi05_w8t(&rtx3050_4gb));
        let err = check_vram_budget(&rtx3050_4gb, None).unwrap_err();
        assert!(err.contains("RTX 3050 Laptop GPU") && err.contains("--device cpu") && err.contains("BRAIN_SKIP_VRAM_CHECK=1"), "{err}");
        assert!(check_vram_budget(&rtx3050_4gb, Some("1")).is_ok());

        // 6 GB laptop GPU (RTX 4050 6GB): fits when idle (4,900 MiB free), rejected when compositor eats 2.5 GiB (3,600 MiB free)
        let mut rtx4050_6gb = CudaCaps {
            ordinal: 0,
            name: "NVIDIA GeForce RTX 4050 Laptop GPU".into(),
            compute_cap: 89,
            max_optin_smem: 101_376,
            integrated: false,
            total_vram_mib: 6_144,
            free_vram_mib: 4_900,
        };
        assert!(check_vram_budget(&rtx4050_6gb, None).is_ok());
        rtx4050_6gb.free_vram_mib = 3_600;
        assert!(check_vram_budget(&rtx4050_6gb, None).is_err());
    }
}
