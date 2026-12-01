// With `--features cuda`, compiles kernels/*.cu to PTX for the Jetson Orin (sm_87) with nvcc; the PTX is embedded in the
// binary and loaded through candle's custom-kernel API. Without the feature (the Mac) it does nothing. With `--features
// trt` it also builds the TensorRT shim (see below).
use std::{env, path::PathBuf, process::Command};

fn parse_compute_cap(raw: &str) -> Option<String> {
    raw.lines()
        .filter_map(|line| {
            let s: String = line.trim().chars().filter(|c| !c.is_whitespace() && *c != '.').collect();
            (s.len() >= 2 && s.bytes().all(|b| b.is_ascii_digit()))
                .then(|| s.parse::<u32>().ok().map(|num| (num, s)))
                .flatten()
        })
        .min_by_key(|(num, _)| *num)
        .map(|(_, s)| s)
}

fn clamp_ptx_arch(arch: &str) -> String {
    let digits: String = arch.bytes().take_while(u8::is_ascii_digit).map(char::from).collect();
    match digits.parse::<u32>() {
        Ok(cap) if cap < 80 => "80".into(),
        _ => arch.into(),
    }
}

fn nvcc_supports_ptx_arch(nvcc: &std::path::Path, arch: &str, out: &std::path::Path) -> bool {
    let probe_cu = out.join("_arch_probe.cu");
    let probe_ptx = out.join("_arch_probe.ptx");
    let _ = std::fs::write(&probe_cu, "");
    let ok = Command::new(nvcc)
        .args(["--ptx", &format!("-arch=sm_{arch}"), "-o"])
        .arg(&probe_ptx)
        .arg(&probe_cu)
        .output()
        .is_ok_and(|o| o.status.success());
    let _ = std::fs::remove_file(&probe_cu);
    let _ = std::fs::remove_file(&probe_ptx);
    ok
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let cuda = env::var("CUDA_HOME")
        .or_else(|_| env::var("CUDA_PATH"))
        .unwrap_or_else(|_| "/usr/local/cuda".into());
    let nvcc_name = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    let nvcc_in_cuda = PathBuf::from(&cuda).join("bin").join(nvcc_name);
    let nvcc = if nvcc_in_cuda.is_file() { nvcc_in_cuda } else { PathBuf::from(nvcc_name) };
    let arch = env::var("CUDA_COMPUTE_CAP")
        .ok()
        .map(|v| v.trim().replace('.', ""))
        .filter(|v| !v.is_empty())
        .or_else(|| {
            Command::new("nvidia-smi")
                .args(["--query-gpu=compute_cap", "--format=csv,noheader,nounits"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .and_then(|s| parse_compute_cap(&s))
        })
        .unwrap_or_else(|| "87".into());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    // Custom PTX kernels use sm_80 instructions (cp.async, ldmatrix, mma.sync bf16/s8):
    // - Clamp pre-Ampere GPUs (e.g. sm_75 T4) to sm_80 so PTX compiles (runtime gates sm_80 PTX off on < sm_80).
    // - Fall back to forward-compatible sm_80 PTX when nvcc predates a newer GPU (e.g. sm_120 Blackwell on CUDA 12.6).
    let candidate = clamp_ptx_arch(&arch);
    let ptx_arch = if candidate != "80" && !nvcc_supports_ptx_arch(&nvcc, &candidate, &out) {
        println!("cargo:warning=nvcc does not support sm_{candidate}; compiling forward-compatible sm_80 PTX");
        "80".to_string()
    } else {
        candidate
    };
    for name in ["w8_dequant", "fused", "w8_gemm", "w8a8", "attn", "glue"] {
        let st = Command::new(&nvcc)
            .args(["--ptx", "-O3", "-std=c++17", "-D_USE_MATH_DEFINES", &format!("-arch=sm_{ptx_arch}"), &format!("kernels/{name}.cu"), "-o"])
            .arg(out.join(format!("{name}.ptx")))
            .status()
            .expect("run nvcc (set CUDA_HOME or CUDA_PATH)");
        assert!(st.success(), "nvcc failed on kernels/{name}.cu");
    }
    // `--features flashinfer`: FlashInfer's prefill attention (kernels/fi_attn.cu), compiled for this GPU.
    if env::var_os("CARGO_FEATURE_FLASHINFER").is_some() {
        println!("cargo:rerun-if-env-changed=FLASHINFER_DIR");
        let fi = env::var("FLASHINFER_DIR").expect("FLASHINFER_DIR (FlashInfer v0.7.2.post1 checkout)");
        let cccl = env::var("CCCL_DIR").expect("CCCL_DIR (CCCL v3.5.0 checkout)");
        let obj = out.join("brain_fi.o");
        let st = Command::new(PathBuf::from(&cuda).join("bin/nvcc"))
            .args(["-O2", "-std=c++17", &format!("-arch=sm_{arch}"), "-Xcompiler", "-fPIC", "-c", "kernels/fi_attn.cu"])
            .arg(format!("-I{cccl}/libcudacxx/include"))
            .arg(format!("-I{cccl}/cub"))
            .arg(format!("-I{cccl}/thrust"))
            .arg(format!("-I{fi}/include"))
            .arg("-o")
            .arg(&obj)
            .status()
            .expect("run nvcc on fi_attn.cu");
        assert!(st.success(), "nvcc failed on kernels/fi_attn.cu");
        let st = Command::new("ar").arg("rcs").arg(out.join("libbrain_fi.a")).arg(&obj).status().expect("run ar");
        assert!(st.success(), "ar failed");
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-search=native={cuda}/lib64");
        println!("cargo:rustc-link-lib=static=brain_fi");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
    // `--features ltune`: the timed-kernel cuBLASLt matmul (kernels/ltune.cu).
    if env::var_os("CARGO_FEATURE_LTUNE").is_some() {
        let obj = out.join("brain_ltune.o");
        let st = Command::new(PathBuf::from(&cuda).join("bin/nvcc"))
            .args(["-O2", "-std=c++17", &format!("-arch=sm_{arch}"), "-Xcompiler", "-fPIC", "-c", "kernels/ltune.cu", "-o"])
            .arg(&obj)
            .status()
            .expect("run nvcc on ltune.cu");
        assert!(st.success(), "nvcc failed on kernels/ltune.cu");
        let st = Command::new("ar").arg("rcs").arg(out.join("libbrain_ltune.a")).arg(&obj).status().expect("run ar");
        assert!(st.success(), "ar failed");
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-search=native={cuda}/lib64");
        println!("cargo:rustc-link-lib=static=brain_ltune");
        println!("cargo:rustc-link-lib=dylib=cublasLt");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
    // `--features w8tl`: TensorRT-LLM's int8 weight-only GEMM (kernels/w8tl.cu) and the TensorRT-LLM sources it needs.
    if env::var_os("CARGO_FEATURE_W8TL").is_some() {
        println!("cargo:rerun-if-env-changed=TRTLLM_DIR");
        let t = env::var("TRTLLM_DIR").expect("TRTLLM_DIR (TensorRT-LLM v0.15.0 checkout)") + "/cpp";
        let cut = env::var("CUTLASS_TRTLLM_DIR").expect("CUTLASS_TRTLLM_DIR (CUTLASS 19b4c5e)");
        let gemm = out.join("w8tl_gemm.cu");
        std::fs::write(&gemm, format!(
            "#include \"{t}/tensorrt_llm/kernels/cutlass_kernels/fpA_intB_gemm/bf16_int8_gemm_fg_scaleonly.cu\"\n\
             #include \"{t}/tensorrt_llm/kernels/cutlass_kernels/fpA_intB_gemm/launchers/fpA_intB_launcher_sm90.inl\"\n")).unwrap();
        let srcs: Vec<PathBuf> = vec![
            PathBuf::from("kernels/w8tl.cu"),
            gemm,
            format!("{t}/tensorrt_llm/kernels/cutlass_kernels/cutlass_preprocessors.cpp").into(),
            format!("{t}/tensorrt_llm/kernels/cutlass_kernels/cutlass_heuristic.cpp").into(),
            format!("{t}/tensorrt_llm/common/assert.cpp").into(),
            format!("{t}/tensorrt_llm/common/logger.cpp").into(),
            format!("{t}/tensorrt_llm/common/stringUtils.cpp").into(),
            format!("{t}/tensorrt_llm/common/tllmException.cpp").into(),
            format!("{t}/tensorrt_llm/common/envUtils.cpp").into(),
            format!("{t}/tensorrt_llm/common/cudaDriverWrapper.cpp").into(),
        ];
        let mut objs = Vec::new();
        for (i, src) in srcs.iter().enumerate() {
            let obj = out.join(format!("w8tl_{i}.o"));
            let st = Command::new(PathBuf::from(&cuda).join("bin/nvcc"))
                .args(["-O2", "-std=c++17", &format!("-arch=sm_{arch}"), "-DENABLE_BF16", "--expt-relaxed-constexpr"])
                .args(["--expt-extended-lambda", "-Xcompiler", "-fPIC", "-x", "cu", "-c"])
                .arg(src)
                .args([format!("-I{t}"), format!("-I{t}/include"), format!("-I{t}/tensorrt_llm/cutlass_extensions/include")])
                .args([format!("-I{cut}/include"), format!("-I{cut}/tools/util/include")])
                .arg("-o")
                .arg(&obj)
                .status()
                .expect("run nvcc for w8tl");
            assert!(st.success(), "nvcc failed on {}", src.display());
            objs.push(obj);
        }
        let st = Command::new("ar").arg("rcs").arg(out.join("libbrain_w8tl.a")).args(&objs).status().expect("run ar");
        assert!(st.success(), "ar failed");
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-search=native={cuda}/lib64");
        println!("cargo:rustc-link-lib=static=brain_w8tl");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=cuda");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
    // `--features trt`: the C shim over the TensorRT runtime (trt/shim.cpp), linked against libnvinfer.
    if env::var_os("CARGO_FEATURE_TRT").is_some() {
        println!("cargo:rerun-if-changed=trt");
        let obj = out.join("brain_trt.o");
        let st = Command::new("c++")
            .args(["-O2", "-fPIC", "-std=c++17", "-c", "trt/shim.cpp", "-I/usr/include/aarch64-linux-gnu"])
            .arg(format!("-I{cuda}/include"))
            .arg("-o")
            .arg(&obj)
            .status()
            .expect("run c++");
        assert!(st.success(), "c++ failed on trt/shim.cpp");
        let st = Command::new("ar").arg("rcs").arg(out.join("libbrain_trt.a")).arg(&obj).status().expect("run ar");
        assert!(st.success(), "ar failed");
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-search=native={cuda}/lib64");
        println!("cargo:rustc-link-lib=static=brain_trt");
        println!("cargo:rustc-link-lib=dylib=nvinfer");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
