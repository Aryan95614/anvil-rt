// With `--features cuda`, compiles kernels/*.cu to PTX for the Jetson Orin (sm_87) with nvcc; the PTX is embedded in the
// binary and loaded through candle's custom-kernel API. Without the feature (the Mac) it does nothing. With `--features
// trt` it also builds the TensorRT shim (see below).
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let cuda = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into());
    let arch = env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| "87".into());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    for name in ["w8_dequant", "fused", "w8_gemm"] {
        let st = Command::new(PathBuf::from(&cuda).join("bin/nvcc"))
            .args(["--ptx", "-O3", &format!("-arch=sm_{arch}"), &format!("kernels/{name}.cu"), "-o"])
            .arg(out.join(format!("{name}.ptx")))
            .status()
            .expect("run nvcc (set CUDA_HOME)");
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
