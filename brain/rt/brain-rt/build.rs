// With `--features cuda`, compiles kernels/*.cu to PTX for the Jetson Orin (sm_87) with nvcc; the PTX is embedded in the
// binary and loaded through candle's custom-kernel API. Without the feature (the Mac) it does nothing.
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
}
