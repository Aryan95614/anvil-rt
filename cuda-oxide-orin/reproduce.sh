#!/usr/bin/env bash
# Reproduces the cuda-oxide vs nvcc interleaved benchmarks on Jetson Orin (JetPack 6 / CUDA 12.6).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d cuda-rust ]; then
  git clone https://github.com/NVIDIA/cuda-rust.git
fi
git -C cuda-rust checkout dff7767e702457d5070f3649fd73d9fa425c40e3

EX=cuda-rust/cuda-oxide/crates/rustc-codegen-cuda/examples
cp -r examples/* "$EX"/

(
  cd cuda-rust/cuda-oxide
  for k in w8t_port axpy_port mma_port; do
    cargo run -p cargo-oxide -- inspect "$k" --arch sm_87
  done
)

nvcc -O3 -arch=sm_87 --ptx c/w8_dequant.cu -o w8_dequant.ptx
nvcc -O3 -arch=sm_87 --ptx c/axpy.cu -o axpy.ptx

W8T_PTX=$(find cuda-rust -name 'w8t_port*.ptx' | head -1)
AXPY_PTX=$(find cuda-rust -name 'axpy_port*.ptx' | head -1)
[ -n "$W8T_PTX" ] || { echo "w8t_port PTX not found under cuda-rust/" >&2; exit 1; }
[ -n "$AXPY_PTX" ] || { echo "axpy_port PTX not found under cuda-rust/" >&2; exit 1; }

cargo run --release --manifest-path host/Cargo.toml -- w8t \
  "nvcc=w8_dequant.ptx=w8t_dequant_bf16=c" \
  "rust_naive=${W8T_PTX}=w8t_dequant_bf16=rust" \
  "rust_wide=${W8T_PTX}=w8t_dequant_bf16_wide=rust" \
  "rust_vec=${W8T_PTX}=w8t_dequant_bf16_vec=rust"

cargo run --release --manifest-path host/Cargo.toml -- axpy \
  "plain=axpy.ptx=axpy_plain=c" \
  "restrict=axpy.ptx=axpy_restrict=c" \
  "rust=${AXPY_PTX}=axpy=rust"
