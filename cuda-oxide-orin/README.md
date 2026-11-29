# `cuda-oxide` on Jetson Orin Nano (`sm_87`, JetPack 6 / CUDA 12.6)

Standalone `no_std` Rust GPU kernels compiled to `sm_87` PTX 7.4 via NVIDIA's [`cuda-oxide`](https://github.com/NVIDIA/cuda-rust) (`rustc-codegen-cuda` at upstream commit `dff7767e702457d5070f3649fd73d9fa425c40e3`, zero patches to upstream), loaded on stock JetPack 6 (CUDA 12.6) through `cudarc` without reflashing the board to CUDA 13.

All timings were collected interleaved (350 rounds, last 50 measured) on a physical 8 GB Jetson Orin Nano Super (`MAXN_SUPER`), with every output element verified bit-for-bit against a CPU reference (`0` differing elements).

## Results on Jetson Orin Nano (`sm_87`)

### 1. `w8t_dequant_bf16` (`2048 × 16384`, group `128`, 33.5M weights → bf16)

Port of `brain/rt/brain-rt/kernels/w8_dequant.cu` (`w8t_dequant_bf16`):

| Implementation | Kernel | Median (ms) | Diffs vs CPU | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `nvcc` C++ | `c/w8_dequant.cu` (`w8t_dequant_bf16`) | **1.102** | `0 / 33,554,432` | `uint2` + `2 × float4` loads, `uint4` store |
| `cuda-oxide` Rust (naive) | `w8t_dequant_bf16` | 2.45 | `0 / 33,554,432` | Scalar `ld.global.nc.b8` / `st.global.b16` |
| `cuda-oxide` Rust (wide) | `w8t_dequant_bf16_wide` | 1.39 | `0 / 33,554,432` | `u64` / `[f32; 8]` reads |
| **`cuda-oxide` Rust (aligned vec)** | **`w8t_dequant_bf16_vec`** | **1.113** | **`0 / 33,554,432`** | `#[repr(C, align(16))]` `F4`/`U4`/`U2` → `ld/st.global.v4` (**within 1.0% of `nvcc`**) |

### 2. Aliasing & `ld.global.nc` (`axpy`, `33,554,432` `f32`, `64` elems/thread)

Rust's `&[f32]` + `DisjointSlice<f32>` borrow rules emit LLVM `noalias` automatically, unlocking read-only texture cache loads (`ld.global.nc`) and full memory-level parallelism without manual `__restrict__`:

| Implementation | Kernel | Median (ms) | Diffs vs CPU |
| :--- | :--- | ---: | ---: |
| `nvcc` C++ (plain pointers) | `axpy_plain` | 66.0 | `0 / 33,554,432` |
| `nvcc` C++ (`__restrict__`) | `axpy_restrict` | **21.6** | `0 / 33,554,432` |
| **`cuda-oxide` Rust (`&[f32]` + `DisjointSlice`)** | **`axpy`** | **21.6** | **`0 / 33,554,432`** |

### 3. `int8` Tensor Core MMA (`mma_port`)

`examples/mma_port/src/main.rs` ports `brain-rt`'s `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` peak and shared-memory inner loop (`cuda_device::wmma::mma_m16n8k32_s32_s8`) to `no_std` Rust.

## Reproducing on a Jetson Orin (JetPack 6 / CUDA 12.6)

The upstream `cuda-rust` host crates target CUDA 13, but `rustc-codegen-cuda` emits standard PTX 7.4 for `sm_87` that runs directly on JetPack 6's CUDA 12.6 driver via `host/`:

```bash
# 1. Clone NVIDIA/cuda-rust at commit dff7767e702457d5070f3649fd73d9fa425c40e3
git clone https://github.com/NVIDIA/cuda-rust.git
git -C cuda-rust checkout dff7767e702457d5070f3649fd73d9fa425c40e3

# 2. Copy the device examples into cuda-oxide
cp -r examples/* cuda-rust/cuda-oxide/crates/rustc-codegen-cuda/examples/

# 3. Compile Rust kernels to sm_87 PTX
cd cuda-rust/cuda-oxide
cargo run -p cargo-oxide -- inspect w8t_port --arch sm_87
cargo run -p cargo-oxide -- inspect axpy_port --arch sm_87
cargo run -p cargo-oxide -- inspect mma_port --arch sm_87

# 4. Compile C++ twins to sm_87 PTX
nvcc -O3 -arch=sm_87 --ptx c/w8_dequant.cu -o w8_dequant.ptx
nvcc -O3 -arch=sm_87 --ptx c/axpy.cu -o axpy.ptx

# 5. Run interleaved A/B benchmark on GPU via cudarc host
cargo run --release --manifest-path host/Cargo.toml -- \
  w8t nvcc=w8_dequant.ptx=w8t_dequant_bf16=c \
      rust_vec=w8t_port.ptx=w8t_dequant_bf16_vec=rust
```
