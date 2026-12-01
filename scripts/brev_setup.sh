#!/usr/bin/env bash
# =============================================================================
# NVIDIA Brev (brev.nvidia.com) Launchable VM Setup Script for anvil-rt
# Recommended Brev Hardware: NVIDIA L4 (exercises <=99 KB GeForce/Ada tile tier)
#                            or NVIDIA A100 (exercises >=164 KB Ampere/Orin tier)
# Entry Notebook:            notebooks/anvil_rt_quickstart.ipynb
# =============================================================================
set -euo pipefail

echo "[anvil-rt] Starting NVIDIA Brev Launchable setup..."

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# 1. System build prerequisites (Ubuntu Brev VM)
if command -v apt-get >/dev/null 2>&1 && ! command -v pkg-config >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq build-essential pkg-config libssl-dev git curl
fi

# 2. Minimal Rust toolchain
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
export PATH="${HOME}/.cargo/bin:/usr/local/cuda/bin:${PATH}"

# 3. Minimal Python notebook + zero-PyTorch SDK runtime dependencies
python3 -m pip install -q --upgrade pip
python3 -m pip install -q jupyterlab ipykernel numpy huggingface_hub
python3 -m pip install -q --no-build-isolation --no-deps -e sdk/python || true

# 4. Pre-compile Rust + CUDA runtime & shared library (auto-detects GPU SM via nvidia-smi)
if command -v nvcc >/dev/null 2>&1; then
  echo "[anvil-rt] Compiling Rust + CUDA runtime (brain-rt + libbrain_rt)..."
  cargo build --release --manifest-path brain/rt/Cargo.toml --features cuda
  ./brain/rt/target/release/brain-rt --fast doctor --device cuda || true
else
  echo "[anvil-rt] No nvcc detected on host; compiling pure-Rust CPU twin..."
  cargo build --release --manifest-path brain/rt/Cargo.toml
fi

# 5. Pre-stage W8T weights if public on Hugging Face (or HF_TOKEN provided)
if [ ! -f "${REPO_ROOT}/pi05-libero-anvil-w8t/config.json" ]; then
  echo "[anvil-rt] Attempting pre-download of Aryan95614/pi05-libero-anvil-w8t..."
  python3 -c '
from huggingface_hub import snapshot_download
try:
    snapshot_download("Aryan95614/pi05-libero-anvil-w8t", local_dir="./pi05-libero-anvil-w8t")
    print("[anvil-rt] Pre-rotated W8T weights staged in ./pi05-libero-anvil-w8t")
except Exception as exc:
    print(f"[anvil-rt] Skipping boot weight download ({exc}); notebook Cell 2 will fetch on demand.")
'
fi

echo "[anvil-rt] Brev environment ready! Open notebooks/anvil_rt_quickstart.ipynb"
