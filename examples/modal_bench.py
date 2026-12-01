#!/usr/bin/env python3
"""Modal cloud benchmark for `anvil-rt` across Ada L4 (`sm_89`, 99 KB smem) and Ampere A100 (`sm_80`, 164 KB smem).

Quick smoke check (<60s after image build, zero Hugging Face download):
    modal run examples/modal_bench.py --smoke

Full end-to-end pi0.5 W8A8 benchmark on both L4 and A100:
    modal run examples/modal_bench.py --iters 20
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("anvil-rt-bench")

image = (
    modal.Image.from_registry("nvidia/cuda:12.6.2-devel-ubuntu22.04", add_python="3.11")
    .apt_install("curl", "ca-certificates", "git", "pkg-config", "libssl-dev", "build-essential")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
    )
    .env(
        {
            "PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "CUDA_HOME": "/usr/local/cuda",
            # sm_80 PTX JITs cleanly across Ampere (A100), Ada (L4 / RTX 4090), Hopper (H100), and Blackwell.
            "CUDA_COMPUTE_CAP": "80",
        }
    )
    .pip_install("numpy>=1.24", "huggingface-hub>=0.23")
    .add_local_dir(str(REPO_ROOT / "brain" / "rt"), remote_path="/workspace/anvil-rt/brain/rt", copy=True)
    .add_local_dir(str(REPO_ROOT / "brain" / "golden"), remote_path="/workspace/anvil-rt/brain/golden", copy=True)
    .add_local_dir(str(REPO_ROOT / "include"), remote_path="/workspace/anvil-rt/include", copy=True)
    .add_local_dir(str(REPO_ROOT / "sdk" / "python"), remote_path="/workspace/anvil-rt/sdk/python", copy=True)
    .add_local_file(
        str(REPO_ROOT / "assets" / "sample_obs.safetensors"),
        remote_path="/workspace/anvil-rt/assets/sample_obs.safetensors",
        copy=True,
    )
    .run_commands(
        "cargo build --release --manifest-path /workspace/anvil-rt/brain/rt/Cargo.toml --features cuda",
        "python -m pip install -e /workspace/anvil-rt/sdk/python",
    )
)


def _run_gpu_suite(gpu_label: str, smoke: bool, repo_id: str, iters: int, hf_token: str | None) -> dict:
    import ctypes
    import json
    import statistics
    import struct
    import subprocess

    import anvil_rt
    from anvil_rt import AnvilEngine

    assert anvil_rt.has_cuda(), "Expected CUDA-enabled libbrain_rt on Modal GPU container"

    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()

    # Query CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN (attribute 97) via libcuda.so.1
    libcuda = ctypes.CDLL("libcuda.so.1")
    libcuda.cuInit(0)
    dev = ctypes.c_int(0)
    libcuda.cuDeviceGet(ctypes.byref(dev), 0)
    optin_smem = ctypes.c_int(0)
    libcuda.cuDeviceGetAttribute(ctypes.byref(optin_smem), 97, dev.value)
    smem_bytes = int(optin_smem.value)
    tier = "<=99 KB (2-stage 74 KB W8A8 + 97 KB BN=32 Attn)" if smem_bytes <= 101_376 else "164 KB (3-stage 111 KB W8A8 + 161 KB BN=64 Attn)"

    obs_path = Path("/workspace/anvil-rt/assets/sample_obs.safetensors")
    with open(obs_path, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        obs_hdr = json.loads(fh.read(hdr_len))

    cli_help = subprocess.check_output(
        ["/workspace/anvil-rt/brain/rt/target/release/brain-rt", "--fast", "--help"],
        text=True,
    )
    assert "--rtx-99k" in cli_help

    result: dict = {
        "target": gpu_label,
        "nvidia_smi": smi,
        "max_optin_smem_bytes": smem_bytes,
        "selected_kernel_tier": tier,
        "anvil_rt_version": anvil_rt.version(),
        "has_cuda": anvil_rt.has_cuda(),
        "sample_obs_tensors": sorted(k for k in obs_hdr if k != "__metadata__"),
    }

    if smoke:
        return result

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    from huggingface_hub import snapshot_download

    weights_dir = snapshot_download(repo_id=repo_id, token=hf_token)
    with AnvilEngine(weights_dir, device="cuda", dtype="bf16", fast=True) as engine:
        # Warmup chunk (captures CUDA graph / JITs PTX if needed)
        actions, warmup_t = engine.infer_safetensors(obs_path, action_dims=7)
        totals, prefixes, denoises = [], [], []
        for _ in range(iters):
            actions, t = engine.infer_safetensors(obs_path, action_dims=7)
            totals.append(t.total_ms)
            prefixes.append(t.prefix_ms)
            denoises.append(t.denoise_ms)

    totals_sorted = sorted(totals)
    p99_idx = min(len(totals_sorted) - 1, int(round(0.99 * (len(totals_sorted) - 1))))
    result.update(
        {
            "actions_shape": list(actions.shape),
            "warmup_ms": round(warmup_t.total_ms, 2),
            "p50_total_ms": round(statistics.median(totals_sorted), 2),
            "p99_total_ms": round(totals_sorted[p99_idx], 2),
            "mean_prefix_ms": round(statistics.mean(prefixes), 2),
            "mean_denoise_ms": round(statistics.mean(denoises), 2),
        }
    )
    return result


@app.function(gpu="L4", image=image, timeout=600)
def bench_l4(smoke: bool = False, repo_id: str = "Aryan95614/pi05-libero-anvil-w8t", iters: int = 10, hf_token: str | None = None) -> dict:
    return _run_gpu_suite("NVIDIA L4 (Ada sm_89)", smoke, repo_id, iters, hf_token)


@app.function(gpu="A100", image=image, timeout=600)
def bench_a100(smoke: bool = False, repo_id: str = "Aryan95614/pi05-libero-anvil-w8t", iters: int = 10, hf_token: str | None = None) -> dict:
    return _run_gpu_suite("NVIDIA A100 (Ampere sm_80)", smoke, repo_id, iters, hf_token)


@app.local_entrypoint()
def main(smoke: bool = False, repo_id: str = "Aryan95614/pi05-libero-anvil-w8t", iters: int = 10) -> None:
    import json

    hf_token = os.environ.get("HF_TOKEN")
    l4_handle = bench_l4.spawn(smoke=smoke, repo_id=repo_id, iters=iters, hf_token=hf_token)
    a100_handle = bench_a100.spawn(smoke=smoke, repo_id=repo_id, iters=iters, hf_token=hf_token)
    for res in (l4_handle.get(), a100_handle.get()):
        print(json.dumps(res, indent=2))
