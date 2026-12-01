"""Hatchling wheel build hook: compiles `libbrain_rt` via Cargo when installing from source/git."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

try:
    from hatchling.builders.hooks.plugin.interface import BuildHookInterface
except ImportError:  # pragma: no cover - allows unit-testing helper functions without hatchling installed
    class BuildHookInterface:  # type: ignore[no-redef]
        def __init__(self, root: str, *args: Any, **kwargs: Any) -> None:
            self.root = root


def shared_lib_names(plat: str = sys.platform) -> tuple[str, str, str]:
    """Return `(cargo_output_name, bundled_cuda_name, bundled_cpu_name)` for `plat`."""
    if plat == "darwin":
        return ("libbrain_rt.dylib", "libbrain_rt_cuda.dylib", "libbrain_rt.dylib")
    if plat == "win32":
        return ("brain_rt.dll", "brain_rt_cuda.dll", "brain_rt.dll")
    return ("libbrain_rt.so", "libbrain_rt_cuda.so", "libbrain_rt.so")


def find_nvcc(env: dict[str, str], plat: str = sys.platform) -> str | None:
    nvcc_bin = "nvcc.exe" if plat == "win32" else "nvcc"
    for var in ("CUDA_HOME", "CUDA_PATH"):
        cuda_root = env.get(var, "").strip()
        if cuda_root:
            cand = Path(cuda_root) / "bin" / nvcc_bin
            if cand.is_file():
                return str(cand)
    if plat != "win32":
        default_nvcc = Path("/usr/local/cuda/bin/nvcc")
        if default_nvcc.is_file():
            return str(default_nvcc)
    return shutil.which(nvcc_bin, path=env.get("PATH"))


def parse_compute_cap(raw: str) -> str | None:
    """Parse `nvidia-smi` compute_cap lines, selecting the minimum numeric cap across mixed multi-GPU hosts."""
    candidates: list[tuple[int, str]] = []
    for line in raw.splitlines():
        s = "".join(ch for ch in line.strip() if not ch.isspace() and ch != ".")
        if len(s) >= 2 and s.isdigit():
            candidates.append((int(s), s))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def nvcc_supports_arch(nvcc: str, arch: str, env: dict[str, str]) -> bool:
    try:
        with tempfile.TemporaryDirectory(prefix="anvil_nvcc_probe_") as tmp:
            probe_cu = Path(tmp) / "probe.cu"
            probe_ptx = Path(tmp) / "probe.ptx"
            probe_cu.write_text("", encoding="utf-8")
            res = subprocess.run(
                [nvcc, "--ptx", f"-arch={arch}", str(probe_cu), "-o", str(probe_ptx)],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return res.returncode == 0
    except OSError:
        return False


def resolve_cargo_target_dir(rt_dir: Path, env: dict[str, str]) -> Path:
    """Resolve Cargo's target directory, honoring `CARGO_TARGET_DIR` (absolute or relative to `rt_dir`)."""
    override = env.get("CARGO_TARGET_DIR", "").strip()
    if override:
        p = Path(override).expanduser()
        return p if p.is_absolute() else (rt_dir / p)
    return rt_dir / "target"


def resolve_cuda_compute_cap(
    nvcc: str,
    env: dict[str, str],
    detected_cap: str | None = None,
    probe_fn: Any = nvcc_supports_arch,
) -> str | None:
    """Return a `CUDA_COMPUTE_CAP` override when `nvcc` predates the resident GPU (e.g. RTX 5090 sm_120 on CUDA 12.6)."""
    if env.get("CUDA_COMPUTE_CAP", "").strip():
        return env["CUDA_COMPUTE_CAP"].strip()
    cap = detected_cap
    if cap is None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"],
                env=env,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            cap = parse_compute_cap(out)
        except Exception:
            cap = None
    if not cap:
        return None
    cap_num = int(cap)
    # Upstream `candle-kernels` (`bindgen_cuda`) appends `a` for cap >= 90 (`compute_120a`), which fails on CUDA < 12.8.
    candle_arch = f"compute_{cap}a" if cap_num >= 90 else f"compute_{cap}"
    if not probe_fn(nvcc, candle_arch, env) or (cap_num >= 80 and not probe_fn(nvcc, f"sm_{cap}", env)):
        return "80"
    return None


MAX_CUDARC_CUDA_VERSION = (13, 4)


def resolve_cudarc_cuda_version(
    nvcc: str,
    env: dict[str, str],
    version_output: str | None = None,
) -> str | None:
    """Clamp `CUDARC_CUDA_VERSION` when `nvcc` is newer than the pinned cudarc build.rs table (e.g. CUDA 13.5+)."""
    if env.get("CUDARC_CUDA_VERSION", "").strip():
        return env["CUDARC_CUDA_VERSION"].strip()
    raw = version_output
    if raw is None:
        try:
            raw = subprocess.check_output([nvcc, "--version"], env=env, stderr=subprocess.STDOUT, text=True)
        except Exception:
            return None
    m = re.search(r"release\s+(\d+)\.(\d+)", raw)
    if not m:
        return None
    ver = (int(m.group(1)), int(m.group(2)))
    if ver > MAX_CUDARC_CUDA_VERSION:
        return f"{MAX_CUDARC_CUDA_VERSION[0]}.{MAX_CUDARC_CUDA_VERSION[1]}"
    return None


def prepare_build_env(base_env: dict[str, str] | None = None, plat: str = sys.platform, machine: str | None = None) -> dict[str, str]:
    env = dict(base_env if base_env is not None else os.environ)
    arch = (machine or platform.machine()).lower()
    extra_paths = [str(Path.home() / ".cargo" / "bin")]
    if Path("/usr/local/cuda/bin").is_dir():
        extra_paths.append("/usr/local/cuda/bin")
    env["PATH"] = os.pathsep.join([*extra_paths, env.get("PATH", "")])

    if plat.startswith("linux") and arch in ("aarch64", "arm64"):
        rf = env.get("RUSTFLAGS", "")
        if "+fp16" not in rf and "target-cpu" not in rf:
            env["RUSTFLAGS"] = f"{rf} -C target-feature=+fp16".strip()
    return env


class CustomBuildHook(BuildHookInterface):
    PLUGIN_NAME = "custom"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._stage_dir: Path | None = None

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        build_data["pure_python"] = False
        bundled_dir = Path(self.root) / "src" / "anvil_rt" / "_lib"
        if os.environ.get("ANVIL_RT_SKIP_CARGO_BUILD") == "1":
            return
        if bundled_dir.is_dir() and any(p.is_file() and "brain_rt" in p.name for p in bundled_dir.iterdir()):
            return

        repo_root = Path(self.root).resolve().parents[1]
        manifest = repo_root / "brain" / "rt" / "Cargo.toml"
        if not manifest.is_file():
            return

        env = prepare_build_env()
        cargo = shutil.which("cargo", path=env.get("PATH"))
        if not cargo:
            raise RuntimeError("`cargo` not found on PATH; install Rust via https://rustup.rs to build anvil-rt from source.")

        cargo_lib, cuda_dest, cpu_dest = shared_lib_names()
        rt_dir = repo_root / "brain" / "rt"
        target_root = resolve_cargo_target_dir(rt_dir, env)
        target_release = target_root / "release"
        self._stage_dir = Path(tempfile.mkdtemp(prefix="anvil_rt_wheel_"))
        force_include = build_data.setdefault("force_include", {})

        nvcc = find_nvcc(env)
        if nvcc is not None:
            if Path("/etc/nv_tegra_release").exists() and not (rt_dir / ".cargo" / "config.toml").exists():
                subprocess.check_call(["bash", str(rt_dir / "jetson-sync-alloc.sh")], cwd=str(rt_dir), env=env)
            cudarc_ver = resolve_cudarc_cuda_version(nvcc, env)
            if cudarc_ver:
                env["CUDARC_CUDA_VERSION"] = cudarc_ver
            cap_override = resolve_cuda_compute_cap(nvcc, env)
            if cap_override:
                env["CUDA_COMPUTE_CAP"] = cap_override
            subprocess.check_call(
                [cargo, "build", "--release", "--manifest-path", str(manifest), "--lib", "--features", "cuda"],
                env=env,
                cwd=str(rt_dir),
            )
            staged_cuda = self._stage_dir / cuda_dest
            shutil.copy2(target_release / cargo_lib, staged_cuda)
            force_include[str(staged_cuda)] = f"anvil_rt/_lib/{cuda_dest}"

        cpu_target = target_root / "wheel-cpu"
        subprocess.check_call(
            [cargo, "build", "--release", "--manifest-path", str(manifest), "--lib", "--target-dir", str(cpu_target)],
            env=env,
            cwd=str(rt_dir),
        )
        staged_cpu = self._stage_dir / cpu_dest
        shutil.copy2(cpu_target / "release" / cargo_lib, staged_cpu)
        force_include[str(staged_cpu)] = f"anvil_rt/_lib/{cpu_dest}"

    def finalize(self, version: str, build_data: dict[str, Any], artifact_path: str) -> None:
        if self._stage_dir is not None and self._stage_dir.exists():
            shutil.rmtree(self._stage_dir, ignore_errors=True)
            self._stage_dir = None
