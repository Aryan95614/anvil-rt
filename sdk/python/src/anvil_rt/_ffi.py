"""Low-level `ctypes` bindings for `include/anvil_rt.h` (`libbrain_rt_cuda` / `libbrain_rt`)."""

from __future__ import annotations

import ctypes
import json
import os
import sys
import sysconfig
from pathlib import Path
from typing import Any, Callable

ANVIL_RT_FLAG_FAST = 1 << 0
ANVIL_RT_FLAG_RTX_99K = 1 << 1
ANVIL_RT_FLAG_DRIFT_1STEP = 1 << 2

_LIB: ctypes.CDLL | None = None
_DLL_DIR_HANDLES: list[Any] = []


def _register_windows_dll_dirs(
    pkg_dir: Path | None = None,
    env: dict[str, str] | None = None,
    plat: str = sys.platform,
    adder: Callable[[str], Any] | None = None,
) -> list[str]:
    """On Windows Python 3.8+, register CUDA `bin` directories so `brain_rt_cuda.dll` finds `cudart64_*.dll`."""
    if plat != "win32":
        return []
    add_fn = adder or getattr(os, "add_dll_directory", None)
    if add_fn is None:
        return []
    e = env if env is not None else os.environ
    base_dir = (pkg_dir or Path(__file__).resolve().parent).resolve()
    dirs: list[Path] = [base_dir / "_lib"]
    for var in ("CUDA_PATH", "CUDA_HOME"):
        root = e.get(var, "").strip()
        if root:
            dirs.append(Path(root) / "bin")
            dirs.append(Path(root) / "bin" / "x64")
    added: list[str] = []
    seen: set[str] = set()
    for d in dirs:
        s = str(d)
        if s not in seen and d.is_dir():
            seen.add(s)
            try:
                _DLL_DIR_HANDLES.append(add_fn(s))
                added.append(s)
            except OSError:
                pass
    return added


def _cuda_compute_cap_major() -> int | None:
    """Query CUDA device 0 compute capability major version via libcuda (returns None if unavailable)."""
    if sys.platform != "linux":
        return None
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        if libcuda.cuInit(0) != 0:
            return None
        dev = ctypes.c_int(0)
        if libcuda.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return None
        major = ctypes.c_int(0)
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
        if libcuda.cuDeviceGetAttribute(ctypes.byref(major), 75, dev.value) != 0:
            return None
        return int(major.value)
    except OSError:
        return None


def _candidate_names(compute_major: int | None = None) -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libbrain_rt_cuda.dylib", "libbrain_rt.dylib", "libanvil_rt_cuda.dylib", "libanvil_rt.dylib")
    if sys.platform == "win32":
        return ("brain_rt_cuda.dll", "brain_rt.dll", "anvil_rt_cuda.dll", "anvil_rt.dll")
    major = _cuda_compute_cap_major() if compute_major is None else compute_major
    if major is not None and major < 8:
        return ("libbrain_rt_cuda_sm70.so", "libbrain_rt_cuda.so", "libbrain_rt.so", "libanvil_rt_cuda.so", "libanvil_rt.so")
    return ("libbrain_rt_cuda.so", "libbrain_rt.so", "libanvil_rt_cuda.so", "libanvil_rt.so")


def _candidate_library_paths(pkg_dir: Path | None = None) -> list[Path]:
    env_path = os.environ.get("ANVIL_RT_LIB", "").strip()
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"ANVIL_RT_LIB points to missing file: {p}")
        return [p]

    names = _candidate_names()
    base_dir = (pkg_dir or Path(__file__).resolve().parent).resolve()
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(cand: Path) -> None:
        if cand.is_file():
            rc = cand.resolve()
            if rc not in seen:
                seen.add(rc)
                found.append(cand)

    # 1. Bundled wheel library directory: `anvil_rt/_lib/` (checks `libbrain_rt_cuda` before `libbrain_rt`)
    bundled_dir = base_dir / "_lib"
    for name in names:
        _add(bundled_dir / name)

    # 1b. Installed site-packages copy for editable installs (`pip install -e sdk/python`)
    if pkg_dir is None:
        for key in ("platlib", "purelib"):
            sp = sysconfig.get_paths().get(key)
            if sp:
                sp_lib = Path(sp) / "anvil_rt" / "_lib"
                for name in names:
                    _add(sp_lib / name)

    # 2. Local repo checkout: `CARGO_TARGET_DIR` (if set) + `<repo>/brain/rt/target/{release,debug}/`
    target_roots: list[Path] = []
    cargo_target_env = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if cargo_target_env:
        ct = Path(cargo_target_env).expanduser()
        if ct.is_dir():
            target_roots.append(ct)
    for parent in base_dir.parents:
        target_root = parent / "brain" / "rt" / "target"
        if target_root.is_dir():
            target_roots.append(target_root)
            break
    for target_root in target_roots:
        for name in names:
            prof_cands = [
                target_root / profile / name
                for profile in ("release", "debug")
                if (target_root / profile / name).is_file()
            ]
            prof_cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for cand in prof_cands:
                _add(cand)

    if not found:
        raise FileNotFoundError(
            f"Could not locate {_candidate_names()[1]}. Set ANVIL_RT_LIB=/path/to/{_candidate_names()[1]} "
            "or run `cargo build --release --manifest-path brain/rt/Cargo.toml`."
        )
    return found


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.anvil_rt_version.argtypes = []
    lib.anvil_rt_version.restype = ctypes.c_char_p

    lib.anvil_rt_last_error.argtypes = []
    lib.anvil_rt_last_error.restype = ctypes.c_char_p

    lib.anvil_rt_has_cuda.argtypes = []
    lib.anvil_rt_has_cuda.restype = ctypes.c_int

    lib.anvil_rt_device_info.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.anvil_rt_device_info.restype = ctypes.c_int

    lib.anvil_rt_load.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
    ]
    lib.anvil_rt_load.restype = ctypes.c_void_p

    if hasattr(lib, "anvil_rt_engine_info"):
        lib.anvil_rt_engine_info.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.anvil_rt_engine_info.restype = ctypes.c_int

    if hasattr(lib, "anvil_rt_encode_prompt"):
        lib.anvil_rt_encode_prompt.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.anvil_rt_encode_prompt.restype = ctypes.c_int

    lib.anvil_rt_infer_safetensors.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.anvil_rt_infer_safetensors.restype = ctypes.c_int

    lib.anvil_rt_infer_raw.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.anvil_rt_infer_raw.restype = ctypes.c_int

    lib.anvil_rt_free.argtypes = [ctypes.c_void_p]
    lib.anvil_rt_free.restype = None
    return lib


def _load_library(
    candidates: list[Path] | None = None,
    loader: Callable[[str], ctypes.CDLL] = ctypes.CDLL,
) -> ctypes.CDLL:
    _register_windows_dll_dirs()
    paths = candidates if candidates is not None else _candidate_library_paths()
    errors: list[str] = []
    for path in paths:
        try:
            return _bind(loader(str(path)))
        except OSError as exc:
            errors.append(f"{path}: {exc}")
    raise OSError("Failed to load any anvil-rt shared library:\n  " + "\n  ".join(errors))


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_library()
    return _LIB


def version() -> str:
    raw = get_lib().anvil_rt_version()
    return raw.decode("utf-8") if raw else ""


def last_error() -> str:
    raw = get_lib().anvil_rt_last_error()
    return raw.decode("utf-8", errors="replace") if raw else ""


def has_cuda() -> bool:
    return bool(get_lib().anvil_rt_has_cuda())


def device_info(device: str = "auto") -> dict[str, Any]:
    """Query backend, GPU compute capability, shared-memory tier, and selected kernels (<5 ms, zero weights)."""
    lib = get_lib()
    buf = ctypes.create_string_buffer(4096)
    if device == "auto":
        if has_cuda() and lib.anvil_rt_device_info(b"cuda", buf, ctypes.c_size_t(len(buf))) == 0:
            return json.loads(buf.value.decode("utf-8"))
        resolved = "cpu"
    else:
        resolved = device
    rc = lib.anvil_rt_device_info(resolved.encode("utf-8"), buf, ctypes.c_size_t(len(buf)))
    if rc != 0:
        raise RuntimeError(last_error() or f"anvil_rt_device_info({resolved!r}) failed")
    return json.loads(buf.value.decode("utf-8"))
