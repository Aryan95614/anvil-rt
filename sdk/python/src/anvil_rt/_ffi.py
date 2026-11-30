"""Low-level `ctypes` bindings for `include/anvil_rt.h` (`libbrain_rt_cuda` / `libbrain_rt`)."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Callable

ANVIL_RT_FLAG_FAST = 1 << 0
ANVIL_RT_FLAG_RTX_99K = 1 << 1
ANVIL_RT_FLAG_DRIFT_1STEP = 1 << 2

_LIB: ctypes.CDLL | None = None


def _candidate_names() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libbrain_rt_cuda.dylib", "libbrain_rt.dylib", "libanvil_rt_cuda.dylib", "libanvil_rt.dylib")
    if sys.platform == "win32":
        return ("brain_rt_cuda.dll", "brain_rt.dll", "anvil_rt_cuda.dll", "anvil_rt.dll")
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

    # 1. Bundled wheel library directory: `anvil_rt/_lib/` (checks `libbrain_rt_cuda` before `libbrain_rt`)
    bundled_dir = base_dir / "_lib"
    for name in names:
        cand = bundled_dir / name
        if cand.is_file():
            found.append(cand)

    # 2. Local repo checkout: `<repo>/brain/rt/target/{release,debug}/`
    for parent in base_dir.parents:
        target_root = parent / "brain" / "rt" / "target"
        if target_root.is_dir():
            for profile in ("release", "debug"):
                for name in names:
                    cand = target_root / profile / name
                    if cand.is_file():
                        found.append(cand)
            break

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

    lib.anvil_rt_load.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
    ]
    lib.anvil_rt_load.restype = ctypes.c_void_p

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
