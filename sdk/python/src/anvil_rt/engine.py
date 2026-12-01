"""High-level `AnvilEngine` wrapper around `libbrain_rt`."""

from __future__ import annotations

import ctypes
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ._ffi import (
    ANVIL_RT_FLAG_DRIFT_1STEP,
    ANVIL_RT_FLAG_FAST,
    ANVIL_RT_FLAG_RTX_99K,
    device_info,
    get_lib,
    has_cuda,
    last_error,
)

MAX_TOKENS = 200


@dataclass(frozen=True)
class StepTimings:
    """Per-chunk stage wall times in milliseconds (`images_ms` is the SigLIP subset of `prefix_ms`)."""

    images_ms: float
    prefix_ms: float
    denoise_ms: float

    @property
    def total_ms(self) -> float:
        return self.prefix_ms + self.denoise_ms


def _looks_like_hf_repo_id(weights: str) -> bool:
    if weights.startswith((".", "/", "~")) or "\\" in weights:
        return False
    parts = weights.split("/")
    return len(parts) == 2 and all(bool(p.strip()) for p in parts)


def resolve_weights(weights: str | Path) -> Path:
    """Return a local checkpoint directory, or download a Hugging Face Hub repo ID if needed."""
    expanded = Path(weights).expanduser()
    if expanded.exists():
        if expanded.is_file() and expanded.name == "model.safetensors":
            return expanded.parent
        return expanded
    if isinstance(weights, str) and _looks_like_hf_repo_id(weights):
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                f"Checkpoint '{weights}' is not a local path and `huggingface_hub` is not installed. "
                "Install it via `pip install huggingface-hub` or pass a local directory path."
            ) from exc
        return Path(snapshot_download(repo_id=weights))
    return expanded


def encode_prompt(
    task: str,
    state: np.ndarray | Sequence[float] | None = None,
    *,
    q01: np.ndarray | Sequence[float] | None = None,
    q99: np.ndarray | Sequence[float] | None = None,
    tokenizer_path: str | Path | None = None,
    _engine_ptr: ctypes.c_void_p | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a `pi0.5` task instruction and robot state into `(ids[200], mask[200])` via Rust `tokenizers`."""
    lib = get_lib()
    if not hasattr(lib, "anvil_rt_encode_prompt"):
        raise RuntimeError("Loaded libbrain_rt predates anvil_rt_encode_prompt; rebuild brain-rt.")

    state_arr = (
        np.zeros(0, dtype=np.float64)
        if state is None
        else np.ascontiguousarray(np.asarray(state, dtype=np.float64)).reshape(-1)
    )
    state_len = int(state_arr.shape[0])
    state_ptr = (
        state_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if state_len > 0
        else ctypes.POINTER(ctypes.c_double)()
    )

    if (q01 is None) != (q99 is None):
        raise ValueError("q01 and q99 must both be provided or both be None")

    q01_arr: np.ndarray | None = None
    q99_arr: np.ndarray | None = None
    q01_ptr = ctypes.POINTER(ctypes.c_double)()
    q99_ptr = ctypes.POINTER(ctypes.c_double)()
    if q01 is not None and q99 is not None:
        q01_arr = np.ascontiguousarray(np.asarray(q01, dtype=np.float64)).reshape(-1)
        q99_arr = np.ascontiguousarray(np.asarray(q99, dtype=np.float64)).reshape(-1)
        if q01_arr.shape[0] != state_len or q99_arr.shape[0] != state_len:
            raise ValueError(
                f"q01/q99 lengths ({q01_arr.shape[0]}, {q99_arr.shape[0]}) must match state length ({state_len})"
            )
        if state_len > 0:
            q01_ptr = q01_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            q99_ptr = q99_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    tok_bytes = str(Path(tokenizer_path).expanduser()).encode("utf-8") if tokenizer_path is not None else None
    out_ids = np.empty(MAX_TOKENS, dtype=np.uint32)
    out_mask = np.empty(MAX_TOKENS, dtype=np.float32)

    rc = lib.anvil_rt_encode_prompt(
        _engine_ptr if _engine_ptr is not None else ctypes.c_void_p(),
        tok_bytes,
        task.encode("utf-8"),
        state_ptr,
        ctypes.c_size_t(state_len),
        q01_ptr,
        q99_ptr,
        out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(last_error() or "anvil_rt_encode_prompt failed")
    return out_ids, out_mask


class AnvilEngine:
    """Zero-Python-overhead Rust/CUDA inference engine for pi0.5 checkpoints."""

    def __init__(
        self,
        weights: str | Path,
        *,
        device: str = "auto",
        dtype: str = "auto",
        fast: bool = True,
        rtx_99k: bool = False,
        drift_1step: bool = False,
    ) -> None:
        self._ptr: int | None = None
        lib = get_lib()

        info: dict | None = None
        if device == "auto":
            info = device_info("auto")
            if info.get("backend") == "cuda":
                device = "cuda"
            else:
                device = "cpu"
                reason = "no usable CUDA GPU detected" if has_cuda() else "CUDA feature not compiled in libbrain_rt"
                print(f"anvil-rt: {reason}; falling back to pure-Rust CPU.", file=sys.stderr)

        if dtype == "auto":
            if device.startswith("cuda"):
                try:
                    if info is None:
                        info = device_info(device)
                    dtype = str(info.get("recommended_dtype", "bf16"))
                except Exception:
                    dtype = "bf16"
            else:
                dtype = "f32"

        flags = 0
        if fast:
            flags |= ANVIL_RT_FLAG_FAST
        if rtx_99k:
            flags |= ANVIL_RT_FLAG_RTX_99K
        if drift_1step:
            flags |= ANVIL_RT_FLAG_DRIFT_1STEP

        weights_dir = resolve_weights(weights)
        ptr = lib.anvil_rt_load(
            str(weights_dir).encode("utf-8"),
            device.encode("utf-8"),
            dtype.encode("utf-8"),
            ctypes.c_uint32(flags),
        )
        if not ptr:
            raise RuntimeError(last_error() or f"Failed to load checkpoint from {weights_dir}")

        self._ptr = ptr
        self.device = device
        self.dtype = dtype
        self.weights_dir = weights_dir

    def __enter__(self) -> AnvilEngine:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._ptr is not None:
            ptr, self._ptr = self._ptr, None
            get_lib().anvil_rt_free(ctypes.c_void_p(ptr))

    def __del__(self) -> None:
        self.close()

    def _require_ptr(self) -> ctypes.c_void_p:
        if self._ptr is None:
            raise RuntimeError("AnvilEngine has already been closed")
        return ctypes.c_void_p(self._ptr)

    def info(self) -> dict:
        """Return resolved per-engine runtime options (`denoise_steps`, `fast`, `siglip_backend`, etc.)."""
        lib = get_lib()
        buf = ctypes.create_string_buffer(2048)
        rc = lib.anvil_rt_engine_info(self._require_ptr(), buf, len(buf))
        if rc != 0:
            raise RuntimeError(last_error() or "anvil_rt_engine_info failed")
        return json.loads(buf.value.decode("utf-8"))

    def encode_prompt(
        self,
        task: str,
        state: np.ndarray | Sequence[float] | None = None,
        *,
        q01: np.ndarray | Sequence[float] | None = None,
        q99: np.ndarray | Sequence[float] | None = None,
        tokenizer_path: str | Path | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode `task` + `state` into `(ids[200], mask[200])`, caching `<weights_dir>/tokenizer.json` on the engine."""
        return encode_prompt(
            task,
            state,
            q01=q01,
            q99=q99,
            tokenizer_path=tokenizer_path,
            _engine_ptr=self._require_ptr(),
        )

    def infer(
        self,
        images: np.ndarray,
        ids: np.ndarray,
        id_mask: np.ndarray | None = None,
        image_mask: np.ndarray | None = None,
        noise: np.ndarray | None = None,
        action_dims: int = 32,
    ) -> tuple[np.ndarray, StepTimings]:
        """Run zero-disk in-memory inference and return `(actions[50, action_dims], StepTimings)`."""
        if not (1 <= action_dims <= 32):
            raise ValueError(f"action_dims must be in 1..=32, got {action_dims}")

        imgs = np.ascontiguousarray(images, dtype=np.float32)
        if imgs.ndim == 3:
            imgs = imgs[np.newaxis, ...]
        if imgs.ndim != 4 or imgs.shape[1:] != (3, 224, 224) or not (1 <= imgs.shape[0] <= 3):
            raise ValueError(f"images must have shape (num_cams, 3, 224, 224) with 1..3 cams, got {imgs.shape}")
        num_cams = int(imgs.shape[0])

        tok_ids = np.ascontiguousarray(ids, dtype=np.uint32).reshape(-1)
        seq_len = int(tok_ids.shape[0])
        if not (1 <= seq_len <= 512):
            raise ValueError(f"ids length must be in 1..=512, got {seq_len}")

        if id_mask is None:
            tok_mask = np.ones(seq_len, dtype=np.float32)
        else:
            tok_mask = np.ascontiguousarray(id_mask, dtype=np.float32).reshape(-1)
            if tok_mask.shape[0] != seq_len:
                raise ValueError(f"id_mask length {tok_mask.shape[0]} != ids length {seq_len}")

        if image_mask is None:
            cam_mask = np.ones(num_cams, dtype=np.uint8)
        else:
            cam_mask = np.ascontiguousarray(np.asarray(image_mask) != 0, dtype=np.uint8).reshape(-1)
            if cam_mask.shape[0] != num_cams:
                raise ValueError(f"image_mask length {cam_mask.shape[0]} != num_cams {num_cams}")

        noise_ptr = ctypes.POINTER(ctypes.c_float)()
        noise_arr: np.ndarray | None = None
        if noise is not None:
            noise_arr = np.ascontiguousarray(noise, dtype=np.float32).reshape(-1)
            if noise_arr.shape[0] != 50 * 32:
                raise ValueError(f"noise must have 50*32=1600 elements, got {noise_arr.shape[0]}")
            noise_ptr = noise_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        out_actions = np.empty((50, 32), dtype=np.float32)
        out_timings = np.empty(3, dtype=np.float64)

        rc = get_lib().anvil_rt_infer_raw(
            self._require_ptr(),
            imgs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_size_t(num_cams),
            cam_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tok_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            tok_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_size_t(seq_len),
            noise_ptr,
            out_actions.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_timings.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(last_error() or "anvil_rt_infer_raw failed")

        timings = StepTimings(
            images_ms=float(out_timings[0]),
            prefix_ms=float(out_timings[1]),
            denoise_ms=float(out_timings[2]),
        )
        return out_actions[:, :action_dims], timings

    def infer_safetensors(
        self,
        obs_path: str | Path,
        action_dims: int = 32,
    ) -> tuple[np.ndarray, StepTimings]:
        """Run inference from a `.safetensors` observation file."""
        if not (1 <= action_dims <= 32):
            raise ValueError(f"action_dims must be in 1..=32, got {action_dims}")

        out_actions = np.empty((50, 32), dtype=np.float32)
        out_timings = np.empty(3, dtype=np.float64)

        rc = get_lib().anvil_rt_infer_safetensors(
            self._require_ptr(),
            str(Path(obs_path).expanduser()).encode("utf-8"),
            out_actions.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_timings.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(last_error() or f"anvil_rt_infer_safetensors failed on {obs_path}")

        timings = StepTimings(
            images_ms=float(out_timings[0]),
            prefix_ms=float(out_timings[1]),
            denoise_ms=float(out_timings[2]),
        )
        return out_actions[:, :action_dims], timings
