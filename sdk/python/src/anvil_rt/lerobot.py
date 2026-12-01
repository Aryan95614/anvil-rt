"""Drop-in LeRobot-compatible policy wrapper (`reset`, `predict_action_chunk`, `select_action`)."""

from __future__ import annotations

import json
import struct
import sys
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .engine import AnvilEngine, StepTimings, encode_prompt


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _detect_torch_device(batch: Mapping[str, Any]) -> tuple[bool, Any]:
    """Return `(is_torch_batch, device)` without importing `torch` unless it is already loaded."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None or not hasattr(torch_mod, "Tensor"):
        return False, None
    tensor_cls = torch_mod.Tensor
    for val in batch.values():
        if isinstance(val, tensor_cls):
            return True, getattr(val, "device", None)
    return False, None


def _read_safetensors_vectors(path: Path) -> dict[str, np.ndarray]:
    """Minimal zero-dependency `.safetensors` reader for small 1D normalizer/unnormalizer statistics."""
    raw = path.read_bytes()
    if len(raw) < 8:
        return {}
    (hdr_len,) = struct.unpack("<Q", raw[:8])
    if hdr_len > 10_000_000 or 8 + hdr_len > len(raw):
        return {}
    header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    base = 8 + hdr_len
    out: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__" or not isinstance(info, dict):
            continue
        offsets = info.get("data_offsets")
        dtype = info.get("dtype")
        if not offsets or len(offsets) != 2:
            continue
        start, end = int(offsets[0]), int(offsets[1])
        if start > end or base + end > len(raw):
            continue
        buf = raw[base + start : base + end]
        if dtype == "F32":
            arr = np.frombuffer(buf, dtype="<f4").astype(np.float64)
        elif dtype == "F64":
            arr = np.frombuffer(buf, dtype="<f8").copy()
        elif dtype == "F16":
            arr = np.frombuffer(buf, dtype="<f2").astype(np.float64)
        elif dtype == "BF16":
            u32 = np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16
            arr = u32.view("<f4").astype(np.float64)
        else:
            continue
        out[name] = arr.reshape(-1)
    return out


def _detect_processor_norm_mode(json_path: Path, modality: str) -> str | None:
    """Inspect LeRobot `policy_{pre,post}processor.json` for `QUANTILES` vs `MEAN_STD` on `STATE`/`ACTION`."""
    if not json_path.is_file():
        return None
    try:
        cfg = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    steps = cfg.get("steps") if isinstance(cfg, dict) else None
    if not isinstance(steps, list):
        return None
    for step in steps:
        if not isinstance(step, dict):
            continue
        scfg = step.get("config")
        if isinstance(scfg, dict) and isinstance(scfg.get("norm_map"), dict):
            mode = scfg["norm_map"].get(modality)
            if isinstance(mode, str):
                return mode.upper()
    return None


def _resize_chw_bilinear(img: np.ndarray, size: int = 224) -> np.ndarray:
    """Resize a `(3, H, W)` float32 image to `(3, size, size)` with bilinear interpolation (pure NumPy fallback)."""
    c, h, w = img.shape
    if h == size and w == size:
        return img
    ys = np.linspace(0.0, h - 1.0, size, dtype=np.float32) if h > 1 else np.zeros(size, dtype=np.float32)
    xs = np.linspace(0.0, w - 1.0, size, dtype=np.float32) if w > 1 else np.zeros(size, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0).reshape(1, size, 1)
    wx = (xs - x0).reshape(1, 1, size)
    top = img[:, y0[:, None], x0[None, :]] * (1.0 - wx) + img[:, y0[:, None], x1[None, :]] * wx
    bot = img[:, y1[:, None], x0[None, :]] * (1.0 - wx) + img[:, y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32, copy=False)


def _preprocess_frame(img: np.ndarray, normalize: str = "auto") -> np.ndarray:
    """Convert a single HWC/CHW frame (`uint8 [0,255]`, `float [0,1]`, or `[-1,1]`) into `(3, 224, 224)` f32 in `[-1, 1]`."""
    arr = img
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D image tensor (C,H,W) or (H,W,C), got shape {arr.shape}")
    if arr.shape[0] != 3 and arr.shape[-1] == 3:
        arr = np.transpose(arr, (2, 0, 1))
    if arr.shape[0] != 3:
        raise ValueError(f"Expected 3 color channels, got shape {arr.shape}")

    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 127.5 - 1.0
    else:
        arr = arr.astype(np.float32, copy=False)
        if normalize == "unit":
            arr = arr * 2.0 - 1.0
        elif normalize == "auto":
            vmin = float(arr.min()) if arr.size else 0.0
            vmax = float(arr.max()) if arr.size else 0.0
            if vmax > 1.001 and vmin >= 0.0:
                arr = arr / 127.5 - 1.0
            elif vmin >= -1e-6 and vmax <= 1.001:
                arr = arr * 2.0 - 1.0
        elif normalize != "none":
            raise ValueError(f"Unknown normalize mode {normalize!r} (expected 'auto', 'unit', or 'none')")

    if arr.shape[1] != 224 or arr.shape[2] != 224:
        arr = _resize_chw_bilinear(arr, 224)
    return np.ascontiguousarray(arr, dtype=np.float32)


class AnvilPi05Policy:
    """Lightweight action-chunking policy wrapper compatible with LeRobot rollout loops."""

    def __init__(
        self,
        engine: AnvilEngine,
        *,
        action_dims: int = 32,
        chunk_horizon: int = 50,
        image_keys: Sequence[str] | None = None,
        normalize_images: str = "auto",
        tokenizer_path: str | Path | None = None,
        state_q01: Sequence[float] | np.ndarray | None = None,
        state_q99: Sequence[float] | np.ndarray | None = None,
        state_mean: Sequence[float] | np.ndarray | None = None,
        state_std: Sequence[float] | np.ndarray | None = None,
        action_q01: Sequence[float] | np.ndarray | None = None,
        action_q99: Sequence[float] | np.ndarray | None = None,
        action_mean: Sequence[float] | np.ndarray | None = None,
        action_std: Sequence[float] | np.ndarray | None = None,
        unnormalize_actions: bool = True,
        return_tensors: str = "auto",
    ) -> None:
        if not (1 <= chunk_horizon <= 50):
            raise ValueError(f"chunk_horizon must be in 1..=50, got {chunk_horizon}")
        if return_tensors not in ("auto", "np", "numpy", "pt", "torch"):
            raise ValueError(f"return_tensors must be 'auto', 'np', or 'pt', got {return_tensors!r}")
        self.engine = engine
        self.action_dims = action_dims
        self.chunk_horizon = chunk_horizon
        self.image_keys = tuple(image_keys) if image_keys is not None else None
        self.normalize_images = normalize_images
        self.tokenizer_path = Path(tokenizer_path) if tokenizer_path is not None else None
        self.unnormalize_actions = unnormalize_actions
        self.return_tensors = return_tensors
        self.last_timings: StepTimings | None = None
        self._queue: deque[np.ndarray] = deque(maxlen=chunk_horizon)

        self._state_q01 = np.asarray(state_q01, dtype=np.float64).reshape(-1) if state_q01 is not None else None
        self._state_q99 = np.asarray(state_q99, dtype=np.float64).reshape(-1) if state_q99 is not None else None
        self._state_mean = np.asarray(state_mean, dtype=np.float64).reshape(-1) if state_mean is not None else None
        self._state_std = np.asarray(state_std, dtype=np.float64).reshape(-1) if state_std is not None else None

        self._action_q01 = np.asarray(action_q01, dtype=np.float32).reshape(-1) if action_q01 is not None else None
        self._action_q99 = np.asarray(action_q99, dtype=np.float32).reshape(-1) if action_q99 is not None else None
        self._action_mean = np.asarray(action_mean, dtype=np.float32).reshape(-1) if action_mean is not None else None
        self._action_std = np.asarray(action_std, dtype=np.float32).reshape(-1) if action_std is not None else None

        weights_dir = getattr(engine, "weights_dir", None)
        if isinstance(weights_dir, Path) and weights_dir.is_dir():
            self._autoload_checkpoint_stats(weights_dir)

    def _autoload_checkpoint_stats(self, weights_dir: Path) -> None:
        pre_st = weights_dir / "policy_preprocessor_step_2_normalizer_processor.safetensors"
        if pre_st.is_file() and self._state_q01 is None and self._state_mean is None:
            vecs = _read_safetensors_vectors(pre_st)
            mode = _detect_processor_norm_mode(weights_dir / "policy_preprocessor.json", "STATE")
            if mode == "MEAN_STD" and "observation.state.mean" in vecs and "observation.state.std" in vecs:
                self._state_mean = vecs["observation.state.mean"]
                self._state_std = vecs["observation.state.std"]
            elif "observation.state.q01" in vecs and "observation.state.q99" in vecs:
                self._state_q01 = vecs["observation.state.q01"]
                self._state_q99 = vecs["observation.state.q99"]
            elif "observation.state.mean" in vecs and "observation.state.std" in vecs:
                self._state_mean = vecs["observation.state.mean"]
                self._state_std = vecs["observation.state.std"]

        post_st = weights_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
        if post_st.is_file() and self._action_q01 is None and self._action_mean is None:
            vecs = _read_safetensors_vectors(post_st)
            mode = _detect_processor_norm_mode(weights_dir / "policy_postprocessor.json", "ACTION")
            if mode == "MEAN_STD" and "action.mean" in vecs and "action.std" in vecs:
                self._action_mean = vecs["action.mean"].astype(np.float32)
                self._action_std = vecs["action.std"].astype(np.float32)
            elif "action.q01" in vecs and "action.q99" in vecs:
                self._action_q01 = vecs["action.q01"].astype(np.float32)
                self._action_q99 = vecs["action.q99"].astype(np.float32)
            elif "action.mean" in vecs and "action.std" in vecs:
                self._action_mean = vecs["action.mean"].astype(np.float32)
                self._action_std = vecs["action.std"].astype(np.float32)

    def reset(self) -> None:
        """Clear queued actions at episode boundaries."""
        self._queue.clear()

    def _extract_images(self, batch: Mapping[str, Any]) -> np.ndarray:
        if "images" in batch:
            arr = _to_numpy(batch["images"])
            if arr.ndim == 3:
                return _preprocess_frame(arr, self.normalize_images)[np.newaxis, ...]
            return np.stack([_preprocess_frame(arr[i], self.normalize_images) for i in range(arr.shape[0])], axis=0)

        keys = self.image_keys
        if keys is None:
            numbered = [f"image_{i}" for i in range(3) if f"image_{i}" in batch]
            keys = tuple(numbered) if numbered else tuple(
                sorted(k for k in batch if k.startswith("observation.images.") and "empty_camera" not in k)
            )
        if not keys:
            raise KeyError("Batch must contain 'images', 'image_0..2', or 'observation.images.*'")

        cams = [_preprocess_frame(_to_numpy(batch[k]), self.normalize_images) for k in keys]
        return np.stack(cams, axis=0)

    def _extract_tokens(self, batch: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray | None]:
        ids_raw = batch.get("ids", batch.get("observation.language.tokens"))
        if ids_raw is not None:
            ids = _to_numpy(ids_raw)
            id_mask_raw = batch.get("id_mask", batch.get("observation.language.attention_mask"))
            id_mask = _to_numpy(id_mask_raw) if id_mask_raw is not None else None
            return ids, id_mask

        task_raw: Any = None
        for key in ("task", "observation.task", "language_instruction", "prompt"):
            if key in batch and batch[key] is not None:
                task_raw = batch[key]
                break
        if task_raw is None:
            raise KeyError("Batch must contain 'ids', 'observation.language.tokens', or raw 'task'")

        if isinstance(task_raw, (list, tuple)):
            if len(task_raw) != 1:
                raise ValueError(f"Expected single task string, got sequence of length {len(task_raw)}")
            task_str = str(task_raw[0])
        else:
            task_str = str(task_raw)

        state_raw = batch.get("observation.state", batch.get("state"))
        if state_raw is None:
            state = np.zeros(0, dtype=np.float64)
        else:
            s_np = _to_numpy(state_raw)
            if s_np.ndim == 2 and s_np.shape[0] == 1:
                s_np = s_np[0]
            state = np.asarray(s_np, dtype=np.float64).reshape(-1)

        q01_arg = batch.get("state_q01")
        q99_arg = batch.get("state_q99")
        q01 = _to_numpy(q01_arg).astype(np.float64).reshape(-1) if q01_arg is not None else self._state_q01
        q99 = _to_numpy(q99_arg).astype(np.float64).reshape(-1) if q99_arg is not None else self._state_q99

        n = state.shape[0]
        if q01 is not None and q99 is not None and n > 0:
            q01_use = q01[:n]
            q99_use = q99[:n]
        elif self._state_mean is not None and self._state_std is not None and n > 0:
            state = (state - self._state_mean[:n]) / (self._state_std[:n] + 1e-8)
            q01_use = None
            q99_use = None
        else:
            q01_use = None
            q99_use = None

        if hasattr(self.engine, "encode_prompt"):
            return self.engine.encode_prompt(
                task_str,
                state,
                q01=q01_use,
                q99=q99_use,
                tokenizer_path=self.tokenizer_path,
            )
        return encode_prompt(
            task_str,
            state,
            q01=q01_use,
            q99=q99_use,
            tokenizer_path=self.tokenizer_path,
        )

    def _postprocess_actions(self, actions: np.ndarray) -> np.ndarray:
        if not self.unnormalize_actions:
            return actions
        d = actions.shape[-1]
        if self._action_q01 is not None and self._action_q99 is not None and len(self._action_q01) >= d:
            lo = self._action_q01[:d]
            hi = self._action_q99[:d]
            return ((actions + 1.0) * 0.5 * (hi - lo) + lo).astype(np.float32, copy=False)
        if self._action_mean is not None and self._action_std is not None and len(self._action_mean) >= d:
            return (actions * self._action_std[:d] + self._action_mean[:d]).astype(np.float32, copy=False)
        return actions

    def _format_output(self, arr: np.ndarray, batch: Mapping[str, Any]) -> Any:
        if self.return_tensors in ("np", "numpy"):
            return arr
        is_torch, dev = _detect_torch_device(batch)
        if self.return_tensors in ("pt", "torch") or is_torch:
            import torch

            out = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
            if dev is not None and getattr(dev, "type", "cpu") != "cpu":
                out = out.to(device=dev)
            return out
        return arr

    def _predict_chunk_numpy(self, batch: Mapping[str, Any]) -> np.ndarray:
        images = self._extract_images(batch)
        ids, id_mask = self._extract_tokens(batch)
        image_mask = _to_numpy(batch["image_mask"]) if "image_mask" in batch else None
        noise = _to_numpy(batch["noise"]) if "noise" in batch else None

        actions, timings = self.engine.infer(
            images=images,
            ids=ids,
            id_mask=id_mask,
            image_mask=image_mask,
            noise=noise,
            action_dims=self.action_dims,
        )
        self.last_timings = timings
        return self._postprocess_actions(actions)

    def predict_action_chunk(self, batch: Mapping[str, Any]) -> Any:
        """Predict a `(50, action_dims)` action chunk (`torch.Tensor` when given PyTorch tensors, else `np.ndarray`)."""
        return self._format_output(self._predict_chunk_numpy(batch), batch)

    def select_action(self, batch: Mapping[str, Any]) -> Any:
        """Return the next `(action_dims,)` action, replanning only when the chunk queue is empty."""
        if not self._queue:
            chunk = self._predict_chunk_numpy(batch)
            for i in range(self.chunk_horizon):
                self._queue.append(chunk[i])
        return self._format_output(self._queue.popleft(), batch)
