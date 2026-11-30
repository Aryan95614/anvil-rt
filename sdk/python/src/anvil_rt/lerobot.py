"""Drop-in LeRobot-compatible policy wrapper (`reset`, `predict_action_chunk`, `select_action`)."""

from __future__ import annotations

from collections import deque
from typing import Any, Mapping, Sequence

import numpy as np

from .engine import AnvilEngine, StepTimings


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


class AnvilPi05Policy:
    """Lightweight action-chunking policy wrapper compatible with LeRobot rollout loops."""

    def __init__(
        self,
        engine: AnvilEngine,
        *,
        action_dims: int = 32,
        chunk_horizon: int = 50,
        image_keys: Sequence[str] | None = None,
    ) -> None:
        if not (1 <= chunk_horizon <= 50):
            raise ValueError(f"chunk_horizon must be in 1..=50, got {chunk_horizon}")
        self.engine = engine
        self.action_dims = action_dims
        self.chunk_horizon = chunk_horizon
        self.image_keys = tuple(image_keys) if image_keys is not None else None
        self.last_timings: StepTimings | None = None
        self._queue: deque[np.ndarray] = deque(maxlen=chunk_horizon)

    def reset(self) -> None:
        """Clear queued actions at episode boundaries."""
        self._queue.clear()

    def _extract_images(self, batch: Mapping[str, Any]) -> np.ndarray:
        if "images" in batch:
            arr = _to_numpy(batch["images"])
            return arr[np.newaxis, ...] if arr.ndim == 3 else arr

        keys = self.image_keys
        if keys is None:
            numbered = [f"image_{i}" for i in range(3) if f"image_{i}" in batch]
            keys = tuple(numbered) if numbered else tuple(sorted(k for k in batch if k.startswith("observation.images.")))
        if not keys:
            raise KeyError("Batch must contain 'images', 'image_0..2', or 'observation.images.*'")

        cams = []
        for k in keys:
            img = _to_numpy(batch[k])
            if img.ndim == 4 and img.shape[0] == 1:
                img = img[0]
            cams.append(img)
        return np.stack(cams, axis=0)

    def predict_action_chunk(self, batch: Mapping[str, Any]) -> np.ndarray:
        """Predict a `(50, action_dims)` normalized action chunk from `batch`."""
        images = self._extract_images(batch)
        ids_raw = batch.get("ids", batch.get("observation.language.tokens"))
        if ids_raw is None:
            raise KeyError("Batch must contain 'ids' or 'observation.language.tokens'")
        ids = _to_numpy(ids_raw)

        id_mask_raw = batch.get("id_mask", batch.get("observation.language.attention_mask"))
        id_mask = _to_numpy(id_mask_raw) if id_mask_raw is not None else None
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
        return actions

    def select_action(self, batch: Mapping[str, Any]) -> np.ndarray:
        """Return the next `(action_dims,)` action, replanning only when the chunk queue is empty."""
        if not self._queue:
            chunk = self.predict_action_chunk(batch)
            for i in range(self.chunk_horizon):
                self._queue.append(chunk[i])
        return self._queue.popleft()
