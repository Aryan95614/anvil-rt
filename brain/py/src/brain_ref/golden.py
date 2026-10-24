"""Golden files: small safetensors holding a layer's input, output and weights, read back by brain-rt tests."""

from safetensors import safe_open
from safetensors.torch import save_file
import torch


def write_golden(path: str, tensors: dict[str, torch.Tensor], meta: dict[str, str]) -> None:
    save_file({k: v.detach().contiguous().to(torch.float32) for k, v in tensors.items()}, path, metadata=meta)


def read_golden(path: str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    with safe_open(path, framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, dict(f.metadata() or {})
