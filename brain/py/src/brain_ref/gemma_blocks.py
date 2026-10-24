"""Gemma building blocks (same math as transformers' Gemma) and the synthetic golden files for them.

Run `python -m brain_ref.gemma_blocks <golden_dir>` to regenerate gemma_rmsnorm / gemma_mlp.
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from brain_ref.golden import write_golden

DIM, HIDDEN, EPS, SEED = 256, 256, 1e-6, 0  # MLP hidden kept at 256 so the golden file stays < 1 MB


class GemmaRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * (1 + self.weight)


class GemmaMLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


@torch.no_grad()
def write_all(out_dir: Path) -> None:
    torch.manual_seed(SEED)
    x = torch.randn(2, 8, DIM)

    norm = GemmaRMSNorm(DIM, EPS)
    norm.weight.copy_(torch.randn(DIM) * 0.1)
    write_golden(
        str(out_dir / "gemma_rmsnorm.safetensors"),
        {"input": x, "output": norm(x), "weight": norm.weight},
        {"layer": "gemma_rmsnorm", "dim": str(DIM), "eps": str(EPS), "seed": str(SEED)},
    )

    mlp = GemmaMLP(DIM, HIDDEN)
    write_golden(
        str(out_dir / "gemma_mlp.safetensors"),
        {"input": x, "output": mlp(x), **{k: v for k, v in mlp.state_dict().items()}},
        {"layer": "gemma_mlp", "dim": str(DIM), "hidden": str(HIDDEN), "seed": str(SEED)},
    )


if __name__ == "__main__":
    write_all(Path(sys.argv[1]))
