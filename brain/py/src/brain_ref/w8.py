"""W8 weights for pi0.5: symmetric int8, one scale per output row, stored as u8 (value + 128).

`python -m brain_ref.w8 <out_file>` converts the f32 checkpoint: 2D linear weights -> `<name>.q` + `<name>.scale`; the
tied token embedding (paligemma lm_head) -> bf16; the unused expert lm_head is dropped; the rest stays f32.
Also writes golden/w8_linear.safetensors for the Rust W8Linear test.
"""

import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from brain_ref.export_inventory import checkpoint_dir
from brain_ref.golden import write_golden

EMBEDDING = "paligemma_with_expert.paligemma.lm_head.weight"
DROPPED = ("paligemma_with_expert.gemma_expert.lm_head.weight",)


def is_linear_weight(name: str, shape) -> bool:
    return (
        len(shape) == 2
        and name.endswith(".weight")
        and "embedding" not in name
        and "lm_head" not in name
    )


def quantize_rows(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w = w.float()
    scale = w.abs().amax(dim=1) / 127.0
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(w / scale[:, None]), -127, 127) + 128
    return q.to(torch.uint8), scale


def dequantize_rows(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (q.float() - 128.0) * scale[:, None]


def convert(src: Path, out: Path) -> None:
    tensors = {}
    with safe_open(str(src / "model.safetensors"), framework="pt") as f:
        for name in f.keys():
            if name in DROPPED:
                continue
            t = f.get_tensor(name)
            if name == EMBEDDING:
                tensors[name] = t.to(torch.bfloat16)
            elif is_linear_weight(name, t.shape):
                tensors[name + ".q"], tensors[name + ".scale"] = quantize_rows(t)
            else:
                tensors[name] = t.float()
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata={"format": "brain-w8", "source": "lerobot/pi05_base"})
    print(f"{len(tensors)} tensors, {out.stat().st_size / 1e9:.2f} GB -> {out}")


def write_linear_golden(path: Path) -> None:
    torch.manual_seed(0)
    w, x = torch.randn(96, 64), torch.randn(2, 5, 64)
    q, scale = quantize_rows(w)
    y = x @ dequantize_rows(q, scale).T
    write_golden(str(path), {"input": x, "output": y, "weight.scale": scale}, {"layer": "w8_linear", "in": "64", "out": "96"})
    # write_golden casts to f32; the u8 tensor is stored as-is next to it.
    from safetensors.torch import load_file

    stored = load_file(str(path))
    save_file({**stored, "weight.q": q}, str(path), metadata={"layer": "w8_linear", "in": "64", "out": "96"})


if __name__ == "__main__":
    write_linear_golden(Path(__file__).resolve().parents[3] / "golden" / "w8_linear.safetensors")
    convert(checkpoint_dir(), Path(sys.argv[1]))
