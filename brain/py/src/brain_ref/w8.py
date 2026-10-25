"""W8 weights for pi0.5: symmetric int8 with one scale per 128 inputs of each output row (per row when 128 does not
divide the input size), stored as u8 (value + 128); scale shape (out, in/128) or (out,).

`python -m brain_ref.w8 <out_file> [checkpoint_dir]` converts a checkpoint (default lerobot/pi05_base; fine-tunes such as
lerobot/pi05_libero_finetuned save keys under `model.`, which is stripped): 2D linear weights -> `<name>.q` + `<name>.scale`; the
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
# The action expert runs 180 times per chunk and is kept dequantized in bf16 on the robot anyway (0.86 GB either way),
# so storing it unquantized costs no runtime memory and removes quantization error from the most-used weights.
UNQUANTIZED = ("paligemma_with_expert.gemma_expert.",)


def keep_unquantized(name: str) -> bool:
    return name.startswith(UNQUANTIZED)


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


GROUP = 128


def quantize(w: torch.Tensor, group: int = GROUP) -> tuple[torch.Tensor, torch.Tensor]:
    out_dim, in_dim = w.shape
    if in_dim % group:
        return quantize_rows(w)
    q, scale = quantize_rows(w.reshape(out_dim * in_dim // group, group))
    return q.reshape(out_dim, in_dim), scale.reshape(out_dim, in_dim // group)


def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if scale.ndim == 1:
        return dequantize_rows(q, scale)
    out_dim, in_dim = q.shape
    groups = scale.shape[1]
    return dequantize_rows(q.reshape(out_dim * groups, in_dim // groups), scale.reshape(-1)).reshape(out_dim, in_dim)


def convert(src: Path, out: Path, source: str = "lerobot/pi05_base") -> None:
    tensors = {}
    with safe_open(str(src / "model.safetensors"), framework="pt") as f:
        for key in f.keys():
            name = key.removeprefix("model.")
            if name in DROPPED:
                continue
            t = f.get_tensor(key)
            if name == EMBEDDING or (keep_unquantized(name) and is_linear_weight(name, t.shape)):
                tensors[name] = t.to(torch.bfloat16)
            elif is_linear_weight(name, t.shape):
                tensors[name + ".q"], tensors[name + ".scale"] = quantize(t)
            else:
                tensors[name] = t.float()
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata={"format": "brain-w8", "source": source})
    print(f"{len(tensors)} tensors, {out.stat().st_size / 1e9:.2f} GB -> {out}")


def write_linear_golden(path: Path) -> None:
    torch.manual_seed(0)
    w, x = torch.randn(96, 256), torch.randn(2, 5, 256)
    q, scale = quantize(w)
    y = x @ dequantize(q, scale).T
    write_golden(str(path), {"input": x, "output": y, "weight.scale": scale}, {"layer": "w8_linear", "in": "256", "out": "96"})
    # write_golden casts to f32; the u8 tensor is stored as-is next to it.
    from safetensors.torch import load_file

    stored = load_file(str(path))
    save_file({**stored, "weight.q": q}, str(path), metadata={"layer": "w8_linear", "in": "256", "out": "96"})


if __name__ == "__main__":
    write_linear_golden(Path(__file__).resolve().parents[3] / "golden" / "w8_linear.safetensors")
    src = Path(sys.argv[2]) if len(sys.argv) > 2 else checkpoint_dir()
    convert(src, Path(sys.argv[1]), str(src) if len(sys.argv) > 2 else "lerobot/pi05_base")
