"""W8 weights for pi0.5: symmetric int8 with one scale per 128 inputs of each output row (per row when 128 does not
divide the input size), stored as u8 (value + 128); scale shape (out, in/128) or (out,).

Stored pre-transposed for the runtime: `<name>.qt` = q^T (in, out) and `<name>.scale_t` = scale^T (groups, out), or
(1, out) for per-row scales, so dequantizing on the robot is a streaming pass that already yields W^T (the layout the
matmul wants); brain-rt also still reads the original `.q` (out, in) + `.scale` (out, groups) layout.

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


def quantize_rows(w: torch.Tensor, bits: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row quantization. bits < 8 (the 4-bit study, QUANT-4BIT.md) uses the integer levels -7..7 inside
    the same u8 storage, so brain-rt runs the exact 4-bit weights with its 8-bit kernels (same memory as 8-bit)."""
    qmax = 2 ** (bits - 1) - 1
    w = w.float()
    scale = w.abs().amax(dim=1) / qmax
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(w / scale[:, None]), -qmax, qmax) + 128
    return q.to(torch.uint8), scale


def dequantize_rows(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (q.float() - 128.0) * scale[:, None]


GROUP = 128


def quantize(w: torch.Tensor, group: int = GROUP, bits: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    out_dim, in_dim = w.shape
    if in_dim % group:
        return quantize_rows(w, bits)
    q, scale = quantize_rows(w.reshape(out_dim * in_dim // group, group), bits)
    return q.reshape(out_dim, in_dim), scale.reshape(out_dim, in_dim // group)


def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if scale.ndim == 1:
        return dequantize_rows(q, scale)
    out_dim, in_dim = q.shape
    groups = scale.shape[1]
    return dequantize_rows(q.reshape(out_dim * groups, in_dim // groups), scale.reshape(-1)).reshape(out_dim, in_dim)


def transpose_for_runtime(q: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(q (out, in), scale (out, groups) or (out,)) -> (qt (in, out), scale_t (groups, out))."""
    return q.T.contiguous(), (scale[None, :] if scale.ndim == 1 else scale.T).contiguous()


def rot_block(in_dim: int) -> int:
    """Input-rotation block size; must match brain-rt `qlinear::rot_block`."""
    return GROUP if in_dim % GROUP == 0 else min(in_dim & -in_dim, GROUP)


def hadamard(n: int) -> torch.Tensor:
    """Normalized Sylvester Hadamard matrix (symmetric, orthogonal)."""
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / n**0.5


def rotate_input(w: torch.Tensor) -> torch.Tensor:
    """W·blockdiag(H): with the input rotated the same way at run time, x·Wᵀ is unchanged (H·H = I), but each
    quantization group now holds a mix of the original weights, so single large weights no longer set the scale."""
    out_dim, in_dim = w.shape
    b = rot_block(in_dim)
    return (w.float().reshape(out_dim, in_dim // b, b) @ hadamard(b)).reshape(out_dim, in_dim)


def convert(src: Path, out: Path, source: str = "lerobot/pi05_base", rotate: bool = False, bits: dict | None = None,
            expert_bits: int | None = None) -> None:
    """`bits`: {name prefix: bits} for the 4-bit study (default 8 everywhere). `expert_bits`: quantize the action expert
    too (normally kept in bf16); brain-rt dequantizes it once at load, so only the rounding changes, not the speed."""
    bits = bits or {}
    tensors = {}
    with safe_open(str(src / "model.safetensors"), framework="pt") as f:
        for key in f.keys():
            name = key.removeprefix("model.")
            if name in DROPPED:
                continue
            t = f.get_tensor(key)
            nbits = next((b for p, b in bits.items() if name.startswith(p)), 8)
            if expert_bits and keep_unquantized(name) and is_linear_weight(name, t.shape):
                tensors[name + ".qt"], tensors[name + ".scale_t"] = transpose_for_runtime(*quantize(t, bits=expert_bits))
            elif name == EMBEDDING or (keep_unquantized(name) and is_linear_weight(name, t.shape)):
                tensors[name] = t.to(torch.bfloat16)
            elif nbits != 8 and is_linear_weight(name, t.shape):
                tensors[name + ".qt"], tensors[name + ".scale_t"] = transpose_for_runtime(*quantize(t, bits=nbits))
            elif is_linear_weight(name, t.shape):
                if rotate:
                    tensors[name + ".rqt"], tensors[name + ".rscale_t"] = transpose_for_runtime(*quantize(rotate_input(t)))
                else:
                    tensors[name + ".qt"], tensors[name + ".scale_t"] = transpose_for_runtime(*quantize(t))
            else:
                tensors[name] = t.float()
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata={"format": "brain-w8t-rot" if rotate else "brain-w8t", "source": source})
    print(f"{len(tensors)} tensors, {out.stat().st_size / 1e9:.2f} GB -> {out}")


def relayout(src_file: Path, out_file: Path) -> None:
    """Rewrite an original-layout W8 file (`.q` / `.scale`) in the runtime layout; the int8 values are untouched."""
    tensors = {}
    with safe_open(str(src_file), framework="pt") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            if k.endswith(".q"):
                base = k[: -len(".q")]
                tensors[base + ".qt"], tensors[base + ".scale_t"] = transpose_for_runtime(f.get_tensor(k), f.get_tensor(base + ".scale"))
            elif not k.endswith(".scale"):
                tensors[k] = f.get_tensor(k)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_file), metadata={**meta, "format": "brain-w8t"})
    print(f"{len(tensors)} tensors -> {out_file}")


LANGUAGE_MODEL = "paligemma_with_expert.paligemma.model.language_model."


def pack4(qt: torch.Tensor) -> torch.Tensor:
    """4-bit weight in the 8-bit pre-transposed layout (qt (in, out) u8 = 128 + q, q in -7..7) -> packed (in / 2, out):
    input row 2p in the low nibble, 2p + 1 in the high one, each as q + 8 (brain-rt `QLinear::W4T`)."""
    if qt.shape[0] % 2 or qt.min() < 121 or qt.max() > 135:
        raise ValueError(f"not a 4-bit weight: shape {tuple(qt.shape)}, values {int(qt.min())}..{int(qt.max())}")
    n = qt.to(torch.int16) - 120
    return (n[0::2] | (n[1::2] << 4)).to(torch.uint8)


def unpack4(q4t: torch.Tensor) -> torch.Tensor:
    lo, hi = (q4t & 0xF).to(torch.uint8) + 120, (q4t >> 4).to(torch.uint8) + 120
    return torch.stack([lo, hi], 1).reshape(-1, q4t.shape[1])


def pack4_file(src_file: Path, out_file: Path, prefix: str = LANGUAGE_MODEL) -> None:
    """Rewrite the 4-bit study file (`--study vlm4`) with the `prefix` layers packed (`.qt` -> `.q4t`): the same
    weights, bit for bit, in half the bytes."""
    tensors = {}
    with safe_open(str(src_file), framework="pt") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            t = f.get_tensor(k)
            if k.startswith(prefix) and k.endswith(".qt"):
                tensors[k[: -len(".qt")] + ".q4t"] = pack4(t)
            else:
                tensors[k] = t
    out_file.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_file), metadata={**meta, "format": "brain-w8t", "w4": prefix})
    print(f"{sum(k.endswith('.q4t') for k in tensors)} packed, {out_file.stat().st_size / 1e9:.2f} GB -> {out_file}")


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
    if sys.argv[1] == "--rotate":  # python -m brain_ref.w8 --rotate <out_file> [checkpoint_dir]
        src = Path(sys.argv[3]) if len(sys.argv) > 3 else checkpoint_dir()
        convert(src, Path(sys.argv[2]), str(src) if len(sys.argv) > 3 else "lerobot/pi05_base", rotate=True)
        sys.exit()
    if sys.argv[1] == "--study":  # python -m brain_ref.w8 --study <vlm4|expert4|expert8> <out_file> <checkpoint_dir>
        kind, out_file, src = sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
        vlm = "paligemma_with_expert.paligemma.model.language_model."
        args = {"vlm4": ({vlm: 4}, None), "expert4": ({}, 4), "expert8": ({}, 8)}[kind]
        convert(src, out_file, str(src), bits=args[0], expert_bits=args[1])
        sys.exit(0)
    if sys.argv[1] == "--pack4":  # python -m brain_ref.w8 --pack4 <study_vlm4_file> <out_file>
        pack4_file(Path(sys.argv[2]), Path(sys.argv[3]))
        sys.exit()
    if sys.argv[1] == "--relayout":  # python -m brain_ref.w8 --relayout <old_w8_file> <out_file>
        relayout(Path(sys.argv[2]), Path(sys.argv[3]))
        sys.exit()
    write_linear_golden(Path(__file__).resolve().parents[3] / "golden" / "w8_linear.safetensors")
    src = Path(sys.argv[2]) if len(sys.argv) > 2 else checkpoint_dir()
    convert(src, Path(sys.argv[1]), str(src) if len(sys.argv) > 2 else "lerobot/pi05_base")
