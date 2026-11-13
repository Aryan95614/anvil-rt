"""Accuracy gate for int8 activations (W8A8) before any kernel is written: stock LeRobot pi0.5 (LIBERO weights, f32,
CPU) with fake quantization on every linear layer of one component at a time.

Fake W8A8 per linear: input rounded to int8 per token (symmetric, absmax / 127 per row), weight rounded to int8 per
output channel; the matmul then runs in f32 on those rounded values, which is what int8 tensor cores with int32
accumulation compute exactly. Components: siglip (vision tower), vlm (Gemma 2B trunk), expert (action expert), all.

Frames: golden/local/libero_frames/frame_*.safetensors (`f32_k` = stock f32 outputs for `noise_k`; from the Edge-LLM
benchmark's stock_libero_ref.py). Score like `brain-rt eval`: per frame and seed, mean / max |diff| over the 7 real
LIBERO action dims. frame_000 seed 0 is the canary: a borderline gripper value there already flips under bf16.

`python -m brain_ref.w8a8_gate <frames_dir> [out.jsonl]`
"""

import json
import sys
from pathlib import Path

import torch

DIMS = 7
PARTS = {
    "siglip": "paligemma_with_expert.paligemma.model.vision_tower",
    "vlm": "paligemma_with_expert.paligemma.model.language_model",
    "expert": "paligemma_with_expert.gemma_expert",
}


def q8(x: torch.Tensor, dim: int) -> torch.Tensor:
    s = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-12) / 127
    return (x / s).round().clamp(-127, 127) * s


def q8_blocks(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """One scale per `block` consecutive values of the last (input) dim: what a block-scaled int8 kernel computes
    (llama.cpp's Q8_0 weights x Q8_1 activations use 32)."""
    shp = x.shape
    b = x.reshape(*shp[:-1], shp[-1] // block, block)
    return q8(b, -1).reshape(shp)


def fake_w8a8(model, prefix: str, block: int = 0) -> list:
    """Hooks every nn.Linear under `prefix`; weights rounded once (restored by `undo`). block = 0: per token / per
    output channel; else one scale per `block` inputs for both (layers whose input size it does not divide: per token)."""
    undo = []
    for name, mod in model.named_modules():
        if name.startswith(prefix) and isinstance(mod, torch.nn.Linear):
            w = mod.weight.data
            b = block if block and w.shape[1] % block == 0 else 0
            undo.append((mod, w.clone()))
            mod.weight.data = q8_blocks(w, b) if b else q8(w, 1)
            qa = (lambda x: q8_blocks(x, b)) if b else (lambda x: q8(x, -1))
            undo.append(mod.register_forward_pre_hook(lambda m, a, qa=qa: (qa(a[0]),) + a[1:]))
    return undo


def restore(undo: list) -> None:
    for u in undo:
        if isinstance(u, tuple):
            u[0].weight.data = u[1]
        else:
            u.remove()


@torch.no_grad()
def run(model, f: Path) -> list[dict]:
    from safetensors.torch import load_file

    t = load_file(str(f))
    images = [t[f"image_{i}"] for i in range(3)]
    masks = [t["image_mask"][i : i + 1].bool() for i in range(3)]
    out = []
    for k in range(8):
        if f"noise_{k}" not in t:
            break
        a = model.sample_actions(images, masks, t["ids"].long(), t["id_mask"].bool(), noise=t[f"noise_{k}"])
        d = (a[0, :, :DIMS] - t[f"f32_{k}"][0, :, :DIMS]).abs()
        i = int(d.argmax())
        out.append({"frame": f.stem, "seed": k, "mean": float(d.mean()), "max": float(d.max()), "at": [i // DIMS, i % DIMS]})
    return out


def main(frames: Path, out: Path | None) -> None:
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    from lerobot.configs.policies import PreTrainedConfig

    repo = "lerobot/pi05_libero_finetuned"
    cfg = PreTrainedConfig.from_pretrained(repo)
    cfg.compile_model, cfg.device = False, "cpu"  # the checkpoint's config asks for torch.compile (and picks MPS here)
    model = PI05Policy.from_pretrained(repo, config=cfg).model.to(device="cpu", dtype=torch.float32).eval()
    files = sorted(frames.glob("frame_*.safetensors"))
    import os

    parts = os.environ.get("GATE_PARTS", "none,siglip,vlm,expert,all").split(",")
    for part in parts:  # "<part>_b32": block-32 scales on the VLM (the others stay per token / per channel)
        base, block = (part[:-4], 32) if part.endswith("_b32") else (part, 0)
        prefixes = [] if base == "none" else list(PARTS.values()) if base == "all" else [PARTS[base]]
        undo = [u for p in prefixes for u in fake_w8a8(model, p, block if p == PARTS["vlm"] else 0)]
        rows = [r for f in files for r in run(model, f)]
        restore(undo)
        s = {"part": part, "mean": sum(r["mean"] for r in rows) / len(rows), "max": max(r["max"] for r in rows),
             "flips": sum(r["max"] > 0.5 for r in rows), "worst": max(rows, key=lambda r: r["max"]), "rows": rows}
        print(json.dumps({k: v for k, v in s.items() if k != "rows"}), flush=True)
        if out:
            with out.open("a") as fh:
                fh.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
