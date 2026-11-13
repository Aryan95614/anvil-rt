"""How much accuracy 4-bit weights cost pi0.5, before any kernel exists: stock LeRobot pi0.5 (LIBERO weights, f32, CPU)
with each linear layer's weight rounded to n-bit integers, one scale per `group` inputs per output row (symmetric
round-to-nearest, the plain baseline; GPTQ/AWQ-style calibration would do better). Activations stay full precision,
as in a weight-only kernel. Scored like `brain-rt eval` on golden/local/libero_frames (see w8a8_gate).

Configs `<parts>:w<bits>g<group>`, parts joined by `+` from siglip, vlm, expert. Anvil today = siglip+vlm:w8g128
(expert unquantized).

`python -m brain_ref.w4_gate <frames_dir> [out.jsonl]`  (GATE_CONFIGS="siglip+vlm:w8g128,vlm:w4g128,...")
"""

import json
import os
import sys
from pathlib import Path

import torch

from brain_ref.w8a8_gate import PARTS, run

DEFAULT = "none,siglip+vlm:w8g128,vlm:w4g128,siglip:w4g128,siglip+vlm:w4g128,siglip+vlm:w4g32,expert:w4g128"


def q_weight(w: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    out_dim, in_dim = w.shape
    g = group if in_dim % group == 0 else in_dim
    qmax = 2 ** (bits - 1) - 1
    b = w.reshape(out_dim, in_dim // g, g)
    s = b.abs().amax(-1, keepdim=True).clamp(min=1e-12) / qmax
    return ((b / s).round().clamp(-qmax, qmax) * s).reshape(out_dim, in_dim)


def apply(model, parts: list[str], bits: int, group: int) -> list:
    undo = []
    for name, mod in model.named_modules():
        if any(name.startswith(PARTS[p]) for p in parts) and isinstance(mod, torch.nn.Linear):
            undo.append((mod, mod.weight.data.clone()))
            mod.weight.data = q_weight(mod.weight.data, bits, group)
    return undo


def main(frames: Path, out: Path | None) -> None:
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    repo = "lerobot/pi05_libero_finetuned"
    cfg = PreTrainedConfig.from_pretrained(repo)
    cfg.compile_model, cfg.device = False, "cpu"
    model = PI05Policy.from_pretrained(repo, config=cfg).model.to(device="cpu", dtype=torch.float32).eval()
    files = sorted(frames.glob("frame_*.safetensors"))
    for c in os.environ.get("GATE_CONFIGS", DEFAULT).split(","):
        undo = []
        if c != "none":
            parts, spec = c.split(":")
            bits, group = int(spec[1 : spec.index("g")]), int(spec[spec.index("g") + 1 :])
            undo = apply(model, parts.split("+"), bits, group)
        rows = [r for f in files for r in run(model, f)]
        for mod, w in undo:
            mod.weight.data = w
        s = {"config": c, "mean": sum(r["mean"] for r in rows) / len(rows), "max": max(r["max"] for r in rows),
             "flips": sum(r["max"] > 0.5 for r in rows), "worst": max(rows, key=lambda r: r["max"]), "rows": rows}
        print(json.dumps({k: v for k, v in s.items() if k != "rows"}), flush=True)
        if out:
            with out.open("a") as fh:
                fh.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
