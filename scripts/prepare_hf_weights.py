#!/usr/bin/env python3
"""Convert a stock pi0.5 Hugging Face checkpoint into pre-rotated Anvil W8T (`brain-w8t-rot`).

Offline rotation (`W · H_128`, with `down_proj` pre-quantized through W8 as in `brain_ref.export_rotmix2`)
lets `brain-rt --fast` load directly into int8 tensor-core layout without f32 load-time temporaries.

Usage:
    # Preview conversion steps and generated model card (no network / no torch required):
    python3 scripts/prepare_hf_weights.py --dry-run

    # Convert local or HF checkpoint locally (no upload):
    python3 scripts/prepare_hf_weights.py --src lerobot/pi05_libero_finetuned --out-dir artifacts/pi05-libero-anvil-w8t

    # Opt-in upload to Hugging Face Hub (requires HF_TOKEN / `hf auth login`):
    python3 scripts/prepare_hf_weights.py --out-dir artifacts/pi05-libero-anvil-w8t --repo-id Aryan95614/pi05-libero-anvil-w8t --upload
"""

from __future__ import annotations

import argparse
import inspect
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BRAIN_PY_SRC = REPO_ROOT / "brain" / "py" / "src"


def render_model_card(src: str, repo_id: str) -> str:
    return f"""---
license: apache-2.0
base_model: {src}
library_name: anvil-rt
tags:
  - robotics
  - vla
  - pi05
  - int8
  - w8a8
  - anvil-rt
---

# {repo_id.split("/")[-1]}

Pre-rotated `W8T` (`brain-w8t-rot`) weights converted from [`{src}`](https://huggingface.co/{src}) for zero-Python inference with [`anvil-rt`](https://github.com/Aryan95614/anvil-rt).

- **SigLIP + PaliGemma VLM linear layers**: block-128 Walsh-Hadamard input-rotated symmetric int8 (`128`-element group scales, pre-transposed `.rqt` / `.rscale_t`, with `down_proj` offline double-quantized so 8 GB edge boards need zero `f32` load temporaries).
- **Action expert (`gemma_expert`)**: preserved in `bf16`.

## Quickstart (CLI, zero Python)

```bash
brain-rt --fast run \\
  --weights ./{repo_id.split("/")[-1]} \\
  --obs assets/sample_obs.safetensors \\
  --out /tmp/actions.json \\
  --device cuda --dtype bf16
```

## Quickstart (Python SDK)

```python
from anvil_rt import AnvilEngine

with AnvilEngine("{repo_id}") as engine:
    actions, timings = engine.infer_safetensors("assets/sample_obs.safetensors", action_dims=7)
    print(actions.shape, f"{{timings.total_ms:.1f}} ms")
```
"""


def convert_rotmix2(src_dir: Path, out_file: Path, source_label: str) -> None:
    if str(BRAIN_PY_SRC) not in sys.path:
        sys.path.insert(0, str(BRAIN_PY_SRC))

    import torch
    from brain_ref import w8

    orig_quantize = w8.quantize
    orig_rotate = w8.rotate_input

    def rotate_input(t: torch.Tensor) -> torch.Tensor:
        if getattr(rotate_input, "current", "").endswith("down_proj.weight"):
            q, s = orig_quantize(t)
            t = w8.dequantize(q, s)
        return orig_rotate(t)

    code = inspect.getsource(w8.convert)
    if "if rotate:" not in code:
        raise RuntimeError("Unexpected brain_ref.w8.convert implementation (missing `if rotate:`)")
    code = code.replace("if rotate:", "rotate_input.current = name\n                if rotate:")
    ns = dict(w8.__dict__)
    ns["rotate_input"] = rotate_input
    exec(code, ns)
    ns["convert"](src_dir, out_file, source_label, rotate=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare pre-rotated W8T pi0.5 weights for anvil-rt.")
    parser.add_argument(
        "--src",
        default="lerobot/pi05_libero_finetuned",
        help="Source Hugging Face repo ID or local checkpoint directory (default: lerobot/pi05_libero_finetuned)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/pi05-libero-anvil-w8t"),
        help="Local output directory for pre-rotated model.safetensors + README.md",
    )
    parser.add_argument(
        "--repo-id",
        default="Aryan95614/pi05-libero-anvil-w8t",
        help="Target Hugging Face repo ID for model card and optional --upload",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload --out-dir to --repo-id via huggingface_hub (OFF by default)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned conversion/upload actions and model card preview without network or torch calls",
    )
    args = parser.parse_args()

    card = render_model_card(args.src, args.repo_id)
    out_safetensors = args.out_dir / "model.safetensors"

    if args.dry_run:
        print(f"[dry-run] source checkpoint : {args.src}")
        print(f"[dry-run] output file       : {out_safetensors} (format=brain-w8t-rot, down_proj offline rotmix2)")
        print(f"[dry-run] model card        : {args.out_dir / 'README.md'}")
        print(f"[dry-run] upload enabled    : {args.upload} (target repo: {args.repo_id})")
        print("--- model card preview ---")
        print(card.rstrip())
        return 0

    src_path = Path(args.src).expanduser()
    if src_path.is_dir():
        resolved_src = src_path
    else:
        from huggingface_hub import snapshot_download

        resolved_src = Path(snapshot_download(repo_id=args.src))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    convert_rotmix2(resolved_src, out_safetensors, args.src)

    for aux in ("config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
        cand = resolved_src / aux
        if cand.is_file():
            shutil.copy2(cand, args.out_dir / aux)

    (args.out_dir / "README.md").write_text(card, encoding="utf-8")
    print(f"Prepared pre-rotated W8T directory at {args.out_dir}")

    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(args.out_dir), repo_id=args.repo_id, repo_type="model")
        print(f"Uploaded {args.out_dir} -> https://huggingface.co/{args.repo_id}")
    else:
        print("Upload skipped (pass --upload after inspecting output to publish to Hugging Face Hub).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
