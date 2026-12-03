#!/usr/bin/env python3
"""Convert a stock pi0.5 Hugging Face checkpoint into pre-rotated Anvil W8T (`brain-w8t-rot`).

Offline rotation (`W · H_128`, with `down_proj` pre-quantized through W8 as in `brain_ref.export_rotmix2`)
lets `brain-rt --fast` load directly into int8 tensor-core layout without f32 load-time temporaries.

By default, `--upload` creates/updates the target Hugging Face repository with `private=True`
(pass `--public` only when explicitly ready to publish publicly).

Usage:
    # Preview conversion steps and generated model card (no network / no torch required):
    python3 scripts/prepare_hf_weights.py --dry-run

    # Convert local or HF checkpoint locally (no upload):
    python3 scripts/prepare_hf_weights.py --src lerobot/pi05_libero_finetuned --out-dir /tmp/pi05-libero-anvil-w8t

    # Opt-in PRIVATE upload to Hugging Face Hub (`private=True` by default):
    python3 scripts/prepare_hf_weights.py --out-dir /tmp/pi05-libero-anvil-w8t --repo-id Aryan95614/pi05-libero-anvil-w8t --skip-convert --upload
"""

from __future__ import annotations

import argparse
import ctypes
import inspect
import json
import mmap
import shutil
import struct
import sys
import types
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BRAIN_PY_SRC = REPO_ROOT / "brain" / "py" / "src"

AUX_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_2_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
)


def infer_clean_source_label(src: str) -> str:
    """Ensure local filesystem paths (e.g. ~/.cache/huggingface/hub/models--org--repo/...) never leak into metadata."""
    marker = "models--"
    if marker in src:
        tail = src.split(marker, 1)[1].split("/", 1)[0]
        parts = tail.split("--", 1)
        if len(parts) == 2 and all(parts):
            return f"{parts[0]}/{parts[1]}"
    p = Path(src)
    if p.is_absolute() or src.startswith((".", "~")):
        return "lerobot/pi05_libero_finetuned"
    return src


def render_model_card(source_label: str, repo_id: str) -> str:
    short_name = repo_id.split("/")[-1]
    return f"""---
license: gemma
license_link: https://ai.google.dev/gemma/terms
base_model: {source_label}
library_name: anvil-rt
tags:
  - robotics
  - vla
  - pi05
  - int8
  - w8a8
  - anvil-rt
---

# {short_name}

Pre-rotated `W8T` (`brain-w8t-rot`) weights converted from [`{source_label}`](https://huggingface.co/{source_label}) for zero-Python inference with [`anvil-rt`](https://github.com/Aryan95614/anvil-rt).

> **License & Attribution Notice:** These weights are a quantized derivative of `{source_label}` (Physical Intelligence π0.5 built on Google PaliGemma / Gemma). Gemma is provided under and subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) (including the Gemma Prohibited Use Policy); downstream use and redistribution of these derivative weights remain subject to those terms. The [`anvil-rt`](https://github.com/Aryan95614/anvil-rt) runtime code and Python SDK are separately licensed under the MIT License.

- **SigLIP + PaliGemma VLM linear layers**: block-128 Walsh-Hadamard input-rotated symmetric int8 (`128`-element group scales, pre-transposed `.rqt` / `.rscale_t`, with `down_proj` offline double-quantized so 8 GB edge boards need zero `f32` load temporaries).
- **Action expert (`gemma_expert`)**: preserved in `bf16`.
- **Compatible hardware**: NVIDIA GeForce RTX 30xx/40xx/50xx (`<=99 KB` smem auto-dispatch), NVIDIA Jetson Orin (`sm_87`), datacenter Ampere/Ada/Hopper (`L4`, `A100`, `H100`), and Apple Silicon / x86 CPU.

## Quickstart (CLI, zero Python)

```bash
brain-rt --fast run \\
  --weights ./{short_name} \\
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


def _install_pure_torch_safetensors_shim() -> None:
    """Install a minimal pure-PyTorch `safetensors` reader/writer if the C-extension is absent."""
    try:
        import safetensors  # noqa: F401
        import safetensors.torch  # noqa: F401
        return
    except ImportError:
        pass

    import torch

    str_to_dtype = {
        "F32": torch.float32,
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "U8": torch.uint8,
        "I8": torch.int8,
        "I32": torch.int32,
        "I64": torch.int64,
    }
    dtype_to_str = {v: k for k, v in str_to_dtype.items()}

    class _SafeReader:
        def __init__(self, path: str) -> None:
            self._fh = open(path, "rb")
            hdr_len = struct.unpack("<Q", self._fh.read(8))[0]
            self._hdr = json.loads(self._fh.read(hdr_len))
            self._base = 8 + hdr_len
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

        def keys(self):
            return [k for k in self._hdr.keys() if k != "__metadata__"]

        def metadata(self):
            return self._hdr.get("__metadata__", {})

        def get_tensor(self, key: str) -> torch.Tensor:
            info = self._hdr[key]
            dt = str_to_dtype[info["dtype"]]
            start, end = info["data_offsets"]
            mv = memoryview(self._mm)[self._base + start : self._base + end]
            if end == start:
                return torch.empty(info["shape"], dtype=dt)
            return torch.frombuffer(mv, dtype=dt).reshape(info["shape"]).clone()

        def close(self) -> None:
            self._mm.close()
            self._fh.close()

    @contextmanager
    def safe_open(path: str, framework: str = "pt", device: str = "cpu"):
        assert framework == "pt" and device == "cpu"
        r = _SafeReader(path)
        try:
            yield r
        finally:
            r.close()

    def save_file(tensors: dict[str, torch.Tensor], filename: str, metadata: dict[str, str] | None = None) -> None:
        header: dict[str, object] = {}
        if metadata:
            header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
        offset = 0
        ordered: list[tuple[str, torch.Tensor, int]] = []
        for k in sorted(tensors.keys()):
            t = tensors[k].detach().cpu().contiguous()
            nbytes = t.numel() * t.element_size()
            header[k] = {
                "dtype": dtype_to_str[t.dtype],
                "shape": list(t.shape),
                "data_offsets": [offset, offset + nbytes],
            }
            ordered.append((k, t, nbytes))
            offset += nbytes
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        hdr_bytes += b" " * pad
        with open(filename, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr_bytes)))
            fh.write(hdr_bytes)
            for _, t, nbytes in ordered:
                if nbytes > 0:
                    buf = (ctypes.c_ubyte * nbytes).from_address(t.data_ptr())
                    fh.write(buf)

    st_mod = types.ModuleType("safetensors")
    st_mod.safe_open = safe_open  # type: ignore[attr-defined]
    st_torch = types.ModuleType("safetensors.torch")
    st_torch.save_file = save_file  # type: ignore[attr-defined]
    st_mod.torch = st_torch  # type: ignore[attr-defined]
    sys.modules["safetensors"] = st_mod
    sys.modules["safetensors.torch"] = st_torch


def verify_w8t_header(safetensors_path: Path) -> dict[str, object]:
    with open(safetensors_path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    meta = hdr.get("__metadata__", {})
    keys = [k for k in hdr if k != "__metadata__"]
    rqt = [k for k in keys if k.endswith(".rqt")]
    down_rqt = [k for k in rqt if "down_proj.weight.rqt" in k]
    if meta.get("format") != "brain-w8t-rot":
        raise RuntimeError(f"Expected format='brain-w8t-rot', got {meta!r}")
    if len(rqt) == 0 or len(down_rqt) == 0:
        raise RuntimeError(f"Missing rotated tensors: rqt={len(rqt)}, down_proj_rqt={len(down_rqt)}")
    src_val = str(meta.get("source", ""))
    if src_val.startswith(("/", "~")) or "/Users/" in src_val or "/home/" in src_val:
        raise RuntimeError(f"Local path leaked in safetensors metadata source: {src_val!r}")
    return {"metadata": meta, "tensors": len(keys), "rqt": len(rqt), "down_proj_rqt": len(down_rqt)}


def convert_rotmix2(src_dir: Path, out_file: Path, source_label: str) -> None:
    _install_pure_torch_safetensors_shim()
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
        "--skip-convert",
        action="store_true",
        help="Reuse existing <out-dir>/model.safetensors if already converted and verified",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload --out-dir to --repo-id via huggingface_hub (OFF by default)",
    )
    vis = parser.add_mutually_exclusive_group()
    vis.add_argument(
        "--private",
        dest="private",
        action="store_true",
        default=True,
        help="Create/keep Hugging Face repo private on upload (DEFAULT: True)",
    )
    vis.add_argument(
        "--public",
        dest="private",
        action="store_false",
        help="Create Hugging Face repo as public (only pass explicitly at public launch)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned conversion/upload actions and model card preview without network or torch calls",
    )
    args = parser.parse_args()

    source_label = infer_clean_source_label(args.src)
    card = render_model_card(source_label, args.repo_id)
    out_safetensors = args.out_dir / "model.safetensors"

    if args.dry_run:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        print(f"[dry-run] source checkpoint : {args.src} (label: {source_label})")
        print(f"[dry-run] output file       : {out_safetensors} (format=brain-w8t-rot, down_proj offline rotmix2)")
        print(f"[dry-run] model card        : {args.out_dir / 'README.md'}")
        print(f"[dry-run] upload enabled    : {args.upload} (target repo: {args.repo_id}, private={args.private})")
        print("--- model card preview ---")
        print(card.rstrip())
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_convert and out_safetensors.is_file():
        print(f"Reusing existing {out_safetensors}")
    else:
        src_path = Path(args.src).expanduser()
        if src_path.is_dir():
            resolved_src = src_path
        else:
            from huggingface_hub import snapshot_download

            resolved_src = Path(snapshot_download(repo_id=args.src))

        convert_rotmix2(resolved_src, out_safetensors, source_label)
        for aux in AUX_FILES:
            cand = resolved_src / aux
            if cand.is_file():
                shutil.copy2(cand, args.out_dir / aux)
        fallback_tok = Path.home() / ".cache" / "brain" / "tokenizer" / "tokenizer.json"
        if not (args.out_dir / "tokenizer.json").is_file() and fallback_tok.is_file():
            shutil.copy2(fallback_tok, args.out_dir / "tokenizer.json")

    stats = verify_w8t_header(out_safetensors)
    print(f"Verified W8T header: {stats}")

    (args.out_dir / "README.md").write_text(card, encoding="utf-8")
    print(f"Prepared pre-rotated W8T directory at {args.out_dir}")

    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(folder_path=str(args.out_dir), repo_id=args.repo_id, repo_type="model")
        vis_label = "PRIVATE" if args.private else "PUBLIC"
        print(f"Uploaded ({vis_label}) {args.out_dir} -> https://huggingface.co/{args.repo_id}")
    else:
        print("Upload skipped (pass --upload after inspecting output to publish to Hugging Face Hub).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
