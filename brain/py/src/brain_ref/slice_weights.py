"""Write the subset of pi0.5 weights the per-part benchmark needs (SigLIP + projector, VLM layer 0, expert layer 0).

~2.2 GB in f32 instead of 14.5 GB, so it fits on the Jetson. Keys keep their full checkpoint names.
`python -m brain_ref.slice_weights <out_dir>`
"""

import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from brain_ref.export_inventory import checkpoint_dir

PREFIXES = (
    "paligemma_with_expert.paligemma.model.vision_tower.",
    "paligemma_with_expert.paligemma.model.multi_modal_projector.",
    "paligemma_with_expert.paligemma.model.language_model.layers.0.",
    "paligemma_with_expert.gemma_expert.model.layers.0.",
)


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with safe_open(str(checkpoint_dir() / "model.safetensors"), framework="pt") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys() if k.startswith(PREFIXES)}
    save_file(tensors, str(out_dir / "model.safetensors"))
    print(f"{len(tensors)} tensors, {sum(t.numel() for t in tensors.values()):,} params -> {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
