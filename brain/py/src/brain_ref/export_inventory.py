"""Inventory of the pi0.5 checkpoint (tensor name -> shape, dtype), read from the safetensors header only.

`python -m brain_ref.export_inventory` writes golden/pi05_inventory.json, which brain-rt checks its loader against.
"""

import json
import math
import os
from pathlib import Path

from safetensors import safe_open

REPO = "lerobot/pi05_base"
INVENTORY_PATH = Path(__file__).resolve().parents[3] / "golden" / "pi05_inventory.json"


def checkpoint_dir() -> Path | None:
    if env := os.environ.get("BRAIN_PI05_DIR"):
        return Path(env)
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(REPO, local_files_only=True))
    except Exception:
        return None


def inventory_from_checkpoint(directory: Path) -> dict:
    tensors = {}
    with safe_open(str(directory / "model.safetensors"), framework="pt") as f:
        for name in sorted(f.keys()):
            s = f.get_slice(name)
            tensors[name] = {"shape": list(s.get_shape()), "dtype": s.get_dtype()}
    total = sum(math.prod(t["shape"]) for t in tensors.values())
    return {"tensors": tensors, "total_params": total}


if __name__ == "__main__":
    inv = inventory_from_checkpoint(checkpoint_dir())
    INVENTORY_PATH.write_text(json.dumps(inv, indent=1) + "\n")
    print(f"{len(inv['tensors'])} tensors, {inv['total_params']:,} params -> {INVENTORY_PATH}")
