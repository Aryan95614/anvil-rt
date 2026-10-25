"""Time stock LeRobot pi0.5 `sample_actions` on a golden observation (CPU, f32), for comparison with brain-rt.

`python -m brain_ref.bench_pytorch <golden_file> [runs]`
"""

import sys
import time

import torch

from brain_ref.golden import read_golden
from brain_ref.pi05 import load_reference


@torch.no_grad()
def main(path: str, runs: int = 3) -> None:
    g, _ = read_golden(path)
    t0 = time.perf_counter()
    model = load_reference()
    print(f"load {time.perf_counter() - t0:.1f}s")
    images = [g[f"image_{i}"] for i in range(3)]
    masks = [g["image_mask"][i : i + 1].bool() for i in range(3)]
    args = (images, masks, g["ids"].long(), g["id_mask"].bool())
    print(f"output |max| {g['output'].abs().max():.3f}, std {g['output'].std():.3f}")
    for i in range(runs):
        t = time.perf_counter()
        out = model.sample_actions(*args, noise=g["noise"])
        print(f"run {i}: {time.perf_counter() - t:.1f}s, max diff vs golden {(out - g['output']).abs().max():.1e}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
