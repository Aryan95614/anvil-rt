"""How close to stock PyTorch pi0.5 is good enough? Real frames from LIBERO (lerobot/libero_10_image, episode 0).

For each frame: the real task text, robot state and the two camera images (resized to 224 with LeRobot's own
resize_with_pad, third camera masked), then stock LeRobot `sample_actions` with K noise seeds, in f32 and in LeRobot's
bf16 mode. Writes golden/local/good_enough/frame_XXX.safetensors with image_0..2, image_mask, ids, id_mask, noise_k,
f32_k, bf16_k. `brain-rt eval` then runs brain-rt on the same inputs and puts its error next to two bars that stock
itself sets: how far apart two noise seeds land (the policy's own randomness) and stock's own bf16 error.

`python -m brain_ref.good_enough <golden_dir> [frames] [seeds]`  (loads the full 14.5 GB model)
"""

import io
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from brain_ref.golden import write_golden
from brain_ref.pi05 import load_reference
from brain_ref.prompt import build_prompt, discretize_state, tokenize

DATA = Path.home() / ".cache" / "brain" / "datasets" / "libero_10_image"
FRAMES = (0, 40, 80, 120, 160, 200)


def load_frames(frames=FRAMES):
    import json

    from lerobot.policies.common.vla_utils import resize_with_pad_torch

    rows = pq.read_table(DATA / "data" / "chunk-000" / "file-000.parquet").to_pylist()
    tasks = {r["task_index"]: r["task"] for r in pq.read_table(DATA / "meta" / "tasks.parquet").to_pylist()}
    stats = json.loads((DATA / "meta" / "stats.json").read_text())["observation.state"]
    lo, hi = np.array(stats["min"]), np.array(stats["max"])  # no quantiles in this dataset: min/max stand in
    ep = [r for r in rows if r["episode_index"] == rows[0]["episode_index"]]
    for f in frames:
        r = ep[f]
        imgs = []
        for key in ("observation.images.image", "observation.images.wrist_image"):
            img = np.asarray(Image.open(io.BytesIO(r[key]["bytes"])).convert("RGB"), dtype=np.float32) / 255.0
            t = resize_with_pad_torch(torch.from_numpy(img)[None], 224, 224)  # (1, H, W, C) in [0, 1]
            imgs.append((t.permute(0, 3, 1, 2) * 2.0 - 1.0).contiguous())
        imgs.append(-torch.ones_like(imgs[0]))
        state = np.asarray(r["observation.state"], dtype=np.float64)
        norm = 2.0 * (state - lo) / np.where(hi - lo == 0, 1e-8, hi - lo) - 1.0
        ids, mask = tokenize(build_prompt(tasks[r["task_index"]], discretize_state(norm)))
        yield f, tasks[r["task_index"]], imgs, torch.tensor([ids]), torch.tensor([mask])


@torch.no_grad()
def main(out_dir: Path, n_frames: int, n_seeds: int) -> None:
    frames = list(load_frames(FRAMES[:n_frames]))
    noises = [torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(s)) for s in range(n_seeds)]
    model = load_reference()
    masks = [torch.tensor([True]), torch.tensor([True]), torch.tensor([False])]
    out = {f: {} for f, *_ in frames}
    for mode in ("f32", "bf16"):
        if mode == "bf16":
            model.paligemma_with_expert.to_bfloat16_for_selected_params(torch.bfloat16)  # LeRobot's own bf16 mode
        for f, _, imgs, ids, mask in frames:
            for k, n in enumerate(noises):
                out[f][f"{mode}_{k}"] = model.sample_actions(imgs, masks, ids, mask, noise=n).float()
            print(f"frame {f} {mode} done", flush=True)
    (out_dir / "local" / "good_enough").mkdir(parents=True, exist_ok=True)
    for f, task, imgs, ids, mask in frames:
        write_golden(
            str(out_dir / "local" / "good_enough" / f"frame_{f:03d}.safetensors"),
            {**{f"image_{i}": im for i, im in enumerate(imgs)}, "image_mask": torch.tensor([1.0, 1.0, 0.0]),
             "ids": ids.float(), "id_mask": mask.float(), **{f"noise_{k}": n for k, n in enumerate(noises)}, **out[f]},
            {"task": task, "frame": str(f), "seeds": str(n_seeds), "dataset": "lerobot/libero_10_image episode 0"},
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 6, int(sys.argv[3]) if len(sys.argv) > 3 else 8)
