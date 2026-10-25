"""End-to-end golden: LeRobot pi0.5 `sample_actions` on fixed inputs and fixed noise.

Writes golden/local/e2e_three_cameras.safetensors and e2e_one_camera.safetensors (several MB, git-ignored). Keys are the
`brain-rt run --obs` format: image_0..image_2 (1,3,224,224) in [-1,1], image_mask (3,), ids (1,200), id_mask (1,200),
noise (1,50,32), plus output (1,50,32). Loads the full 14.5 GB model.

`python -m brain_ref.dump_e2e <golden_dir>`
"""

import sys
from pathlib import Path

import torch

from brain_ref.golden import write_golden
from brain_ref.pi05 import load_reference

SEED, MAX_TOKENS, N_TOKENS = 0, 200, 37


@torch.no_grad()
def case(model, n_real_cameras: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(SEED)
    images = [torch.rand(1, 3, 224, 224, generator=g) * 2 - 1 for _ in range(3)]
    # Missing cameras are all -1 with a false mask, as LeRobot `_preprocess_images` pads them.
    images = [img if i < n_real_cameras else -torch.ones_like(img) for i, img in enumerate(images)]
    mask = torch.tensor([i < n_real_cameras for i in range(3)])
    ids = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    ids[0, :N_TOKENS] = torch.randint(0, 257_152, (N_TOKENS,), generator=g)
    id_mask = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    id_mask[0, :N_TOKENS] = True
    noise = torch.randn(1, 50, 32, generator=g)

    out = model.sample_actions(images, [m[None] for m in mask], ids, id_mask, noise=noise)

    return {
        **{f"image_{i}": img for i, img in enumerate(images)},
        "image_mask": mask.float(),
        "ids": ids.float(),
        "id_mask": id_mask.float(),
        "noise": noise,
        "output": out,
    }


TASK = "pick up the cup and put it in the coffee machine"


@torch.no_grad()
def task_case(model) -> dict[str, torch.Tensor]:
    """A real prompt: task + robot state -> ids with brain_ref.prompt (Google's SentencePiece), then stock sample_actions."""
    import numpy as np

    from brain_ref.prompt import build_prompt, discretize_state, normalize_state, tokenize

    t = case(model, 3)
    rng = np.random.default_rng(1)
    q01, q99 = -rng.uniform(1, 2, 8), rng.uniform(1, 2, 8)
    state = rng.uniform(-1, 1, 8) * q99
    ids, mask = tokenize(build_prompt(TASK, discretize_state(normalize_state(state, q01, q99))))
    t["ids"], t["id_mask"] = torch.tensor([ids]), torch.tensor([mask])
    imgs = [t[f"image_{i}"] for i in range(3)]
    masks = [t["image_mask"][i : i + 1].bool() for i in range(3)]
    t["output"] = model.sample_actions(imgs, masks, t["ids"], t["id_mask"], noise=t["noise"])
    t["ids"], t["id_mask"] = t["ids"].float(), t["id_mask"].float()
    t["state"], t["state_q01"], t["state_q99"] = (torch.tensor(v) for v in (state, q01, q99))
    return t


def main(out_dir: Path) -> None:
    model = load_reference()
    (out_dir / "local").mkdir(exist_ok=True)
    for name, n in [("e2e_three_cameras", 3), ("e2e_one_camera", 1)]:
        write_golden(str(out_dir / "local" / f"{name}.safetensors"), case(model, n), {"case": name, "seed": str(SEED)})
        print("wrote", name)
    write_golden(str(out_dir / "local" / "e2e_task_prompt.safetensors"), task_case(model), {"case": "task", "task": TASK})
    print("wrote e2e_task_prompt")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
