"""Stock PyTorch pi0.5, end to end, on the 8 GB Jetson: the measured baseline for the speed ladder.

Stock LeRobot `PI05Pytorch.sample_actions` in LeRobot's own bf16 mode (`to_bfloat16_for_selected_params`: bf16 except
the vision tower, projector and norms, which stay f32) needs ~7.2 GB, more than the board has. So the layers that do
not fit in the GPU budget are offloaded to the SSD with Hugging Face accelerate (`load_checkpoint_and_dispatch`,
disk offload): the standard PyTorch way to run a model bigger than memory. Nothing else is changed.

- `python -m brain_ref.stock_jetson export <out_dir>` (Mac): the bf16-mode checkpoint + config, ~7.2 GB.
- `python -m brain_ref.stock_jetson run <ckpt_dir> <golden.safetensors> <gpu_gib> <offload_dir>` (Jetson): times
  `sample_actions` on the golden input (1 warm-up + 3 runs) and compares with the stock f32 output stored there.
"""

import json
import sys
import time
from pathlib import Path

import torch


def export(out: Path) -> None:
    from safetensors.torch import save_model

    from brain_ref.pi05 import REPO, load_reference

    model = load_reference()
    model.paligemma_with_expert.to_bfloat16_for_selected_params(torch.bfloat16)  # LeRobot bf16 mode
    out.mkdir(parents=True, exist_ok=True)
    save_model(model, str(out / "model.safetensors"))
    from huggingface_hub import hf_hub_download

    (out / "config.json").write_text(Path(hf_hub_download(REPO, "config.json")).read_text())
    print(f"{(out / 'model.safetensors').stat().st_size / 1e9:.2f} GB -> {out}")


def run(ckpt: Path, golden: Path, gpu_gib: float, offload: Path) -> dict:
    from accelerate import infer_auto_device_map, init_empty_weights, load_checkpoint_and_dispatch
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch
    from safetensors.torch import load_file

    cfg = PI05Config.from_pretrained(str(ckpt))
    cfg.validate_features()
    with init_empty_weights():  # PI05Policy itself moves the model to a device at init, which meta tensors can't do
        model = PI05Pytorch(cfg)
    model.paligemma_with_expert.to_bfloat16_for_selected_params(torch.bfloat16)  # dtypes = the checkpoint's
    no_split = sorted({type(m).__name__ for n, m in model.named_modules() if n.endswith("layers.0")})
    device_map = infer_auto_device_map(model, max_memory={0: f"{gpu_gib}GiB", "cpu": "0GiB", "disk": "64GiB"},
                                       no_split_module_classes=no_split)
    t0 = time.time()
    model = load_checkpoint_and_dispatch(model, str(ckpt / "model.safetensors"), device_map=device_map,
                                         offload_folder=str(offload), offload_state_dict=True)
    load_s = time.time() - t0
    placed = {}
    for v in device_map.values():
        placed[str(v)] = placed.get(str(v), 0) + 1

    g = load_file(str(golden))
    images = [g[f"image_{i}"].cuda() for i in range(3)]
    masks = [g["image_mask"][i : i + 1].bool().cuda() for i in range(3)]
    ids, id_mask, noise = g["ids"].long().cuda(), g["id_mask"].bool().cuda(), g["noise"].cuda()
    times = []
    with torch.no_grad():
        for k in range(4):
            torch.cuda.synchronize()
            t = time.time()
            out = model.sample_actions(images, masks, ids, id_mask, noise=noise)
            torch.cuda.synchronize()
            times.append(time.time() - t)
    diff = (out.float().cpu() - g["output"]).abs()
    res = {"runtime": "stock LeRobot PyTorch, bf16 mode, accelerate disk offload", "gpu_budget_gib": gpu_gib,
           "modules_by_device": placed, "load_s": round(load_s, 1), "chunk_s": [round(x, 3) for x in times[1:]],
           "warmup_s": round(times[0], 3), "vs_f32_golden": {"mean": float(diff.mean()), "max": float(diff.max())},
           "torch": torch.__version__}
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(Path(sys.argv[2]))
    else:
        run(Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5]))
