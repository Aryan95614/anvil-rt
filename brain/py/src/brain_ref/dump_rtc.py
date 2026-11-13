"""Real-time chunking golden: LeRobot pi0.5 `sample_actions` with a committed action prefix.

Two cases on the three-camera e2e inputs (golden/local/e2e_three_cameras.safetensors, from brain_ref.dump_e2e), each
with `rtc_prefix` (1, D, 32) and `output` (1, 50, 32):
- rtc_trained: LeRobot's own training-time RTC path (RTC mode "trained": the prefix clamped clean before and after every
  Euler step, its tokens at timestep 0). The stock checkpoint was not fine-tuned for it; `rtc_training_max_delay` is set
  only to pass LeRobot's checks. This tests brain-rt's per-token plumbing, not the policy's quality.
- rtc_inpaint: no-training inpainting (brain-rt `RtcMode::Inpaint`): before every step the prefix is replaced by
  `t * noise + (1 - t) * prefix`, and the final chunk starts with the prefix. LeRobot has no such mode, so this is the
  reference written on LeRobot's own `denoise_step`.

`python -m brain_ref.dump_rtc <golden_dir>`
"""

import sys
from pathlib import Path

import torch

from brain_ref.golden import read_golden, write_golden
from brain_ref.pi05 import load_reference

D = 10


def inputs(golden_dir: Path):
    t, _ = read_golden(str(golden_dir / "local" / "e2e_three_cameras.safetensors"))
    images = [t[f"image_{i}"] for i in range(3)]
    masks = [t["image_mask"][i : i + 1].bool() for i in range(3)]
    # A realistic prefix: actions 15..24 of the stock chunk on the same inputs (what the robot would still be playing).
    prefix = t["output"][:, 15 : 15 + D].clone()
    return t, images, masks, prefix


@torch.no_grad()
def trained(model, t, images, masks, prefix):
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.policies.rtc.modeling_rtc import RTCProcessor

    model.config.rtc_training_max_delay = D
    model.config.rtc_config = RTCConfig(mode="trained", execution_horizon=D)
    model.rtc_processor = RTCProcessor(model.config.rtc_config, trained_mode_supported=True)
    try:
        return model.sample_actions(images, masks, t["ids"].long(), t["id_mask"].bool(), noise=t["noise"],
                                    inference_delay=D, prev_chunk_left_over=prefix)
    finally:
        model.config.rtc_config, model.rtc_processor = None, None


@torch.no_grad()
def inpaint(model, t, images, masks, prefix):
    noise = t["noise"]
    full = torch.zeros_like(noise)
    full[:, :D] = prefix
    keep = (torch.arange(noise.shape[1]) < D)[None, :, None].expand_as(noise)
    step = type(model).denoise_step

    def clamped(self, prefix_pad_masks, past_key_values, x_t, timestep):
        tt = float(timestep.reshape(-1)[0])
        x_t = torch.where(keep, tt * noise + (1 - tt) * full, x_t)
        return step(self, prefix_pad_masks, past_key_values, x_t, timestep)

    type(model).denoise_step = clamped
    try:
        out = model.sample_actions(images, masks, t["ids"].long(), t["id_mask"].bool(), noise=noise)
    finally:
        type(model).denoise_step = step
    return torch.where(keep, full, out)


def main(golden_dir: Path) -> None:
    model = load_reference()
    t, images, masks, prefix = inputs(golden_dir)
    base = {k: v for k, v in t.items() if k != "output"}
    for name, fn in [("rtc_trained", trained), ("rtc_inpaint", inpaint)]:
        out = fn(model, t, images, masks, prefix)
        assert torch.equal(out[:, :D], prefix), "the committed prefix must come back unchanged"
        write_golden(str(golden_dir / "local" / f"{name}.safetensors"), {**base, "rtc_prefix": prefix, "output": out},
                     {"case": name, "d": str(D)})
        print(name, "max |out - stock| after the prefix:", float((out - t["output"])[:, D:].abs().max()))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
