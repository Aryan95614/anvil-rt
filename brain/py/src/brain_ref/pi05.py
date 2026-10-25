"""The reference: LeRobot's pi0.5 loaded from lerobot/pi05_base, f32 on CPU, eval mode."""

from brain_ref.export_inventory import REPO


def load_reference(device: str = "cpu"):
    import torch
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    policy = PI05Policy.from_pretrained(REPO)
    return policy.model.to(device=device, dtype=torch.float32).eval()
