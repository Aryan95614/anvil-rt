"""Task success in the LIBERO simulator: stock LeRobot pi0.5 vs brain-rt, everything else identical.

Runs LeRobot's own `lerobot-eval` (same env, seeds, pre/post-processing, noise draws). With `--brain-weights`, only
the network core (`PI05Pytorch.sample_actions`) is swapped for a `brain-rt serve` process; images, prompt and
normalization still come from LeRobot. The PaliGemma tokenizer is gated on the Hub, so both arms use Google's
SentencePiece file converted to tokenizer.json (`make tokenizer`; ids proven equal in tests/test_prompt.py).

`python -m brain_ref.libero_eval [--brain-weights W8_FILE_OR_DIR] [--brain-rt BIN] -- <lerobot-eval args>`
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

TOKENIZER = Path.home() / ".cache" / "brain" / "tokenizer" / "tokenizer.json"
GATED = "google/paligemma-3b-pt-224"


def use_local_tokenizer() -> None:
    from transformers import PreTrainedTokenizerFast

    import lerobot.processor.tokenizer_processor as tp

    original = tp.AutoTokenizer.from_pretrained

    def from_pretrained(name, *a, **kw):
        if name != GATED:
            return original(name, *a, **kw)
        return PreTrainedTokenizerFast(
            tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>", pad_token="<pad>",
            unk_token="<unk>", mask_token="<mask>",
        )

    tp.AutoTokenizer.from_pretrained = from_pretrained


class BrainRt:
    """One `brain-rt serve` process: obs file path in on stdin, `ok` out, actions in `<path>.out.safetensors`."""

    def __init__(self, binary: str, weights: str, device: str = "cpu", dtype: str = "f32"):
        self.proc = subprocess.Popen(
            [binary, "serve", "--weights", weights, "--device", device, "--dtype", dtype],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        self.dir = tempfile.mkdtemp(prefix="brain-rt-")
        if (line := self.proc.stdout.readline().strip()) != "ready":
            raise RuntimeError(f"brain-rt serve did not start: {line!r}")

    def sample(self, images, img_masks, tokens, masks, noise, rtc_prefix=None, rtc_trained=False) -> torch.Tensor:
        """`rtc_prefix` (1, d, A): real-time chunking, the chunk continues these committed actions (brain_ref.rtc_sim)."""
        from safetensors.torch import load_file, save_file

        path = os.path.join(self.dir, "obs.safetensors")
        rtc = {} if rtc_prefix is None else {"rtc_prefix": rtc_prefix.float().contiguous().clone(),
                                             "rtc_trained": torch.tensor([float(rtc_trained)])}
        save_file(
            {**{f"image_{k}": im.float().clone() for k, im in enumerate(images)},
             "image_mask": torch.stack([m.reshape(-1)[0] for m in img_masks]).float(),
             "ids": tokens.float().clone(), "id_mask": masks.float().clone(), "noise": noise.float().clone(), **rtc},
            path,
        )
        self.proc.stdin.write(path + "\n")
        self.proc.stdin.flush()
        if (line := self.proc.stdout.readline().strip()) != "ok":
            raise RuntimeError(f"brain-rt: {line}")
        out = load_file(path + ".out.safetensors")
        if keep := os.environ.get("BRAIN_KEEP_OBS"):  # keep every chunk's observation (token-reuse study, GOAL-0.1S.md)
            import shutil

            self.kept = getattr(self, "kept", 0) + 1
            os.makedirs(keep, exist_ok=True)
            shutil.copy(path, os.path.join(keep, f"obs_{self.kept:04d}.safetensors"))
        if "k_00" in out:  # BRAIN_DUMP_MEMORY: keep a compact summary of Anvil's prefix memory (issue #33)
            self.last_memory = pool_memory(out)
            if os.environ.get("BRAIN_DUMP_KV"):  # and the full cache for C2C v2: (layers, k/v, real prefix, 256) fp16
                pad = out["prefix_pad"].reshape(-1) > 0.5
                n = sum(k.startswith("k_") for k in out)
                self.last_kv = torch.stack([torch.stack([out[f"{kv}_{i:02}"].float().reshape(-1, out[f"{kv}_{i:02}"].shape[-1])[pad]
                                                         for kv in ("k", "v")]) for i in range(n)]).half().numpy()
        return out["actions"]


RT: "BrainRt | None" = None  # the running brain-rt, for callers that read `last_memory`


def pool_memory(out: dict[str, torch.Tensor]) -> np.ndarray:
    """Anvil's prefix memory -> one vector: per layer, keys (pre-RoPE) and values averaged over the real prefix
    tokens, then the same at the last real token (the end of the prompt). 18 layers x (256 + 256) x 2 = 18432."""
    pad = out["prefix_pad"].reshape(-1) > 0.5
    last = int(pad.nonzero().max())
    feats = []
    for pool in ("mean", "last"):
        for i in range(sum(k.startswith("k_") for k in out)):
            for kv in ("k", "v"):
                t = out[f"{kv}_{i:02}"].float().reshape(-1, out[f"{kv}_{i:02}"].shape[-1])  # (prefix, 256)
                feats.append(t[pad].mean(0) if pool == "mean" else t[last])
    return torch.cat(feats).numpy()


def use_brain_rt(binary: str, weights: str, device: str = "cpu", dtype: str = "f32", no_weights: bool = False) -> None:
    from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch

    global RT
    rt = RT = BrainRt(binary, weights, device, dtype)

    @torch.no_grad()
    def sample_actions(self, images, img_masks, tokens, masks, states=None, state_masks=None, noise=None, **kw):
        b = tokens.shape[0]
        if noise is None:  # same draw as stock, so both arms consume the RNG identically
            noise = self.sample_noise((b, self.config.chunk_size, self.config.max_action_dim), tokens.device)
        from brain_ref.rtc_sim import REQUEST  # real-time chunking: committed actions for this chunk, if any

        prefix = REQUEST["prefix"]
        out = [
            rt.sample([im[i : i + 1] for im in images], [m[i : i + 1] for m in img_masks], tokens[i : i + 1],
                      masks[i : i + 1], noise[i : i + 1],
                      None if prefix is None else prefix[i : i + 1], REQUEST["trained"])
            for i in range(b)
        ]
        return torch.cat(out).to(tokens.device)

    PI05Pytorch.sample_actions = sample_actions

    import lerobot.scripts.lerobot_eval as le

    make_policy = le.make_policy

    def make_policy_without_network(*a, **kw):
        """LeRobot's policy minus its 7 GB network: only brain-rt runs it now; preprocessing stays LeRobot's.
        With no_weights (the 8 GB Jetson) the policy is built on the meta device and only its small heads are
        materialized, so the checkpoint is never loaded."""
        import gc

        if no_weights:
            from accelerate import init_empty_weights
            from lerobot.policies.pi05.modeling_pi05 import PI05Policy

            cfg = kw.get("cfg") or a[0]
            cfg.device = "meta"
            with init_empty_weights():
                policy = PI05Policy(cfg)
            del policy.model.paligemma_with_expert
            policy = policy.to_empty(device="cpu")
            policy.config.device = "cpu"
            return policy
        policy = make_policy(*a, **kw)
        del policy.model.paligemma_with_expert
        gc.collect()
        return policy

    le.make_policy = make_policy_without_network


def offset_init_states(env_cls, offset: int) -> None:
    """Start every LIBERO env `offset` init states later. LIBERO picks each episode's start layout from its episode
    index (0, 1, ...), not the seed, so a new --seed alone replays the same layouts; this gives new ones."""
    init = env_cls.__init__

    def __init__(self, *a, **kw):
        init(self, *a, **kw)
        self.init_state_id += offset

    env_cls.__init__ = __init__


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain-weights")
    ap.add_argument("--brain-device", default="cpu")
    ap.add_argument("--brain-dtype", default="f32")
    ap.add_argument("--no-policy-weights", action="store_true", help="build LeRobot's policy without loading its weights")
    ap.add_argument("--brain-rt", default=str(Path(__file__).resolve().parents[3] / "rt" / "target" / "release" / "brain-rt"))
    args, rest = ap.parse_known_args()
    use_local_tokenizer()
    if args.brain_weights:
        use_brain_rt(args.brain_rt, args.brain_weights, args.brain_device, args.brain_dtype, args.no_policy_weights)
        from brain_ref.rtc_sim import install_from_env

        install_from_env()  # BRAIN_RTC_ARM: charge the inference delay, with or without real-time chunking
        from brain_ref.vjepa_retry import install_from_env as install_vjepa_retry

        # BRAIN_VJEPA_RETRY: V-JEPA stuck check on the agent image of every chunk, scripted retreat (Meta pack)
        install_vjepa_retry(RT, next((a.split("=", 1)[1] for a in rest if a.startswith("--output_dir=")), None))
    if offset := int(os.environ.get("BRAIN_LIBERO_INIT_OFFSET", "0")):  # more episodes on new layouts (libero_study.sh)
        from lerobot.envs.libero import LiberoEnv

        offset_init_states(LiberoEnv, offset)
    from lerobot.scripts.lerobot_eval import eval_main

    sys.argv = [sys.argv[0], *[a for a in rest if a != "--"]]
    eval_main()


if __name__ == "__main__":
    main()
