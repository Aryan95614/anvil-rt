"""OpenPI-compatible WebSocket policy server backed by 8-bit W8A8 brain-rt for VLABench.

Uses openpi_vlabench's exact DataConfig input/output transforms (normalization, ResizeImages,
PaligemmaTokenizer, AbsoluteActions) so preprocessing and postprocessing are bit-identical
to Stock pi0.5; only the model forward pass is swapped to 8-bit W8A8 5-step brain-rt.
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from openpi import transforms as _transforms
from openpi.serving import websocket_policy_server
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
from openpi_client import base_policy as _base_policy


class BrainRtVLABenchPolicy(_base_policy.BasePolicy):
    def __init__(
        self,
        *,
        config_name: str,
        norm_stats_checkpoint_dir: Path,
        w8_weights: Path,
        brain_rt_bin: Path,
        action_horizon: int = 10,
        seed: int = 0,
    ) -> None:
        train_config = _config.get_config(config_name)
        data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
        norm_stats = _checkpoints.load_norm_stats(
            norm_stats_checkpoint_dir / "assets", data_config.asset_id
        )
        self._input_transform = _transforms.compose(
            [
                *data_config.data_transforms.inputs,
                _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
                *data_config.model_transforms.inputs,
            ]
        )
        self._output_transform = _transforms.compose(
            [
                *data_config.model_transforms.outputs,
                _transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
                *data_config.data_transforms.outputs,
            ]
        )
        self._metadata = dict(train_config.policy_metadata or {})
        self._chunk = int(action_horizon)
        self._action_dim = int(train_config.model.action_dim)
        self._rng = np.random.default_rng(seed)
        self._tmpdir = tempfile.mkdtemp(prefix="brain-rt-vlabench-", dir="/dev/shm")

        env = os.environ.copy()
        env.setdefault("BRAIN_W8A8", "1")
        env.setdefault("BRAIN_ATTN", "1")
        env.setdefault("BRAIN_GEMM_V4", "1")
        env.setdefault("BRAIN_FUSE_GLUE", "1")
        env.setdefault("BRAIN_DENOISE_STEPS", "5")
        env["BRAIN_CHUNK"] = str(self._chunk)

        logging.info("Launching brain-rt serve (%s) with %s (chunk=%d)...", brain_rt_bin, w8_weights, self._chunk)
        self._proc = subprocess.Popen(
            [str(brain_rt_bin), "serve", "--weights", str(w8_weights), "--device", "cuda", "--dtype", "bf16"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        ready = self._proc.stdout.readline().strip()
        if ready != "ready":
            raise RuntimeError(f"brain-rt serve failed to become ready: {ready!r}")
        logging.info("brain-rt serve ready on CUDA (8-bit W8A8 5-step)!")

    def infer(self, obs: dict) -> dict:
        t0 = time.monotonic()
        # Deep-copy dict shallowly as openpi Policy does
        inp = self._input_transform(dict(obs))
        img_keys = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        tensors: dict[str, torch.Tensor] = {}
        img_masks = []
        for idx, k in enumerate(img_keys):
            im = np.asarray(inp["image"][k])
            if im.dtype == np.uint8:
                im_f = im.astype(np.float32) / 255.0 * 2.0 - 1.0
            else:
                im_f = im.astype(np.float32)
                if im_f.max() > 1.5:
                    im_f = im_f / 255.0 * 2.0 - 1.0
                elif im_f.min() >= 0.0:
                    im_f = im_f * 2.0 - 1.0
            if im_f.ndim == 3 and im_f.shape[-1] == 3:
                im_f = np.transpose(im_f, (2, 0, 1))
            tensors[f"image_{idx}"] = torch.from_numpy(np.ascontiguousarray(im_f[None, ...]))
            img_masks.append(float(bool(inp["image_mask"][k])))

        tensors["image_mask"] = torch.tensor(img_masks, dtype=torch.float32)
        toks = np.asarray(inp["tokenized_prompt"], dtype=np.float32)[None, ...]
        tmask = np.asarray(inp["tokenized_prompt_mask"], dtype=np.float32)[None, ...]
        noise = self._rng.standard_normal((1, self._chunk, self._action_dim)).astype(np.float32)
        tensors["ids"] = torch.from_numpy(np.ascontiguousarray(toks))
        tensors["id_mask"] = torch.from_numpy(np.ascontiguousarray(tmask))
        tensors["noise"] = torch.from_numpy(noise)

        obs_path = os.path.join(self._tmpdir, "obs.safetensors")
        save_file(tensors, obs_path)
        self._proc.stdin.write(obs_path + "\n")
        self._proc.stdin.flush()
        resp = self._proc.stdout.readline().strip()
        if resp != "ok":
            raise RuntimeError(f"brain-rt error: {resp}")
        out = load_file(obs_path + ".out.safetensors")
        actions = out["actions"][0].numpy()
        model_ms = (time.monotonic() - t0) * 1000.0
        result = self._output_transform({"state": inp["state"], "actions": actions})
        result["policy_timing"] = {"infer_ms": model_ms}
        return result

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--config-name", default="pi05_ft_vlabench_primitive")
    ap.add_argument("--norm-stats-dir", type=Path, default=Path("/workspace/weights/pi05-primitive-10task"))
    ap.add_argument("--w8-weights", type=Path, default=Path("/workspace/weights/pi05-vlabench-w8t-rotmix2"))
    ap.add_argument("--brain-rt", type=Path, default=Path("/workspace/brain/rt/target/release/brain-rt"))
    ap.add_argument("--action-horizon", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    policy = BrainRtVLABenchPolicy(
        config_name=args.config_name,
        norm_stats_checkpoint_dir=args.norm_stats_dir,
        w8_weights=args.w8_weights,
        brain_rt_bin=args.brain_rt,
        action_horizon=args.action_horizon,
        seed=args.seed,
    )
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host=args.host, port=args.port, metadata=policy.metadata
    )
    logging.info("Serving 8-bit brain-rt VLABench policy on %s:%d", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
