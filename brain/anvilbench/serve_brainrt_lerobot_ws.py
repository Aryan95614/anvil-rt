"""Generic msgpack WebSocket policy server backed by 8-bit W8A8 brain-rt for LeRobot pi0.5 checkpoints
(e.g., SidneyXie/pi05_robotwin with MEAN_STD norm and 3 cameras).
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path

import msgpack
import msgpack_numpy as m
import numpy as np
import torch
import websockets
from PIL import Image
from safetensors.torch import load_file, save_file

m.patch()


class BrainRtLeRobotServer:
    def __init__(
        self,
        *,
        w8_dir: Path,
        norm_file: Path,
        brain_rt_bin: Path,
        camera_keys: list[str],
        action_dim: int,
        chunk: int = 50,
        seed: int = 0,
    ) -> None:
        import sentencepiece as spm

        stats = load_file(str(norm_file))
        self.state_mean = stats["observation.state.mean"].float().numpy()
        self.state_std = stats["observation.state.std"].float().numpy()
        self.act_mean = stats["action.mean"].float().numpy()
        self.act_std = stats["action.std"].float().numpy()
        self.eps = 1e-8
        self.camera_keys = camera_keys
        self.action_dim = action_dim
        self.chunk = chunk
        self.max_tokens = 200
        self.rng = np.random.default_rng(seed)

        tok_path = Path.home() / ".cache" / "brain" / "tokenizer" / "paligemma_tokenizer.model"
        self.sp = spm.SentencePieceProcessor(model_file=str(tok_path))
        self.tmpdir = tempfile.mkdtemp(prefix="brain-rt-lerobot-", dir="/dev/shm")

        env = os.environ.copy()
        env.setdefault("BRAIN_W8A8", "1")
        env.setdefault("BRAIN_ATTN", "1")
        env.setdefault("BRAIN_GEMM_V4", "1")
        env.setdefault("BRAIN_FUSE_GLUE", "1")
        env.setdefault("BRAIN_DENOISE_STEPS", "5")
        env["BRAIN_CHUNK"] = str(chunk)

        logging.info("Starting brain-rt serve (%s) chunk=%d...", w8_dir, chunk)
        self.proc = subprocess.Popen(
            [str(brain_rt_bin), "serve", "--weights", str(w8_dir), "--device", "cuda", "--dtype", "bf16"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        ready = self.proc.stdout.readline().strip()
        if ready != "ready":
            raise RuntimeError(f"brain-rt serve failed: {ready!r}")
        logging.info("brain-rt serve ready on CUDA!")

    def infer(self, req: dict) -> tuple[np.ndarray, float]:
        t0 = time.monotonic()
        state = np.asarray(req["state"], dtype=np.float32)
        s_norm = (state - self.state_mean) / (self.state_std + self.eps)
        bins = np.digitize(s_norm, bins=np.linspace(-1.0, 1.0, 257)[:-1]) - 1
        cleaned = str(req["task"]).strip().replace("_", " ").replace("\n", " ")
        state_str = " ".join(map(str, bins.tolist()))
        prompt = f"Task: {cleaned}, State: {state_str};\nAction: "
        ids = ([self.sp.bos_id()] + self.sp.encode(prompt))[: self.max_tokens]
        n = len(ids)
        ids_pad = np.array(ids + [0] * (self.max_tokens - n), dtype=np.float32)[None, :]
        mask_pad = np.array([1.0] * n + [0.0] * (self.max_tokens - n), dtype=np.float32)[None, :]

        tensors: dict[str, torch.Tensor] = {}
        for idx, k in enumerate(self.camera_keys):
            im = np.asarray(req[k], dtype=np.uint8)
            # Resize with aspect-ratio pad to 224x224 matching LeRobot/openpi pi05!
            h, w = im.shape[:2]
            scale = min(224.0 / w, 224.0 / h)
            nw, nh = int(round(w * scale)), int(round(h * scale))
            resized = np.asarray(Image.fromarray(im).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
            canvas = np.zeros((224, 224, 3), dtype=np.uint8)
            y0, x0 = (224 - nh) // 2, (224 - nw) // 2
            canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
            im_f = canvas.astype(np.float32) / 255.0 * 2.0 - 1.0
            tensors[f"image_{idx}"] = torch.from_numpy(np.ascontiguousarray(np.transpose(im_f, (2, 0, 1))[None, ...]))
        tensors["image_mask"] = torch.tensor([1.0] * len(self.camera_keys), dtype=torch.float32)
        tensors["ids"] = torch.from_numpy(ids_pad)
        tensors["id_mask"] = torch.from_numpy(mask_pad)
        tensors["noise"] = torch.from_numpy(
            self.rng.standard_normal((1, self.chunk, 32)).astype(np.float32)
        )
        obs_path = os.path.join(self.tmpdir, "obs.safetensors")
        save_file(tensors, obs_path)
        self.proc.stdin.write(obs_path + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if resp != "ok":
            raise RuntimeError(f"brain-rt error: {resp}")
        out = load_file(obs_path + ".out.safetensors")
        act_norm = out["actions"][0, :, : self.action_dim].numpy()
        actions = (act_norm * self.act_std + self.act_mean).astype(np.float32)
        return actions, (time.monotonic() - t0) * 1000.0


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8201)
    ap.add_argument("--w8-dir", type=Path, required=True)
    ap.add_argument("--norm-file", type=Path, required=True)
    ap.add_argument("--brain-rt", type=Path, default=Path("/workspace/brain/rt/target/release/brain-rt"))
    ap.add_argument("--camera-keys", default="cam_high,cam_left_wrist,cam_right_wrist")
    ap.add_argument("--action-dim", type=int, default=14)
    ap.add_argument("--chunk", type=int, default=50)
    args = ap.parse_args()

    srv = BrainRtLeRobotServer(
        w8_dir=args.w8_dir,
        norm_file=args.norm_file,
        brain_rt_bin=args.brain_rt,
        camera_keys=args.camera_keys.split(","),
        action_dim=args.action_dim,
        chunk=args.chunk,
    )

    async def handler(ws):
        async for raw in ws:
            req = msgpack.unpackb(raw, raw=False)
            if req.get("cmd") == "reset":
                await ws.send(msgpack.packb({"ok": True}))
                continue
            actions, ms = srv.infer(req)
            await ws.send(msgpack.packb({"actions": actions, "infer_ms": ms}))

    async def run():
        async with websockets.serve(handler, args.host, args.port, max_size=64 * 1024 * 1024, ping_interval=None, ping_timeout=None):
            logging.info("Serving 8-bit brain-rt LeRobot policy on %s:%d", args.host, args.port)
            await asyncio.Future()

    asyncio.run(run())


if __name__ == "__main__":
    main()
