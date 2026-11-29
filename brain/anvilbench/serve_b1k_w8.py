"""Msgpack WebSocket policy server backed by 8-bit W8A8 brain-rt (BRAIN_CHUNK=32) for BEHAVIOR-1K."""
from __future__ import annotations

import argparse
import asyncio
import json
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

CAMERA_KEYS = ("head", "left_wrist", "right_wrist")


class BrainRtB1KServer:
    def __init__(self, *, w8_dir: Path, norm_json: Path, brain_rt_bin: Path, chunk: int = 32, seed: int = 0) -> None:
        import sentencepiece as spm

        raw = json.loads(norm_json.read_text())
        ns = raw.get("norm_stats", raw)
        self.s_q01 = np.asarray(ns["state"]["q01"], dtype=np.float32)[:23]
        self.s_q99 = np.asarray(ns["state"]["q99"], dtype=np.float32)[:23]
        self.a_q01 = np.asarray(ns["actions"]["q01"], dtype=np.float32)[:23]
        self.a_q99 = np.asarray(ns["actions"]["q99"], dtype=np.float32)[:23]
        self.eps = 1e-6
        self.chunk = chunk
        self.max_tokens = 200
        self.rng = np.random.default_rng(seed)

        tok_path = Path.home() / ".cache" / "brain" / "tokenizer" / "paligemma_tokenizer.model"
        self.sp = spm.SentencePieceProcessor(model_file=str(tok_path))
        self.tmpdir = tempfile.mkdtemp(prefix="brain-rt-b1k-", dir="/dev/shm")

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
        logging.info("brain-rt B1K serve ready on CUDA!")

    def infer(self, req: dict) -> tuple[np.ndarray, float]:
        t0 = time.monotonic()
        state = np.asarray(req["state"], dtype=np.float32)[:23]
        denom = np.where((self.s_q99 - self.s_q01) == 0, self.eps, self.s_q99 - self.s_q01)
        s_norm = 2.0 * (state - self.s_q01) / denom - 1.0
        bins = np.digitize(s_norm, bins=np.linspace(-1.0, 1.0, 257)[:-1]) - 1
        cleaned = str(req["task"]).strip().replace("_", " ").replace("\n", " ")
        state_str = " ".join(map(str, bins.tolist()))
        prompt = f"Task: {cleaned}, State: {state_str};\nAction: "
        ids = ([self.sp.bos_id()] + self.sp.encode(prompt))[: self.max_tokens]
        n = len(ids)
        ids_pad = np.array(ids + [0] * (self.max_tokens - n), dtype=np.float32)[None, :]
        mask_pad = np.array([1.0] * n + [0.0] * (self.max_tokens - n), dtype=np.float32)[None, :]

        tensors: dict[str, torch.Tensor] = {}
        for idx, k in enumerate(CAMERA_KEYS):
            im = np.asarray(req[k], dtype=np.uint8)
            im_224 = np.asarray(Image.fromarray(im).resize((224, 224), Image.BILINEAR), dtype=np.float32)
            im_f = im_224 / 255.0 * 2.0 - 1.0
            tensors[f"image_{idx}"] = torch.from_numpy(np.ascontiguousarray(np.transpose(im_f, (2, 0, 1))[None, ...]))
        tensors["image_mask"] = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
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
        act_norm = out["actions"][0, :, :23].numpy()
        a_denom = np.where((self.a_q99 - self.a_q01) == 0, self.eps, self.a_q99 - self.a_q01)
        actions = ((act_norm + 1.0) * 0.5 * a_denom + self.a_q01).astype(np.float32)
        return actions, (time.monotonic() - t0) * 1000.0


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8202)
    ap.add_argument("--w8-dir", type=Path, default=Path("/workspace/weights/pi05-behavior1k-w8t-rotmix2"))
    ap.add_argument("--norm-json", type=Path, default=Path("/workspace/weights/pi05_behavior1k/assets/behavior-1k/2025-challenge-demos/norm_stats.json"))
    ap.add_argument("--brain-rt", type=Path, default=Path("/workspace/brain/rt/target/release/brain-rt"))
    ap.add_argument("--chunk", type=int, default=32)
    args = ap.parse_args()

    srv = BrainRtB1KServer(w8_dir=args.w8_dir, norm_json=args.norm_json, brain_rt_bin=args.brain_rt, chunk=args.chunk)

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
            logging.info("Serving 8-bit brain-rt B1K policy on %s:%d", args.host, args.port)
            await asyncio.Future()

    asyncio.run(run())


if __name__ == "__main__":
    main()
