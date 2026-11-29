"""Lightweight msgpack WebSocket policy server for Stock bf16 SidneyXie/pi05_robotwin."""
from __future__ import annotations

import argparse
import asyncio
import logging
import time
from pathlib import Path

import msgpack
import msgpack_numpy as m
import numpy as np
import torch
import websockets

m.patch()

CAMERA_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--weights-dir", type=Path, default=Path("/workspace/weights/pi05_robotwin"))
    args = ap.parse_args()

    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    logging.info("Loading Stock bf16 PI05Policy from %s ...", args.weights_dir)
    policy = PI05Policy.from_pretrained(str(args.weights_dir)).to("cuda").eval()
    preprocess, postprocess = make_pre_post_processors(
        policy.config, pretrained_path=str(args.weights_dir)
    )
    logging.info("Stock RoboTwin pi0.5 ready on CUDA!")

    async def handler(ws):
        async for raw in ws:
            req = msgpack.unpackb(raw, raw=False)
            if req.get("cmd") == "reset":
                policy.reset()
                await ws.send(msgpack.packb({"ok": True}))
                continue
            t0 = time.monotonic()
            state = np.asarray(req["state"], dtype=np.float32)
            batch = {
                "observation.state": torch.from_numpy(state).float(),
                "task": str(req["task"]),
            }
            for k in CAMERA_KEYS:
                im = np.asarray(req[k], dtype=np.uint8)
                batch[f"observation.images.{k}"] = (
                    torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0
                )
            batch = preprocess(batch)
            with torch.inference_mode():
                act_chunk = policy.predict_action_chunk(batch)
            steps = []
            for i in range(act_chunk.shape[1]):
                a = postprocess(act_chunk[:, i, :])
                steps.append(a[0].detach().cpu().numpy().astype(np.float32))
            actions = np.stack(steps, axis=0)
            ms = (time.monotonic() - t0) * 1000.0
            await ws.send(msgpack.packb({"actions": actions, "infer_ms": ms}))

    async def run():
        async with websockets.serve(handler, args.host, args.port, max_size=64 * 1024 * 1024, ping_interval=None, ping_timeout=None):
            logging.info("Serving Stock RoboTwin pi0.5 on %s:%d", args.host, args.port)
            await asyncio.Future()

    asyncio.run(run())


if __name__ == "__main__":
    main()
