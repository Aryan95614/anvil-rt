"""Msgpack WebSocket policy server for Stock bf16 RLinf-Pi05-BEHAVIOR-1K-PT50-CS32 (10 denoise steps)."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path

import msgpack
import msgpack_numpy as m
import numpy as np
import sentencepiece as spm
import torch
import websockets
from PIL import Image
from safetensors.torch import load_file

m.patch()

CAMERA_KEYS = ("head", "left_wrist", "right_wrist")


class StockB1KServer:
    def __init__(self, *, weights_dir: Path, chunk: int = 32) -> None:
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch

        norm_json = weights_dir / "assets" / "behavior-1k" / "2025-challenge-demos" / "norm_stats.json"
        raw = json.loads(norm_json.read_text())
        ns = raw.get("norm_stats", raw)
        self.s_q01 = np.asarray(ns["state"]["q01"], dtype=np.float32)[:23]
        self.s_q99 = np.asarray(ns["state"]["q99"], dtype=np.float32)[:23]
        self.a_q01 = np.asarray(ns["actions"]["q01"], dtype=np.float32)[:23]
        self.a_q99 = np.asarray(ns["actions"]["q99"], dtype=np.float32)[:23]
        self.eps = 1e-6
        self.chunk = chunk
        self.max_tokens = 200

        tok_path = Path.home() / ".cache" / "brain" / "tokenizer" / "paligemma_tokenizer.model"
        self.sp = spm.SentencePieceProcessor(model_file=str(tok_path))

        logging.info("Building Stock bf16 PI05Pytorch (chunk=%d, steps=10)...", chunk)
        cfg = PI05Config(
            chunk_size=chunk,
            n_action_steps=chunk,
            max_state_dim=32,
            max_action_dim=32,
            num_inference_steps=10,
            compile_model=False,
            device="cuda",
        )
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            model = PI05Pytorch(cfg)
        sd_raw = load_file(str(weights_dir / "model.safetensors"), device="cuda")
        sd = {}
        for k, v in sd_raw.items():
            nk = k
            sd[nk] = v.to(dtype=torch.bfloat16)
        if "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight" not in sd:
            sd["paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"] = sd[
                "paligemma_with_expert.paligemma.lm_head.weight"
            ]
        missing, unexpected = model.load_state_dict(sd, strict=True, assign=True)
        logging.info("Loaded Stock B1K strictly! missing=%d unexpected=%d", len(missing), len(unexpected))
        torch.set_default_dtype(torch.float32)
        for mod in (model.action_in_proj, model.action_out_proj, model.time_mlp_in, model.time_mlp_out):
            mod.to(dtype=torch.float32)
        self.model = model.eval()
        logging.info("Stock B1K bf16 ready on CUDA!")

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
        tokens = torch.tensor([ids + [0] * (self.max_tokens - n)], dtype=torch.long, device="cuda")
        masks = torch.tensor([[True] * n + [False] * (self.max_tokens - n)], dtype=torch.bool, device="cuda")

        images = []
        img_masks = []
        for k in CAMERA_KEYS:
            im = np.asarray(req[k], dtype=np.uint8)
            while im.ndim > 3:
                im = im[0]
            if im.ndim == 3 and im.shape[-1] == 4:
                im = im[..., :3]
            if im.shape[:2] != (224, 224):
                im = np.asarray(Image.fromarray(im).resize((224, 224), Image.BILINEAR), dtype=np.uint8)
            im_f = im.astype(np.float32) / 255.0 * 2.0 - 1.0
            t_im = torch.from_numpy(np.ascontiguousarray(np.transpose(im_f, (2, 0, 1))[None, ...])).to(
                device="cuda", dtype=torch.bfloat16
            )
            images.append(t_im)
            img_masks.append(torch.ones((1,), dtype=torch.bool, device="cuda"))

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            act_norm = self.model.sample_actions(images, img_masks, tokens, masks)[0, :, :23].float().cpu().numpy()
        a_denom = np.where((self.a_q99 - self.a_q01) == 0, self.eps, self.a_q99 - self.a_q01)
        actions = ((act_norm + 1.0) * 0.5 * a_denom + self.a_q01).astype(np.float32)
        return actions, (time.monotonic() - t0) * 1000.0


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8203)
    ap.add_argument("--weights-dir", type=Path, default=Path("/workspace/weights/pi05_behavior1k"))
    ap.add_argument("--chunk", type=int, default=32)
    args = ap.parse_args()

    srv = StockB1KServer(weights_dir=args.weights_dir, chunk=args.chunk)

    async def handler(ws):
        async for raw in ws:
            req = msgpack.unpackb(raw, raw=False)
            if req.get("cmd") == "reset":
                await ws.send(msgpack.packb({"ok": True}))
                continue
            actions, ms = srv.infer(req)
            await ws.send(msgpack.packb({"actions": actions, "infer_ms": ms}))

    async def run():
        async with websockets.serve(
            handler, args.host, args.port, max_size=64 * 1024 * 1024, ping_interval=None, ping_timeout=None
        ):
            logging.info("Serving Stock bf16 B1K policy on %s:%d", args.host, args.port)
            await asyncio.Future()

    asyncio.run(run())


if __name__ == "__main__":
    main()
