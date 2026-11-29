"""Manifest-aligned RoboCasa365 runner for AnvilBench Suite (100 Dev + 100 Sealed across 50 TARGET_TASKS).

Supports both:
  --mode stock : unquantized bf16 LeRobot PI05Policy (lerobot/pi05_robocasa, 10 denoise steps)
  --mode fast  : 8-bit W8A8 brain-rt serve (/workspace/weights/pi05-robocasa-w8t-rotmix2, 5 denoise steps)

Both modes share identical environment creation, vertical image flip, 16-dim state assembly,
MEAN_STD normalization/unnormalization, and 12-dim action execution.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import schema as sc
import scorer as sr
import telemetry as tel

CAMERA_KEYS = (
    "robot0_agentview_left",
    "robot0_eye_in_hand",
    "robot0_agentview_right",
)


def build_cases(split: str) -> list[dict[str, str]]:
    from robocasa.utils.dataset_registry import TARGET_TASKS

    ep_ids = (0, 1) if split == "dev" else (2, 3)
    tag = "dev" if split == "dev" else "sealed"
    half = "anvilbench_dev" if split == "dev" else "anvilbench_sealed"
    rows: list[dict[str, str]] = []
    tidx = 0
    for group in ("atomic_seen", "composite_seen", "composite_unseen"):
        for task_name in TARGET_TASKS[group]:
            for ep in ep_ids:
                rows.append(
                    {
                        "case_id": f"robocasa365:{tag}:{group}-{task_name}-l{ep}",
                        "set": half,
                        "suite": "robocasa365",
                        "sub_suite": group,
                        "task_id": str(tidx),
                        "task_name": task_name,
                        "layout": str(ep),
                        "category": "new_scenes_and_visuals",
                        "chore": "kitchen",
                    }
                )
            tidx += 1
    return rows


def extract_state(obs: dict) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(obs["robot0_base_to_eef_pos"], dtype=np.float32).reshape(-1),
            np.asarray(obs["robot0_base_to_eef_quat"], dtype=np.float32).reshape(-1),
            np.asarray(obs["robot0_base_pos"], dtype=np.float32).reshape(-1),
            np.asarray(obs["robot0_base_quat"], dtype=np.float32).reshape(-1),
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1),
        ],
        axis=0,
    )


def flip_rgb(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img[::-1, :, :])


class StockRoboCasaPolicy:
    def __init__(self, weights_dir: Path) -> None:
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        self.policy = PI05Policy.from_pretrained(str(weights_dir)).to("cuda").eval()
        # Keep bf16 if weights are bf16 / match stock eval
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config, pretrained_path=str(weights_dir)
        )

    def reset(self) -> None:
        self.policy.reset()

    def predict_chunk(self, obs: dict, lang: str) -> np.ndarray:
        state = extract_state(obs)
        batch = {
            "observation.state": torch.from_numpy(state).float(),
            "task": lang,
        }
        for cam in CAMERA_KEYS:
            im = flip_rgb(obs[f"{cam}_image"])
            # (H,W,C) uint8 -> (C,H,W) float32 [0,1]
            batch[f"observation.images.{cam}"] = (
                torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
            )
        batch = self.preprocess(batch)
        with torch.inference_mode():
            # predict_action_chunk returns (B, chunk, action_dim) normalized
            act_chunk = self.policy.predict_action_chunk(batch)
        # Unnormalize each step via postprocess
        out_steps = []
        for i in range(act_chunk.shape[1]):
            step_act = self.postprocess(act_chunk[:, i, :])
            out_steps.append(step_act[0].detach().cpu().numpy().astype(np.float32))
        return np.stack(out_steps, axis=0)


class FastBrainRtRoboCasaPolicy:
    def __init__(self, w8_dir: Path, norm_dir: Path, brain_rt_bin: Path, seed: int = 0) -> None:
        import sentencepiece as spm

        stats = load_file(str(norm_dir / "policy_preprocessor_step_3_normalizer_processor.safetensors"))
        self.state_mean = stats["observation.state.mean"].float().numpy()
        self.state_std = stats["observation.state.std"].float().numpy()
        self.act_mean = stats["action.mean"].float().numpy()
        self.act_std = stats["action.std"].float().numpy()
        self.eps = 1e-8

        tok_path = Path.home() / ".cache" / "brain" / "tokenizer" / "paligemma_tokenizer.model"
        self.sp = spm.SentencePieceProcessor(model_file=str(tok_path))
        self.max_tokens = 200
        self.chunk = 50
        self.action_dim = 32
        self.rng = np.random.default_rng(seed)
        self.tmpdir = tempfile.mkdtemp(prefix="brain-rt-robocasa-", dir="/dev/shm")

        env = os.environ.copy()
        env.setdefault("BRAIN_W8A8", "1")
        env.setdefault("BRAIN_ATTN", "1")
        env.setdefault("BRAIN_GEMM_V4", "1")
        env.setdefault("BRAIN_FUSE_GLUE", "1")
        env.setdefault("BRAIN_DENOISE_STEPS", "5")
        env["BRAIN_CHUNK"] = str(self.chunk)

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

    def reset(self) -> None:
        pass

    def _tokenize(self, lang: str, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s_norm = (state - self.state_mean) / (self.state_std + self.eps)
        bins = np.digitize(s_norm, bins=np.linspace(-1.0, 1.0, 257)[:-1]) - 1
        cleaned = lang.strip().replace("_", " ").replace("\n", " ")
        state_str = " ".join(map(str, bins.tolist()))
        prompt = f"Task: {cleaned}, State: {state_str};\nAction: "
        ids = ([self.sp.bos_id()] + self.sp.encode(prompt))[: self.max_tokens]
        n = len(ids)
        ids_pad = np.array(ids + [0] * (self.max_tokens - n), dtype=np.float32)[None, :]
        mask_pad = np.array([1.0] * n + [0.0] * (self.max_tokens - n), dtype=np.float32)[None, :]
        return ids_pad, mask_pad

    def predict_chunk(self, obs: dict, lang: str) -> np.ndarray:
        state = extract_state(obs)
        ids, id_mask = self._tokenize(lang, state)
        tensors: dict[str, torch.Tensor] = {}
        for idx, cam in enumerate(CAMERA_KEYS):
            im = flip_rgb(obs[f"{cam}_image"])
            im_224 = np.asarray(Image.fromarray(im).resize((224, 224), Image.BILINEAR), dtype=np.float32)
            im_f = im_224 / 255.0 * 2.0 - 1.0
            im_chw = np.transpose(im_f, (2, 0, 1))[None, ...]
            tensors[f"image_{idx}"] = torch.from_numpy(np.ascontiguousarray(im_chw))
        tensors["image_mask"] = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
        tensors["ids"] = torch.from_numpy(ids)
        tensors["id_mask"] = torch.from_numpy(id_mask)
        tensors["noise"] = torch.from_numpy(
            self.rng.standard_normal((1, self.chunk, self.action_dim)).astype(np.float32)
        )
        obs_path = os.path.join(self.tmpdir, "obs.safetensors")
        save_file(tensors, obs_path)
        self.proc.stdin.write(obs_path + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if resp != "ok":
            raise RuntimeError(f"brain-rt error: {resp}")
        out = load_file(obs_path + ".out.safetensors")
        act_norm = out["actions"][0, :, :12].numpy()
        return (act_norm * self.act_std + self.act_mean).astype(np.float32)


def run_episode(row: dict, policy, replan_steps: int, max_steps: int, base_seed: int) -> dict:
    from robocasa.utils.env_utils import create_env

    ep_seed = base_seed + int(row["task_id"]) * 10 + int(row["layout"])
    latencies: list[float] = []
    t_ep0 = time.monotonic()
    env = None
    try:
        env = create_env(
            env_name=row["task_name"],
            robots="PandaOmron",
            camera_widths=256,
            camera_heights=256,
            split="target",
            seed=ep_seed,
        )
        obs = env.reset()
        policy.reset()
        lang = env.get_ep_meta().get("lang", row["task_name"])
        queue: collections.deque[np.ndarray] = collections.deque()
        passed = False
        steps = 0
        chunks = 0
        for step in range(max_steps):
            if not queue:
                t0 = time.monotonic()
                chunk = policy.predict_chunk(obs, lang)
                latencies.append((time.monotonic() - t0) * 1000.0)
                chunks += 1
                for a in chunk[:replan_steps]:
                    queue.append(a)
            act = queue.popleft()
            obs, reward, done, info = env.step(act)
            steps = step + 1
            if env._check_success():
                passed = True
                break
        wall_s = time.monotonic() - t_ep0
        lat_arr = np.asarray(latencies, dtype=np.float64) if latencies else np.array([0.0])
        import resource; ram_mib = max(1.0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
        rec = {
            "schema_version": 1,
            "case_id": row["case_id"],
            "set": row["set"],
            "suite": row["suite"],
            "sub_suite": row["sub_suite"],
            "task_id": row["task_id"],
            "layout": row["layout"],
            "category": row["category"],
            "chore": row["chore"],
            "status": "completed",
            "passed": bool(passed),
            "progress": 1.0 if passed else 0.0,
            "failure_mode": "none" if passed else "timeout",
            "steps": steps,
            "max_steps": max_steps,
            "chunks": chunks,
            "replan_steps": replan_steps,
            "chunk_duration_s": round(replan_steps / 20.0, 3),
            "episode_wall_s": round(wall_s, 3),
            "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
            "peak_ram_mib": round(float(ram_mib), 2),
            "swap_used_mib": 0.0,
            "mean_power_w": 0.0,
            "peak_temp_c": 0.0,
            "thermal_throttled": False,
            "gpu_alloc_errors": 0,
            "action_l1_deg": None,
            "action_max_deg": None,
            "detector_enabled": False,
            "detector_flagged": None,
            "detector_score": None,
            "seed": ep_seed,
            "video_path": None,
        }
    except Exception as exc:
        wall_s = time.monotonic() - t_ep0
        rec = {
            "schema_version": 1,
            "case_id": row["case_id"],
            "set": row["set"],
            "suite": row["suite"],
            "sub_suite": row["sub_suite"],
            "task_id": row["task_id"],
            "layout": row["layout"],
            "category": row["category"],
            "chore": row["chore"],
            "status": "crashed",
            "passed": False,
            "progress": 0.0,
            "failure_mode": "crash",
            "steps": 0,
            "max_steps": max_steps,
            "chunks": 0,
            "replan_steps": replan_steps,
            "chunk_duration_s": round(replan_steps / 20.0, 3),
            "episode_wall_s": round(wall_s, 3),
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "latency_p99_ms": 0.0,
            "peak_ram_mib": round(max(1.0, __import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss / 1024.0), 2),
            "swap_used_mib": 0.0,
            "mean_power_w": 0.0,
            "peak_temp_c": 0.0,
            "thermal_throttled": False,
            "gpu_alloc_errors": 0,
            "action_l1_deg": None,
            "action_max_deg": None,
            "detector_enabled": False,
            "detector_flagged": None,
            "detector_score": None,
            "seed": ep_seed,
            "video_path": None,
        }
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    sc.validate_episode(rec)
    return rec




class WsRoboCasaPolicy:
    """Msgpack WebSocket policy client for generic multi-model RoboCasa365 evaluation."""

    def __init__(self, host: str, port: int) -> None:
        import msgpack
        import msgpack_numpy as mn
        from websockets.sync.client import connect

        mn.patch()
        self._msgpack = msgpack
        self._connect_fn = connect
        self._uri = f"ws://{host}:{port}"
        self._ws = self._open()

    def _open(self):
        return self._connect_fn(self._uri, max_size=64 * 1024 * 1024, ping_interval=None, ping_timeout=None)

    def reset(self) -> None:
        for attempt in range(3):
            try:
                self._ws.send(self._msgpack.packb({"cmd": "reset"}))
                _ = self._msgpack.unpackb(self._ws.recv(), raw=False)
                return
            except Exception:
                if attempt == 2:
                    raise
                self._ws = self._open()

    def predict_chunk(self, obs: dict, lang: str) -> np.ndarray:
        state = extract_state(obs)
        payload: dict = {"state": state, "task": lang}
        for cam in CAMERA_KEYS:
            payload[f"observation.images.{cam}"] = flip_rgb(obs[f"{cam}_image"])
        for attempt in range(3):
            try:
                self._ws.send(self._msgpack.packb(payload))
                resp = self._msgpack.unpackb(self._ws.recv(), raw=False)
                return np.asarray(resp["actions"], dtype=np.float32)
            except Exception:
                if attempt == 2:
                    raise
                self._ws = self._open()
        raise RuntimeError("WsRoboCasaPolicy failed after 3 attempts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "sealed"), default="dev")
    ap.add_argument("--mode", choices=("stock", "fast", "ws"), required=True)
    ap.add_argument("--ws-host", "--host", dest="ws_host", default="127.0.0.1")
    ap.add_argument("--ws-port", "--port", dest="ws_port", type=int, default=8200)
    ap.add_argument("--weights-dir", type=Path, default=Path("/workspace/weights/pi05_robocasa"))
    ap.add_argument("--w8-dir", type=Path, default=Path("/workspace/weights/pi05-robocasa-w8t-rotmix2"))
    ap.add_argument("--brain-rt", type=Path, default=Path("/workspace/brain/rt/target/release/brain-rt"))
    ap.add_argument("--replan-steps", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    if args.split == "sealed" and os.environ.get("ANVILBENCH_ALLOW_SEALED_EVAL") != "1":
        raise SystemExit("REFUSED: set ANVILBENCH_ALLOW_SEALED_EVAL=1 for sealed eval.")

    rows = build_cases(args.split)
    if args.limit is not None:
        rows = rows[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_p = args.out_dir / "results.jsonl"
    done: dict[str, dict] = {}
    if jsonl_p.exists():
        for rec in sc.read_jsonl(jsonl_p):
            done[rec["case_id"]] = rec

    if args.mode == "stock":
        policy = StockRoboCasaPolicy(args.weights_dir)
    elif args.mode == "ws":
        policy = WsRoboCasaPolicy(args.ws_host, args.ws_port)
    else:
        policy = FastBrainRtRoboCasaPolicy(args.w8_dir, args.weights_dir, args.brain_rt, seed=args.seed)

    for idx, row in enumerate(rows, 1):
        if row["case_id"] in done:
            continue
        rec = run_episode(row, policy, args.replan_steps, args.max_steps, args.seed)
        done[row["case_id"]] = rec
        with jsonl_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        cid, st, ps, stp, p50 = row["case_id"], rec["status"], rec["passed"], rec["steps"], rec["latency_p50_ms"]
        print(f"DONE {idx}/{len(rows)} {cid} status={st} pass={ps} steps={stp} p50={p50}", flush=True)

    recs = [done[r["case_id"]] for r in rows if r["case_id"] in done]
    summary = sr.score_run(recs, expected_total=len(rows))
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    md = sr.render_markdown(summary)
    (args.out_dir / "summary.md").write_text(md + "\n")
    print(md, flush=True)


if __name__ == "__main__":
    main()
