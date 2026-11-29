"""Manifest-aligned BEHAVIOR-1K runner for AnvilBench Suite (100 Dev + 100 Sealed across 50 PT50 tasks).

Uses OmniGibson official BatchedEvaluator + DefaultWrapper (224x224 RGB) + r1pro.yaml, running each
task in an isolated subprocess so Isaac Sim frees 100% of GPU/CPU RAM between scenes.
Held-out instances (outside the 0..199 training demos):
  - Dev:    instances 200, 201 (layout 0, 1)
  - Sealed: instances 202, 203 (layout 2, 3)

Talks via msgpack WebSocket to either:
  - port 8203: Stock bf16 RLinf-Pi05-BEHAVIOR-1K-PT50-CS32 (serve_b1k_stock.py)
  - port 8202: 8-bit W8A8 brain-rt serve tunneled from A100 box (serve_b1k_w8.py)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import msgpack
import msgpack_numpy as m
import numpy as np

m.patch()

sys.path.insert(0, str(Path(__file__).resolve().parent))
import schema as sc
import scorer as sr

OG_DATA = Path(os.environ.get("OMNIGIBSON_DATA_PATH", "/workspace/og_data"))
TASK_JSONL = OG_DATA / "2026-challenge-task-instances" / "metadata" / "task.jsonl"
R1PRO_YAML = Path("/workspace/suites/BEHAVIOR-1K/OmniGibson/omnigibson/eval/r1pro.yaml")


def list_pt50_tasks() -> list[tuple[int, str]]:
    tasks: list[tuple[int, str]] = []
    for line in TASK_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tasks.append((int(row["task_index"]), str(row["task_name"])))
    tasks.sort(key=lambda x: x[0])
    return tasks[:50]


def build_cases(split: str) -> list[dict]:
    ep_pairs = ((0, 200), (1, 201)) if split == "dev" else ((2, 202), (3, 203))
    tag = "dev" if split == "dev" else "sealed"
    half = "anvilbench_dev" if split == "dev" else "anvilbench_sealed"
    rows: list[dict] = []
    for tidx, tname in list_pt50_tasks():
        for layout, inst_id in ep_pairs:
            rows.append(
                {
                    "case_id": f"behavior1k:{tag}:pt50-{tname}-l{layout}",
                    "set": half,
                    "suite": "behavior1k",
                    "sub_suite": "pt50",
                    "task_id": str(tidx),
                    "task_name": tname,
                    "layout": str(layout),
                    "instance_id": int(inst_id),
                    "category": "cross_robot_and_whole_home",
                    "chore": "whole_home",
                }
            )
    return rows


def extract_r1pro_state_23(proprio: np.ndarray) -> np.ndarray:
    """Exact 23-dim state matching RLinf-Pi05-BEHAVIOR-1K norm_stats.json:
    [base_qvel(3), trunk_qpos(4), arm_left_qpos(7), arm_right_qpos(7), grip_l_sum(1), grip_r_sum(1)]
    """
    p = np.asarray(proprio, dtype=np.float32).reshape(-1)
    return np.concatenate(
        [
            p[0:3],
            p[53:57],
            p[3:10],
            p[28:35],
            np.array([p[24:26].sum()], dtype=np.float32),
            np.array([p[49:51].sum()], dtype=np.float32),
        ],
        axis=0,
    )


def _to_rgb_uint8(arr) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[-1] == 4:
        a = a[..., :3]
    if a.dtype != np.uint8:
        a = np.clip(a * 255.0 if a.max() <= 1.5 else a, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


class _WsChunkPolicy:
    def __init__(self, host: str, port: int, task_name: str, replan_steps: int) -> None:
        from websockets.sync.client import connect as ws_connect

        self._ws_connect = ws_connect
        self._uri = f"ws://{host}:{port}"
        self._ws = self._connect()
        self._task_prompt = task_name.replace("_", " ")
        self._replan = replan_steps
        self._queue: collections.deque[np.ndarray] = collections.deque()
        self.latencies_ms: list[float] = []
        self.chunks: int = 0
        self.steps: int = 0

    def _connect(self):
        return self._ws_connect(self._uri, max_size=64 * 1024 * 1024, ping_interval=None, ping_timeout=None)

    def reset(self) -> None:
        self._queue.clear()
        self.latencies_ms = []
        self.chunks = 0
        self.steps = 0
        for attempt in range(3):
            try:
                self._ws.send(msgpack.packb({"cmd": "reset"}))
                _ = msgpack.unpackb(self._ws.recv(), raw=False)
                return
            except Exception:
                if attempt == 2:
                    raise
                self._ws = self._connect()

    def _find_key(self, obs: dict, suffix: str):
        for k, v in obs.items():
            if k.endswith(suffix):
                return v
        raise KeyError(f"Missing obs key ending with {suffix!r}; keys={list(obs.keys())[:10]}")

    def act(self, obs: dict):
        import torch as th

        if not self._queue:
            proprio = self._find_key(obs, "::proprio")
            if hasattr(proprio, "detach"):
                proprio = proprio.detach().cpu().numpy()
            state = extract_r1pro_state_23(proprio)
            head = _to_rgb_uint8(self._find_key(obs, "zed_link:Camera:0::rgb"))
            left_w = _to_rgb_uint8(self._find_key(obs, "left_realsense_link:Camera:0::rgb"))
            right_w = _to_rgb_uint8(self._find_key(obs, "right_realsense_link:Camera:0::rgb"))
            payload = {
                "state": state,
                "head": head,
                "left_wrist": left_w,
                "right_wrist": right_w,
                "task": self._task_prompt,
            }
            t0 = time.monotonic()
            for attempt in range(3):
                try:
                    self._ws.send(msgpack.packb(payload))
                    resp = msgpack.unpackb(self._ws.recv(), raw=False)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    self._ws = self._connect()
            self.latencies_ms.append((time.monotonic() - t0) * 1000.0)
            self.chunks += 1
            if self.chunks <= 2 or self.chunks % 10 == 0:
                print(
                    f"[B1K_STEP] task={self._task_prompt} chunk={self.chunks} steps={self.steps} ms={self.latencies_ms[-1]:.1f}",
                    flush=True,
                )
            actions = np.asarray(resp["actions"], dtype=np.float32)[: self._replan]
            for a in actions:
                self._queue.append(a)
        self.steps += 1
        return th.from_numpy(self._queue.popleft().copy()).float()

    def close(self) -> None:
        try:
            self._ws.close()
        except Exception:
            pass


def run_worker_task(
    task_name: str,
    instances: list[int],
    host: str,
    port: int,
    replan_steps: int,
    max_steps: int,
    seed: int,
    out_json: Path,
) -> None:
    from omegaconf import OmegaConf
    from omnigibson.eval.evaluator import BatchedEvaluator
    from omnigibson.eval.utils.eval_utils import seed_everything
    from omnigibson.macros import gm

    gm.HEADLESS = True
    gm.RENDER_VIEWER_CAMERA = False
    seed_everything(seed)

    robot_cfg = OmegaConf.load(str(R1PRO_YAML))
    cfg = OmegaConf.create(
        {
            "env_wrapper": {"_target_": "omnigibson.eval.wrappers.default_wrapper.DefaultWrapper"},
            "policy_name": "local",
            "model": {"_target_": "omnigibson.eval.policies.LocalPolicy", "action_dim": 23},
            "headless": True,
            "partial_scene_load": True,
            "max_steps": max_steps,
            "write_video": False,
            "mode": "train",
            "seed": seed,
            "num_envs": 1,
            "task": {"name": task_name},
            "robot": robot_cfg,
        }
    )

    client = _WsChunkPolicy(host, port, task_name, replan_steps)
    results_out: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="b1k_metrics_") as mdir:
        with BatchedEvaluator(cfg) as evaluator:
            evaluator.policy.policy = client
            for inst_id in instances:
                client.latencies_ms.clear()
                client.chunks = 0
                client.steps = 0
                t0 = time.monotonic()
                try:
                    res_map = evaluator.run(
                        [int(inst_id)],
                        write_video=False,
                        video_path=mdir,
                        metrics_dir=mdir,
                        rollout_id=0,
                    )
                    res = next(iter(res_map.values()))
                    wall_s = time.monotonic() - t0
                    lat_arr = np.asarray(client.latencies_ms, dtype=np.float64) if client.latencies_ms else np.array([0.0])
                    ram_mib = max(1.0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
                    q_final = float(res.get("q_score", {}).get("final", 0.0)) if isinstance(res.get("q_score"), dict) else 0.0
                    passed = bool(res.get("success", False))
                    results_out[str(inst_id)] = {
                        "status": "completed",
                        "passed": passed,
                        "progress": round(max(0.0, min(1.0, 1.0 if passed else q_final)), 4),
                        "steps": min(int(client.steps), max_steps),
                        "chunks": int(client.chunks),
                        "wall_s": round(wall_s, 3),
                        "p50": round(float(np.percentile(lat_arr, 50)), 2),
                        "p95": round(float(np.percentile(lat_arr, 95)), 2),
                        "p99": round(float(np.percentile(lat_arr, 99)), 2),
                        "ram_mib": round(ram_mib, 2),
                    }
                    out_json.write_text(json.dumps(results_out, indent=2) + "\n")
                except Exception as exc:
                    wall_s = time.monotonic() - t0
                    ram_mib = max(1.0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
                    print(f"WORKER_ERR {task_name} inst={inst_id}: {exc!r}", flush=True)
                    results_out[str(inst_id)] = {
                        "status": "crashed",
                        "passed": False,
                        "progress": 0.0,
                        "steps": 0,
                        "chunks": 0,
                        "wall_s": round(wall_s, 3),
                        "p50": 0.0,
                        "p95": 0.0,
                        "p99": 0.0,
                        "ram_mib": round(ram_mib, 2),
                    }
                    out_json.write_text(json.dumps(results_out, indent=2) + "\n")
    client.close()
    out_json.write_text(json.dumps(results_out, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "sealed"), default="dev")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8203)
    ap.add_argument("--replan-steps", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--worker-task", default=None)
    ap.add_argument("--worker-instances", default=None)
    ap.add_argument("--worker-out", type=Path, default=None)
    args = ap.parse_args()

    if args.worker_task is not None:
        insts = [int(x) for x in args.worker_instances.split(",") if x.strip()]
        run_worker_task(
            args.worker_task, insts, args.host, args.port, args.replan_steps, args.max_steps, args.seed, args.worker_out
        )
        os._exit(0)

    assert args.out_dir is not None, "--out-dir required"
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

    by_task: dict[str, list[dict]] = {}
    for r in rows:
        if r["case_id"] not in done:
            by_task.setdefault(r["task_name"], []).append(r)

    for task_name, t_rows in by_task.items():
        inst_str = ",".join(str(r["instance_id"]) for r in t_rows)
        with tempfile.NamedTemporaryFile(prefix="b1k_w_", suffix=".json", delete=False) as tf:
            w_out = Path(tf.name)
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker-task", task_name,
            "--worker-instances", inst_str,
            "--host", args.host,
            "--port", str(args.port),
            "--replan-steps", str(args.replan_steps),
            "--max-steps", str(args.max_steps),
            "--seed", str(args.seed + int(t_rows[0]["task_id"]) * 100),
            "--worker-out", str(w_out),
        ]
        t_sub0 = time.monotonic()
        try:
            subprocess.run(cmd, check=False, timeout=1800)
        except subprocess.TimeoutExpired:
            print(f"TIMEOUT task={task_name}", flush=True)
        w_data = json.loads(w_out.read_text()) if w_out.exists() and w_out.stat().st_size > 0 else {}
        w_out.unlink(missing_ok=True)
        fallback_wall = round(time.monotonic() - t_sub0, 3)

        for r in t_rows:
            d = w_data.get(str(r["instance_id"]))
            if d is None:
                d = {
                    "status": "crashed", "passed": False, "progress": 0.0,
                    "steps": 0, "chunks": 0, "wall_s": fallback_wall,
                    "p50": 0.0, "p95": 0.0, "p99": 0.0, "ram_mib": 1.0,
                }
            rec = sc.EpisodeRecord(
                case_id=r["case_id"],
                set=r["set"],
                category=r["category"],
                chore=r["chore"],
                suite=r["suite"],
                sub_suite=r["sub_suite"],
                task_id=r["task_id"],
                layout=r["layout"],
                seed=args.seed + int(r["task_id"]) * 100 + int(r["layout"]),
                status=d["status"],
                passed=bool(d["passed"]),
                progress=float(d["progress"]),
                steps=int(d["steps"]),
                max_steps=args.max_steps,
                failure_mode="none" if d["passed"] else ("crash" if d["status"] != "completed" else "timeout"),
                chunks=int(d["chunks"]),
                replan_steps=args.replan_steps,
                chunk_duration_s=round(args.replan_steps / 30.0, 3),
                episode_wall_s=float(d["wall_s"]),
                latency_p50_ms=float(d["p50"]),
                latency_p95_ms=float(d["p95"]),
                latency_p99_ms=float(d["p99"]),
                peak_ram_mib=max(1.0, float(d["ram_mib"])),
                swap_used_mib=0.0,
                gpu_alloc_errors=0,
                mean_power_w=0.0,
                peak_temp_c=0.0,
                thermal_throttled=False,
                video_path=None,
            ).to_dict()
            sc.validate_episode(rec)
            done[r["case_id"]] = rec
            with jsonl_p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
            print(
                f"DONE {len(done)}/{len(rows)} {r['case_id']} status={rec['status']} pass={rec['passed']} prog={rec['progress']} steps={rec['steps']} p50={rec['latency_p50_ms']}",
                flush=True,
            )

    ordered = [done[r["case_id"]] for r in rows if r["case_id"] in done]
    summary = sr.score_run(ordered, expected_total=len(rows))
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    md = sr.render_markdown(summary)
    (args.out_dir / "summary.md").write_text(md + "\n")
    print(md, flush=True)


if __name__ == "__main__":
    main()
