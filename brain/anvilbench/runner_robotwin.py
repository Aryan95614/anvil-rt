"""Manifest-aligned RoboTwin 2.0 runner for AnvilBench Suite (100 Dev + 100 Sealed across 50 bimanual tasks).

Talks via msgpack WebSocket to either:
  - port 8200: Stock bf16 SidneyXie/pi05_robotwin (serve_robotwin_stock.py)
  - port 8201: 8-bit W8A8 brain-rt serve (serve_robotwin_w8.py)
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import msgpack
import msgpack_numpy as m
import numpy as np
from websockets.sync.client import connect as ws_connect

m.patch()

ROBOTWIN_ROOT = Path("/workspace/suites/RoboTwin")
sys.path.insert(0, str(ROBOTWIN_ROOT))
sys.path.insert(0, str(ROBOTWIN_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import schema as sc
import scorer as sr


def list_tasks() -> list[str]:
    tasks = []
    for p in sorted((ROBOTWIN_ROOT / "envs").glob("*.py")):
        if p.stem.startswith("_") or p.stem == "model_utils":
            continue
        tasks.append(p.stem)
    return tasks[:50]


def build_cases(split: str) -> list[dict[str, str]]:
    ep_ids = (0, 1) if split == "dev" else (2, 3)
    tag = "dev" if split == "dev" else "sealed"
    half = "anvilbench_dev" if split == "dev" else "anvilbench_sealed"
    rows: list[dict[str, str]] = []
    for tidx, task_name in enumerate(list_tasks()):
        for ep in ep_ids:
            rows.append(
                {
                    "case_id": f"robotwin:{tag}:demo_clean-{task_name}-l{ep}",
                    "set": half,
                    "suite": "robotwin",
                    "sub_suite": "demo_clean",
                    "task_id": str(tidx),
                    "task_name": task_name,
                    "layout": str(ep),
                    "category": "cross_robot_and_whole_home",
                    "chore": "bimanual",
                }
            )
    return rows


def extract_obs_payload(obs: dict, instruction: str) -> dict:
    ja = obs["joint_action"]
    state = np.concatenate(
        [
            np.asarray(ja["left_arm"], dtype=np.float32).reshape(-1),
            np.asarray([ja["left_gripper"]], dtype=np.float32).reshape(-1),
            np.asarray(ja["right_arm"], dtype=np.float32).reshape(-1),
            np.asarray([ja["right_gripper"]], dtype=np.float32).reshape(-1),
        ],
        axis=0,
    )
    cams = obs["observation"]
    return {
        "state": state,
        "cam_high": np.asarray(cams["head_camera"]["rgb"], dtype=np.uint8),
        "cam_left_wrist": np.asarray(cams["left_camera"]["rgb"], dtype=np.uint8),
        "cam_right_wrist": np.asarray(cams["right_camera"]["rgb"], dtype=np.uint8),
        "task": instruction,
    }


def run_episode(row: dict, ws, replan_steps: int, base_seed: int) -> dict:
    os.chdir(ROBOTWIN_ROOT)
    import eval_policy_xpolicylab as epx

    task_name = row["task_name"]
    ep_seed = base_seed + int(row["task_id"]) * 100 + int(row["layout"])
    usr_args = {
        "task_name": task_name,
        "task_config": "demo_clean",
        "policy_name": "pi05",
        "ckpt_setting": "anvilbench",
        "seed": ep_seed,
    }
    args, _ = epx.load_task_args(usr_args)
    args["render_freq"] = 0
    args["eval_video_log"] = False
    args["eval_mode"] = True
    instruction_type = args.get("eval_instruction", "seen")

    latencies: list[float] = []
    t_ep0 = time.monotonic()
    task_env = None
    try:
        task_env = epx.class_decorator(task_name)
        # Try seed, stepping by +1 up to 5 times if UnStableError on scene spawn
        setup_ok = False
        used_seed = ep_seed
        for attempt in range(5):
            used_seed = ep_seed + attempt * 10
            try:
                task_env.setup_demo(now_ep_num=int(row["layout"]), seed=used_seed, is_test=True, **args)
                setup_ok = True
                break
            except Exception as exc:
                if "UnStableError" in type(exc).__name__:
                    epx.safe_close_env(task_env)
                    task_env = epx.class_decorator(task_name)
                    continue
                raise
        if not setup_ok:
            raise RuntimeError(f"UnStableError on all 5 seed attempts from {ep_seed}")

        ep_info = task_env.get_info() if hasattr(task_env, "get_info") else {}
        instruction = epx.build_instruction(args, {"info": ep_info}, instruction_type, 100, used_seed)
        if instruction == task_name:
            inst_f = ROBOTWIN_ROOT / "description" / "task_instruction" / f"{task_name}.json"
            if inst_f.exists():
                instruction = json.loads(inst_f.read_text()).get("full_description") or task_name
        task_env.set_instruction(instruction=instruction)
        ws.send(msgpack.packb({"cmd": "reset"}))
        _ = msgpack.unpackb(ws.recv(), raw=False)

        max_steps = int(getattr(task_env, "step_lim", 400) or 400)
        passed = False
        chunks = 0
        steps = 0
        while not epx.is_episode_end(task_env):
            obs = task_env.get_obs()
            payload = extract_obs_payload(obs, task_env.get_instruction() or instruction)
            t0 = time.monotonic()
            ws.send(msgpack.packb(payload))
            resp = msgpack.unpackb(ws.recv(), raw=False)
            latencies.append((time.monotonic() - t0) * 1000.0)
            chunks += 1
            actions = np.asarray(resp["actions"], dtype=np.float32)[:replan_steps]
            for act in actions:
                task_env.take_action(act, action_type="qpos")
                steps += 1
                if getattr(task_env, "eval_success", False) or task_env.check_success():
                    passed = True
                    break
                if epx.is_episode_end(task_env):
                    break
            if passed:
                break

        wall_s = time.monotonic() - t_ep0
        lat_arr = np.asarray(latencies, dtype=np.float64) if latencies else np.array([0.0])
        ram_mib = max(1.0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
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
            "chunk_duration_s": round(replan_steps / 30.0, 3),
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
            "seed": used_seed,
            "video_path": None,
        }
    except Exception as exc:
        wall_s = time.monotonic() - t_ep0
        ram_mib = max(1.0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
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
            "max_steps": 400,
            "chunks": 0,
            "replan_steps": replan_steps,
            "chunk_duration_s": round(replan_steps / 30.0, 3),
            "episode_wall_s": round(wall_s, 3),
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "latency_p99_ms": 0.0,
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
    finally:
        if task_env is not None:
            try:
                task_env.close_env()
            except Exception:
                pass
    sc.validate_episode(rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "sealed"), default="dev")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--replan-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=100000)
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

    with ws_connect(f"ws://{args.host}:{args.port}", max_size=64 * 1024 * 1024, ping_interval=None, ping_timeout=None) as ws:
        for idx, row in enumerate(rows, 1):
            if row["case_id"] in done:
                continue
            rec = run_episode(row, ws, args.replan_steps, args.seed)
            done[row["case_id"]] = rec
            with jsonl_p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
            cid, st, ps, stp, p50 = (
                row["case_id"], rec["status"], rec["passed"], rec["steps"], rec["latency_p50_ms"]
            )
            print(f"DONE {idx}/{len(rows)} {cid} status={st} pass={ps} steps={stp} p50={p50}", flush=True)

    recs = [done[r["case_id"]] for r in rows if r["case_id"] in done]
    summary = sr.score_run(recs, expected_total=len(rows))
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    md = sr.render_markdown(summary)
    (args.out_dir / "summary.md").write_text(md + "\n")
    print(md, flush=True)


if __name__ == "__main__":
    main()
