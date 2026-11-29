'''Manifest-aligned VLABench runner for AnvilBench Suite (100 Dev + 100 Sealed across 5 tracks x 10 tasks).

Connects to any openpi-compatible WebSocket policy server (port 8000 for Stock JAX/PyTorch pi0.5,
or port 8001 for 8-bit brain-rt W8A8), validates every episode through schema.py, and emits lean
results.jsonl, summary.json, and summary.md.
'''
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from VLABench.robots import *  # noqa: F401,F403
from VLABench.tasks import *  # noqa: F401,F403

sys.path.insert(0, str(Path(__file__).resolve().parent))
import schema as sc
import scorer as sr
import telemetry as tel

TRACKS = (
    'track_1_in_distribution',
    'track_2_cross_category',
    'track_3_common_sense',
    'track_4_semantic_instruction',
    'track_6_unseen_texture',
)


def build_cases(split: str) -> list[dict[str, str]]:
    vroot = Path(os.environ['VLABENCH_ROOT'])
    ep_ids = (0, 1) if split == 'dev' else (2, 3)
    tag = 'dev' if split == 'dev' else 'sealed'
    half = 'anvilbench_dev' if split == 'dev' else 'anvilbench_sealed'
    rows: list[dict[str, str]] = []
    for track in TRACKS:
        cfg = json.loads((vroot / 'configs' / 'evaluation' / 'tracks' / f'{track}.json').read_text())
        for tidx, tname in enumerate(sorted(cfg.keys())):
            for ep in ep_ids:
                rows.append(
                    {
                        'case_id': f'vlabench:{tag}:{track}-{tname}-l{ep}',
                        'set': half,
                        'category': 'instruction_following',
                        'chore': 'unsorted',
                        'suite': 'vlabench',
                        'sub_suite': track,
                        'task_id': str(tidx),
                        'task_name': tname,
                        'layout': str(ep),
                    }
                )
    return rows


def run_episode(row: dict[str, str], client, track_cfgs: dict, task_cfgs: dict, replan_steps: int, seed: int) -> dict:
    from VLABench.configs import name2config
    from VLABench.envs import load_env
    from VLABench.utils.utils import euler_to_quaternion, find_key_by_value, quaternion_to_euler

    track = row['sub_suite']
    tname = row['task_name']
    ep_idx = int(row['layout'])
    ep_cfg = track_cfgs[track][tname][ep_idx]

    max_steps = 200
    ckey = find_key_by_value(name2config, tname)
    if ckey and task_cfgs.get(ckey):
        max_steps = int(task_cfgs[ckey].get('evaluation', {}).get('max_episode_length', 200) or 200)

    chunks_ms: list[float] = []
    plan: collections.deque = collections.deque(maxlen=replan_steps)
    t0 = time.perf_counter()
    env = None
    try:
        env = load_env(tname, episode_config=ep_cfg, random_init=False, eval=True, run_mode='eval')
        env.reset()
        robot_frame = env.get_robot_frame_position()
        success = False
        steps = 0
        for step_i in range(max_steps):
            obs = env.get_observation(require_pcd=False)
            obs['instruction'] = env.task.get_instruction()
            if len(plan) == 0:
                second_image, _, image, image_wrist = obs['rgb']
                state = obs['ee_state']
                pos, quat, gripper_state = state[:3].copy(), state[3:7], state[-1]
                ee_euler = quaternion_to_euler(quat)
                pos -= np.array([0.0, -0.4, 0.78])
                st = np.concatenate([pos, ee_euler, np.array(gripper_state).reshape(-1)])
                inp = {
                    'observation/image': image,
                    'observation/second_image': second_image,
                    'observation/wrist_image': image_wrist,
                    'observation/state': st,
                    'prompt': obs['instruction'],
                }
                c0 = time.perf_counter()
                out = client.infer(inp)['actions']
                chunks_ms.append(round((time.perf_counter() - c0) * 1000.0, 3))
                plan.extend(out[:replan_steps])
            act = plan.popleft()
            target_pos = act[:3].copy() + robot_frame
            target_euler = act[3:6]
            gripper = np.ones(2) * 0.04 if act[-1] >= 0.1 else np.zeros(2)
            quat = euler_to_quaternion(*target_euler)
            _, qpos = env.robot.get_qpos_from_ee_pos(physics=env.physics, pos=target_pos, quat=quat)
            full_act = np.concatenate([qpos, gripper])
            ts = env.step(full_act)
            steps = step_i + 1
            if ts.last():
                success = True
                break
        try:
            prog = float(env.get_task_progress())
        except Exception:
            prog = 1.0 if success else 0.0
        prog = max(0.0, min(1.0, prog))
        wall_s = time.perf_counter() - t0
        rec = sc.EpisodeRecord(
            case_id=row['case_id'],
            set=row['set'],
            category=row['category'],
            chore=row['chore'],
            suite=row['suite'],
            sub_suite=track,
            task_id=row['task_id'],
            layout=row['layout'],
            seed=seed,
            status='completed',
            passed=bool(success),
            progress=round(prog, 4),
            steps=steps,
            max_steps=max_steps,
            failure_mode='none' if success else 'timeout',
            chunks=len(chunks_ms),
            replan_steps=replan_steps,
            chunk_duration_s=0.5,
            episode_wall_s=round(wall_s, 3),
            latency_p50_ms=round(tel.percentile(chunks_ms, 50), 2),
            latency_p95_ms=round(tel.percentile(chunks_ms, 95), 2),
            latency_p99_ms=round(tel.percentile(chunks_ms, 99), 2),
            peak_ram_mib=round(tel.current_process_peak_ram_mib(), 2),
            swap_used_mib=0.0,
            gpu_alloc_errors=0,
            mean_power_w=0.0,
            peak_temp_c=0.0,
            thermal_throttled=False,
            video_path=None,
        ).to_dict()
    except Exception as e:
        wall_s = time.perf_counter() - t0
        print("CRASH", row["case_id"], repr(e), flush=True)
        rec = sc.EpisodeRecord(
            case_id=row['case_id'],
            set=row['set'],
            category=row['category'],
            chore=row['chore'],
            suite=row['suite'],
            sub_suite=track,
            task_id=row['task_id'],
            layout=row['layout'],
            seed=seed,
            status='crashed',
            passed=False,
            progress=0.0,
            steps=0,
            max_steps=max_steps,
            failure_mode='crash',
            chunks=len(chunks_ms),
            replan_steps=replan_steps,
            chunk_duration_s=0.5,
            episode_wall_s=round(wall_s, 3),
            latency_p50_ms=round(tel.percentile(chunks_ms, 50), 2),
            latency_p95_ms=round(tel.percentile(chunks_ms, 95), 2),
            latency_p99_ms=round(tel.percentile(chunks_ms, 99), 2),
            peak_ram_mib=round(tel.current_process_peak_ram_mib(), 2),
            swap_used_mib=0.0,
            gpu_alloc_errors=0,
            mean_power_w=0.0,
            peak_temp_c=0.0,
            thermal_throttled=False,
            video_path=None,
        ).to_dict()
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    return sc.validate_episode(rec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=('dev', 'sealed'), default='dev')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--replan-steps', type=int, default=5)
    ap.add_argument('--seed', type=int, default=1000)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()

    if args.split == 'sealed' and os.environ.get('ANVILBENCH_ALLOW_SEALED_EVAL') != '1':
        raise SystemExit('REFUSED: set ANVILBENCH_ALLOW_SEALED_EVAL=1 for sealed eval.')

    try:
        from openpi_client import websocket_client_policy
        client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    except ImportError:
        import msgpack
        import msgpack_numpy as _mnp
        from websockets.sync.client import connect as _ws_connect
        _mnp.patch()

        class _FallbackOpenPiWsClient:
            def __init__(self, host: str, port: int) -> None:
                self._uri = f"ws://{host}:{port}"
                self._ws = self._connect()

            def _connect(self):
                ws = _ws_connect(self._uri, max_size=64 * 1024 * 1024, ping_interval=None, ping_timeout=None)
                ws.recv()  # Consume initial server metadata frame (openpi wire protocol)
                return ws

            def infer(self, obs: dict) -> dict:
                payload = msgpack.packb(obs, use_bin_type=True)
                last_err = None
                for _ in range(3):
                    try:
                        self._ws.send(payload)
                        return msgpack.unpackb(self._ws.recv(), raw=False)
                    except Exception as exc:
                        last_err = exc
                        try:
                            self._ws.close()
                        except Exception:
                            pass
                        time.sleep(1.0)
                        self._ws = self._connect()
                raise RuntimeError(f"VLABench WS infer failed after 3 attempts: {last_err}")

        client = _FallbackOpenPiWsClient(host=args.host, port=args.port)

    vroot = Path(os.environ['VLABENCH_ROOT'])
    track_cfgs = {
        tr: json.loads((vroot / 'configs' / 'evaluation' / 'tracks' / f'{tr}.json').read_text())
        for tr in TRACKS
    }
    task_cfgs = json.loads((vroot / 'configs' / 'task_config.json').read_text())

    rows = build_cases(args.split)
    if args.limit is not None:
        rows = rows[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_p = args.out_dir / 'results.jsonl'
    done: dict[str, dict] = {}
    if jsonl_p.exists():
        for rec in sc.read_jsonl(jsonl_p):
            done[rec['case_id']] = rec
    for row in rows:
        if row['case_id'] in done:
            continue
        rec = run_episode(row, client, track_cfgs, task_cfgs, args.replan_steps, args.seed)
        done[row['case_id']] = rec
        with jsonl_p.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
        ordered = [done[r['case_id']] for r in rows if r['case_id'] in done]
        card = sr.score_run(ordered, expected_total=len(rows))
        (args.out_dir / 'summary.json').write_text(json.dumps(card, indent=2) + '\n')
        (args.out_dir / 'summary.md').write_text(sr.render_markdown(card))
        print("DONE", f"{len(ordered)}/{len(rows)}", row["case_id"], "pass=", rec["passed"], "prog=", rec["progress"], "p50=", rec["latency_p50_ms"], flush=True)

    ordered = [done[r['case_id']] for r in rows]
    card = sr.score_run(ordered, expected_total=len(rows))
    print(sr.render_markdown(card), end='', flush=True)
    os._exit(0)


if __name__ == '__main__':
    main()
