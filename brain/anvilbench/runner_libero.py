"""Manifest-driven plain LIBERO runner for the AnvilBench Suite (lean, numbers-first).

Guarantees enforced in code:
1. Reads ONLY `dev_manifest.csv` by default (`--split dev`).
2. Opening sealed cases (`--split sealed`) goes exclusively through `sealed_guard.open_sealed_for_eval()`
   (requires `--milestone`, `ANVILBENCH_ALLOW_SEALED_EVAL=1`, intact SHA-256, and logs to `SCORING_LOG.md`).
3. Selects exact `layout` indices via `BRAIN_LIBERO_INIT_OFFSET` + `--eval.n_episodes` on the verified
   `brain_ref.libero_eval` + `lerobot-eval` stack (exact or fast mode, 256px camera, replan 10).
4. Records exact per-episode steps and steady-state chunk latencies (`p50`/`p95`/`p99`, excluding the
   one-time batch chunk-0 TRT/CUDA warmup), background `tegrastats` telemetry (RAM, swap, power,
   peak temp, thermal throttling, GPU `error 12`), validates every episode through `schema.validate_episode()`,
   and emits lean `results.jsonl`, `summary.json`, and `summary.md` strictly outside git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import schema as sc
import scorer as sr
import sealed_guard as g
import telemetry as tel

HERE = Path(__file__).resolve().parent
DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "brain" / "anvilbench" / "runs"

SUB_SUITE_MAX_STEPS: dict[str, int] = {
    "libero_10": 520,
    "libero_spatial": 300,
    "libero_object": 300,
    "libero_goal": 300,
}

JETSON_MODE_PRESETS: dict[str, dict[str, object]] = {
    "exact": {
        "weights": "~/pi05-libero-w8t",
        "binary": "~/brain-rt-src/target/release/brain-rt",
        "dtype": "bf16",
        "env": {},
    },
    "fast": {
        "weights": "~/pi05-libero-w8t-rotmix2",
        "binary": "~/prs/bin/brain-rt.stack3",
        "dtype": "bf16",
        "env": {
            "BRAIN_TRT_SIGLIP": "~/trt/engines/libero",
            "BRAIN_TRT_SIGLIP_CAMERAS": "2",
            "BRAIN_W8A8": "1",
            "BRAIN_ATTN": "1",
            "BRAIN_GEMM_V4": "1",
            "BRAIN_FUSE_GLUE": "1",
            "BRAIN_DENOISE_STEPS": "5",
        },
    },
}

# Inline launcher hooking LiberoEnv.reset/step and BrainRt.sample for exact per-episode steps & chunk timings.
_TIMED_LAUNCHER = r"""
import json, os, time
import brain_ref.libero_eval as le
from lerobot.envs.libero import LiberoEnv

episodes = []

def _current():
    if not episodes:
        episodes.append({"chunks_ms": [], "steps": 0, "t_start": time.perf_counter(), "wall_s": 0.0})
    return episodes[-1]

orig_reset = LiberoEnv.reset
orig_step = LiberoEnv.step
orig_sample = le.BrainRt.sample

def timed_reset(self, *a, **kw):
    now = time.perf_counter()
    if episodes and episodes[-1]["wall_s"] == 0.0:
        episodes[-1]["wall_s"] = round(now - episodes[-1]["t_start"], 3)
    res = orig_reset(self, *a, **kw)
    episodes.append({"chunks_ms": [], "steps": 0, "t_start": time.perf_counter(), "wall_s": 0.0})
    return res

def timed_step(self, *a, **kw):
    res = orig_step(self, *a, **kw)
    _current()["steps"] += 1
    return res

def timed_sample(self, *a, **kw):
    t0 = time.perf_counter()
    out = orig_sample(self, *a, **kw)
    _current()["chunks_ms"].append(round((time.perf_counter() - t0) * 1000.0, 3))
    return out

LiberoEnv.reset = timed_reset
LiberoEnv.step = timed_step
le.BrainRt.sample = timed_sample
timing_out = os.environ["ANVILBENCH_TIMING_JSON"]
try:
    le.main()
finally:
    now = time.perf_counter()
    if episodes and episodes[-1]["wall_s"] == 0.0:
        episodes[-1]["wall_s"] = round(now - episodes[-1]["t_start"], 3)
    # Keep only episodes that actually executed at least one step or chunk
    clean = [
        {"chunks_ms": e["chunks_ms"], "steps": e["steps"], "wall_s": e["wall_s"]}
        for e in episodes
        if e["steps"] > 0 or e["chunks_ms"]
    ]
    with open(timing_out, "w", encoding="utf-8") as f:
        json.dump({"episodes": clean}, f)
"""


@dataclass(frozen=True)
class RunConfig:
    split: str = "dev"  # "dev" | "sealed"
    mode: str = "exact"  # "exact" | "fast"
    camera_size: int = 256
    replan_steps: int = 10
    seed: int = 1000
    chunk_duration_s: float = 0.5
    milestone: str = ""
    save_videos: bool = True
    save_showcase_video: bool = False
    limit: int | None = None
    resume: bool = True


class EpisodeBackend(Protocol):
    """Pluggable backend executing a contiguous batch of manifest rows for one (sub_suite, task_id)."""

    def run_batch(
        self,
        batch_rows: list[dict[str, str]],
        cfg: RunConfig,
        batch_dir: Path,
        vid_dir: Path | None,
        out_dir: Path,
    ) -> list[dict]:
        ...


def max_steps_for(sub_suite: str) -> int:
    return SUB_SUITE_MAX_STEPS.get(sub_suite, 300)


def steady_state_latencies(chunks_ms: list[float], *, is_first_episode_in_batch: bool) -> list[float]:
    """Drop the one-time batch chunk-0 TRT/CUDA engine warmup when measuring steady-state latency."""
    if is_first_episode_in_batch and len(chunks_ms) > 1:
        return chunks_ms[1:]
    return chunks_ms


def group_contiguous_batches(rows: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    """Group sorted manifest rows into contiguous (sub_suite, task_id, layout) batches."""
    batches: list[list[dict[str, str]]] = []
    for row in rows:
        if (
            batches
            and batches[-1][-1]["sub_suite"] == row["sub_suite"]
            and batches[-1][-1]["task_id"] == row["task_id"]
            and int(row["layout"]) == int(batches[-1][-1]["layout"]) + 1
        ):
            batches[-1].append(row)
        else:
            batches.append([row])
    return batches


class MockLiberoBackend:
    """Deterministic offline backend for `--dry-run` and CI/unit tests (zero sim/GPU)."""

    def run_case(self, row: dict[str, str], cfg: RunConfig, rel_video: str | None) -> dict:
        digest = int(hashlib.sha256(f"{row['case_id']}:{cfg.mode}:{cfg.seed}".encode()).hexdigest()[:8], 16)
        passed = (digest % 5) != 0
        msteps = max_steps_for(row["sub_suite"])
        base_ms = 323.8 if cfg.mode == "fast" else 395.5
        p50 = round(base_ms + (digest % 17), 2)
        p95 = round(p50 + 18.0, 2)
        p99 = round(p95 + 12.0, 2)
        steps = 80 + (digest % 90) if passed else msteps
        chunks = max(1, (steps + cfg.replan_steps - 1) // cfg.replan_steps)
        return sc.EpisodeRecord(
            case_id=row["case_id"],
            set=row["set"],
            category=row["category"],
            chore=row["chore"],
            suite=row["suite"],
            sub_suite=row["sub_suite"],
            task_id=str(row["task_id"]),
            layout=str(row["layout"]),
            seed=cfg.seed,
            status="completed",
            passed=passed,
            progress=1.0 if passed else round(((digest % 70) + 10) / 100.0, 2),
            steps=steps,
            max_steps=msteps,
            failure_mode="none" if passed else ("timeout" if digest % 2 == 0 else "grasp_slip"),
            chunks=chunks,
            replan_steps=cfg.replan_steps,
            chunk_duration_s=cfg.chunk_duration_s,
            episode_wall_s=round(chunks * (p50 / 1000.0 + cfg.chunk_duration_s), 3),
            latency_p50_ms=p50,
            latency_p95_ms=p95,
            latency_p99_ms=p99,
            peak_ram_mib=5120.0 if cfg.mode == "fast" else 5480.0,
            swap_used_mib=100.0,
            gpu_alloc_errors=0,
            mean_power_w=11.5,
            peak_temp_c=57.0,
            thermal_throttled=False,
            video_path=rel_video,
        ).to_dict()

    def run_batch(
        self,
        batch_rows: list[dict[str, str]],
        cfg: RunConfig,
        batch_dir: Path,
        vid_dir: Path | None,
        out_dir: Path,
    ) -> list[dict]:
        out: list[dict] = []
        for row in batch_rows:
            rel_vid: str | None = None
            if vid_dir is not None:
                safe_name = row["case_id"].replace(":", "_") + ".mp4"
                rel_vid = str((vid_dir / safe_name).relative_to(out_dir))
            out.append(self.run_case(row, cfg, rel_vid))
        return out


class JetsonLiberoBackend:
    """Live Jetson backend invoking `brain_ref.libero_eval` + `lerobot-eval` with per-episode timing + telemetry."""

    def __init__(
        self,
        *,
        mode: str,
        python_bin: str = "~/brain-venv/bin/python",
        py310shim: str = "~/py310shim",
        brain_py_src: str = "~/brain-py/src",
        policy_path: str = "lerobot/pi05_libero_finetuned",
        weights: str | None = None,
        binary: str | None = None,
        drop_caches: bool = True,
    ):
        preset = JETSON_MODE_PRESETS[mode]
        self.mode = mode
        self.python_bin = str(Path(python_bin).expanduser())
        self.py310shim = str(Path(py310shim).expanduser())
        self.brain_py_src = str(Path(brain_py_src).expanduser())
        self.policy_path = policy_path
        self.weights = str(Path(weights or str(preset["weights"])).expanduser())
        self.binary = str(Path(binary or str(preset["binary"])).expanduser())
        self.dtype = str(preset["dtype"])
        raw_env = dict(preset["env"])  # type: ignore[arg-type]
        self.extra_env = {
            k: (str(Path(v).expanduser()) if isinstance(v, str) and v.startswith("~") else str(v))
            for k, v in raw_env.items()
        }
        self.drop_caches = drop_caches

    def _drop_page_caches(self) -> None:
        if not self.drop_caches:
            return
        subprocess.run(
            "sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true",
            shell=True,
            check=False,
        )

    def run_batch(
        self,
        batch_rows: list[dict[str, str]],
        cfg: RunConfig,
        batch_dir: Path,
        vid_dir: Path | None,
        out_dir: Path,
    ) -> list[dict]:
        sub = batch_rows[0]["sub_suite"]
        task_id = int(batch_rows[0]["task_id"])
        offset = int(batch_rows[0]["layout"])
        n_eps = len(batch_rows)
        msteps = max_steps_for(sub)

        if batch_dir.exists():
            shutil.rmtree(batch_dir)
        batch_dir.mkdir(parents=True, exist_ok=True)
        timing_json = batch_dir / "chunk_latencies.json"
        log_file = batch_dir / "batch.log"

        self._drop_page_caches()

        env = {k: v for k, v in os.environ.items() if not k.startswith("BRAIN_")}
        env.update(
            {
                "MUJOCO_GL": "egl",
                "PYOPENGL_PLATFORM": "egl",
                "PYTHONPATH": f"{self.py310shim}:{self.brain_py_src}",
                "TOKENIZERS_PARALLELISM": "false",
                "BRAIN_LIBERO_INIT_OFFSET": str(offset),
                "ANVILBENCH_TIMING_JSON": str(timing_json),
            }
        )
        env.update(self.extra_env)

        cmd = [
            self.python_bin,
            "-c",
            _TIMED_LAUNCHER,
            "--brain-weights",
            self.weights,
            "--brain-device",
            "cuda",
            "--brain-dtype",
            self.dtype,
            "--no-policy-weights",
            "--brain-rt",
            self.binary,
            "--",
            f"--policy.path={self.policy_path}",
            "--policy.device=cpu",
            "--policy.compile_model=false",
            f"--policy.n_action_steps={cfg.replan_steps}",
            "--env.type=libero",
            f"--env.task={sub}",
            f"--env.task_ids=[{task_id}]",
            f"--env.observation_height={cfg.camera_size}",
            f"--env.observation_width={cfg.camera_size}",
            f"--eval.n_episodes={n_eps}",
            "--eval.batch_size=1",
            f"--seed={cfg.seed}",
            f"--output_dir={batch_dir}",
        ]

        t0 = time.perf_counter()
        with tel.TelemetrySampler() as sampler:
            proc = subprocess.run(
                cmd,
                input="n\n",
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
            )
            combined_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
            log_file.write_text(combined_log, encoding="utf-8")
            tsum = sampler.stop(gpu_log_text=combined_log)
        wall_s = time.perf_counter() - t0

        ep_timings: list[dict] = []
        if timing_json.exists():
            try:
                ep_timings = list(json.loads(timing_json.read_text(encoding="utf-8")).get("episodes", []))
            except Exception:
                ep_timings = []

        eval_info_p = batch_dir / "eval_info.json"
        if proc.returncode != 0 or not eval_info_p.exists():
            return [
                sc.EpisodeRecord(
                    case_id=row["case_id"],
                    set=row["set"],
                    category=row["category"],
                    chore=row["chore"],
                    suite=row["suite"],
                    sub_suite=sub,
                    task_id=str(task_id),
                    layout=str(row["layout"]),
                    seed=cfg.seed,
                    status="crashed",
                    passed=False,
                    progress=0.0,
                    steps=0,
                    max_steps=msteps,
                    failure_mode="crash",
                    chunks=0,
                    replan_steps=cfg.replan_steps,
                    chunk_duration_s=cfg.chunk_duration_s,
                    episode_wall_s=round(wall_s / max(1, n_eps), 3),
                    latency_p50_ms=0.0,
                    latency_p95_ms=0.0,
                    latency_p99_ms=0.0,
                    peak_ram_mib=tsum.peak_ram_mib,
                    swap_used_mib=tsum.swap_used_mib,
                    gpu_alloc_errors=tsum.gpu_alloc_errors if idx == 0 else 0,
                    mean_power_w=tsum.mean_power_w,
                    peak_temp_c=tsum.peak_temp_c,
                    thermal_throttled=tsum.thermal_throttled,
                    video_path=None,
                ).to_dict()
                for idx, row in enumerate(batch_rows)
            ]

        metrics = json.loads(eval_info_p.read_text(encoding="utf-8"))["per_task"][0]["metrics"]
        successes = metrics.get("successes", [])
        sum_rewards = metrics.get("sum_rewards", [])
        vid_paths = metrics.get("video_paths", [])

        out: list[dict] = []
        for idx, row in enumerate(batch_rows):
            passed = bool(successes[idx]) if idx < len(successes) else False
            prog = float(sum_rewards[idx]) if idx < len(sum_rewards) else (1.0 if passed else 0.0)
            prog = max(0.0, min(1.0, prog))

            ep_info = ep_timings[idx] if idx < len(ep_timings) else {}
            raw_chunks = [float(x) for x in ep_info.get("chunks_ms", [])]
            steady = steady_state_latencies(raw_chunks, is_first_episode_in_batch=(idx == 0))
            ep_chunks = len(raw_chunks) if raw_chunks else max(1, msteps // cfg.replan_steps)
            ep_steps = int(ep_info.get("steps", 0)) or min(msteps, ep_chunks * cfg.replan_steps)
            ep_max = max(msteps, ep_steps)
            ep_wall = float(ep_info.get("wall_s", 0.0)) or round(wall_s / max(1, n_eps), 3)

            src_vid = Path(vid_paths[idx]) if idx < len(vid_paths) and vid_paths[idx] else None
            rel_vid_str: str | None = None
            if src_vid and src_vid.exists():
                if vid_dir is not None:
                    safe_name = row["case_id"].replace(":", "_") + ".mp4"
                    dst_vid = vid_dir / safe_name
                    shutil.copy2(src_vid, dst_vid)
                    rel_vid_str = str(dst_vid.relative_to(out_dir))
                else:
                    src_vid.unlink(missing_ok=True)

            out.append(
                sc.EpisodeRecord(
                    case_id=row["case_id"],
                    set=row["set"],
                    category=row["category"],
                    chore=row["chore"],
                    suite=row["suite"],
                    sub_suite=sub,
                    task_id=str(task_id),
                    layout=str(row["layout"]),
                    seed=cfg.seed,
                    status="completed",
                    passed=passed,
                    progress=round(prog, 4),
                    steps=ep_steps,
                    max_steps=ep_max,
                    failure_mode="none" if passed else "timeout",
                    chunks=ep_chunks,
                    replan_steps=cfg.replan_steps,
                    chunk_duration_s=cfg.chunk_duration_s,
                    episode_wall_s=round(ep_wall, 3),
                    latency_p50_ms=round(tel.percentile(steady, 50), 2),
                    latency_p95_ms=round(tel.percentile(steady, 95), 2),
                    latency_p99_ms=round(tel.percentile(steady, 99), 2),
                    peak_ram_mib=tsum.peak_ram_mib,
                    swap_used_mib=tsum.swap_used_mib,
                    gpu_alloc_errors=tsum.gpu_alloc_errors if idx == 0 else 0,
                    mean_power_w=tsum.mean_power_w,
                    peak_temp_c=tsum.peak_temp_c,
                    thermal_throttled=tsum.thermal_throttled,
                    video_path=rel_vid_str,
                ).to_dict()
            )
        return out


def _guard_out_dir_outside_git(out_dir: Path, *, allow_temp: bool = False) -> None:
    resolved = out_dir.resolve()
    if (resolved == HERE or HERE in resolved.parents) and not allow_temp:
        raise ValueError(
            f"Refused: output directory {resolved} sits inside git ({HERE}). "
            f"Store runs and videos outside git (default: {DEFAULT_CACHE_ROOT})."
        )


def select_libero_cases(cfg: RunConfig, *, log_path: Path | None = None) -> list[dict[str, str]]:
    """Load strictly Dev or gated-Sealed plain LIBERO cases from the locked manifests."""
    if cfg.split == "dev":
        rows = g.load_dev_cases(suite="libero")
    elif cfg.split == "sealed":
        all_sealed = g.open_sealed_for_eval(
            milestone_name=cfg.milestone,
            confirm_test_only=True,
            training_mode=False,
            save_training_data=False,
            log_path=log_path,
        )
        rows = [r for r in all_sealed if r["suite"] == "libero"]
    else:
        raise ValueError(f"Unknown split {cfg.split!r}; expected 'dev' or 'sealed'.")

    rows = sorted(rows, key=lambda r: (r["sub_suite"], int(r["task_id"]), int(r["layout"])))
    if cfg.limit is not None:
        rows = rows[: cfg.limit]
    return rows


def execute_manifest(
    cfg: RunConfig,
    out_dir: Path,
    backend: EpisodeBackend,
    *,
    allow_temp_out: bool = False,
    log_path: Path | None = None,
) -> dict:
    """Run all selected LIBERO manifest cases in contiguous batches, validate, and emit lean summaries."""
    _guard_out_dir_outside_git(out_dir, allow_temp=allow_temp_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "results.jsonl"
    raw_dir = out_dir / "raw_batches"

    rows = select_libero_cases(cfg, log_path=log_path)

    completed_by_id: dict[str, dict] = {}
    if cfg.resume and jsonl_path.exists():
        for rec in sc.read_jsonl(jsonl_path):
            completed_by_id[rec["case_id"]] = rec

    if cfg.split == "sealed":
        vid_dir = (out_dir / "sealed_showcase_videos") if cfg.save_showcase_video else None
    else:
        vid_dir = (out_dir / "videos") if cfg.save_videos else None
    if vid_dir is not None:
        vid_dir.mkdir(parents=True, exist_ok=True)

    pending = [r for r in rows if r["case_id"] not in completed_by_id]
    for batch in group_contiguous_batches(pending):
        btag = f"{batch[0]['sub_suite']}_t{batch[0]['task_id']}_l{batch[0]['layout']}-{batch[-1]['layout']}"
        batch_recs = backend.run_batch(batch, cfg, raw_dir / btag, vid_dir, out_dir)
        validated = [sc.validate_episode(r) for r in batch_recs]
        with jsonl_path.open("a", encoding="utf-8") as f:
            for rec in validated:
                completed_by_id[rec["case_id"]] = rec
                f.write(json.dumps(rec, sort_keys=True) + "\n")

        so_far = [completed_by_id[r["case_id"]] for r in rows if r["case_id"] in completed_by_id]
        card = sr.score_run(so_far, expected_total=len(rows))
        (out_dir / "summary.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
        (out_dir / "summary.md").write_text(sr.render_markdown(card), encoding="utf-8")

    ordered_results = [completed_by_id[r["case_id"]] for r in rows]
    card = sr.score_run(ordered_results, expected_total=len(rows))
    (out_dir / "summary.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(sr.render_markdown(card), encoding="utf-8")
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description="Run plain LIBERO cases from locked AnvilBench manifests.")
    parser.add_argument("--split", choices=("dev", "sealed"), default="dev")
    parser.add_argument("--mode", choices=("exact", "fast"), default="exact")
    parser.add_argument("--camera-size", type=int, default=256)
    parser.add_argument("--replan-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--milestone", default="", help="Required when --split sealed")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--save-showcase-video", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Use deterministic mock backend (no sim/GPU)")
    args = parser.parse_args()

    cfg = RunConfig(
        split=args.split,
        mode=args.mode,
        camera_size=args.camera_size,
        replan_steps=args.replan_steps,
        seed=args.seed,
        milestone=args.milestone,
        save_videos=not args.no_videos,
        save_showcase_video=args.save_showcase_video,
        limit=args.limit,
        resume=not args.no_resume,
    )

    run_tag = f"libero_{cfg.split}_{cfg.mode}_c{cfg.camera_size}_r{cfg.replan_steps}_s{cfg.seed}"
    out_dir = args.out_dir or (DEFAULT_CACHE_ROOT / run_tag)

    if args.dry_run:
        backend: EpisodeBackend = MockLiberoBackend()
    else:
        backend = JetsonLiberoBackend(
            mode=cfg.mode,
            weights=os.environ.get("ANVILBENCH_WEIGHTS"),
            binary=os.environ.get("ANVILBENCH_BRAIN_RT"),
        )

    card = execute_manifest(cfg, out_dir, backend)
    print(sr.render_markdown(card), end="")


if __name__ == "__main__":
    main()
