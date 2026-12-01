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
    "stock": {
        "weights": "",
        "binary": "",
        "dtype": "bf16",
        "env": {"ANVILBENCH_STOCK_MODE": "1"},
    },
}

# Inline launcher hooking LiberoEnv.__init__/reset/step and either:
#   - stock mode (ANVILBENCH_STOCK_MODE=1): standalone lerobot_eval.eval_main() with generic
#     PreTrainedPolicy timing (no brain_ref dependency on clean cloud boxes), or
#   - brain-rt mode (exact/fast): brain_ref.libero_eval.BrainRt.sample.
_TIMED_LAUNCHER = r"""
import json, os, pathlib, re, sys, time
import torch
try:
    from lerobot.envs.libero import LiberoEnv
except ImportError:
    from lerobot.sim.integrations.libero import LiberoEnv

if os.environ.get("ANVILBENCH_PRO_ROOT") and os.environ.get("ANVILBENCH_PRO_CHANGE"):
    _pro_root = pathlib.Path(os.environ["ANVILBENCH_PRO_ROOT"])
    _pro_change = os.environ["ANVILBENCH_PRO_CHANGE"]
    _orig_init = LiberoEnv.__init__

    def _pro_init(self, task_suite, task_id, task_suite_name, *a, **kw):
        _orig_init(self, task_suite, task_id, task_suite_name, *a, **kw)
        task = task_suite.get_task(task_id)
        folder = f"{task_suite_name}_{_pro_change}"
        bddl_path = _pro_root / "bddl_files" / folder / task.bddl_file
        init_path = _pro_root / "init_files" / folder / task.init_states_file
        self._task_bddl_file = str(bddl_path)
        self._init_states = torch.load(init_path, weights_only=False)
        m = re.search(r"\(:language\s+([^)]+)\)", bddl_path.read_text(encoding="utf-8"))
        if m:
            self.task_description = m.group(1).strip()

    LiberoEnv.__init__ = _pro_init

episodes = []

def _current():
    if not episodes:
        episodes.append({"task_id": -1, "chunks_ms": [], "steps": 0, "t_start": time.perf_counter(), "wall_s": 0.0})
    return episodes[-1]

orig_reset = LiberoEnv.reset
orig_step = LiberoEnv.step

def timed_reset(self, *a, **kw):
    now = time.perf_counter()
    if episodes and episodes[-1]["wall_s"] == 0.0:
        episodes[-1]["wall_s"] = round(now - episodes[-1]["t_start"], 3)
    res = orig_reset(self, *a, **kw)
    episodes.append({
        "task_id": int(getattr(self, "task_id", -1)),
        "chunks_ms": [],
        "steps": 0,
        "t_start": time.perf_counter(),
        "wall_s": 0.0,
    })
    return res

def timed_step(self, *a, **kw):
    res = orig_step(self, *a, **kw)
    _current()["steps"] += 1
    return res

LiberoEnv.reset = timed_reset
LiberoEnv.step = timed_step

_stock_mode = os.environ.get("ANVILBENCH_STOCK_MODE") == "1"
if _stock_mode:
    # Standalone cloud-safe stock mode: zero dependency on brain_ref.libero_eval.
    _tok_file = pathlib.Path.home() / ".cache" / "brain" / "tokenizer" / "tokenizer.json"
    if _tok_file.exists():
        try:
            from transformers import PreTrainedTokenizerFast
            import lerobot.processor.tokenizer_processor as _tp
            _orig_tok_fp = _tp.AutoTokenizer.from_pretrained
            def _local_tok_fp(name, *a, **kw):
                if name != "google/paligemma-3b-pt-224":
                    return _orig_tok_fp(name, *a, **kw)
                return PreTrainedTokenizerFast(
                    tokenizer_file=str(_tok_file), bos_token="<bos>", eos_token="<eos>",
                    pad_token="<pad>", unk_token="<unk>", mask_token="<mask>",
                )
            _tp.AutoTokenizer.from_pretrained = _local_tok_fp
        except Exception:
            pass

    _init_offset = int(os.environ.get("BRAIN_LIBERO_INIT_OFFSET", "0"))
    if _init_offset:
        _pre_off_init = LiberoEnv.__init__
        def _offset_init(self, *a, **kw):
            _pre_off_init(self, *a, **kw)
            self.init_state_id += _init_offset
        LiberoEnv.__init__ = _offset_init

    import lerobot.scripts.lerobot_eval as _le_eval
    _orig_make_policy = _le_eval.make_policy

    def _timed_make_policy(*a, **kw):
        policy = _orig_make_policy(*a, **kw)
        _pac_hits = [0]

        if hasattr(policy, "predict_action_chunk"):
            _orig_pac = policy.predict_action_chunk
            def _timed_pac(*pa, **pkw):
                _pac_hits[0] += 1
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = _orig_pac(*pa, **pkw)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                _current()["chunks_ms"].append(round((time.perf_counter() - t0) * 1000.0, 3))
                return out
            policy.predict_action_chunk = _timed_pac

        if hasattr(policy, "select_action"):
            _orig_sa = policy.select_action
            def _timed_sa(*pa, **pkw):
                q = getattr(policy, "_action_queue", None)
                q_empty = (q is None) or (len(q) == 0)
                before_hits = _pac_hits[0]
                if q_empty and torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = _orig_sa(*pa, **pkw)
                if q_empty and _pac_hits[0] == before_hits:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    _current()["chunks_ms"].append(round((time.perf_counter() - t0) * 1000.0, 3))
                return out
            policy.select_action = _timed_sa

        return policy

    _le_eval.make_policy = _timed_make_policy
else:
    import brain_ref.libero_eval as le
    orig_sample = le.BrainRt.sample

    def timed_sample(self, *a, **kw):
        t0 = time.perf_counter()
        out = orig_sample(self, *a, **kw)
        _current()["chunks_ms"].append(round((time.perf_counter() - t0) * 1000.0, 3))
        return out

    le.BrainRt.sample = timed_sample

timing_out = os.environ["ANVILBENCH_TIMING_JSON"]
try:
    if _stock_mode:
        sys.argv = [sys.argv[0], *[a for a in sys.argv[1:] if a != "--"]]
        if hasattr(_le_eval, "main"):
            _le_eval.main()
        else:
            _le_eval.eval_main()
    else:
        le.main()
finally:
    now = time.perf_counter()
    if episodes and episodes[-1]["wall_s"] == 0.0:
        episodes[-1]["wall_s"] = round(now - episodes[-1]["t_start"], 3)
    clean = [
        {"task_id": e["task_id"], "chunks_ms": e["chunks_ms"], "steps": e["steps"], "wall_s": e["wall_s"]}
        for e in episodes
        if e["steps"] > 0 or e["chunks_ms"]
    ]
    with open(timing_out, "w", encoding="utf-8") as f:
        json.dump({"episodes": clean}, f)
"""


LIBERO_FAMILY_SUITES: tuple[str, ...] = ("libero", "libero_pro", "libero_plus")


@dataclass(frozen=True)
class RunConfig:
    split: str = "dev"  # "dev" | "sealed"
    mode: str = "exact"  # "exact" | "fast"
    suites: tuple[str, ...] = ("libero",)
    camera_size: int = 256
    replan_steps: int = 10
    seed: int = 1000
    chunk_duration_s: float = 0.5
    milestone: str = ""
    save_videos: bool = True
    save_showcase_video: bool = False
    limit: int | None = None
    resume: bool = True
    max_tasks_per_batch: int = 10


class EpisodeBackend(Protocol):
    """Pluggable backend executing a batch of manifest rows sharing one (suite, sub_suite, env config)."""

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


def group_contiguous_batches(
    rows: list[dict[str, str]],
    *,
    max_tasks_per_batch: int = 10,
) -> list[list[dict[str, str]]]:
    """Group manifest rows into efficient Jetson batches (1 brain-rt load per batch).

    - Plain `libero`: contiguous layouts of one `(sub_suite, task_id)` -> 1 task x N layouts.
    - `libero_pro`: up to `max_tasks_per_batch` distinct tasks sharing `(sub_suite, change, layout)` -> N tasks x 1 layout.
    - `libero_plus`: up to `max_tasks_per_batch` distinct tasks sharing `(sub_suite, layout)` -> N tasks x 1 layout.
    """
    batches: list[list[dict[str, str]]] = []
    for row in rows:
        suite = row["suite"]
        if suite == "libero":
            if (
                batches
                and batches[-1][0]["suite"] == "libero"
                and batches[-1][-1]["sub_suite"] == row["sub_suite"]
                and batches[-1][-1]["task_id"] == row["task_id"]
                and int(row["layout"]) == int(batches[-1][-1]["layout"]) + 1
            ):
                batches[-1].append(row)
            else:
                batches.append([row])
        elif suite == "libero_pro":
            if (
                batches
                and batches[-1][0]["suite"] == "libero_pro"
                and batches[-1][0]["sub_suite"] == row["sub_suite"]
                and batches[-1][0]["change"] == row["change"]
                and batches[-1][0]["layout"] == row["layout"]
                and len(batches[-1]) < max_tasks_per_batch
                and all(r["task_id"] != row["task_id"] for r in batches[-1])
            ):
                batches[-1].append(row)
            else:
                batches.append([row])
        elif suite == "libero_plus":
            if (
                batches
                and batches[-1][0]["suite"] == "libero_plus"
                and batches[-1][0]["sub_suite"] == row["sub_suite"]
                and batches[-1][0]["layout"] == row["layout"]
                and len(batches[-1]) < max_tasks_per_batch
                and all(r["task_id"] != row["task_id"] for r in batches[-1])
            ):
                batches[-1].append(row)
            else:
                batches.append([row])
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
            synthetic=True,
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
    """Live Jetson backend invoking `brain_ref.libero_eval` + `lerobot-eval` for LIBERO, LIBERO-PRO, and LIBERO-Plus."""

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
        pro_root: str = "~/.cache/brain/anvilbench/suites/libero_pro",
        pro_repo: str = "~/.cache/brain/anvilbench/suites/libero_pro_repo",
        pro_cfg: str = "~/.cache/brain/anvilbench/suites/libero_pro_cfg",
        plus_repo: str = "~/meta/LIBERO-plus",
        plus_cfg: str = "~/meta/libero_cfg",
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
        self.pro_root = str(Path(pro_root).expanduser())
        self.pro_repo = str(Path(pro_repo).expanduser())
        self.pro_cfg = str(Path(pro_cfg).expanduser())
        self.plus_repo = str(Path(plus_repo).expanduser())
        self.plus_cfg = str(Path(plus_cfg).expanduser())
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

    def _build_env_and_type(self, batch_rows: list[dict[str, str]], offset: int, timing_json: Path) -> tuple[dict[str, str], str]:
        suite = batch_rows[0]["suite"]
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("BRAIN_") and not k.startswith("ANVILBENCH_PRO_") and k != "LIBERO_CONFIG_PATH"
        }
        py_paths = [p for p in (self.py310shim, self.brain_py_src) if p and os.path.isdir(p)]
        env_type = "libero"
        if suite == "libero_pro":
            py_paths.insert(0, self.pro_repo)
            env["LIBERO_CONFIG_PATH"] = self.pro_cfg
            env["ANVILBENCH_PRO_ROOT"] = self.pro_root
            env["ANVILBENCH_PRO_CHANGE"] = batch_rows[0]["change"]
        elif suite == "libero_plus":
            py_paths.insert(0, self.plus_repo)
            env["LIBERO_CONFIG_PATH"] = self.plus_cfg
            env_type = "libero_plus"
        env.update(
            {
                "MUJOCO_GL": os.environ.get("ANVILBENCH_MUJOCO_GL", "egl"),
                "PYOPENGL_PLATFORM": os.environ.get("ANVILBENCH_MUJOCO_GL", "egl"),
                "PYTHONPATH": ":".join(p for p in py_paths if p),
                "TOKENIZERS_PARALLELISM": "false",
                "BRAIN_LIBERO_INIT_OFFSET": str(offset),
                "ANVILBENCH_TIMING_JSON": str(timing_json),
            }
        )
        env.update(self.extra_env)
        return env, env_type

    def run_batch(
        self,
        batch_rows: list[dict[str, str]],
        cfg: RunConfig,
        batch_dir: Path,
        vid_dir: Path | None,
        out_dir: Path,
        *,
        _allow_split_retry: bool = True,
    ) -> list[dict]:
        suite = batch_rows[0]["suite"]
        sub = batch_rows[0]["sub_suite"]
        unique_tids = list(dict.fromkeys(int(r["task_id"]) for r in batch_rows))
        is_multi_task = len(unique_tids) > 1
        offset = int(batch_rows[0]["layout"])
        n_eps = 1 if is_multi_task else len(batch_rows)
        msteps = max_steps_for(sub)

        if batch_dir.exists():
            shutil.rmtree(batch_dir)
        batch_dir.mkdir(parents=True, exist_ok=True)
        timing_json = batch_dir / "chunk_latencies.json"
        log_file = batch_dir / "batch.log"

        self._drop_page_caches()
        env, env_type = self._build_env_and_type(batch_rows, offset, timing_json)
        tids_arg = ",".join(str(t) for t in unique_tids)

        if self.mode == "stock":
            cmd = [
                self.python_bin,
                "-c",
                _TIMED_LAUNCHER,
                "--",
                f"--policy.path={self.policy_path}",
                "--policy.device=cuda",
                "--policy.compile_model=false",
                f"--policy.n_action_steps={cfg.replan_steps}",
                f"--env.type={env_type}",
                f"--env.task={sub}",
                f"--env.task_ids=[{tids_arg}]",
                f"--env.observation_height={cfg.camera_size}",
                f"--env.observation_width={cfg.camera_size}",
                f"--eval.n_episodes={n_eps}",
                "--eval.batch_size=1",
                f"--seed={cfg.seed}",
                f"--output_dir={batch_dir}",
            ]
        else:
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
                f"--env.type={env_type}",
                f"--env.task={sub}",
                f"--env.task_ids=[{tids_arg}]",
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

        eval_info_p = batch_dir / "eval_info.json"
        if proc.returncode != 0 or not eval_info_p.exists():
            if _allow_split_retry and len(batch_rows) > 1:
                recovered: list[dict] = []
                for idx, single in enumerate(batch_rows):
                    recovered.extend(
                        self.run_batch(
                            [single],
                            cfg,
                            batch_dir / f"retry_{idx}",
                            vid_dir,
                            out_dir,
                            _allow_split_retry=False,
                        )
                    )
                return recovered
            return [
                sc.EpisodeRecord(
                    case_id=row["case_id"],
                    set=row["set"],
                    category=row["category"],
                    chore=row["chore"],
                    suite=suite,
                    sub_suite=sub,
                    task_id=str(row["task_id"]),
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
                    episode_wall_s=round(wall_s / max(1, len(batch_rows)), 3),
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

        ep_timings: list[dict] = []
        if timing_json.exists():
            try:
                ep_timings = list(json.loads(timing_json.read_text(encoding="utf-8")).get("episodes", []))
            except Exception:
                ep_timings = []

        eval_info = json.loads(eval_info_p.read_text(encoding="utf-8"))
        metrics_by_task = {int(entry["task_id"]): entry["metrics"] for entry in eval_info.get("per_task", [])}
        timings_by_task: dict[int, list[dict]] = {}
        for item in ep_timings:
            timings_by_task.setdefault(int(item.get("task_id", -1)), []).append(item)

        seen_per_task: dict[int, int] = {}
        out: list[dict] = []
        for global_idx, row in enumerate(batch_rows):
            tid = int(row["task_id"])
            ep_idx = seen_per_task.get(tid, 0)
            seen_per_task[tid] = ep_idx + 1

            metrics = metrics_by_task.get(tid, {})
            successes = metrics.get("successes", [])
            sum_rewards = metrics.get("sum_rewards", [])
            vid_paths = metrics.get("video_paths", [])

            passed = bool(successes[ep_idx]) if ep_idx < len(successes) else False
            prog = float(sum_rewards[ep_idx]) if ep_idx < len(sum_rewards) else (1.0 if passed else 0.0)
            prog = max(0.0, min(1.0, prog))

            t_list = timings_by_task.get(tid) or ep_timings
            ep_info = t_list[ep_idx] if ep_idx < len(t_list) else (ep_timings[global_idx] if global_idx < len(ep_timings) else {})
            raw_chunks = [float(x) for x in ep_info.get("chunks_ms", [])]
            steady = steady_state_latencies(raw_chunks, is_first_episode_in_batch=(global_idx == 0))
            ep_chunks = len(raw_chunks) if raw_chunks else max(1, msteps // cfg.replan_steps)
            ep_steps = int(ep_info.get("steps", 0)) or min(msteps, ep_chunks * cfg.replan_steps)
            ep_max = max(msteps, ep_steps)
            ep_wall = float(ep_info.get("wall_s", 0.0)) or round(wall_s / max(1, len(batch_rows)), 3)

            src_vid = Path(vid_paths[ep_idx]) if ep_idx < len(vid_paths) and vid_paths[ep_idx] else None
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
                    suite=suite,
                    sub_suite=sub,
                    task_id=str(tid),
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
                    gpu_alloc_errors=tsum.gpu_alloc_errors if global_idx == 0 else 0,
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


def parse_suites_arg(raw: str) -> tuple[str, ...]:
    if raw.strip().lower() == "all":
        return LIBERO_FAMILY_SUITES
    parts = tuple(s.strip() for s in raw.split(",") if s.strip())
    for s in parts:
        if s not in LIBERO_FAMILY_SUITES:
            raise ValueError(f"Unsupported suite {s!r}; expected subset of {LIBERO_FAMILY_SUITES} or 'all'.")
    if not parts:
        raise ValueError("At least one suite must be selected.")
    return parts


def _sort_key_for_batching(row: dict[str, str]) -> tuple:
    suite = row["suite"]
    s_rank = LIBERO_FAMILY_SUITES.index(suite) if suite in LIBERO_FAMILY_SUITES else 99
    if suite == "libero":
        return (s_rank, row["sub_suite"], int(row["task_id"]), int(row["layout"]))
    if suite == "libero_pro":
        return (s_rank, row["sub_suite"], row["change"], int(row["layout"]), int(row["task_id"]))
    return (s_rank, row["sub_suite"], int(row["layout"]), int(row["task_id"]))


def select_libero_cases(cfg: RunConfig, *, log_path: Path | None = None) -> list[dict[str, str]]:
    """Load strictly Dev or gated-Sealed LIBERO-family cases from the locked manifests."""
    wanted = set(cfg.suites)
    if cfg.split == "dev":
        all_rows = g.load_dev_cases()
    elif cfg.split == "sealed":
        all_rows = g.open_sealed_for_eval(
            milestone_name=cfg.milestone,
            confirm_test_only=True,
            training_mode=False,
            save_training_data=False,
            log_path=log_path,
        )
    else:
        raise ValueError(f"Unknown split {cfg.split!r}; expected 'dev' or 'sealed'.")

    rows = [r for r in all_rows if r["suite"] in wanted and r["status"] == "picked"]
    rows = sorted(rows, key=_sort_key_for_batching)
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
    """Run all selected LIBERO-family manifest cases in batches, validate, and emit lean summaries."""
    _guard_out_dir_outside_git(out_dir, allow_temp=allow_temp_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "results.jsonl"
    raw_dir = out_dir / "raw_batches"

    rows = select_libero_cases(cfg, log_path=log_path)

    completed_by_id: dict[str, dict] = {}
    if cfg.resume and jsonl_path.exists():
        want_synth = isinstance(backend, MockLiberoBackend)
        prior = sc.read_jsonl(jsonl_path)
        for rec in prior:
            if bool(rec.get("synthetic", False)) != want_synth:
                raise ValueError(
                    f"Refused: {jsonl_path} mixes --dry-run mock rows with measured rows "
                    f"(case {rec['case_id']}). Use a fresh --out-dir or --no-resume."
                )
        # Only finished rollouts count as done; crashed/skipped rows are retried on resume.
        keep = [rec for rec in prior if rec.get("status") == "completed"]
        if len(keep) != len(prior):
            sc.write_jsonl(jsonl_path, keep)
        completed_by_id = {rec["case_id"]: rec for rec in keep}

    if cfg.split == "sealed":
        vid_dir = (out_dir / "sealed_showcase_videos") if cfg.save_showcase_video else None
    else:
        vid_dir = (out_dir / "videos") if cfg.save_videos else None
    if vid_dir is not None:
        vid_dir.mkdir(parents=True, exist_ok=True)

    pending = [r for r in rows if r["case_id"] not in completed_by_id]
    batches = group_contiguous_batches(pending, max_tasks_per_batch=cfg.max_tasks_per_batch)
    for b_idx, batch in enumerate(batches):
        first = batch[0]
        change_slug = first["change"].lower().replace(" ", "_")
        btag = f"{b_idx:03d}_{first['suite']}_{first['sub_suite']}_{change_slug}_t{first['task_id']}_l{first['layout']}_n{len(batch)}"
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

    ordered_results = [completed_by_id[r["case_id"]] for r in rows if r["case_id"] in completed_by_id]
    card = sr.score_run(ordered_results, expected_total=len(rows))
    (out_dir / "summary.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(sr.render_markdown(card), encoding="utf-8")
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LIBERO-family cases (LIBERO, PRO, Plus) from locked AnvilBench manifests.")
    parser.add_argument("--split", choices=("dev", "sealed"), default="dev")
    parser.add_argument("--mode", choices=("exact", "fast", "stock"), default="exact")
    parser.add_argument("--policy-path", default=os.environ.get("ANVILBENCH_POLICY_PATH", "lerobot/pi05_libero_finetuned"), help="HuggingFace repo or local dir for --policy.path (used in stock/lerobot-eval mode)")
    parser.add_argument("--suites", default="libero", help="Comma-separated subset of libero,libero_pro,libero_plus or 'all'")
    parser.add_argument("--camera-size", type=int, default=256)
    parser.add_argument("--replan-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tasks-per-batch", type=int, default=10)
    parser.add_argument("--milestone", default="", help="Required when --split sealed")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--save-showcase-video", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Use deterministic mock backend (no sim/GPU)")
    args = parser.parse_args()

    suites = parse_suites_arg(args.suites)
    cfg = RunConfig(
        split=args.split,
        mode=args.mode,
        suites=suites,
        camera_size=args.camera_size,
        replan_steps=args.replan_steps,
        seed=args.seed,
        milestone=args.milestone,
        save_videos=not args.no_videos,
        save_showcase_video=args.save_showcase_video,
        limit=args.limit,
        resume=not args.no_resume,
        max_tasks_per_batch=args.max_tasks_per_batch,
    )

    suite_tag = "libero_family" if len(suites) > 1 else suites[0]
    run_tag = f"{suite_tag}_{cfg.split}_{cfg.mode}_c{cfg.camera_size}_r{cfg.replan_steps}_s{cfg.seed}"
    out_dir = args.out_dir or (DEFAULT_CACHE_ROOT / (run_tag + ("_DRYRUN" if args.dry_run else "")))

    if args.dry_run:
        backend: EpisodeBackend = MockLiberoBackend()
    else:
        backend = JetsonLiberoBackend(
            mode=cfg.mode,
            policy_path=args.policy_path,
            python_bin=os.environ.get("ANVILBENCH_PYTHON", "~/brain-venv/bin/python"),
            py310shim=os.environ.get("ANVILBENCH_PY310SHIM", "~/py310shim"),
            brain_py_src=os.environ.get("ANVILBENCH_BRAIN_PY_SRC", "~/brain-py/src"),
            weights=os.environ.get("ANVILBENCH_WEIGHTS"),
            binary=os.environ.get("ANVILBENCH_BRAIN_RT"),
            drop_caches=(cfg.mode != "stock"),
            pro_root=os.environ.get("ANVILBENCH_PRO_ROOT", "~/.cache/brain/anvilbench/suites/libero_pro"),
            pro_repo=os.environ.get("ANVILBENCH_PRO_REPO", "~/.cache/brain/anvilbench/suites/libero_pro_repo"),
            pro_cfg=os.environ.get("ANVILBENCH_PRO_CFG", "~/.cache/brain/anvilbench/suites/libero_pro_cfg"),
            plus_repo=os.environ.get("ANVILBENCH_PLUS_REPO", "~/meta/LIBERO-plus"),
            plus_cfg=os.environ.get("ANVILBENCH_PLUS_CFG", "~/meta/libero_cfg"),
        )

    card = execute_manifest(cfg, out_dir, backend)
    print(sr.render_markdown(card), end="")


if __name__ == "__main__":
    main()
