"""Manifest-driven plain LIBERO runner for the AnvilBench Suite.

Guarantees enforced in code:
1. Reads ONLY `dev_manifest.csv` by default (`--split dev`).
2. Opening sealed cases (`--split sealed`) goes exclusively through `sealed_guard.open_sealed_for_eval()`
   (requires `--milestone`, `ANVILBENCH_ALLOW_SEALED_EVAL=1`, intact SHA-256, and logs to `SCORING_LOG.md`).
3. Selects exact `layout` indices from the manifest — never wastes episodes on earlier layouts.
4. Captures background Jetson telemetry (`tegrastats`, RAM, swap, power, temp, GPU error-12),
   validates every episode through `schema.validate_episode()`, writes `results.jsonl`, `summary.json`,
   `summary.md`, and `report.html`, and keeps heavy runs/videos strictly outside git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import schema as sc
import scorer as sr
import sealed_guard as g
import telemetry as tel
import viewer as vw

HERE = Path(__file__).resolve().parent
DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "brain" / "anvilbench" / "runs"

JETSON_MODE_PRESETS = {
    "exact": {
        "weights": "~/pi05-libero-w8t",
        "binary": "~/brain-rt-src/target/release/brain-rt",
        "dtype": "bf16",
        "denoise_steps": 10,
    },
    "fast": {
        "weights": "~/pi05-libero-w8t-rotmix2",
        "binary": "~/prs/bin/brain-rt.stack3",
        "dtype": "bf16",
        "denoise_steps": 5,
    },
}


@dataclass(frozen=True)
class RunConfig:
    split: str = "dev"  # "dev" | "sealed"
    mode: str = "exact"  # "exact" | "fast"
    camera_size: int = 256
    replan_steps: int = 10
    seed: int = 1000
    max_steps: int = 220
    chunk_duration_s: float = 0.5
    milestone: str = ""
    save_videos: bool = True
    save_showcase_video: bool = False
    limit: int | None = None
    resume: bool = True


class EpisodeBackend(Protocol):
    """Pluggable execution backend for one manifest case."""

    def run_case(self, row: dict[str, str], cfg: RunConfig, video_out: Path | None) -> dict:
        ...


class MockLiberoBackend:
    """Deterministic offline backend for `--dry-run` and CI/unit tests (zero sim/GPU)."""

    def run_case(self, row: dict[str, str], cfg: RunConfig, video_out: Path | None) -> dict:
        digest = int(hashlib.sha256(f"{row['case_id']}:{cfg.mode}:{cfg.seed}".encode()).hexdigest()[:8], 16)
        passed = (digest % 5) != 0  # deterministic 80% pass rate for mock verification
        base_ms = 323.8 if cfg.mode == "fast" else 395.5
        p50 = round(base_ms + (digest % 17), 2)
        p95 = round(p50 + 18.0, 2)
        p99 = round(p95 + 12.0, 2)
        steps = 80 + (digest % 90) if passed else cfg.max_steps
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
            max_steps=cfg.max_steps,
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
            video_path=str(video_out) if video_out is not None else None,
        ).to_dict()


class LiberoLiveBackend:
    """Live LIBERO + brain-rt backend executing the exact `layout` index from the manifest.

    Imports LIBERO / torch / brain_ref lazily so offline tests run without simulator dependencies.
    """

    def __init__(self, *, weights: str, binary: str, device: str = "cuda", dtype: str = "bf16"):
        self.weights = str(Path(weights).expanduser())
        self.binary = str(Path(binary).expanduser())
        self.device = device
        self.dtype = dtype

    def run_case(self, row: dict[str, str], cfg: RunConfig, video_out: Path | None) -> dict:
        try:
            from libero.libero import benchmark as libero_bench  # type: ignore[import-not-found]
            from libero.libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]
            from brain_ref import libero_eval  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Live LIBERO backend requires the Jetson/sim venv with `libero` and `brain_ref` installed. "
                "Use --dry-run on a dev laptop without LIBERO."
            ) from exc

        sub = row["sub_suite"]
        task_id = int(row["task_id"])
        layout = int(row["layout"])

        suite_cls = libero_bench.get_benchmark_dict()[sub]
        suite = suite_cls()
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        if layout >= len(init_states):
            raise RuntimeError(f"Layout {layout} out of range for {sub} task {task_id} (len={len(init_states)})")

        bddl = suite.get_task_bddl_file_path(task_id)
        env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=cfg.camera_size,
            camera_widths=cfg.camera_size,
        )
        t_start = time.perf_counter()
        latencies_ms: list[float] = []
        stderr_capture = ""
        passed = False
        steps = 0
        chunks = 0
        status = "completed"
        failure_mode = "none"

        with tel.TelemetrySampler() as sampler:
            try:
                env.seed(cfg.seed)
                env.reset()
                obs = env.set_init_state(init_states[layout])
                # Delegate policy step loop to brain_ref helper when available
                if not hasattr(libero_eval, "run_manifest_episode"):
                    raise RuntimeError(
                        "brain_ref.libero_eval.run_manifest_episode hook is not installed in this venv yet."
                    )
                res = libero_eval.run_manifest_episode(
                    env=env,
                    obs=obs,
                    language=task.language,
                    weights=self.weights,
                    binary=self.binary,
                    device=self.device,
                    dtype=self.dtype,
                    replan_steps=cfg.replan_steps,
                    max_steps=cfg.max_steps,
                    video_out=str(video_out) if video_out is not None else None,
                )
                passed = bool(res["passed"])
                steps = int(res["steps"])
                chunks = int(res["chunks"])
                latencies_ms = [float(x) for x in res["latencies_ms"]]
                stderr_capture = str(res.get("stderr", ""))
                failure_mode = "none" if passed else str(res.get("failure_mode", "timeout"))
            except Exception:
                status = "crashed"
                passed = False
                failure_mode = "crash"
                raise
            finally:
                env.close()
                tsum = sampler.stop(gpu_log_text=stderr_capture)

        wall_s = round(time.perf_counter() - t_start, 3)
        return sc.EpisodeRecord(
            case_id=row["case_id"],
            set=row["set"],
            category=row["category"],
            chore=row["chore"],
            suite=row["suite"],
            sub_suite=sub,
            task_id=str(task_id),
            layout=str(layout),
            seed=cfg.seed,
            status=status,
            passed=passed,
            progress=1.0 if passed else 0.0,
            steps=steps,
            max_steps=cfg.max_steps,
            failure_mode=failure_mode,
            chunks=chunks,
            replan_steps=cfg.replan_steps,
            chunk_duration_s=cfg.chunk_duration_s,
            episode_wall_s=wall_s,
            latency_p50_ms=round(tel.percentile(latencies_ms, 50), 2),
            latency_p95_ms=round(tel.percentile(latencies_ms, 95), 2),
            latency_p99_ms=round(tel.percentile(latencies_ms, 99), 2),
            peak_ram_mib=tsum.peak_ram_mib,
            swap_used_mib=tsum.swap_used_mib,
            gpu_alloc_errors=tsum.gpu_alloc_errors,
            mean_power_w=tsum.mean_power_w,
            peak_temp_c=tsum.peak_temp_c,
            thermal_throttled=tsum.thermal_throttled,
            video_path=str(video_out) if video_out is not None else None,
        ).to_dict()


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
    """Run all selected LIBERO manifest cases, validate every record, score, and build report.html."""
    _guard_out_dir_outside_git(out_dir, allow_temp=allow_temp_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "results.jsonl"

    rows = select_libero_cases(cfg, log_path=log_path)

    completed_by_id: dict[str, dict] = {}
    if cfg.resume and jsonl_path.exists():
        for rec in sc.read_jsonl(jsonl_path):
            completed_by_id[rec["case_id"]] = rec

    # Video policy: Dev saves freely; Sealed disables videos unless explicit showcase folder requested
    if cfg.split == "sealed":
        vid_dir = (out_dir / "sealed_showcase_videos") if cfg.save_showcase_video else None
    else:
        vid_dir = (out_dir / "videos") if cfg.save_videos else None
    if vid_dir is not None:
        vid_dir.mkdir(parents=True, exist_ok=True)

    ordered_results: list[dict] = []
    for row in rows:
        cid = row["case_id"]
        if cid in completed_by_id:
            ordered_results.append(completed_by_id[cid])
            continue

        safe_name = cid.replace(":", "_") + ".mp4"
        video_out = (vid_dir / safe_name) if vid_dir is not None else None
        rec = sc.validate_episode(backend.run_case(row, cfg, video_out))
        completed_by_id[cid] = rec
        ordered_results.append(rec)

        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    card = sr.score_run(ordered_results, expected_total=len(rows))
    (out_dir / "summary.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(sr.render_markdown(card), encoding="utf-8")
    vw.build_report_html(
        card,
        ordered_results,
        out_dir / "report.html",
        title=f"AnvilBench LIBERO ({cfg.split} · {cfg.mode})",
    )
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
        preset = JETSON_MODE_PRESETS[cfg.mode]
        backend = LiberoLiveBackend(
            weights=os.environ.get("ANVILBENCH_WEIGHTS", str(preset["weights"])),
            binary=os.environ.get("ANVILBENCH_BRAIN_RT", str(preset["binary"])),
            dtype=str(preset["dtype"]),
        )

    card = execute_manifest(cfg, out_dir, backend)
    print(sr.render_markdown(card), end="")


if __name__ == "__main__":
    main()
