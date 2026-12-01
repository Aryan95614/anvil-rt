"""Mandatory per-episode schema and strict validator for the AnvilBench Suite.

Every runner (plain LIBERO, PRO, Plus, outside suites) MUST emit records passing `validate_episode`
and `validate_run`. Missing, NaN, or leaked fields fail loudly rather than silently skewing a score.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

import make_manifest as m
import sealed_guard as g

SCHEMA_VERSION = 1
JETSON_MEM_LIMIT_MIB = 7607.0  # Measured Linux MemTotal on our 8 GB Orin Nano (`free -m`)

VALID_SETS = frozenset(m.HALVES)
VALID_CATEGORIES = frozenset(m.CATEGORIES)
VALID_STATUSES = frozenset({"completed", "crashed", "skipped"})
VALID_FAILURE_MODES = frozenset({"none", "timeout", "wrong_object", "grasp_slip", "crash", "other"})


class SchemaError(ValueError):
    """Raised when an episode or run violates the mandatory AnvilBench metric contract."""


@dataclass(frozen=True)
class EpisodeRecord:
    """One mandatory per-episode log entry written to results.jsonl."""

    # Identity
    case_id: str
    set: str
    category: str
    chore: str
    suite: str
    sub_suite: str
    task_id: str
    layout: str
    seed: int

    # Policy outcome & coverage
    status: str  # completed | crashed | skipped
    passed: bool
    progress: float  # 0.0..1.0 partial task progress
    steps: int
    max_steps: int
    failure_mode: str  # "none" when passed, else timeout|wrong_object|grasp_slip|crash|other

    # Speed & PI throughput inputs
    chunks: int
    replan_steps: int
    chunk_duration_s: float
    episode_wall_s: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float

    # Edge hardware telemetry (mandatory on every episode)
    peak_ram_mib: float
    swap_used_mib: float
    gpu_alloc_errors: int
    mean_power_w: float
    peak_temp_c: float
    thermal_throttled: bool

    # Action fidelity vs full-size stock on identical frames (None only when unpaired)
    action_l1_deg: float | None = None
    action_max_deg: float | None = None

    # Add-on / watchdog detector signals (mandatory when detector_enabled=True)
    detector_enabled: bool = False
    detector_flagged: bool | None = None
    detector_score: float | None = None

    # Optional video path (always outside git; never training data on sealed runs)
    video_path: str | None = None
    schema_version: int = SCHEMA_VERSION
    # True only for MockLiberoBackend (`--dry-run`) rows: sha256-derived placeholders, never a measurement.
    synthetic: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


REQUIRED_KEYS = frozenset(EpisodeRecord.__dataclass_fields__.keys()) - {"synthetic"}


def _is_finite_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check_nonneg(rec: Mapping[str, object], key: str, *, strictly_positive: bool = False) -> float:
    val = rec.get(key)
    if not _is_finite_number(val):
        raise SchemaError(f"Episode {rec.get('case_id')}: '{key}' must be a finite number, got {val!r}")
    fval = float(val)  # type: ignore[arg-type]
    if strictly_positive and fval <= 0.0:
        raise SchemaError(f"Episode {rec.get('case_id')}: '{key}' must be > 0, got {fval}")
    if not strictly_positive and fval < 0.0:
        raise SchemaError(f"Episode {rec.get('case_id')}: '{key}' must be >= 0, got {fval}")
    return fval


def validate_episode(rec: Mapping[str, object]) -> dict:
    """Validate one episode record dict against every mandatory AnvilBench rule."""
    missing = REQUIRED_KEYS - set(rec.keys())
    if missing:
        raise SchemaError(f"Episode {rec.get('case_id')}: missing mandatory fields {sorted(missing)}")

    cid = str(rec["case_id"])
    if not cid:
        raise SchemaError("Episode missing non-empty case_id")
    if rec["set"] not in VALID_SETS:
        raise SchemaError(f"Episode {cid}: invalid set {rec['set']!r}")
    if rec["category"] not in VALID_CATEGORIES:
        raise SchemaError(f"Episode {cid}: invalid category {rec['category']!r}")
    if rec["status"] not in VALID_STATUSES:
        raise SchemaError(f"Episode {cid}: invalid status {rec['status']!r}")
    if not isinstance(rec["passed"], bool):
        raise SchemaError(f"Episode {cid}: 'passed' must be bool")
    if not isinstance(rec["thermal_throttled"], bool):
        raise SchemaError(f"Episode {cid}: 'thermal_throttled' must be bool")
    if not isinstance(rec["detector_enabled"], bool):
        raise SchemaError(f"Episode {cid}: 'detector_enabled' must be bool")

    if rec["status"] != "completed" and rec["passed"]:
        raise SchemaError(f"Episode {cid}: non-completed episode cannot have passed=True")

    fm = rec["failure_mode"]
    if fm not in VALID_FAILURE_MODES:
        raise SchemaError(f"Episode {cid}: invalid failure_mode {fm!r}")
    if rec["passed"] and fm != "none":
        raise SchemaError(f"Episode {cid}: passed episode must have failure_mode='none', got {fm!r}")
    if (not rec["passed"]) and rec["status"] == "completed" and fm == "none":
        raise SchemaError(f"Episode {cid}: failed episode must tag a failure_mode, not 'none'")

    prog = _check_nonneg(rec, "progress")
    if prog > 1.0:
        raise SchemaError(f"Episode {cid}: progress must be in [0, 1], got {prog}")

    steps = _check_nonneg(rec, "steps")
    max_steps = _check_nonneg(rec, "max_steps", strictly_positive=True)
    if steps > max_steps:
        raise SchemaError(f"Episode {cid}: steps ({steps}) > max_steps ({max_steps})")

    _check_nonneg(rec, "chunks")
    _check_nonneg(rec, "replan_steps", strictly_positive=True)
    _check_nonneg(rec, "chunk_duration_s", strictly_positive=True)
    _check_nonneg(rec, "episode_wall_s")

    p50 = _check_nonneg(rec, "latency_p50_ms")
    p95 = _check_nonneg(rec, "latency_p95_ms")
    p99 = _check_nonneg(rec, "latency_p99_ms")
    if not (p50 <= p95 <= p99):
        raise SchemaError(f"Episode {cid}: latency percentiles out of order ({p50}, {p95}, {p99})")

    _check_nonneg(rec, "peak_ram_mib", strictly_positive=True)
    _check_nonneg(rec, "swap_used_mib")
    _check_nonneg(rec, "gpu_alloc_errors")
    _check_nonneg(rec, "mean_power_w")
    _check_nonneg(rec, "peak_temp_c")

    # Action error: both None (unpaired) or both valid finite non-negative with max >= l1
    a_l1, a_max = rec["action_l1_deg"], rec["action_max_deg"]
    if (a_l1 is None) != (a_max is None):
        raise SchemaError(f"Episode {cid}: action_l1_deg and action_max_deg must both be set or both None")
    if a_l1 is not None:
        l1 = _check_nonneg(rec, "action_l1_deg")
        mx = _check_nonneg(rec, "action_max_deg")
        if mx < l1:
            raise SchemaError(f"Episode {cid}: action_max_deg ({mx}) < action_l1_deg ({l1})")

    # Detector fields: mandatory when detector_enabled=True
    if rec["detector_enabled"]:
        if not isinstance(rec["detector_flagged"], bool):
            raise SchemaError(f"Episode {cid}: detector_enabled=True requires bool detector_flagged")
        score = _check_nonneg(rec, "detector_score")
        if score > 1.0:
            raise SchemaError(f"Episode {cid}: detector_score must be in [0, 1], got {score}")

    # Enforce anti-leakage guard on Dev runs
    if rec["set"] == "anvilbench_dev":
        g.assert_not_sealed(
            case_id=cid,
            suite=str(rec["suite"]),
            sub_suite=str(rec["sub_suite"]),
            task_id=str(rec["task_id"]),
            layout=str(rec["layout"]),
            context="anvilbench_dev_result",
        )

    return dict(rec)


def validate_run(records: Iterable[Mapping[str, object]], *, expected_set: str | None = None) -> list[dict]:
    """Validate an entire run's episode list: unique case_ids, consistent set, all fields valid."""
    out: list[dict] = []
    seen_ids: set[str] = set()
    sets_seen: set[str] = set()
    for raw in records:
        rec = validate_episode(raw)
        cid = rec["case_id"]
        if cid in seen_ids:
            raise SchemaError(f"Duplicate case_id in run: {cid}")
        seen_ids.add(cid)
        sets_seen.add(rec["set"])
        if expected_set is not None and rec["set"] != expected_set:
            raise SchemaError(f"Episode {cid} has set={rec['set']!r}, expected {expected_set!r}")
        out.append(rec)
    if len(sets_seen) > 1:
        raise SchemaError(f"Run mixes Dev and Sealed sets ({sorted(sets_seen)}) — strictly forbidden.")
    return out


def write_jsonl(path: Path, records: Iterable[EpisodeRecord | Mapping[str, object]]) -> int:
    """Validate and write episode records to a JSONL file."""
    dicts = [r.to_dict() if isinstance(r, EpisodeRecord) else r for r in records]
    validated = validate_run(dicts)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in validated:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    return len(validated)


def read_jsonl(path: Path, *, expected_set: str | None = None) -> list[dict]:
    """Read and strictly validate an episode JSONL log."""
    raw = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return validate_run(raw, expected_set=expected_set)
