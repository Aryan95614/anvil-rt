"""Anti-leakage guard and official manifest loader for the AnvilBench Suite.

Rules enforced in code:
1. Training, data collection, and daily dev scripts MUST only call `load_dev_cases()` and check
   inputs through `assert_not_sealed()` / `guard_training_records()`.
2. The 1,000 sealed AnvilBench cases live in read-only `.sealed/anvilbench_sealed.csv` and can
   NEVER be opened in training mode or with training-data dumping enabled.
3. Opening sealed cases for a milestone evaluation requires:
   - explicit `confirm_test_only=True`
   - explicit non-empty `milestone_name`
   - explicit `training_mode=False` and `save_training_data=False`
   - environment opt-in `ANVILBENCH_ALLOW_SEALED_EVAL=1`
   - intact SHA-256 hash against `manifest.sha256`
   Every sealed eval access appends an audit entry to `SCORING_LOG.md`.
"""

from __future__ import annotations

import csv
import hashlib
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping

HERE = Path(__file__).parent
DEV_PATH = HERE / "dev_manifest.csv"
SEALED_PATH = HERE / ".sealed" / "anvilbench_sealed.csv"
SHA_PATH = HERE / "manifest.sha256"
SCORING_LOG_PATH = HERE / "SCORING_LOG.md"

SEALED_ENV_VAR = "ANVILBENCH_ALLOW_SEALED_EVAL"

# Static forbidden ranges (matches TEST-PLAN-2000.md §4 — blocks sealed layouts even before reading CSV)
SEALED_LIBERO_10_TASKS = frozenset({1, 2, 4, 5, 6, 8})
SEALED_PRO_LAYOUTS = frozenset({2, 3})


class SealedLeakError(RuntimeError):
    """Raised whenever code attempts to train on, tune on, or unsafely access sealed AnvilBench cases."""


def _expected_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in SHA_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, label = line.split(None, 1)
        out[label.strip()] = digest
    return out


def verify_manifest_hashes() -> dict[str, str]:
    """Verify both Dev and Sealed manifests on disk match manifest.sha256 exactly."""
    expected = _expected_hashes()
    dev_bytes = DEV_PATH.read_bytes()
    sealed_bytes = SEALED_PATH.read_bytes()

    checks = {
        "dev_manifest.csv": hashlib.sha256(dev_bytes).hexdigest(),
        ".sealed/anvilbench_sealed.csv": hashlib.sha256(sealed_bytes).hexdigest(),
        "anvilbench_suite_combined (dev + sealed)": hashlib.sha256(dev_bytes + sealed_bytes).hexdigest(),
    }
    for label, actual in checks.items():
        want = expected.get(label)
        if want != actual:
            raise SealedLeakError(
                f"Manifest hash mismatch for {label}: expected {want}, got {actual}. "
                "Refusing to proceed until integrity is restored."
            )
    return checks


def load_dev_cases(category: str | None = None, suite: str | None = None) -> list[dict[str, str]]:
    """Load ONLY AnvilBench-Dev cases (safe for debugging, tuning, distillation, and training)."""
    with DEV_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r.get("set") != "anvilbench_dev":
            raise SealedLeakError(f"Non-Dev row found in dev_manifest.csv: {r.get('case_id')}")
    if category is not None:
        rows = [r for r in rows if r["category"] == category]
    if suite is not None:
        rows = [r for r in rows if r["suite"] == suite]
    return rows


@lru_cache(maxsize=1)
def _sealed_index() -> tuple[frozenset[str], frozenset[tuple[str, str, int, str, int]]]:
    """Internal read-only index of sealed identifiers for O(1) leak blocking (never exported).

    In public clones where `.sealed/anvilbench_sealed.csv` is intentionally kept offline,
    this returns empty sets and `is_sealed_case` still enforces `:sealed:` IDs and static
    reserved layout ranges.
    """
    if not SEALED_PATH.exists():
        return frozenset(), frozenset()
    case_ids: set[str] = set()
    picked_keys: set[tuple[str, str, int, str, int]] = set()
    with SEALED_PATH.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            case_ids.add(r["case_id"])
            if r["status"] == "picked":
                picked_keys.add(
                    (r["suite"], r["sub_suite"], int(r["task_id"]), r["change"], int(r["layout"]))
                )
    return frozenset(case_ids), frozenset(picked_keys)


def is_sealed_case(
    *,
    case_id: str | None = None,
    suite: str | None = None,
    sub_suite: str | None = None,
    task_id: int | str | None = None,
    change: str | None = None,
    layout: int | str | None = None,
) -> bool:
    """Return True if the given case or layout belongs to sealed AnvilBench or its reserved ranges."""
    sealed_ids, picked_keys = _sealed_index()
    if case_id is not None and (case_id in sealed_ids or ":sealed:" in case_id):
        return True

    lay_int = int(layout) if layout not in (None, "") else None
    task_int = int(task_id) if task_id not in (None, "") else None

    if suite == "libero" and lay_int is not None and lay_int >= 30:
        if sub_suite in ("libero_object", "libero_goal"):
            return True
        if sub_suite == "libero_10" and (task_int is None or task_int in SEALED_LIBERO_10_TASKS):
            return True

    if suite == "libero_pro" and lay_int is not None and lay_int in SEALED_PRO_LAYOUTS:
        return True

    if (
        suite is not None
        and sub_suite is not None
        and task_int is not None
        and lay_int is not None
    ):
        if change is not None and (suite, sub_suite, task_int, change, lay_int) in picked_keys:
            return True
        if change is None and any(
            k[0] == suite and k[1] == sub_suite and k[2] == task_int and k[4] == lay_int
            for k in picked_keys
        ):
            return True

    return False


def assert_not_sealed(
    *,
    case_id: str | None = None,
    suite: str | None = None,
    sub_suite: str | None = None,
    task_id: int | str | None = None,
    change: str | None = None,
    layout: int | str | None = None,
    context: str = "training/dev",
) -> None:
    """Hard-crash if a training, distillation, or dev script touches any sealed AnvilBench case."""
    if is_sealed_case(
        case_id=case_id,
        suite=suite,
        sub_suite=sub_suite,
        task_id=task_id,
        change=change,
        layout=layout,
    ):
        raise SealedLeakError(
            f"BLOCKED ({context}): attempted to use sealed AnvilBench case "
            f"(case_id={case_id}, suite={suite}, sub_suite={sub_suite}, "
            f"task_id={task_id}, change={change}, layout={layout}). "
            "Sealed AnvilBench is test-only and may NEVER be used for training or tuning."
        )


def guard_training_records(records: Iterable[Mapping[str, object]], context: str = "training") -> int:
    """Validate an iterable of case/episode dicts; crashes on the first sealed match."""
    count = 0
    for rec in records:
        if rec.get("set") == "anvilbench_sealed":
            raise SealedLeakError(f"BLOCKED ({context}): record marked anvilbench_sealed: {rec.get('case_id')}")
        assert_not_sealed(
            case_id=str(rec["case_id"]) if rec.get("case_id") is not None else None,
            suite=str(rec["suite"]) if rec.get("suite") is not None else None,
            sub_suite=str(rec["sub_suite"]) if rec.get("sub_suite") is not None else None,
            task_id=rec.get("task_id"),  # type: ignore[arg-type]
            change=str(rec["change"]) if rec.get("change") is not None else None,
            layout=rec.get("layout"),  # type: ignore[arg-type]
            context=context,
        )
        count += 1
    return count


def open_sealed_for_eval(
    *,
    milestone_name: str,
    confirm_test_only: bool = False,
    training_mode: bool = False,
    save_training_data: bool = False,
    log_path: Path | None = None,
) -> list[dict[str, str]]:
    """Strictly gated read-only loader for milestone evaluation on sealed AnvilBench.

    Never usable for training, distillation, hyperparameter tuning, or dataset recording.
    """
    if training_mode:
        raise SealedLeakError("REFUSED: training_mode=True is forbidden on sealed AnvilBench.")
    if save_training_data:
        raise SealedLeakError("REFUSED: save_training_data=True is forbidden on sealed AnvilBench.")
    if not confirm_test_only:
        raise SealedLeakError("REFUSED: confirm_test_only=True is required to score sealed AnvilBench.")
    if not milestone_name or not milestone_name.strip():
        raise SealedLeakError("REFUSED: milestone_name is required to log a sealed AnvilBench scoring.")
    if os.environ.get(SEALED_ENV_VAR) != "1":
        raise SealedLeakError(
            f"REFUSED: set {SEALED_ENV_VAR}=1 explicitly when running an approved milestone evaluation."
        )

    hashes = verify_manifest_hashes()
    with SEALED_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    target_log = log_path or SCORING_LOG_PATH
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    entry = (
        f"- {ts} | milestone: `{milestone_name.strip()}` | "
        f"sealed_sha256: `{hashes['.sealed/anvilbench_sealed.csv'][:16]}` | mode: test-only\n"
    )
    with target_log.open("a", encoding="utf-8") as lf:
        lf.write(entry)
    return rows
