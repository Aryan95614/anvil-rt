"""Generate the locked 2,000-case AnvilBench Suite split cleanly into Dev and Sealed manifests.

Rules: ../TEST-PLAN-2000.md (D275 / D275b / D275c).
- 1,000 AnvilBench-Dev   -> dev_manifest.csv (open for debugging, tuning, training)
- 1,000 AnvilBench       -> .sealed/anvilbench_sealed.csv (read-only 0444; eval-only at milestones)
- 5 equal capability categories x 200 cases per half = 1,000 per half.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import stat
from pathlib import Path

HERE = Path(__file__).parent
DEV_PATH = HERE / "dev_manifest.csv"
SEALED_DIR = HERE / ".sealed"
SEALED_PATH = SEALED_DIR / "anvilbench_sealed.csv"
SHA_PATH = HERE / "manifest.sha256"

SEED = 20261126
HALVES = ("anvilbench_dev", "anvilbench_sealed")
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

CATEGORIES = (
    "core_and_long",
    "new_scenes_and_visuals",
    "instruction_following",
    "moved_objects_and_new_tasks",
    "cross_robot_and_whole_home",
)

PRO_CHANGES = {
    "object": ("new_scenes_and_visuals", "new scene"),
    "lan": ("instruction_following", "follows instructions"),
    "swap": ("moved_objects_and_new_tasks", "moved objects"),
    "task": ("moved_objects_and_new_tasks", "never-seen task"),
}

PLUS_VISUAL_AXES = (
    "Background Textures",
    "Camera Viewpoints",
    "Light Conditions",
    "Sensor Noise",
)

OUTSIDE = {
    "robocasa365": ("new_scenes_and_visuals", "new scene / unseen kitchen"),
    "vlabench": ("instruction_following", "follows instructions / reasoning"),
    "robotwin": ("cross_robot_and_whole_home", "different robot body / two-arm"),
    "behavior1k": ("cross_robot_and_whole_home", "different robot body / whole-home"),
}

CHORES = {  # base LIBERO task -> where the object ends up (PI-style chore chart)
    "bagging groceries": {"libero_object": range(10), "libero_10": (0, 1, 7)},
    "table setting and bussing": {"libero_spatial": range(10), "libero_goal": (6, 8), "libero_10": (4, 6)},
    "coffee and cooking": {"libero_goal": (1, 5, 7), "libero_10": (2, 8)},
    "putting things away": {"libero_goal": (0, 2, 3, 4, 9), "libero_10": (3, 5, 9)},
}

FIELDS = [
    "case_id",
    "set",
    "category",
    "suite",
    "sub_suite",
    "task_id",
    "task",
    "change",
    "layout",
    "chore",
    "question_type",
    "seen_before",
    "status",
    "runnable_today",
]


def chore(sub: str, task: int) -> str:
    return next(name for name, m in CHORES.items() if task in m.get(sub, ()))


def seen(sub: str, task: int, layout: int) -> bool:
    """Plain LIBERO layouts already run, per result records searched Nov 26."""
    if sub == "libero_spatial":
        return True
    if sub == "libero_10":
        return task in (0, 3, 7, 9) or layout < 25
    return False


def words(name: str) -> str:
    parts = name.split("_")
    while parts and (parts[0].isupper() or parts[0].startswith("SCENE")):
        parts.pop(0)
    return " ".join(parts)


def row(
    half: str,
    category: str,
    suite: str,
    sub: str = "PENDING",
    task_id="",
    task: str = "PENDING",
    change: str = "PENDING",
    layout="",
    chore_: str = "unsorted",
    question: str = "",
    seen_: str = "unknown",
    status: str = "reserved",
    runnable: str = "no",
    n: int = 0,
) -> dict:
    tag = "dev" if half == "anvilbench_dev" else "sealed"
    key = f"{sub}-t{task_id}-{change}-l{layout}" if status == "picked" else f"slot{n:03d}"
    return dict(
        zip(
            FIELDS,
            [
                f"{suite}:{tag}:{key}",
                half,
                category,
                suite,
                sub,
                task_id,
                task,
                change,
                layout,
                chore_,
                question,
                seen_,
                status,
                runnable,
            ],
        )
    )


def plain_q(sub: str) -> str:
    return {
        "libero_10": "long jobs",
        "libero_goal": "trained task, normal scene; follows instructions",
    }.get(sub, "trained task, normal scene")


def plain(tasks: dict, rng: random.Random) -> list[dict]:
    """Dev: 4 suites x 10 tasks x layouts 0-4. Sealed: 200 never-run cases from layout 30 up."""
    out = [
        row(
            "anvilbench_dev",
            "core_and_long",
            "libero",
            s,
            t,
            words(tasks[s][t]),
            "none",
            lay,
            chore(s, t),
            plain_q(s),
            "yes" if seen(s, t, lay) else "no",
            "picked",
            "yes",
        )
        for s in SUITES
        for t in range(10)
        for lay in range(5)
    ]
    clean = {
        "libero_object": list(range(10)),
        "libero_goal": list(range(10)),
        "libero_10": [1, 2, 4, 5, 6, 8],
    }
    for (sub, ids), quota in zip(clean.items(), (67, 67, 66)):
        base, extra = divmod(quota, len(ids))
        more = set(rng.sample(ids, extra))
        for t in ids:
            for lay in range(30, 30 + base + (t in more)):
                assert not seen(sub, t, lay)
                out.append(
                    row(
                        "anvilbench_sealed",
                        "core_and_long",
                        "libero",
                        sub,
                        t,
                        words(tasks[sub][t]),
                        "none",
                        lay,
                        chore(sub, t),
                        plain_q(sub),
                        "no",
                        "picked",
                        "yes",
                    )
                )
    return out


def pro(tasks: dict) -> list[dict]:
    """16 cells (suite x change): every task once, plus 2 or 3 second layouts per cell, per half."""
    out = []
    for h, half in enumerate(HALVES):
        for i, sub in enumerate(SUITES):
            for c, (change, (cat, q)) in enumerate(PRO_CHANGES.items()):
                order = random.Random(f"{SEED}-{sub}-{change}").sample(range(10), 10)
                k = 3 if (i + c) % 2 == 0 else 2
                extras = order[:k] if h == 0 else order[-k:]
                for t in range(10):
                    for lay in [2 * h] + ([2 * h + 1] if t in extras else []):
                        new = change == "task"
                        out.append(
                            row(
                                half,
                                cat,
                                "libero_pro",
                                sub,
                                t,
                                f"changed task (slot of: {words(tasks[sub][t])})" if new else words(tasks[sub][t]),
                                change,
                                lay,
                                "unsorted" if new else chore(sub, t),
                                q,
                                "no",
                                "picked",
                                "no",
                            )
                        )
    return out


def reserved() -> list[dict]:
    """Reserved slots balanced so all 5 capability categories hold exact 200 cases per half.

    LIBERO-Plus (200 per half, 50 per sub-suite):
    - 50 visual (13/13/12/12 across the 4 visual axes & 4 sub-suites) -> new_scenes_and_visuals
    - 50 Language Instructions (12/12/13/13 across sub-suites)       -> instruction_following
    - 50 Objects Layout (13/13/12/12 across sub-suites)              -> moved_objects_and_new_tasks
    - 50 Robot Initial States (12/12/13/13 across sub-suites)        -> moved_objects_and_new_tasks

    Outside suites (100 each per half = 400):
    - RoboCasa365 (100) -> new_scenes_and_visuals
    - VLABench    (100) -> instruction_following
    - RoboTwin    (100) -> cross_robot_and_whole_home
    - BEHAVIOR-1K (100) -> cross_robot_and_whole_home
    """
    out = []
    # Exact 4x4 visual grid: rows = sub-suites (sums 13,13,12,12), cols = visual axes (sums 13,13,12,12)
    visual_grid = [
        (4, 3, 3, 3),  # libero_spatial = 13
        (3, 4, 3, 3),  # libero_object  = 13
        (3, 3, 3, 3),  # libero_goal    = 12
        (3, 3, 3, 3),  # libero_10      = 12
    ]
    lang_counts = (12, 12, 13, 13)
    layout_counts = (13, 13, 12, 12)
    pose_counts = (12, 12, 13, 13)

    for half in HALVES:
        n = 0
        for s_idx, sub in enumerate(SUITES):
            for a_idx, axis in enumerate(PLUS_VISUAL_AXES):
                for _ in range(visual_grid[s_idx][a_idx]):
                    out.append(
                        row(
                            half,
                            "new_scenes_and_visuals",
                            "libero_plus",
                            sub,
                            change=axis,
                            question="new scene",
                            n=n,
                        )
                    )
                    n += 1
            for _ in range(lang_counts[s_idx]):
                out.append(
                    row(
                        half,
                        "instruction_following",
                        "libero_plus",
                        sub,
                        change="Language Instructions",
                        question="follows instructions",
                        n=n,
                    )
                )
                n += 1
            for _ in range(layout_counts[s_idx]):
                out.append(
                    row(
                        half,
                        "moved_objects_and_new_tasks",
                        "libero_plus",
                        sub,
                        change="Objects Layout",
                        question="moved objects",
                        n=n,
                    )
                )
                n += 1
            for _ in range(pose_counts[s_idx]):
                out.append(
                    row(
                        half,
                        "moved_objects_and_new_tasks",
                        "libero_plus",
                        sub,
                        change="Robot Initial States",
                        question="new start pose",
                        n=n,
                    )
                )
                n += 1

        for suite, (cat, q) in OUTSIDE.items():
            for i in range(100):
                out.append(row(half, cat, suite, question=q, n=i))
    return out


def build() -> tuple[list[dict], list[dict]]:
    tasks = json.loads((HERE / "libero_tasks.json").read_text())
    rng = random.Random(SEED)
    rows = plain(tasks, rng) + pro(tasks) + reserved()
    dev = sorted((r for r in rows if r["set"] == "anvilbench_dev"), key=lambda r: r["case_id"])
    sealed = sorted((r for r in rows if r["set"] == "anvilbench_sealed"), key=lambda r: r["case_id"])
    return dev, sealed


def to_csv(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def write_outputs(unlock: bool = False) -> str:
    dev, sealed = build()
    dev_bytes = to_csv(dev)
    sealed_bytes = to_csv(sealed)

    if SEALED_PATH.exists():
        if SEALED_PATH.read_bytes() != sealed_bytes and not unlock:
            raise SystemExit(
                "REFUSED: .sealed/anvilbench_sealed.csv is locked and differs from generated output. "
                "Pass --unlock-for-slot-fill only when filling reserved slots with owner approval."
            )
        # Temporarily allow overwrite if unchanged or explicitly unlocked
        os.chmod(SEALED_PATH, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)

    SEALED_DIR.mkdir(exist_ok=True)
    DEV_PATH.write_bytes(dev_bytes)
    SEALED_PATH.write_bytes(sealed_bytes)
    # Lock sealed file read-only (0444)
    os.chmod(SEALED_PATH, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    dev_sha = hashlib.sha256(dev_bytes).hexdigest()
    sealed_sha = hashlib.sha256(sealed_bytes).hexdigest()
    suite_sha = hashlib.sha256(dev_bytes + sealed_bytes).hexdigest()
    text = (
        f"{dev_sha}  dev_manifest.csv\n"
        f"{sealed_sha}  .sealed/anvilbench_sealed.csv\n"
        f"{suite_sha}  anvilbench_suite_combined (dev + sealed)\n"
    )
    SHA_PATH.write_text(text)
    return text


def main():
    parser = argparse.ArgumentParser(description="Build split AnvilBench-Dev and sealed AnvilBench manifests.")
    parser.add_argument(
        "--unlock-for-slot-fill",
        action="store_true",
        help="Required to overwrite an existing .sealed/anvilbench_sealed.csv when filling reserved slots.",
    )
    args = parser.parse_args()
    print(write_outputs(unlock=args.unlock_for_slot_fill), end="")


if __name__ == "__main__":
    main()
