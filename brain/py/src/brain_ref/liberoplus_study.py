"""The add-ons on LIBERO-Plus (arXiv 2510.13626, github.com/sylvestf/LIBERO-plus): the same LIBERO tasks with the camera,
robot start, lighting, background, sensor noise, object layout or wording changed. Plain LIBERO is near its ceiling for
Anvil (91/100), so a gain cannot show there; pi0 scores 53.6 % overall on LIBERO-Plus, which leaves room both ways.

Frozen before any run (commit this file and the task list first):
- Tasks: 300 perturbed tasks, 150 from libero_spatial and 150 from libero_10, each split evenly over the 7 perturbation
  categories (21-22 per category per suite), drawn at random within a category with seed 0 (`sample`). One episode per
  task: LIBERO-Plus fixes one start state per perturbed task.
- Arms on identical tasks and seed 1000: `ad-ctl` (plain fine-tune, the baseline every add-on must beat), `ad-spd0`
  (speed tag, fast), `ad-flare` (FLARE), and `lm4` (untouched 4-bit Anvil, reference only).
- An add-on GAINS if it beats `ad-ctl` on paired success: more wins than losses and exact McNemar p < 0.05. Otherwise
  "no gain", and with the losses reported.
- The speed tag must ALSO shorten episodes: on tasks both arms solve, the mean paired length difference (frames of the
  rollout video) is below 0 with its 95 % CI below 0.
- Per-category results are exploratory (7 categories x ~43 tasks: only very large effects show).

`python -m brain_ref.liberoplus_study sample <task_classification.json> <out.json>`
`python -m brain_ref.liberoplus_study score <root> <tasks.json> [out.json]`  (<root>/<arm>/<job>/eval_info.json, per_task lists)
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from brain_ref.libero_summary import mcnemar_p
from brain_ref.quant_study import wilson

SUITES = ("libero_spatial", "libero_10")
PER_SUITE = 150
BASE = "ad-ctl"
ADDONS = ("ad-spd0", "ad-flare")


def sample(classification: dict, per_suite: int = PER_SUITE, seed: int = 0) -> list[dict]:
    """Stratified draw. `id` in task_classification.json is 1-based; the benchmark task index is id - 1 (checked: all
    2402 libero_spatial and 2519 libero_10 names match libero_suite_task_map at id - 1)."""
    rng = np.random.default_rng(seed)
    out = []
    for suite in SUITES:
        by_cat = defaultdict(list)
        for r in classification[suite]:
            by_cat[r["category"]].append(r)
        cats = sorted(by_cat)
        quota = [per_suite // len(cats) + (i < per_suite % len(cats)) for i in range(len(cats))]
        for cat, q in zip(cats, quota):
            pool = sorted(by_cat[cat], key=lambda r: r["id"])
            for i in sorted(rng.choice(len(pool), q, replace=False)):
                r = pool[i]
                out.append({"suite": suite, "task": r["id"] - 1, "category": cat, "level": r["difficulty_level"],
                            "name": r["name"]})
    return out


def load(arm_dir: Path) -> dict[tuple[str, int], bool]:
    res = {}
    for f in arm_dir.glob("*/eval_info.json"):  # <suite>-c<chunk> (rental_liberoplus_run.sh) or <suite>-t<id>
        for t in json.loads(f.read_text())["per_task"]:
            res[(t["task_group"], int(t["task_id"]))] = bool(t["metrics"]["successes"][0])
    return res


def paired(a: dict, b: dict, keys) -> dict:
    keys = [k for k in keys if k in a and k in b]
    wins = sum(a[k] and not b[k] for k in keys)
    losses = sum(b[k] and not a[k] for k in keys)
    return {"n": len(keys), "arm": sum(a[k] for k in keys), "base": sum(b[k] for k in keys), "wins": wins,
            "losses": losses, "mcnemar_p": mcnemar_p(wins, losses), "gain": wins > losses and mcnemar_p(wins, losses) < 0.05}


def length_rule(diffs: list[float]) -> dict:
    """Speed claim: paired length differences (add-on minus control, frames) on tasks both solve."""
    d = np.asarray(diffs, float)
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    return {"n": len(d), "mean": m, "ci95": [m - 1.96 * se, m + 1.96 * se], "shorter": bool(m + 1.96 * se < 0)}


def score(root: Path, tasks: list[dict]) -> dict:
    keys = [(t["suite"], t["task"]) for t in tasks]
    cat = {(t["suite"], t["task"]): t["category"] for t in tasks}
    arms = {d.name: load(d) for d in sorted(root.iterdir()) if d.is_dir()}
    out = {"arms": {}, "vs_control": {}, "by_category": {}}
    for a, r in arms.items():
        k = [x for x in keys if x in r]
        s = sum(r[x] for x in k)
        out["arms"][a] = {"n": len(k), "success": s, "pct": round(100 * s / max(len(k), 1), 1), "ci95": wilson(s, len(k)) if k else None}
    if BASE in arms:
        for a in arms:
            if a == BASE:
                continue
            out["vs_control"][a] = paired(arms[a], arms[BASE], keys)
            out["by_category"][a] = {c: paired(arms[a], arms[BASE], [x for x in keys if cat[x] == c])
                                     for c in sorted(set(cat.values()))}
    return out


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "sample":
        tasks = sample(json.loads(Path(args[0]).read_text()))
        Path(args[1]).write_text(json.dumps(tasks, indent=1))
        print(len(tasks), "tasks ->", args[1])
    else:
        res = score(Path(args[0]), json.loads(Path(args[1]).read_text()))
        text = json.dumps(res, indent=1)
        print(text)
        if len(args) > 2:
            Path(args[2]).write_text(text)
