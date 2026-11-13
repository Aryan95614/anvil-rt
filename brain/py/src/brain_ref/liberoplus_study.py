"""The add-ons on LIBERO-Plus (arXiv 2510.13626, github.com/sylvestf/LIBERO-plus): the same LIBERO tasks with the camera,
robot start, lighting, background, sensor noise, object layout or wording changed. Plain LIBERO is near its ceiling for
Anvil (91/100), so a gain cannot show there; pi0 scores 53.6 % overall on LIBERO-Plus, which leaves room both ways.

Frozen before any run. Round 1 picks where the robot is weak; round 2 tests the add-ons there.
- Round 1 (screen): 600 perturbed tasks, 300 from libero_spatial and 300 from libero_10, each suite split evenly over the
  7 perturbation categories and drawn at random within a category with seed 1 (`sample(per_suite=300, seed=1)`). Arm
  `lm4` (untouched 4-bit Anvil, never a compared arm), seed 2000, one episode per task (LIBERO-Plus fixes one start
  state per perturbed task).
- Hard set: the screen's failures. If there are more than 300, keep 300 drawn per suite in proportion, seed 0
  (`select_failures`). Selecting on one run's failures and re-running them on a new seed shows regression to the mean
  for every arm alike, so only paired comparisons inside round 2 are claims.
- Round 2: on the hard set, seed 1000. Arms: `ad-ctl` (the plain fine-tune: the baseline every add-on must beat) and
  every add-on arm (Meta `vjepa`, PI `pi`, NVIDIA `flare2` / `flare2-aug`).
- An add-on GAINS if it beats `ad-ctl` on paired success: more wins than losses and a Holm-adjusted exact McNemar
  p < 0.05 across all add-on arms run (`holm`). Otherwise "no gain", with the losses reported.
- PI's speed claim must ALSO hold: on tasks both arms solve, the mean paired length difference (rollout video frames)
  is below 0 with its 95 % CI below 0 (`length_rule`).
- Per-category results are exploratory. At ~300 pairs only a gain of roughly 10 points resolves.
- Fair-run budgets, set before any result. Each add-on is compared against a control that had the same training
  budget, so a gain cannot come from extra training alone.
  - PI (RECAP): 2 rounds. Each round runs 500 rollouts of the current policy on LIBERO-Plus tasks disjoint from both
    lists, then trains a value head and an advantage-conditioned fine-tune for 1500 steps. Its control is `pi-noadv`:
    the same rollouts, demos, steps, batch and lr, without the advantage/metadata tags (the paper's own ablation).
    Claims: success, and time-to-success on tasks both solve (PI's headline is throughput).
  - NVIDIA: `flare2` and `flare2-aug` at 1500 steps each. Their control is `ctl1500`: the plain fine-tune at the same
    steps, batch, lr and seed, trained on the same box at the same time.
  - Meta: `vjepa` is `ad-ctl`'s weights plus the stuck-retry, so `ad-ctl` is an exact control.
  - Holm runs across every add-on-vs-its-control comparison.
  - Budget raised (Aryan, Oct 27): give each add-on the training it needs to work, with a GPU cap of $100. The one hard
    limit: every choice (how many RECAP rounds, steps, the stuck threshold, which checkpoint) is made on a VALIDATION
    set. That set is LIBERO-Plus tasks disjoint from both the screen and the test lists. The hard test set is run once
    per arm, at the end. Up to 3 RECAP rounds and up to 3000 steps per arm, each control matched to the same budget.
- The earlier single-round list (`addons/liberoplus/tasks.json`, 75b3923) is superseded and was never run.

`python -m brain_ref.liberoplus_study sample <task_classification.json> <out.json> [per_suite seed]`
`python -m brain_ref.liberoplus_study failures <screen root> <screen tasks.json> <out.json>`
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
# each add-on arm -> its equal-budget control (fair-run budgets above); arms not listed, and controls, are not claims
CONTROL = {"vjepa": "ad-ctl", "pi": "pi-noadv", "flare2": "ctl1500", "flare2-aug": "ctl1500",
           "ad-spd0": "ad-ctl", "ad-flare": "ad-ctl"}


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


def select_failures(results: dict[tuple[str, int], bool], tasks: list[dict], cap: int = 300, seed: int = 0) -> list[dict]:
    """Round 1 -> hard set: the screened tasks that failed, at most `cap`, cut per suite in proportion."""
    failed = [t for t in tasks if (t["suite"], t["task"]) in results and not results[(t["suite"], t["task"])]]
    if len(failed) <= cap:
        return failed
    rng = np.random.default_rng(seed)
    out = []
    for suite in SUITES:
        pool = [t for t in failed if t["suite"] == suite]
        k = round(cap * len(pool) / len(failed))
        out += [pool[i] for i in sorted(rng.choice(len(pool), min(k, len(pool)), replace=False))]
    return out[:cap]


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone), one per comparison."""
    order = sorted(ps, key=ps.get)
    adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        adj[k] = run
    return adj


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
    for a, ctl in CONTROL.items():
        if a in arms and ctl in arms:
            out["vs_control"][a] = {"control": ctl, **paired(arms[a], arms[ctl], keys)}
            out["by_category"][a] = {c: paired(arms[a], arms[ctl], [x for x in keys if cat[x] == c])
                                     for c in sorted(set(cat.values()))}
    adj = holm({a: r["mcnemar_p"] for a, r in out["vs_control"].items()})
    for a, p in adj.items():
        r = out["vs_control"][a]
        r["holm_p"], r["gain"] = p, r["wins"] > r["losses"] and p < 0.05
    return out


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "sample":
        tasks = sample(json.loads(Path(args[0]).read_text()), *map(int, args[2:4]))
        Path(args[1]).write_text(json.dumps(tasks, indent=1))
        print(len(tasks), "tasks ->", args[1])
    elif cmd == "failures":
        tasks = json.loads(Path(args[1]).read_text())
        res = {}
        for d in Path(args[0]).iterdir():
            if d.is_dir():
                res.update(load(d))
        hard = select_failures(res, tasks)
        Path(args[2]).write_text(json.dumps(hard, indent=1))
        print(len(hard), "hard tasks of", len(res), "screened ->", args[2])
    else:
        res = score(Path(args[0]), json.loads(Path(args[1]).read_text()))
        text = json.dumps(res, indent=1)
        print(text)
        if len(args) > 2:
            Path(args[2]).write_text(text)
