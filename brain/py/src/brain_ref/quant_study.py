"""LIBERO task success for the 4-bit study (QUANT-4BIT.md, brain/jetson/libero_study.sh): every arm against `base`
(today's Anvil) on the episodes both ran, with the exact McNemar p and a Wilson 95% interval.

Layout: <root>/<arm>/<suite>-t<task>/eval_info.json for start layouts 0..4, <root>/<arm>-x<offset>/... for layouts
offset.. (libero_eval.offset_init_states); an episode is keyed (suite, task, layout), so both merge into one arm.
`--base DIR` adds a base run kept elsewhere (the first 100 baseline episodes are in ~/libero_trt).

`python -m brain_ref.quant_study <root> [--base DIR] [out.json]`
"""

import json
import re
import sys
from math import sqrt
from pathlib import Path

from brain_ref.libero_summary import mcnemar_p

Episode = tuple[str, int, int]


def load(arm_dir: Path, offset: int = 0) -> dict[Episode, bool]:
    res = {}
    for f in sorted(arm_dir.glob("*-t*/eval_info.json")):
        for t in json.loads(f.read_text())["per_task"]:
            for ep, ok in enumerate(t["metrics"]["successes"]):
                res[(t["task_group"], int(t["task_id"]), offset + ep)] = bool(ok)
    return res


def collect(root: Path, base: Path | None = None) -> dict[str, dict[Episode, bool]]:
    arms: dict[str, dict[Episode, bool]] = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        m = re.fullmatch(r"(.+?)(?:-x(\d+))?", d.name)
        arms.setdefault(m[1], {}).update(load(d, int(m[2] or 0)))
    if base:
        arms.setdefault("base", {}).update(load(base))
    return arms


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    p = k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def summarize(arms: dict[str, dict[Episode, bool]]) -> dict:
    out = {"arms": {}, "vs_base": {}}
    for arm, r in arms.items():
        n, k = len(r), sum(r.values())
        out["arms"][arm] = {"episodes": n, "success": k, "pct": round(100 * k / n, 1), "ci95": wilson(k, n)}
    b = arms.get("base", {})
    for arm, r in arms.items():
        if arm == "base" or not (common := r.keys() & b.keys()):
            continue
        only_arm = sum(r[e] and not b[e] for e in common)
        only_base = sum(b[e] and not r[e] for e in common)
        out["vs_base"][arm] = {"episodes": len(common), "arm": sum(r[e] for e in common),
                               "base": sum(b[e] for e in common), "only_arm": only_arm, "only_base": only_base,
                               "mcnemar_p": round(mcnemar_p(only_arm, only_base), 4)}
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    base = Path(args.pop(args.index("--base") + 1)) if "--base" in args else None
    args = [a for a in args if a != "--base"]
    s = summarize(collect(Path(args[0]), base))
    print(json.dumps(s, indent=1))
    if len(args) > 1:
        Path(args[1]).write_text(json.dumps(s, indent=1))
