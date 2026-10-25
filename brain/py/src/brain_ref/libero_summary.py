"""Summarize `libero_eval` runs: task success, stock vs brain-rt, paired episode by episode.

Both arms run the same tasks with the same seeds (same initial scenes), so each episode is a pair. Reports success
counts per suite, the pairs where only one arm succeeded, and an exact two-sided McNemar test on those (binomial,
p = 0.5): a small p would mean the two really differ; a large p means no detectable difference at this sample size.

`python -m brain_ref.libero_summary <runs_dir> [out.json]`  (runs_dir holds `<arm>-<suite>-t<task>/eval_info.json`)
"""

import json
import sys
from math import comb
from pathlib import Path


def mcnemar_p(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def load(runs: Path) -> dict[tuple[str, str, int, int], bool]:
    """(arm, suite, task, episode) -> success."""
    out = {}
    for f in sorted(runs.glob("*-*-t*/eval_info.json")):
        arm, suite = f.parent.name.split("-")[:2]
        for t in json.loads(f.read_text())["per_task"]:
            for ep, ok in enumerate(t["metrics"]["successes"]):
                out[(arm, suite, int(t["task_id"]), ep)] = bool(ok)
    return out


def summarize(results: dict[tuple[str, str, int, int], bool]) -> dict:
    suites = {}
    for suite in sorted({s for _, s, _, _ in results}):
        pairs = [(results[("stock", s, t, e)], results[("ours", s, t, e)])
                 for (a, s, t, e) in results if a == "stock" and s == suite and ("ours", s, t, e) in results]
        if not pairs:  # one arm not finished yet
            continue
        only_stock = sum(a and not b for a, b in pairs)
        only_ours = sum(b and not a for a, b in pairs)
        suites[suite] = {
            "episodes": len(pairs),
            "stock_success": sum(a for a, _ in pairs),
            "ours_success": sum(b for _, b in pairs),
            "both": sum(a and b for a, b in pairs),
            "only_stock": only_stock,
            "only_ours": only_ours,
            "mcnemar_p": mcnemar_p(only_stock, only_ours),
        }
    return suites


def main(runs: Path, out: Path | None) -> None:
    suites = summarize(load(runs))
    print("| Suite | Episodes | Stock success | Ours success | Only stock | Only ours | McNemar p |")
    print("|---|---|---|---|---|---|---|")
    for s, r in suites.items():
        n = r["episodes"]
        print(f"| {s} | {n} | {r['stock_success']}/{n} ({100 * r['stock_success'] / n:.0f}%) | "
              f"{r['ours_success']}/{n} ({100 * r['ours_success'] / n:.0f}%) | {r['only_stock']} | {r['only_ours']} | "
              f"{r['mcnemar_p']:.2f} |")
    if out:
        out.write_text(json.dumps(suites, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
