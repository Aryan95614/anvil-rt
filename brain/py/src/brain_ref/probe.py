"""Does Anvil's own memory know how the task is going? A linear probe on its pooled prefix memory (issue #33).

Input: `memory_t*_e*.npz` from `brain_ref.agent` with AGENT_NO_GEMMA=1 BRAIN_DUMP_MEMORY=1 (one 18432-d vector per
50-step chunk, the episode's outcome and length). Two questions, both graded by the simulator:

- "about done": in a successful episode, the task finishes within the next chunk (<= 50 steps).
- "progress": in a successful episode, how far along it is (step / steps to success).

The probe must beat a baseline that only knows the step count (progress grows with time anyway). Folds are split by
episode, so no chunk of a test episode was seen in training. Ridge regression / regularized logistic regression,
features standardized on the training folds.

`python -m brain_ref.probe <dir with memory_*.npz> [out.json]`
"""

import json
import sys
from pathlib import Path

import numpy as np


def load(root: Path) -> list[dict]:
    eps = []
    for f in sorted(root.rglob("memory_*.npz")):
        d = np.load(f)
        eps.append({"name": f"{f.parent.name}/{f.stem}", "steps": d["steps"], "feats": d["feats"].astype(np.float32),
                    "success": bool(d["success"]), "end": int(d["end_step"]), "suite": f.parent.name.split("-")[0]})
    return eps


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ridge(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Weights plus an unpenalized intercept (last entry); dual form since chunks << 18432 features."""
    xm, ym = x.mean(0), y.mean()
    xc = (x - xm).astype(np.float64)
    if xc.shape[1] < xc.shape[0]:  # few features (the step-count baseline): primal form
        w = np.linalg.solve(xc.T @ xc + lam * np.eye(xc.shape[1]), xc.T @ (y - ym))
    else:
        w = xc.T @ np.linalg.solve(xc @ xc.T + lam * np.eye(len(xc)), y - ym)
    return np.append(w, ym - xm @ w)


def predict(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return x @ w[:-1] + w[-1]


def cross_validate(eps: list[dict], target: str, folds: int = 5, lam: float = 1e3, seed: int = 0) -> dict:
    """Out-of-fold predictions from memory and from the step count alone, for successful episodes."""
    eps = [e for e in eps if e["success"]]
    order = np.random.default_rng(seed).permutation(len(eps))
    preds_mem, preds_step, ys = [], [], []
    for k in range(folds):
        test = [eps[i] for i in order[k::folds]]
        train = [eps[i] for i in order if i not in set(order[k::folds])]

        def xy(es):
            x = np.concatenate([e["feats"] for e in es])
            s = np.concatenate([e["steps"] for e in es]).astype(np.float32)
            end = np.concatenate([np.full(len(e["steps"]), e["end"]) for e in es]).astype(np.float32)
            y = (end - s <= 50).astype(np.float32) if target == "about_done" else s / end
            return x, s, y

        xtr, str_, ytr = xy(train)
        xte, ste, yte = xy(test)
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
        w = ridge((xtr - mu) / sd, ytr, lam)
        preds_mem.append(predict(w, (xte - mu) / sd))
        sb = np.stack([str_, str_ ** 2], 1) / 500.0
        wb = ridge(sb, ytr, 1e-6)
        preds_step.append(predict(wb, np.stack([ste, ste ** 2], 1) / 500.0))
        ys.append(yte)
    y, pm, ps = np.concatenate(ys), np.concatenate(preds_mem), np.concatenate(preds_step)
    if target == "about_done":
        lab = y > 0.5
        return {"chunks": len(y), "positives": int(lab.sum()), "auroc_memory": auroc(pm, lab), "auroc_step_only": auroc(ps, lab)}
    r2 = lambda p: float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return {"chunks": len(y), "r2_memory": r2(pm), "r2_step_only": r2(ps)}


def main(root: Path, out: Path | None) -> None:
    eps = load(root)
    res = {"episodes": len(eps), "successful": sum(e["success"] for e in eps),
           "about_done": cross_validate(eps, "about_done"), "progress": cross_validate(eps, "progress")}
    print(json.dumps(res, indent=1))
    if out:
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
