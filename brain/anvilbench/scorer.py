"""Mandatory full-metric scorecard engine for the AnvilBench Suite (pure Python stdlib).

Computes EVERY required AnvilBench metric across overall, the 5 equal PI-style capability
categories, PI chore groups, and per-suite rollups:
- Skill & coverage: pass rate (accuracy) + 95% Wilson CI, coverage %, partial progress, steps,
  worst category, worst task, failure buckets.
- Paired head-to-head vs stock: both-pass, only-ours, only-stock, both-fail, exact McNemar p,
  point delta + 95% CI, and action deviation vs stock (mean L1 & max degrees).
- Add-on / watchdog confusion matrix: TP, FP, TN, FN, precision, recall, F1, false alarms per 100
  passes (<= 5.0 bar), exact ROC-AUC, and exact PR-AUC.
- Speed & edge hardware: p50/p95/p99 chunk latency, PI successes per robot-hour, peak RAM & 8 GB
  fit check, peak swap, GPU error-12 count, mean power (W), energy per success (Wh), peak temp (C),
  and thermal throttling count.
- Generalization gaps: Shifted-minus-Core gap and (when Dev + Sealed paired) Sealed-minus-Dev gap.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping

import make_manifest as m
import schema as sc
import telemetry as tel

FALSE_ALARM_BAR_PER_100 = 5.0
Z95 = 1.959963984540054


def wilson_ci95(successes: int, total: int) -> tuple[float, float]:
    """95% Wilson score interval in percentage points (0..100)."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = Z95 * Z95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (Z95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def exact_mcnemar_p(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar p-value using binomial tail via math.comb."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _norm_sf(z: float) -> float:
    """Upper-tail standard normal survival function P(Z >= z) using stdlib math.erfc."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def paired_tost_p(only_ours: int, only_stock: int, n: int, margin_pp: float = 2.0) -> float:
    """Two One-Sided Tests (TOST) equivalence p-value for paired binary outcomes at +-margin_pp."""
    if n <= 0:
        return 1.0
    diff = (only_ours - only_stock) / n
    margin = margin_pp / 100.0
    se = math.sqrt(max(0.0, (only_ours + only_stock) - ((only_ours - only_stock) ** 2) / n)) / n
    if se <= 0.0:
        return 0.0 if abs(diff) < margin else 1.0
    # H01: diff <= -margin (reject if z_lo large); H02: diff >= +margin (reject if z_hi large)
    z_lo = (diff + margin) / se
    z_hi = (margin - diff) / se
    return round(min(1.0, max(_norm_sf(z_lo), _norm_sf(z_hi))), 6)


def compute_roc_auc(labels: list[int], scores: list[float]) -> float | None:
    """Exact ROC-AUC (ties averaged via mid-ranks); None if only one class present."""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for idx in range(i, j + 1):
            if pairs[idx][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return round((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg), 4)


def compute_pr_auc(labels: list[int], scores: list[float]) -> float | None:
    """Exact Average Precision (stepwise PR-AUC); None if no positive examples."""
    n_pos = sum(labels)
    if n_pos == 0:
        return None
    # Sort descending by score; for ties, process all tied items as a single threshold step
    order = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    n = len(order)
    while i < n:
        j = i
        while j + 1 < n and order[j + 1][0] == order[i][0]:
            j += 1
        for idx in range(i, j + 1):
            if order[idx][1] == 1:
                tp += 1
            else:
                fp += 1
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j + 1
    return round(ap, 4)


def score_detector(records: list[dict]) -> dict:
    """Score add-on/watchdog confusion matrix (positive = episode failed)."""
    active = [r for r in records if r["detector_enabled"] and r["status"] == "completed"]
    if not active:
        return {"status": "detector_disabled", "n": 0}

    tp = fp = tn = fn = 0
    labels: list[int] = []
    scores: list[float] = []
    for r in active:
        failed = not r["passed"]
        flagged = bool(r["detector_flagged"])
        if failed and flagged:
            tp += 1
        elif (not failed) and flagged:
            fp += 1
        elif (not failed) and (not flagged):
            tn += 1
        else:
            fn += 1
        labels.append(1 if failed else 0)
        scores.append(float(r["detector_score"]))

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    passes = tn + fp
    fa_per_100 = (fp / passes * 100.0) if passes > 0 else 0.0

    return {
        "status": "scored",
        "n": len(active),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_alarms_per_100_passes": round(fa_per_100, 2),
        "passes_5_per_100_bar": fa_per_100 <= FALSE_ALARM_BAR_PER_100,
        "roc_auc": compute_roc_auc(labels, scores),
        "pr_auc": compute_pr_auc(labels, scores),
    }


def score_group(records: list[dict], *, expected_cases: int | None = None) -> dict:
    """Compute every mandatory metric for a slice of validated episode records."""
    n_attempted = len(records)
    completed = [r for r in records if r["status"] == "completed"]
    crashed = sum(1 for r in records if r["status"] == "crashed")
    skipped = sum(1 for r in records if r["status"] == "skipped")
    denom = expected_cases if expected_cases is not None else max(1, n_attempted)

    n_comp = len(completed)
    n_pass = sum(1 for r in completed if r["passed"])
    acc_pct = round((n_pass / n_comp) * 100.0, 2) if n_comp > 0 else 0.0
    ci_lo, ci_hi = wilson_ci95(n_pass, n_comp)
    cov_pct = round((n_comp / denom) * 100.0, 2) if denom > 0 else 0.0

    mean_progress = (
        round((sum(float(r["progress"]) for r in completed) / n_comp) * 100.0, 2) if n_comp > 0 else 0.0
    )
    pass_steps = [int(r["steps"]) for r in completed if r["passed"]]
    mean_steps_pass = round(sum(pass_steps) / len(pass_steps), 2) if pass_steps else None

    failures = Counter(r["failure_mode"] for r in records if not r["passed"])
    failure_buckets = {k: failures.get(k, 0) for k in ("timeout", "wrong_object", "grasp_slip", "crash", "other")}

    # Latency & PI throughput (successes per robot-hour)
    p50s = [float(r["latency_p50_ms"]) for r in completed]
    p95s = [float(r["latency_p95_ms"]) for r in completed]
    p99s = [float(r["latency_p99_ms"]) for r in completed]

    total_robot_s = sum(
        int(r["chunks"]) * (float(r["latency_p50_ms"]) / 1000.0 + float(r["chunk_duration_s"]))
        for r in completed
    )
    succ_per_hr = round(n_pass / (total_robot_s / 3600.0), 2) if total_robot_s > 0 else 0.0

    # Edge hardware telemetry
    peak_ram = max((float(r["peak_ram_mib"]) for r in records), default=0.0)
    peak_swap = max((float(r["swap_used_mib"]) for r in records), default=0.0)
    gpu_err12 = sum(int(r["gpu_alloc_errors"]) for r in records)
    pwrs = [float(r["mean_power_w"]) for r in completed]
    mean_power_w = round(sum(pwrs) / len(pwrs), 3) if pwrs else 0.0
    total_energy_wh = sum(float(r["mean_power_w"]) * (float(r["episode_wall_s"]) / 3600.0) for r in completed)
    wh_per_success = round(total_energy_wh / n_pass, 4) if n_pass > 0 else None
    peak_temp = max((float(r["peak_temp_c"]) for r in records), default=0.0)
    throttled_eps = sum(1 for r in records if r["thermal_throttled"])

    # Action error vs full-size stock (mandatory slot; explicit "not_paired" if unavailable)
    action_l1s = [float(r["action_l1_deg"]) for r in completed if r["action_l1_deg"] is not None]
    action_maxs = [float(r["action_max_deg"]) for r in completed if r["action_max_deg"] is not None]
    if action_l1s:
        action_fidelity: dict = {
            "status": "paired",
            "n": len(action_l1s),
            "mean_l1_deg": round(sum(action_l1s) / len(action_l1s), 4),
            "max_deg": round(max(action_maxs), 4),
        }
    else:
        action_fidelity = {"status": "not_paired", "n": 0, "mean_l1_deg": None, "max_deg": None}

    # Worst task inside this slice
    by_task: dict[str, list[bool]] = defaultdict(list)
    for r in completed:
        key = f"{r['suite']}:{r['sub_suite']}:t{r['task_id']}"
        by_task[key].append(bool(r["passed"]))
    worst_task = None
    if by_task:
        wt_key, wt_vals = min(by_task.items(), key=lambda kv: (sum(kv[1]) / len(kv[1]), kv[0]))
        worst_task = {
            "task_key": wt_key,
            "passed": sum(wt_vals),
            "n": len(wt_vals),
            "accuracy_pct": round((sum(wt_vals) / len(wt_vals)) * 100.0, 2),
        }

    return {
        "coverage": {
            "expected": denom,
            "attempted": n_attempted,
            "completed": n_comp,
            "crashed": crashed,
            "skipped": skipped,
            "coverage_pct": cov_pct,
        },
        "skill": {
            "passed": n_pass,
            "n_completed": n_comp,
            "accuracy_pct": acc_pct,
            "wilson_ci95": [ci_lo, ci_hi],
            "mean_progress_pct": mean_progress,
            "mean_steps_to_success": mean_steps_pass,
            "worst_task": worst_task,
            "failure_buckets": failure_buckets,
        },
        "speed_and_edge": {
            "latency_p50_ms": round(tel.percentile(p50s, 50), 2),
            "latency_p95_ms": round(tel.percentile(p95s, 95), 2),
            "latency_p99_ms": round(tel.percentile(p99s, 99), 2),
            "successes_per_hour": succ_per_hr,
            "peak_ram_mib": round(peak_ram, 2),
            "fits_8gb_jetson": (peak_ram <= sc.JETSON_MEM_LIMIT_MIB) and (peak_swap < 1500.0),
            "fits_8gb_noswap": (256.0 <= peak_ram <= sc.JETSON_MEM_LIMIT_MIB) and (peak_swap < 1500.0) and (gpu_err12 == 0),
            "peak_swap_mib": round(peak_swap, 2),
            "gpu_alloc_errors": gpu_err12,
            "mean_power_w": mean_power_w,
            "energy_wh_per_success": wh_per_success,
            "peak_temp_c": round(peak_temp, 2),
            "thermal_throttle_episodes": throttled_eps,
        },
        "action_fidelity": action_fidelity,
        "detector": score_detector(records),
    }


def score_paired_arms(ours: list[dict], stock: list[dict]) -> dict:
    """Paired head-to-head comparison on identical case_ids (McNemar exact + Wald 95% CI)."""
    ours_map = {r["case_id"]: r for r in ours if r["status"] == "completed"}
    stock_map = {r["case_id"]: r for r in stock if r["status"] == "completed"}
    common = sorted(set(ours_map) & set(stock_map))
    if not common:
        return {"status": "not_paired", "n_paired": 0}

    both_pass = only_ours = only_stock = both_fail = 0
    for cid in common:
        op = bool(ours_map[cid]["passed"])
        sp = bool(stock_map[cid]["passed"])
        if op and sp:
            both_pass += 1
        elif op and not sp:
            only_ours += 1
        elif (not op) and sp:
            only_stock += 1
        else:
            both_fail += 1

    n = len(common)
    diff = (only_ours - only_stock) / n
    se = math.sqrt(max(0.0, (only_ours + only_stock) - ((only_ours - only_stock) ** 2) / n)) / n
    ci_lo = round((diff - Z95 * se) * 100.0, 2)
    ci_hi = round((diff + Z95 * se) * 100.0, 2)

    return {
        "status": "paired",
        "n_paired": n,
        "both_pass": both_pass,
        "only_ours": only_ours,
        "only_stock": only_stock,
        "both_fail": both_fail,
        "ours_pct": round(((both_pass + only_ours) / n) * 100.0, 2),
        "stock_pct": round(((both_pass + only_stock) / n) * 100.0, 2),
        "diff_pp": round(diff * 100.0, 2),
        "diff_ci95_pp": [ci_lo, ci_hi],
        "mcnemar_p": round(exact_mcnemar_p(only_ours, only_stock), 6),
        "tost_2pp_p": paired_tost_p(only_ours, only_stock, n, margin_pp=2.0),
    }


def score_run(
    records: Iterable[Mapping[str, object]],
    *,
    expected_total: int = 1000,
    stock_records: Iterable[Mapping[str, object]] | None = None,
    dev_records: Iterable[Mapping[str, object]] | None = None,
) -> dict:
    """Build the complete mandatory AnvilBench scorecard dict."""
    valid = sc.validate_run(records)
    run_set = valid[0]["set"] if valid else "empty"

    overall = score_group(valid, expected_cases=expected_total)

    # 5 equal PI-style capability categories (200 each)
    by_cat: dict[str, dict] = {}
    for cat in m.CATEGORIES:
        cat_rows = [r for r in valid if r["category"] == cat]
        by_cat[cat] = score_group(cat_rows, expected_cases=200)

    # Worst category among populated categories
    populated_cats = [(c, d) for c, d in by_cat.items() if d["coverage"]["completed"] > 0]
    worst_category = None
    if populated_cats:
        wc_name, wc_data = min(populated_cats, key=lambda kv: (kv[1]["skill"]["accuracy_pct"], kv[0]))
        worst_category = {
            "category": wc_name,
            "accuracy_pct": wc_data["skill"]["accuracy_pct"],
            "n_completed": wc_data["coverage"]["completed"],
        }

    # PI-style chore breakdown
    chores = sorted({r["chore"] for r in valid})
    by_chore = {ch: score_group([r for r in valid if r["chore"] == ch]) for ch in chores}

    # Per-suite breakdown
    suites = sorted({r["suite"] for r in valid})
    by_suite = {su: score_group([r for r in valid if r["suite"] == su]) for su in suites}

    # Shift gap: shifted 4 categories minus core_and_long
    core_n = by_cat["core_and_long"]["coverage"]["completed"]
    shifted_rows = [r for r in valid if r["category"] != "core_and_long" and r["status"] == "completed"]
    shift_gap_pp = None
    if core_n > 0 and shifted_rows:
        shifted_acc = (sum(1 for r in shifted_rows if r["passed"]) / len(shifted_rows)) * 100.0
        shift_gap_pp = round(shifted_acc - by_cat["core_and_long"]["skill"]["accuracy_pct"], 2)

    # Paired head-to-head vs stock
    paired_vs_stock: dict = {"status": "not_paired", "n_paired": 0}
    if stock_records is not None:
        stock_valid = sc.validate_run(stock_records)
        paired_vs_stock = score_paired_arms(valid, stock_valid)

    # Overfitting gap: Sealed accuracy minus Dev accuracy
    overfitting_gap_pp = None
    if dev_records is not None and valid:
        dev_valid = sc.validate_run(dev_records, expected_set="anvilbench_dev")
        dev_score = score_group(dev_valid, expected_cases=expected_total)
        if dev_score["coverage"]["completed"] > 0 and overall["coverage"]["completed"] > 0:
            overfitting_gap_pp = round(
                overall["skill"]["accuracy_pct"] - dev_score["skill"]["accuracy_pct"], 2
            )

    return {
        "schema_version": sc.SCHEMA_VERSION,
        "synthetic": any(bool(r.get("synthetic", False)) for r in valid),
        "set": run_set,
        "overall": overall,
        "worst_category": worst_category,
        "gaps": {
            "shift_gap_pp": shift_gap_pp,
            "overfitting_gap_pp": overfitting_gap_pp,
        },
        "paired_vs_stock": paired_vs_stock,
        "by_category": by_cat,
        "by_chore": by_chore,
        "by_suite": by_suite,
    }


def render_markdown(card: dict) -> str:
    """Render a clean human-readable AnvilBench Markdown scorecard."""
    ov = card["overall"]
    sk = ov["skill"]
    sp = ov["speed_and_edge"]
    cov = ov["coverage"]
    det = ov["detector"]
    af = ov["action_fidelity"]
    gaps = card["gaps"]

    lines = [
        f"# AnvilBench Scorecard (`{card['set']}`)",
        "",
        "## Headline",
        f"- **Pass Rate (Accuracy):** {sk['accuracy_pct']}% (95% Wilson: {sk['wilson_ci95'][0]}–{sk['wilson_ci95'][1]}%) on {sk['n_completed']} completed cases",
        f"- **Coverage:** {cov['completed']}/{cov['expected']} ({cov['coverage_pct']}%; crashed {cov['crashed']}, skipped {cov['skipped']})",
        f"- **Speed & Throughput:** p50 {sp['latency_p50_ms']} ms | p95 {sp['latency_p95_ms']} ms | p99 {sp['latency_p99_ms']} ms | **{sp['successes_per_hour']} successes/hr**",
        f"- **Edge Hardware:** peak RAM {sp['peak_ram_mib']} MiB (8 GB fit: {sp['fits_8gb_jetson']}) | power {sp['mean_power_w']} W | energy/success {sp['energy_wh_per_success']} Wh | peak {sp['peak_temp_c']} C | GPU err12: {sp['gpu_alloc_errors']}",
        f"- **Action Fidelity vs Stock:** status `{af['status']}` | mean L1 {af['mean_l1_deg']} deg | max {af['max_deg']} deg",
        f"- **Gaps:** shift gap {gaps['shift_gap_pp']} pp | overfitting gap (Sealed - Dev) {gaps['overfitting_gap_pp']} pp",
        "",
        "## Equal 5-Way PI Capability Categories",
        "| Category | Completed | Pass % | 95% CI | Progress % | Succ/hr | p99 ms |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    if card.get("synthetic"):
        lines[1:1] = [
            "",
            "> **DRY-RUN: SYNTHETIC MOCK BACKEND, NOT A MEASUREMENT.** Every latency, RAM, power, temperature and "
            "err12 value below is a sha256-derived placeholder from `MockLiberoBackend`. Never cite it.",
        ]
    for cat, data in card["by_category"].items():
        c_cov = data["coverage"]
        c_sk = data["skill"]
        c_sp = data["speed_and_edge"]
        lines.append(
            f"| `{cat}` | {c_cov['completed']}/{c_cov['expected']} | {c_sk['accuracy_pct']} | "
            f"{c_sk['wilson_ci95'][0]}–{c_sk['wilson_ci95'][1]} | {c_sk['mean_progress_pct']} | "
            f"{c_sp['successes_per_hour']} | {c_sp['latency_p99_ms']} |"
        )

    lines += [
        "",
        "## Add-On / Watchdog Confusion Matrix",
    ]
    if det["status"] == "scored":
        lines.append(
            f"- TP {det['tp']} | FP {det['fp']} | TN {det['tn']} | FN {det['fn']} | "
            f"Precision {det['precision']} | Recall {det['recall']} | F1 {det['f1']} | "
            f"False alarms/100: {det['false_alarms_per_100_passes']} (bar <= 5: {det['passes_5_per_100_bar']}) | "
            f"ROC-AUC {det['roc_auc']} | PR-AUC {det['pr_auc']}"
        )
    else:
        lines.append("- Detector disabled on this run.")

    pv = card["paired_vs_stock"]
    if pv["status"] == "paired":
        lines += [
            "",
            "## Paired vs Stock",
            f"- n={pv['n_paired']} | both {pv['both_pass']} | only ours {pv['only_ours']} | "
            f"only stock {pv['only_stock']} | neither {pv['both_fail']} | "
            f"delta {pv['diff_pp']:+.2f} pp (95% CI {pv['diff_ci95_pp'][0]}..{pv['diff_ci95_pp'][1]}) | "
            f"McNemar p={pv['mcnemar_p']} | TOST ±2 pp p={pv.get('tost_2pp_p')}",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score an AnvilBench Suite JSONL run with all mandatory metrics.")
    parser.add_argument("--ours", required=True, type=Path, help="Path to our model's results.jsonl")
    parser.add_argument("--stock", type=Path, help="Optional stock reference results.jsonl for paired McNemar")
    parser.add_argument("--dev", type=Path, help="Optional AnvilBench-Dev results.jsonl for Sealed-minus-Dev gap")
    parser.add_argument("--expected", type=int, default=1000, help="Expected total cases for coverage denominator")
    parser.add_argument("--json-out", type=Path, help="Write full JSON scorecard to this path")
    parser.add_argument("--md-out", type=Path, help="Write Markdown scorecard to this path")
    args = parser.parse_args()

    ours = sc.read_jsonl(args.ours)
    stock = sc.read_jsonl(args.stock) if args.stock else None
    dev = sc.read_jsonl(args.dev, expected_set="anvilbench_dev") if args.dev else None
    card = score_run(ours, expected_total=args.expected, stock_records=stock, dev_records=dev)
    md = render_markdown(card)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    print(md, end="")


if __name__ == "__main__":
    main()
