"""Self-contained dark-mode HTML report & side-by-side video viewer for AnvilBench runs.

Pure Python stdlib (zero external CDN dependencies). Renders:
- Headline KPI strip (pass rate + CI, coverage, p50/p99 latency, successes/hr, 8 GB fit, power, gaps)
- Equal 5-way PI capability bar chart + PI chore bar chart
- Add-on/watchdog confusion matrix & paired McNemar vs stock banner
- Filterable episode gallery with side-by-side HTML5 `<video>` playback (ours vs stock)
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Iterable, Mapping

import schema as sc
import scorer as sr

CATEGORY_LABELS = {
    "core_and_long": "Core & Long Jobs",
    "new_scenes_and_visuals": "New Scenes & Visuals",
    "instruction_following": "Instruction Following",
    "moved_objects_and_new_tasks": "Moved Objects & New Tasks",
    "cross_robot_and_whole_home": "Cross-Robot & Whole-Home",
}


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _bar_rows_html(groups: Mapping[str, dict], labels: Mapping[str, str] | None = None) -> str:
    rows: list[str] = []
    for key, data in groups.items():
        name = labels.get(key, key) if labels else key
        sk = data["skill"]
        cov = data["coverage"]
        sp = data["speed_and_edge"]
        pct = float(sk["accuracy_pct"])
        ci_lo, ci_hi = sk["wilson_ci95"]
        rows.append(
            f"""
            <div class="bar-row">
              <div class="bar-meta">
                <span class="bar-name">{_esc(name)}</span>
                <span class="bar-stats">{pct:.1f}% ({ci_lo:.1f}–{ci_hi:.1f}%) · {cov['completed']}/{cov['expected']} · {sp['successes_per_hour']} succ/hr</span>
              </div>
              <div class="bar-track"><div class="bar-fill" style="width:{min(100.0, max(0.0, pct)):.1f}%"></div></div>
            </div>
            """
        )
    return "\n".join(rows)


def _video_block(label: str, path: str | None) -> str:
    if not path:
        return f'<div class="vid-slot empty"><span>{_esc(label)}: no video saved</span></div>'
    return (
        f'<div class="vid-slot">'
        f'<div class="vid-label">{_esc(label)}</div>'
        f'<video controls preload="metadata" src="{_esc(path)}"></video>'
        f"</div>"
    )


def render_report_html(
    card: dict,
    records: Iterable[Mapping[str, object]],
    *,
    stock_records: Iterable[Mapping[str, object]] | None = None,
    title: str = "AnvilBench Suite Report",
) -> str:
    """Render a complete self-contained HTML string for one AnvilBench run."""
    ours = sc.validate_run(records)
    stock_map: dict[str, dict] = {}
    if stock_records is not None:
        for r in sc.validate_run(stock_records):
            stock_map[r["case_id"]] = r

    ov = card["overall"]
    sk = ov["skill"]
    cov = ov["coverage"]
    sp = ov["speed_and_edge"]
    det = ov["detector"]
    af = ov["action_fidelity"]
    gaps = card["gaps"]
    pv = card["paired_vs_stock"]

    cat_bars = _bar_rows_html(card["by_category"], CATEGORY_LABELS)
    chore_bars = _bar_rows_html(card["by_chore"])

    if det["status"] == "scored":
        bar_badge = "PASS" if det["passes_5_per_100_bar"] else "FAIL"
        det_html = (
            f"TP <b>{det['tp']}</b> · FP <b>{det['fp']}</b> · TN <b>{det['tn']}</b> · FN <b>{det['fn']}</b> | "
            f"Precision <b>{det['precision']}</b> · Recall <b>{det['recall']}</b> · F1 <b>{det['f1']}</b> | "
            f"False alarms/100: <b>{det['false_alarms_per_100_passes']}</b> ({bar_badge}) | "
            f"ROC-AUC <b>{det['roc_auc']}</b> · PR-AUC <b>{det['pr_auc']}</b>"
        )
    else:
        det_html = "Detector disabled on this run."

    if pv["status"] == "paired":
        paired_html = (
            f"Paired n=<b>{pv['n_paired']}</b> | Both pass <b>{pv['both_pass']}</b> · Only ours <b>{pv['only_ours']}</b> · "
            f"Only stock <b>{pv['only_stock']}</b> · Both fail <b>{pv['both_fail']}</b> | "
            f"Delta <b>{pv['diff_pp']:+.2f} pp</b> (95% CI {pv['diff_ci95_pp'][0]}..{pv['diff_ci95_pp'][1]}) · "
            f"McNemar p=<b>{pv['mcnemar_p']}</b>"
        )
    else:
        paired_html = "No paired stock reference run attached yet."

    categories_opt = "".join(
        f'<option value="{_esc(c)}">{_esc(CATEGORY_LABELS.get(c, c))}</option>' for c in card["by_category"]
    )
    chores_opt = "".join(f'<option value="{_esc(c)}">{_esc(c)}</option>' for c in card["by_chore"])

    cards_html: list[str] = []
    for r in ours:
        cid = r["case_id"]
        outcome = "pass" if r["passed"] else ("crash" if r["status"] == "crashed" else "fail")
        badge_cls = "badge-pass" if r["passed"] else "badge-fail"
        stock_r = stock_map.get(cid)
        stock_note = ""
        if stock_r is not None:
            stock_note = f" · Stock: {'PASS' if stock_r['passed'] else 'FAIL'}"
        vids = _video_block("Ours", r.get("video_path"))
        if stock_r is not None:
            vids += _video_block("Stock", stock_r.get("video_path"))
        cards_html.append(
            f"""
            <article class="ep-card" data-cat="{_esc(r['category'])}" data-chore="{_esc(r['chore'])}" data-outcome="{_esc(outcome)}" data-fail="{_esc(r['failure_mode'])}">
              <div class="ep-head">
                <span class="badge {badge_cls}">{_esc(outcome.upper())}</span>
                <code class="ep-id">{_esc(cid)}</code>
                <span class="ep-meta">p50 {r['latency_p50_ms']}ms · p99 {r['latency_p99_ms']}ms · prog {float(r['progress'])*100:.0f}% · {r['steps']} steps · fail:{_esc(r['failure_mode'])}{_esc(stock_note)}</span>
              </div>
              <div class="vid-grid">{vids}</div>
            </article>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; --bad:#f85149; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif; line-height:1.45; }}
  h1,h2 {{ margin:0 0 12px; }}
  .sub {{ color:var(--muted); margin-bottom:20px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:24px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .kpi .k {{ font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }}
  .kpi .v {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .kpi .d {{ font-size:12px; color:var(--muted); margin-top:4px; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:18px; }}
  .bar-row {{ margin-bottom:12px; }}
  .bar-meta {{ display:flex; justify-content:space-between; font-size:13px; margin-bottom:4px; gap:8px; flex-wrap:wrap; }}
  .bar-name {{ font-weight:600; }}
  .bar-stats {{ color:var(--muted); }}
  .bar-track {{ height:10px; background:#21262d; border-radius:999px; overflow:hidden; }}
  .bar-fill {{ height:100%; background:linear-gradient(90deg,#1f6feb,#58a6ff); }}
  .filters {{ display:flex; gap:10px; flex-wrap:wrap; margin-bottom:14px; }}
  select {{ background:#0d1117; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; }}
  .ep-card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; margin-bottom:12px; }}
  .ep-head {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:10px; }}
  .ep-id {{ font-size:12px; color:var(--accent); }}
  .ep-meta {{ font-size:12px; color:var(--muted); }}
  .badge {{ font-size:11px; font-weight:700; padding:2px 8px; border-radius:999px; }}
  .badge-pass {{ background:rgba(63,185,80,.18); color:var(--ok); }}
  .badge-fail {{ background:rgba(248,81,73,.18); color:var(--bad); }}
  .vid-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:10px; }}
  .vid-slot {{ background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:8px; }}
  .vid-slot.empty {{ color:var(--muted); font-size:12px; display:flex; align-items:center; justify-content:center; min-height:80px; }}
  .vid-label {{ font-size:12px; color:var(--muted); margin-bottom:4px; }}
  video {{ width:100%; border-radius:6px; background:#000; }}
</style>
</head>
<body>
  <h1>{_esc(title)}</h1>
  <div class="sub">Split: <code>{_esc(card['set'])}</code> · Action fidelity vs stock: <code>{_esc(af['status'])}</code> (L1 {_esc(af['mean_l1_deg'])} deg, max {_esc(af['max_deg'])} deg)</div>

  <section class="kpi-grid">
    <div class="kpi"><div class="k">Pass Rate (Accuracy)</div><div class="v">{sk['accuracy_pct']}%</div><div class="d">95% Wilson: {sk['wilson_ci95'][0]}–{sk['wilson_ci95'][1]}%</div></div>
    <div class="kpi"><div class="k">Coverage</div><div class="v">{cov['completed']}/{cov['expected']}</div><div class="d">{cov['coverage_pct']}% · crashed {cov['crashed']} · skipped {cov['skipped']}</div></div>
    <div class="kpi"><div class="k">Throughput &amp; Latency</div><div class="v">{sp['successes_per_hour']} /hr</div><div class="d">p50 {sp['latency_p50_ms']} ms · p99 {sp['latency_p99_ms']} ms</div></div>
    <div class="kpi"><div class="k">Edge Fit &amp; Power</div><div class="v">{sp['peak_ram_mib']} MiB</div><div class="d">8 GB fit: {sp['fits_8gb_jetson']} · {sp['mean_power_w']} W · {sp['energy_wh_per_success']} Wh/pass · err12: {sp['gpu_alloc_errors']}</div></div>
    <div class="kpi"><div class="k">Generalization Gaps</div><div class="v">Shift: {_esc(gaps['shift_gap_pp'])} pp</div><div class="d">Sealed − Dev: {_esc(gaps['overfitting_gap_pp'])} pp</div></div>
  </section>

  <section class="panel">
    <h2>Equal 5-Way PI Capability Split</h2>
    {cat_bars}
  </section>

  <section class="panel">
    <h2>PI Chore View</h2>
    {chore_bars}
  </section>

  <section class="panel">
    <h2>Add-On Confusion Matrix &amp; Paired Head-to-Head</h2>
    <p>{det_html}</p>
    <p>{paired_html}</p>
  </section>

  <section>
    <h2>Episode Rollouts &amp; Side-by-Side Video Gallery</h2>
    <div class="filters">
      <select id="f-cat"><option value="">All Categories</option>{categories_opt}</select>
      <select id="f-chore"><option value="">All Chores</option>{chores_opt}</select>
      <select id="f-outcome"><option value="">All Outcomes</option><option value="pass">Pass</option><option value="fail">Fail</option><option value="crash">Crash</option></select>
    </div>
    <div id="ep-list">
      {"".join(cards_html)}
    </div>
  </section>

<script>
(function() {{
  const fc = document.getElementById('f-cat');
  const fch = document.getElementById('f-chore');
  const fo = document.getElementById('f-outcome');
  function apply() {{
    document.querySelectorAll('.ep-card').forEach(el => {{
      const ok = (!fc.value || el.dataset.cat === fc.value)
        && (!fch.value || el.dataset.chore === fch.value)
        && (!fo.value || el.dataset.outcome === fo.value);
      el.style.display = ok ? '' : 'none';
    }});
  }}
  [fc, fch, fo].forEach(s => s.addEventListener('change', apply));
}})();
</script>
</body>
</html>
"""


def build_report_html(
    card: dict,
    records: Iterable[Mapping[str, object]],
    out_path: Path,
    *,
    stock_records: Iterable[Mapping[str, object]] | None = None,
    title: str = "AnvilBench Suite Report",
) -> Path:
    """Write the self-contained HTML report to `out_path`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        render_report_html(card, records, stock_records=stock_records, title=title),
        encoding="utf-8",
    )
    return out_path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build a local HTML video & scorecard viewer from results.jsonl.")
    parser.add_argument("--ours", required=True, type=Path)
    parser.add_argument("--stock", type=Path)
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--expected", type=int, default=1000)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--title", default="AnvilBench Suite Report")
    args = parser.parse_args()

    ours = sc.read_jsonl(args.ours)
    stock = sc.read_jsonl(args.stock) if args.stock else None
    dev = sc.read_jsonl(args.dev, expected_set="anvilbench_dev") if args.dev else None
    card = sr.score_run(ours, expected_total=args.expected, stock_records=stock, dev_records=dev)
    build_report_html(card, ours, args.out, stock_records=stock, title=args.title)
    print(json.dumps({"report_html": str(args.out), "episodes": len(ours)}))


if __name__ == "__main__":
    main()
