import json

from brain_ref.libero_summary import load, mcnemar_p, summarize


def test_mcnemar_p():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(3, 3) == 1.0
    assert abs(mcnemar_p(0, 6) - 2 / 64) < 1e-12  # all 6 discordant pairs one way


def test_pairs_episodes_across_arms(tmp_path):
    for arm, succ in [("stock", [True, True, False]), ("ours", [True, False, True])]:
        d = tmp_path / f"{arm}-libero_10-t4"
        d.mkdir()
        (d / "eval_info.json").write_text(json.dumps({"per_task": [{"task_id": 4, "metrics": {"successes": succ}}]}))

    r = summarize(load(tmp_path))["libero_10"]

    assert (r["episodes"], r["stock_success"], r["ours_success"], r["both"], r["only_stock"], r["only_ours"]) == (3, 2, 2, 1, 1, 1)


def test_skips_suites_without_pairs(tmp_path):
    d = tmp_path / "stock-libero_spatial-t0"
    d.mkdir()
    (d / "eval_info.json").write_text(json.dumps({"per_task": [{"task_id": 0, "metrics": {"successes": [True]}}]}))

    assert summarize(load(tmp_path)) == {}
