import json

from brain_ref.quant_study import collect, summarize


def write(d, suite, task, successes):
    (d / f"{suite}-t{task}").mkdir(parents=True)
    info = {"per_task": [{"task_group": suite, "task_id": task, "metrics": {"successes": successes}}]}
    (d / f"{suite}-t{task}" / "eval_info.json").write_text(json.dumps(info))


def test_offset_runs_merge_and_pair_against_base(tmp_path):
    root, base = tmp_path / "study", tmp_path / "trt"
    write(base, "libero_10", 0, [True, True, True])
    write(root / "base-x3", "libero_10", 0, [True, False])
    write(root / "vlm4", "libero_10", 0, [True, False, True])
    write(root / "vlm4-x3", "libero_10", 0, [False, False])
    write(root / "expert8", "libero_10", 1, [True])  # no base episode in common: not paired

    s = summarize(collect(root, base))

    assert s["arms"]["base"]["episodes"] == 5 and s["arms"]["base"]["success"] == 4
    assert s["arms"]["vlm4"]["episodes"] == 5 and s["arms"]["vlm4"]["success"] == 2
    v = s["vs_base"]["vlm4"]
    assert (v["episodes"], v["only_arm"], v["only_base"]) == (5, 0, 2)  # layouts 1 and 3
    assert "expert8" not in s["vs_base"]
