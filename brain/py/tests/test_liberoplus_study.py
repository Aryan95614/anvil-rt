import json

from brain_ref.liberoplus_study import length_rule, paired, sample, score

CATS = ["Camera Viewpoints", "Robot Initial States", "Language Instructions", "Light Conditions",
        "Background Textures", "Sensor Noise", "Objects Layout"]


def fake_classification():
    return {s: [{"id": i + 1, "name": f"{s}_{i}", "category": CATS[i % 7], "difficulty_level": 1 + i % 5}
                for i in range(700)] for s in ("libero_spatial", "libero_10")}


def test_sample_is_stratified_and_frozen():
    t = sample(fake_classification())
    assert len(t) == 300
    for s in ("libero_spatial", "libero_10"):
        counts = [sum(x["suite"] == s and x["category"] == c for x in t) for c in CATS]
        assert sorted(counts) == [21] * 4 + [22] * 3  # 150 = 7 x 21 + 3
    assert all(x["name"] == f"{x['suite']}_{x['task']}" for x in t)  # task index = id - 1
    assert t == sample(fake_classification())  # same seed, same list


def test_paired_gain_rule():
    a = {i: i < 40 for i in range(100)}
    b = {i: i < 20 for i in range(100)}
    r = paired(a, b, range(100))
    assert (r["wins"], r["losses"]) == (20, 0) and r["gain"]
    assert not paired(b, a, range(100))["gain"]


def test_length_rule():
    assert length_rule([-10, -12, -8, -11, -9])["shorter"]
    assert not length_rule([-10, 10, -5, 5, 0])["shorter"]


def test_score_reads_layout(tmp_path):
    tasks = [{"suite": "libero_10", "task": i, "category": CATS[i % 7]} for i in range(10)]
    for arm, ok in (("ad-ctl", lambda i: i < 5), ("ad-flare", lambda i: i < 8)):
        for i in range(10):
            d = tmp_path / arm / f"libero_10-t{i}"
            d.mkdir(parents=True)
            d.joinpath("eval_info.json").write_text(json.dumps(
                {"per_task": [{"task_group": "libero_10", "task_id": i, "metrics": {"successes": [ok(i)]}}]}))
    r = score(tmp_path, tasks)
    assert r["arms"]["ad-flare"]["success"] == 8 and r["vs_control"]["ad-flare"]["wins"] == 3
