"""The delay scheduler (brain_ref.rtc_sim): which chunk and index each control step plays, per arm."""

import pytest
import torch

pytest.importorskip("lerobot")

from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: E402

from brain_ref import rtc_sim  # noqa: E402

D, S, STEPS = 3, 5, 20


def run(arm: str):
    """Plays STEPS steps; each chunk's action encodes (chunk number, index), so the trace shows what played when."""
    orig = PI05Policy.reset, PI05Policy.select_action
    rtc_sim.install(arm, D, S)
    calls, prefixes = [], []

    class Fake(PI05Policy):
        def __init__(self):  # no network
            from lerobot.policies.pi05.configuration_pi05 import PI05Config

            torch.nn.Module.__init__(self)
            self.config = PI05Config()

        def predict_action_chunk(self, batch, **kw):
            prefixes.append(rtc_sim.REQUEST["prefix"])
            n = len(calls)
            calls.append(batch["t"])
            c = torch.zeros(1, 50, 7)
            c[0, :, 0] = n
            c[0, :, 1] = torch.arange(50)
            return c

    try:
        p = Fake()
        p.reset()
        trace = [tuple(p.select_action({"t": t})[0, :2].tolist()) for t in range(STEPS)]
    finally:
        PI05Policy.reset, PI05Policy.select_action = orig
    return trace, calls, prefixes


def test_sync_replans_every_s_steps_without_delay():
    trace, calls, _ = run("sync")
    assert calls == [0, 5, 10, 15]
    assert trace[:6] == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 0)]


def test_pause_holds_still_for_d_steps():
    trace, calls, _ = run("pause")
    zero, grip = rtc_sim.hold_action()
    assert calls[:2] == [0, 5]  # observed at the start of the pause
    for t in range(5, 8):  # d held steps: zero motion, gripper of the last action
        assert trace[t][1] == pytest.approx(float(zero[1]), abs=1e-6)
    assert trace[8] == (1, 0)  # then the new chunk from its start


def test_async_keeps_playing_then_jumps_to_index_d():
    for arm in ("naive", "inpaint"):
        trace, calls, prefixes = run(arm)
        assert calls[:3] == [0, 5, 10]  # observe at s, then every s steps of each new chunk
        assert trace[5:8] == [(0, 5), (0, 6), (0, 7)]  # old chunk keeps playing during inference
        assert trace[8] == (1, 3)  # new chunk at index d
        assert trace[10:14] == [(1, 5), (1, 6), (1, 7), (2, 3)]  # one cycle = s steps
        if arm == "naive":
            assert all(p is None for p in prefixes)
        else:  # committed actions: what plays during the inference
            assert prefixes[0] is None and prefixes[1][0, :, 1].tolist() == [5, 6, 7]


def test_bounds_are_checked():
    with pytest.raises(ValueError):
        rtc_sim.install("naive", 30, 25)


def test_summary_pairs_episodes(tmp_path):
    import json

    for arm, succ in (("sync", [True, True, False]), ("naive", [True, False, False])):
        d = tmp_path / arm / "libero_10-t0"
        d.mkdir(parents=True)
        (d / "eval_info.json").write_text(json.dumps({"per_task": [
            {"task_group": "libero_10", "task_id": 0, "metrics": {"successes": succ}}]}))
    s = rtc_sim.summarize(tmp_path)
    assert s["arms"]["sync"]["success"] == 2 and s["arms"]["naive"]["success"] == 1
    assert "naive vs sync" not in s["pairs"]  # only the listed comparisons
