"""Inference delay in LIBERO, and real-time chunking (RTC) against it.

LIBERO freezes the world while the policy thinks, so a plain eval never pays for a slow brain. On the robot it does: a
chunk takes `d` control steps to compute (Jetson 0.745 s = 15 steps at LIBERO's 20 Hz). This replaces LeRobot's
`select_action` with a scheduler that charges that delay, one arm per run (BRAIN_RTC_ARM):

- sync    the ceiling: no delay at all (today's eval), a new chunk every `s` steps.
- pause   today's robot: every `s` steps it stops for `d` steps (zero motion, gripper held) while the next chunk is
          computed from the observation at the stop, then plays it from its start.
- naive   asynchronous: at step `s` of a chunk the next one is computed from that observation while the robot keeps
          playing the old chunk's actions s..s+d-1; then it jumps to the new chunk at index d (no regard for continuity).
- inpaint as naive, but the new chunk is generated to continue the d committed actions (brain-rt RtcMode::Inpaint,
          stock weights, no training).
- trained as inpaint with training-time RTC (Physical Intelligence, arXiv 2512.05964): needs a checkpoint fine-tuned
          with LeRobot `policy.rtc_training_max_delay >= d`.

Needs d <= s <= 50 - d (RTC paper's bound). BRAIN_RTC_D and BRAIN_RTC_S set them (default 15 and 25). An episode's
first chunk is computed with the robot standing still in every arm.
"""

import glob
import os
from pathlib import Path

import torch

ARMS = ("sync", "pause", "naive", "inpaint", "trained")
# The committed actions (B, d, A) for the chunk being computed, read by libero_eval's brain-rt hook. Kept here, not in
# libero_eval: run as `python -m brain_ref.libero_eval` that module is `__main__`, a different object.
REQUEST: dict = {"prefix": None, "trained": False}


def hold_action(repo: str = "lerobot/pi05_libero_finetuned") -> tuple[torch.Tensor, int]:
    """The normalized action that means 'do not move' (zero end-effector delta), and the gripper's index (held as is).
    LIBERO actions are MEAN_STD normalized: zero is (0 - mean) / std."""
    from safetensors.torch import load_file

    hub = Path.home() / ".cache/huggingface/hub" / f"models--{repo.replace('/', '--')}" / "snapshots"
    f = glob.glob(str(hub / "*" / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))[0]
    st = load_file(f)
    return -st["action.mean"] / (st["action.std"] + 1e-8), st["action.mean"].numel() - 1


def install(arm: str, d: int, s: int) -> None:
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    if arm not in ARMS:
        raise ValueError(f"BRAIN_RTC_ARM must be one of {ARMS}, got {arm!r}")
    if not 0 < d <= s <= 50 - d:
        raise ValueError(f"needs 0 < d <= s <= 50 - d, got d={d} s={s}")
    zero, grip = hold_action()
    reset = PI05Policy.reset

    def new_reset(self):
        reset(self)
        self._rtc = {"chunk": None, "k": 0, "pending": None, "paused": 0, "last": None}

    def predict(self, batch, prefix=None):
        REQUEST["prefix"], REQUEST["trained"] = prefix, arm == "trained"
        try:
            return self.predict_action_chunk(batch)
        finally:
            REQUEST["prefix"] = None

    @torch.no_grad()
    def select_action(self, batch, *, noise=None):
        self.eval()
        st = self._rtc
        if st["chunk"] is None:  # episode start: computed while standing still, in every arm
            st["chunk"], st["k"] = predict(self, batch), 0
        if arm == "sync" and st["k"] == s:
            st["chunk"], st["k"] = predict(self, batch), 0
        elif arm == "pause" and st["k"] == s:
            if st["paused"] == 0:
                st["pending"] = predict(self, batch)
            if st["paused"] < d:
                st["paused"] += 1
                hold = zero.to(st["last"]).expand_as(st["last"]).clone()
                hold[:, grip] = st["last"][:, grip]
                return hold
            st["chunk"], st["k"], st["paused"], st["pending"] = st["pending"], 0, 0, None
        elif arm in ("naive", "inpaint", "trained"):
            if st["pending"] is not None and st["k"] == s + d:  # the new chunk is ready: its index d is "now"
                st["chunk"], st["k"], st["pending"] = st["pending"], d, None
            if st["k"] == s:  # observe now; actions s..s+d-1 of this chunk play while the next one is computed
                st["pending"] = predict(self, batch, None if arm == "naive" else st["chunk"][:, s : s + d])
        a = st["chunk"][:, st["k"]]
        st["k"] += 1
        st["last"] = a
        return a

    PI05Policy.reset = new_reset
    PI05Policy.select_action = select_action


def install_from_env() -> None:
    if arm := os.environ.get("BRAIN_RTC_ARM"):
        install(arm, int(os.environ.get("BRAIN_RTC_D", "15")), int(os.environ.get("BRAIN_RTC_S", "25")))


PAIRS = [("pause", "sync"), ("naive", "pause"), ("inpaint", "naive"), ("inpaint", "pause"), ("trained", "inpaint")]


def summarize(root: Path) -> dict:
    """Per arm: successes over the same 100 starts (Wilson 95% interval); per pair of arms: episodes only one of them
    solved and the exact McNemar p (brain_ref.libero_summary)."""
    import json
    from math import sqrt

    from brain_ref.libero_summary import mcnemar_p

    res: dict[str, dict] = {}
    for f in sorted(root.glob("*/*-t*/eval_info.json")):
        for t in json.loads(f.read_text())["per_task"]:
            for ep, ok in enumerate(t["metrics"]["successes"]):
                res.setdefault(f.parent.parent.name, {})[(t["task_group"], int(t["task_id"]), ep)] = bool(ok)
    out = {"arms": {}, "pairs": {}}
    for arm, r in res.items():
        n, k = len(r), sum(r.values())
        z, p = 1.96, k / n
        c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        out["arms"][arm] = {"episodes": n, "success": k, "pct": round(100 * p, 1), "ci95": [round(100 * (c - h), 1), round(100 * (c + h), 1)]}
    for a, b in PAIRS:
        if a in res and b in res:
            common = res[a].keys() & res[b].keys()
            only_a = sum(res[a][e] and not res[b][e] for e in common)
            only_b = sum(res[b][e] and not res[a][e] for e in common)
            out["pairs"][f"{a} vs {b}"] = {"episodes": len(common), f"only_{a}": only_a, f"only_{b}": only_b,
                                            "mcnemar_p": round(mcnemar_p(only_a, only_b), 4)}
    return out


if __name__ == "__main__":  # python -m brain_ref.rtc_sim <root with <arm>/<suite>-t<task>/eval_info.json> [out.json]
    import json
    import sys

    s = summarize(Path(sys.argv[1]))
    print(json.dumps(s, indent=1))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(s, indent=1))
