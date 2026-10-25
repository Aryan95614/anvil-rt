import numpy as np

from brain_ref.probe import auroc, cross_validate


def test_auroc():
    assert auroc(np.array([0.9, 0.8, 0.1, 0.2]), np.array([True, True, False, False])) == 1.0
    assert auroc(np.array([0.1, 0.2, 0.9, 0.8]), np.array([True, True, False, False])) == 0.0


def test_probe_finds_a_planted_done_signal():
    rng = np.random.default_rng(0)
    eps = []
    for i in range(30):
        end = int(rng.integers(150, 400))
        steps = np.arange(0, end, 50)
        done = (end - steps <= 50).astype(np.float32)
        feats = rng.normal(size=(len(steps), 64)).astype(np.float32)
        feats[:, 3] += 3 * done  # the memory "knows" it is about done
        eps.append({"steps": steps, "feats": feats, "success": True, "end": end})

    r = cross_validate(eps, "about_done", lam=10.0)

    assert r["auroc_memory"] > 0.9
