import json
import os
from pathlib import Path

import pytest

from brain_ref.export_inventory import INVENTORY_PATH, checkpoint_dir, inventory_from_checkpoint

needs_checkpoint = pytest.mark.skipif(checkpoint_dir() is None, reason="lerobot/pi05_base not downloaded")


@needs_checkpoint
def test_committed_inventory_matches_checkpoint():
    committed = json.loads(Path(INVENTORY_PATH).read_text())

    assert committed == inventory_from_checkpoint(checkpoint_dir())


@needs_checkpoint
def test_inventory_counts_are_pi05_sized():
    inv = inventory_from_checkpoint(checkpoint_dir())

    # SigLIP 400M + Gemma 2B + Gemma 300M expert + projections: ~3.6B parameters.
    assert 3.3e9 < inv["total_params"] < 3.9e9
    assert inv["total_params"] == sum(
        _numel(t["shape"]) for t in inv["tensors"].values()
    )


@needs_checkpoint
@pytest.mark.skipif(os.environ.get("BRAIN_FULL") != "1", reason="loads 14.5 GB; set BRAIN_FULL=1")
def test_reference_model_matches_inventory():
    from brain_ref.pi05 import load_reference

    import torch

    sd = load_reference().state_dict()
    inv = inventory_from_checkpoint(checkpoint_dir())
    embed = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    lm_head = "paligemma_with_expert.paligemma.lm_head.weight"

    # The checkpoint stores the tied token embedding once, as lm_head; the runtime must reuse it.
    assert set(sd) - {embed} == set(inv["tensors"])
    assert torch.equal(sd[embed], sd[lm_head])


def _numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n
