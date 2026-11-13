import os
import stat
import sys

import pytest
import torch

from brain_ref.libero_eval import GATED, TOKENIZER, BrainRt, use_local_tokenizer

FAKE_SERVE = """#!{python}
import sys, torch
from safetensors.torch import load_file, save_file
print("ready", flush=True)
for line in sys.stdin:
    t = load_file(line.strip())
    save_file({{"actions": t["noise"] * 2 + t["image_mask"].sum()}}, line.strip() + ".out.safetensors")
    print("ok", flush=True)
"""


@pytest.mark.skipif(not TOKENIZER.exists(), reason="run `make tokenizer` first")
def test_local_tokenizer_matches_sentencepiece():
    import sentencepiece as spm

    import lerobot.processor.tokenizer_processor as tp

    use_local_tokenizer()
    tok = tp.AutoTokenizer.from_pretrained(GATED)
    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER.parent / "paligemma_tokenizer.model"))
    s = "Task: put both the alphabet soup and the tomato sauce in the basket, State: 12 128 255;\nAction: "

    out = tok(s, max_length=200, padding="max_length", truncation=True)

    n = sum(out["attention_mask"])
    assert out["input_ids"][:n] == [sp.bos_id()] + sp.encode(s)
    assert out["input_ids"][n:] == [0] * (200 - n)


def test_brain_rt_protocol(tmp_path):
    fake = tmp_path / "brain-rt"
    fake.write_text(FAKE_SERVE.format(python=sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    rt = BrainRt(str(fake), "unused")
    images = [torch.zeros(1, 3, 224, 224)] * 3
    masks = [torch.tensor([True]), torch.tensor([True]), torch.tensor([False])]
    noise = torch.randn(1, 50, 32)

    out = rt.sample(images, masks, torch.zeros(1, 200, dtype=torch.long), torch.ones(1, 200, dtype=torch.bool), noise)

    torch.testing.assert_close(out, noise * 2 + 2)
    rt.proc.kill()


def test_pool_memory_shape_and_masking():
    from brain_ref.libero_eval import pool_memory

    pad = torch.tensor([[1.0, 1.0, 0.0]])
    out = {"prefix_pad": pad}
    for i in range(2):
        out[f"k_{i:02}"] = torch.stack([torch.full((4,), 1.0), torch.full((4,), 3.0), torch.full((4,), 100.0)])[None, None]
        out[f"v_{i:02}"] = out[f"k_{i:02}"] * 2

    f = pool_memory(out)

    assert f.shape == (2 * 2 * 2 * 4,)
    assert f[:4].tolist() == [2.0] * 4  # mean over the two real tokens; the padded 100s are ignored
    assert f[16:20].tolist() == [3.0] * 4  # "last" pooling = last real token


def test_offset_init_states_shifts_start_layout():
    from brain_ref.libero_eval import offset_init_states

    class Env:
        def __init__(self, episode_index=0):
            self.init_state_id = episode_index

    offset_init_states(Env, 5)

    assert [Env(i).init_state_id for i in range(3)] == [5, 6, 7]
