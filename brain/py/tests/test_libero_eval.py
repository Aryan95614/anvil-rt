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
