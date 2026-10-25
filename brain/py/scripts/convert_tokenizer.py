"""Convert Google's paligemma_tokenizer.model (SentencePiece) to tokenizer.json for brain-rt's `tokenizers` crate.

Runs under transformers 4.46 (`make tokenizer`): transformers 5's slow->fast converter is broken for Gemma. Checks that
the converted tokenizer gives the same ids as SentencePiece (with <bos>) before writing it.
"""

import os

import sentencepiece as spm
from tokenizers import Tokenizer
from transformers import GemmaTokenizerFast

d = os.path.expanduser("~/.cache/brain/tokenizer")
model = f"{d}/paligemma_tokenizer.model"
fast = GemmaTokenizerFast(vocab_file=model, from_slow=True)
fast.backend_tokenizer.save(f"{d}/tokenizer.json")
sp, tj = spm.SentencePieceProcessor(model_file=model), Tokenizer.from_file(f"{d}/tokenizer.json")
for s in ["Task: pick up the cup, State: 127 3 -1 255;\nAction: ", "café ☕ über", "  a\tb\n\nc  "]:
    assert tj.encode(s).ids == [sp.bos_id()] + sp.encode(s), s
print("tokenizer.json matches SentencePiece ->", f"{d}/tokenizer.json")
