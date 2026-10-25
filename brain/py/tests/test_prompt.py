import numpy as np
import pytest
import torch

from brain_ref.prompt import (
    MAX_TOKENS,
    TOKENIZER_DIR,
    build_prompt,
    discretize_state,
    normalize_state,
    tokenize,
)

needs_tokenizer = pytest.mark.skipif(
    not (TOKENIZER_DIR / "paligemma_tokenizer.model").exists(), reason="run `make tokenizer` first"
)


def lerobot_prompt(task: str, normalized_state: np.ndarray) -> str:
    from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
    from lerobot.processor.converters import create_transition
    from lerobot.lerobot_types import TransitionKey
    from lerobot.utils.constants import OBS_STATE

    step = Pi05PrepareStateTokenizerProcessorStep()
    t = create_transition(
        observation={OBS_STATE: torch.tensor(normalized_state[None], dtype=torch.float32)},
        complementary_data={"task": [task]},
    )
    return step(t)[TransitionKey.COMPLEMENTARY_DATA]["task"][0]


@pytest.mark.parametrize("task", ["pick up the cup", "  make_coffee\nnow  ", "café ☕ über"])
def test_prompt_matches_lerobot_step(task):
    s = np.array([-1.5, -1.0, -0.2, 0.0, 0.42, 0.999, 1.0, 2.0])

    assert build_prompt(task, discretize_state(s)) == lerobot_prompt(task, s)


def test_discretize_edges():
    s = np.array([-1.5, -1.0, -0.9921875, 0.0, 0.999, 1.0, 2.0])

    assert discretize_state(s).tolist() == [-1, 0, 1, 128, 255, 255, 255]


def test_normalize_quantiles():
    x = np.array([0.0, 5.0, 10.0, 3.0])
    q01 = np.array([0.0, 0.0, 0.0, 3.0])
    q99 = np.array([10.0, 10.0, 10.0, 3.0])  # last dim: zero range uses eps, like LeRobot

    np.testing.assert_allclose(normalize_state(x, q01, q99), [-1.0, 0.0, 1.0, -1.0])


@needs_tokenizer
def test_tokenize_pads_and_masks():
    ids, mask = tokenize("Task: pick up the cup;\nAction: ")

    assert len(ids) == len(mask) == MAX_TOKENS
    assert ids[0] == 2  # <bos>
    n = sum(mask)
    assert all(mask[:n]) and not any(mask[n:]) and all(i == 0 for i in ids[n:])


@needs_tokenizer
def test_long_prompt_truncates():
    ids, mask = tokenize("Task: " + "word " * 500 + ";\nAction: ")

    assert len(ids) == MAX_TOKENS and all(mask)


@needs_tokenizer
def test_tokenizer_json_matches_sentencepiece():
    import sentencepiece as spm
    from tokenizers import Tokenizer

    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER_DIR / "paligemma_tokenizer.model"))
    tj = Tokenizer.from_file(str(TOKENIZER_DIR / "tokenizer.json"))
    for s in ["Task: pick up the cup, State: 127 3 -1 255;\nAction: ", "café ☕ über", "  a\tb\n\nc  ", "1234567890"]:
        assert tj.encode(s).ids == [sp.bos_id()] + sp.encode(s), s
