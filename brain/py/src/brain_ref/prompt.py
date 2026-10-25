"""pi0.5's own input path: state normalization, 256-bin state tokens in the prompt, PaliGemma tokenization.

Matches LeRobot (`NormalizerProcessorStep` QUANTILES, `Pi05PrepareStateTokenizerProcessorStep`, `TokenizerProcessorStep`
with max_length 200, right padding). The tokenizer is Google's `paligemma_tokenizer.model` from the public big_vision
bucket (the file openpi uses), because the Hugging Face copy is gated; `make tokenizer` also converts it to the
`tokenizer.json` that brain-rt loads, and the tests check that both give the same ids.

`python -m brain_ref.prompt` writes contract/prompt_cases.json for the Rust tests.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np

MAX_TOKENS = 200
TOKENIZER_DIR = Path.home() / ".cache" / "brain" / "tokenizer"
CASES_PATH = Path(__file__).resolve().parents[3] / "contract" / "prompt_cases.json"


def normalize_state(state: np.ndarray, q01: np.ndarray, q99: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    denom = np.where(q99 - q01 == 0, eps, q99 - q01)
    return 2.0 * (state - q01) / denom - 1.0


def discretize_state(s: np.ndarray) -> np.ndarray:
    return np.digitize(s, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1


def build_prompt(task: str, state_bins: np.ndarray) -> str:
    cleaned = task.strip().replace("_", " ").replace("\n", " ")
    return f"Task: {cleaned}, State: {' '.join(map(str, state_bins))};\nAction: "


@cache
def _sentencepiece():
    import sentencepiece as spm

    return spm.SentencePieceProcessor(model_file=str(TOKENIZER_DIR / "paligemma_tokenizer.model"))


def tokenize(prompt: str, max_tokens: int = MAX_TOKENS) -> tuple[list[int], list[bool]]:
    sp = _sentencepiece()
    ids = ([sp.bos_id()] + sp.encode(prompt))[:max_tokens]
    n = len(ids)
    return ids + [0] * (max_tokens - n), [True] * n + [False] * (max_tokens - n)


def make_cases() -> list[dict]:
    rng = np.random.default_rng(0)
    q01, q99 = -rng.uniform(1, 2, 8), rng.uniform(1, 2, 8)
    cases = []
    for name, task, state in [
        ("basic", "pick up the cup", rng.uniform(-1, 1, 8) * q99),
        ("state_out_of_range", "make_coffee", np.array([-9.0, 9.0, 0.0, 1.0, -1.0, 0.5, 2.5, -2.5])),
        ("unicode_task", "  put the café ☕ cup\non the über tray ", rng.uniform(-1, 1, 8)),
        ("long_prompt_truncates", "stack " * 300, rng.uniform(-1, 1, 8)),
    ]:
        bins = discretize_state(normalize_state(state, q01, q99))
        prompt = build_prompt(task, bins)
        ids, mask = tokenize(prompt)
        cases.append({"name": name, "task": task, "state": state.tolist(), "q01": q01.tolist(), "q99": q99.tolist(),
                      "bins": bins.tolist(), "prompt": prompt, "ids": ids, "mask": mask})
    return cases


if __name__ == "__main__":
    CASES_PATH.parent.mkdir(parents=True, exist_ok=True)
    CASES_PATH.write_text(json.dumps(make_cases(), indent=1, ensure_ascii=False) + "\n")
    print("wrote", CASES_PATH)
