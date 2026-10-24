import torch

from brain_ref.gemma_blocks import GemmaRMSNorm
from brain_ref.golden import read_golden, write_golden


def test_roundtrip(tmp_path):
    path = tmp_path / "g.safetensors"
    tensors = {"input": torch.randn(2, 3), "output": torch.arange(6.0).reshape(2, 3)}
    write_golden(str(path), tensors, {"layer": "toy", "seed": "0"})

    got, meta = read_golden(str(path))

    assert set(got) == {"input", "output"}
    assert torch.equal(got["input"], tensors["input"])
    assert torch.equal(got["output"], tensors["output"])
    assert meta == {"layer": "toy", "seed": "0"}


def test_rmsnorm_matches_formula():
    torch.manual_seed(0)
    norm = GemmaRMSNorm(8, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(8))
    x = torch.randn(2, 4, 8)

    expected = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + norm.weight)

    assert torch.allclose(norm(x), expected, atol=1e-6)
