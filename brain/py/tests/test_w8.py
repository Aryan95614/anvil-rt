import torch

from brain_ref.w8 import dequantize_rows, is_linear_weight, quantize_rows


def test_roundtrip_error_bound():
    torch.manual_seed(0)
    w = torch.randn(64, 256) * torch.logspace(-3, 1, 64)[:, None]

    q, scale = quantize_rows(w)

    assert q.dtype == torch.uint8 and scale.shape == (64,)
    err = (w - dequantize_rows(q, scale)).abs()
    assert torch.all(err <= scale[:, None] / 2 + 1e-7)


def test_zero_row():
    w = torch.zeros(3, 8)
    w[1] = torch.arange(8.0)

    q, scale = quantize_rows(w)

    assert torch.isfinite(scale).all()
    assert torch.equal(dequantize_rows(q, scale)[0], torch.zeros(8))


def test_keeps_non_linears():
    root = "paligemma_with_expert.paligemma.model."
    assert is_linear_weight(root + "language_model.layers.0.mlp.up_proj.weight", (16384, 2048))
    assert is_linear_weight(root + "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight", (1152, 1152))
    assert not is_linear_weight(root + "vision_tower.vision_model.embeddings.position_embedding.weight", (256, 1152))
    assert not is_linear_weight("paligemma_with_expert.paligemma.lm_head.weight", (257152, 2048))
    assert not is_linear_weight(root + "language_model.layers.0.input_layernorm.weight", (2048,))
    assert not is_linear_weight(root + "vision_tower.vision_model.embeddings.patch_embedding.weight", (1152, 3, 14, 14))


def test_group_roundtrip_error_bound():
    from brain_ref.w8 import dequantize, quantize

    torch.manual_seed(0)
    w = torch.randn(8, 512)
    w[0, 3] = 40.0  # one outlier must only coarsen its own group

    q, scale = quantize(w, group=128)

    assert scale.shape == (8, 4)
    err = (w - dequantize(q, scale)).abs().reshape(8, 4, 128)
    assert torch.all(err <= scale[:, :, None] / 2 + 1e-6)
    assert err[0, 1:].max() < 0.05


def test_group_falls_back_to_rows_when_not_divisible():
    from brain_ref.w8 import quantize

    _, scale = quantize(torch.randn(4, 4304), group=128)

    assert scale.shape == (4,)


def test_expert_stays_unquantized():
    from brain_ref.w8 import keep_unquantized

    assert keep_unquantized("paligemma_with_expert.gemma_expert.model.layers.0.mlp.up_proj.weight")
    assert not keep_unquantized("paligemma_with_expert.paligemma.model.language_model.layers.0.mlp.up_proj.weight")
