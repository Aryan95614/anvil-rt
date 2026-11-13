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


def test_convert_strips_finetune_prefix(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    from brain_ref.w8 import convert

    lin = "paligemma_with_expert.paligemma.model.language_model.layers.0.mlp.up_proj.weight"
    save_file(
        {"model." + lin: torch.randn(4, 256, dtype=torch.bfloat16), "model.time_mlp_in.bias": torch.zeros(4),
         "model.paligemma_with_expert.gemma_expert.lm_head.weight": torch.zeros(2, 2)},
        str(tmp_path / "model.safetensors"),
    )

    convert(tmp_path, tmp_path / "w8.safetensors", "test")

    with safe_open(str(tmp_path / "w8.safetensors"), framework="pt") as f:
        assert sorted(f.keys()) == sorted([lin + ".qt", lin + ".scale_t", "time_mlp_in.bias"])
        assert f.get_tensor(lin + ".qt").shape == (256, 4) and f.get_tensor(lin + ".scale_t").shape == (2, 4)


def test_transpose_for_runtime():
    from brain_ref.w8 import quantize, transpose_for_runtime

    for w in (torch.randn(8, 256), torch.randn(8, 4304)):
        q, scale = quantize(w)
        qt, st = transpose_for_runtime(q, scale)

        assert torch.equal(qt.T, q)
        assert st.shape == ((2, 8) if w.shape[1] == 256 else (1, 8))


def test_relayout_keeps_int8_values(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    from brain_ref.w8 import quantize, relayout

    q, scale = quantize(torch.randn(8, 256))
    save_file({"a.weight.q": q, "a.weight.scale": scale, "b.bias": torch.ones(3)}, str(tmp_path / "old.safetensors"))

    relayout(tmp_path / "old.safetensors", tmp_path / "new.safetensors")

    with safe_open(str(tmp_path / "new.safetensors"), framework="pt") as f:
        assert sorted(f.keys()) == ["a.weight.qt", "a.weight.scale_t", "b.bias"]
        assert torch.equal(f.get_tensor("a.weight.qt").T, q) and torch.equal(f.get_tensor("a.weight.scale_t").T, scale)
        assert f.metadata()["format"] == "brain-w8t"


def test_rotation_preserves_products_and_shrinks_outlier_error():
    from brain_ref.w8 import dequantize, hadamard, quantize, rot_block, rotate_input

    h = hadamard(128)
    torch.testing.assert_close(h @ h, torch.eye(128), atol=1e-6, rtol=0)
    assert [rot_block(n) for n in (2048, 16384, 1152, 4304)] == [128, 128, 128, 16]
    torch.manual_seed(0)
    w, x = torch.randn(64, 512), torch.randn(5, 512)
    w[:, 7] *= 50  # one outlier input channel, as real layers have

    wr = rotate_input(w)
    xr = (x.reshape(5, 4, 128) @ h).reshape(5, 512)

    torch.testing.assert_close(xr @ wr.T, x @ w.T, atol=1e-3, rtol=1e-4)
    plain = (x @ dequantize(*quantize(w)).T - x @ w.T).abs().mean()
    rotated = (xr @ dequantize(*quantize(wr)).T - x @ w.T).abs().mean()
    assert rotated < plain


def test_pack4_roundtrip_and_layout():
    from brain_ref.w8 import pack4, quantize, transpose_for_runtime, unpack4

    torch.manual_seed(0)
    qt, _ = transpose_for_runtime(*quantize(torch.randn(48, 256), bits=4))

    p = pack4(qt)

    assert p.shape == (128, 48) and p.dtype == torch.uint8
    assert torch.equal(unpack4(p), qt)
    assert int(p[0, 0]) & 0xF == int(qt[0, 0]) - 120 and int(p[0, 0]) >> 4 == int(qt[1, 0]) - 120


def test_pack4_rejects_8bit_weights():
    import pytest

    from brain_ref.w8 import pack4, quantize, transpose_for_runtime

    qt, _ = transpose_for_runtime(*quantize(torch.randn(48, 256)))
    with pytest.raises(ValueError):
        pack4(qt)
