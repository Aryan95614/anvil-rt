"""Golden files for single pi0.5 layers, built from the real checkpoint without loading the whole 14.5 GB model.

Each layer is rebuilt with the exact HF config LeRobot uses (PaliGemmaWithExpertModel.__init__), its weights are read
by name from model.safetensors, and a fixed random input is run through it. Golden files hold input, positions, mask
and output only; the Rust tests read the same weights from the checkpoint.

`python -m brain_ref.dump_layers <golden_dir>`
"""

import sys
from pathlib import Path

import torch
from safetensors import safe_open

from brain_ref.export_inventory import checkpoint_dir
from brain_ref.golden import write_golden

VLM_PREFIX = "paligemma_with_expert.paligemma.model.language_model."
EXPERT_PREFIX = "paligemma_with_expert.gemma_expert.model."
SEQ, SEED = 16, 0


def vlm_text_config():
    from transformers.models.auto import CONFIG_MAPPING

    cfg = CONFIG_MAPPING["paligemma"]().text_config
    cfg.hidden_size, cfg.intermediate_size = 2048, 16_384
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 8, 1, 256
    cfg.num_hidden_layers, cfg.vocab_size = 18, 257_152
    cfg.hidden_activation, cfg.dtype = "gelu_pytorch_tanh", "float32"
    cfg.use_adarms, cfg.adarms_cond_dim = False, None
    cfg._attn_implementation = "eager"
    return cfg


def expert_config():
    from transformers.models.auto import CONFIG_MAPPING

    cfg = CONFIG_MAPPING["gemma"](
        head_dim=256, hidden_size=1024, intermediate_size=4096, num_attention_heads=8, num_hidden_layers=18,
        num_key_value_heads=1, vocab_size=257_152, hidden_activation="gelu_pytorch_tanh", dtype="float32",
        use_adarms=True, adarms_cond_dim=1024,
    )
    cfg._attn_implementation = "eager"
    return cfg


def load_prefixed(module: torch.nn.Module, prefix: str) -> None:
    with safe_open(str(checkpoint_dir() / "model.safetensors"), framework="pt") as f:
        state = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    missing, unexpected = module.load_state_dict(state, strict=True), None
    assert not missing.missing_keys and not missing.unexpected_keys, (missing, unexpected)


def causal_mask(n: int) -> torch.Tensor:
    return torch.tril(torch.ones(n, n, dtype=torch.bool))[None]


@torch.no_grad()
def dump_vlm_layer0(out_dir: Path) -> None:
    from lerobot.policies.common.vla_utils import prepare_attention_masks_4d
    from lerobot.policies.pi_gemma import _get_pi_gemma_decoder_layer_base
    from transformers.models.gemma.modeling_gemma import GemmaRotaryEmbedding

    cfg = vlm_text_config()
    layer = _get_pi_gemma_decoder_layer_base()(cfg, layer_idx=0).eval()
    load_prefixed(layer, VLM_PREFIX + "layers.0.")

    torch.manual_seed(SEED)
    x = torch.randn(1, SEQ, cfg.hidden_size)
    pos = torch.arange(SEQ)[None]
    mask = causal_mask(SEQ)
    cos_sin = GemmaRotaryEmbedding(config=cfg)(x, pos)
    out = layer(x, attention_mask=prepare_attention_masks_4d(mask), position_ids=pos, position_embeddings=cos_sin)

    write_golden(
        str(out_dir / "vlm_layer0.safetensors"),
        {"input": x, "positions": pos.float(), "mask": mask.float(), "output": out},
        {"layer": "vlm_layer0", "weights": VLM_PREFIX + "layers.0", "seed": str(SEED)},
    )


@torch.no_grad()
def dump_joint_layer0(out_dir: Path) -> None:
    from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d
    from lerobot.policies.pi05.modeling_pi05 import compute_layer_complete
    from lerobot.policies.pi_gemma import _get_pi_gemma_decoder_layer_base
    from transformers.models.gemma.modeling_gemma import GemmaRotaryEmbedding

    layer_cls = _get_pi_gemma_decoder_layer_base()
    vlm_cfg = vlm_text_config()
    vlm = layer_cls(vlm_cfg, layer_idx=0).eval()
    expert = layer_cls(expert_config(), layer_idx=0).eval()
    load_prefixed(vlm, VLM_PREFIX + "layers.0.")
    load_prefixed(expert, EXPERT_PREFIX + "layers.0.")

    torch.manual_seed(SEED)
    n_prefix, n_suffix, n_pad = 12, 6, 2
    prefix = torch.randn(1, n_prefix, 2048)
    suffix = torch.randn(1, n_suffix, 1024)
    cond = torch.randn(1, 1024)
    # Prefix: 10 real tokens + 2 padding, bidirectional (att 0). Suffix: pi0.5 action block, att [1, 0, 0, ...].
    pad = torch.tensor([[True] * (n_prefix - n_pad) + [False] * n_pad + [True] * n_suffix])
    att = torch.tensor([[0] * n_prefix + [1] + [0] * (n_suffix - 1)], dtype=torch.bool)
    mask2d = make_att_2d_masks(pad, att)
    pos = torch.cumsum(pad, dim=1) - 1
    prefix_out, suffix_out = compute_layer_complete(
        [prefix, suffix], prepare_attention_masks_4d(mask2d), pos, [None, cond],
        layers=(vlm, expert), rotary_emb=GemmaRotaryEmbedding(config=vlm_cfg),
    )
    write_golden(
        str(out_dir / "joint_layer0.safetensors"),
        {"prefix": prefix, "suffix": suffix, "cond": cond, "pad": pad.float(), "att": att.float(),
         "mask": mask2d.float(), "positions": pos.float(), "prefix_out": prefix_out, "suffix_out": suffix_out},
        {"layer": "joint_layer0", "vlm_weights": VLM_PREFIX + "layers.0",
         "expert_weights": EXPERT_PREFIX + "layers.0", "seed": str(SEED)},
    )


VISION_PREFIX = "paligemma_with_expert.paligemma.model.vision_tower."
PROJECTOR_PREFIX = "paligemma_with_expert.paligemma.model.multi_modal_projector."


@torch.no_grad()
def dump_siglip(out_dir: Path) -> None:
    """Vision tower + projector on one image. ~2.6 MB, so it goes to golden/local/ (git-ignored)."""
    from transformers.models.auto import CONFIG_MAPPING
    from transformers.models.paligemma.modeling_paligemma import PaliGemmaMultiModalProjector
    from transformers.models.siglip.modeling_siglip import SiglipVisionModel

    cfg = CONFIG_MAPPING["paligemma"]()
    cfg.text_config.hidden_size = 2048
    cfg.vision_config.image_size, cfg.vision_config.intermediate_size = 224, 4304
    cfg.vision_config.projection_dim, cfg.vision_config.projector_hidden_act = 2048, "gelu_fast"
    cfg.vision_config._attn_implementation = "eager"
    tower = SiglipVisionModel(cfg.vision_config).eval()
    projector = PaliGemmaMultiModalProjector(cfg).eval()
    load_prefixed(tower, VISION_PREFIX)
    load_prefixed(projector, PROJECTOR_PREFIX)

    torch.manual_seed(SEED)
    image = torch.rand(1, 3, 224, 224) * 2 - 1
    out = projector(tower(image).last_hidden_state)
    (out_dir / "local").mkdir(exist_ok=True)
    write_golden(
        str(out_dir / "local" / "siglip.safetensors"),
        {"image": image, "output": out},
        {"layer": "siglip+projector", "vision_weights": VISION_PREFIX + "vision_model",
         "projector_weights": PROJECTOR_PREFIX + "linear", "seed": str(SEED)},
    )


if __name__ == "__main__":
    dump_vlm_layer0(Path(sys.argv[1]))
    dump_joint_layer0(Path(sys.argv[1]))
    dump_siglip(Path(sys.argv[1]))
