"""Stock pi0.5 parts as ONNX for a TensorRT baseline on the Jetson (TensorRT 10.3, fp16), at the shapes Anvil-1 runs:
3 cameras, an 832-token prefix (3 x 256 image tokens + 64 prompt tokens), 50 action tokens.

Every part uses LeRobot's own modules and math (`pi_gemma` decoder layers with adaptive norms, `layernorm_forward`,
`_gated_residual`, Gemma rotary, eager attention with the one KV head repeated), with the real pi05_base weights:

- `siglip.onnx`: vision tower + projector, 3 images -> (3, 256, 2048)
- `vlm_layer.onnx`: one PaliGemma decoder layer over the prefix (layer 0's weights)
- `expert_step.onnx`: one action-expert layer for one denoising step: 50 tokens attending to the prefix keys/values
  plus their own (layer 0's weights); Anvil-1 runs 18 of these per step, 10 steps per chunk
- `vlm_stack.onnx` (`--full`): all 18 PaliGemma layers in one graph, to see whether TensorRT can build the whole prefix
  on an 8 GB board

`python -m brain_ref.export_trt <out_dir> [--full]`
`python -m brain_ref.export_trt <out_dir> --expert-stack`: all 18 expert layers for one step (`expert_stack.onnx`)
`python -m brain_ref.export_trt <out_dir> --siglip-only --cameras N`: just `siglip_<N>cam.onnx`, for the engine Anvil-1
calls at runtime (`brain-rt` feature `trt`); the checkpoint is `BRAIN_PI05_DIR` (base or the LIBERO fine-tune, whose
vision weights differ, so each needs its own engine).
"""

import sys
from pathlib import Path

import torch

from brain_ref.dump_layers import EXPERT_PREFIX, PROJECTOR_PREFIX, VISION_PREFIX, VLM_PREFIX, expert_config, load_prefixed, vlm_text_config

PREFIX, SUFFIX, CAMERAS = 832, 50, 3


def rotary(cfg, n: int, offset: int = 0):
    from transformers.models.gemma.modeling_gemma import GemmaRotaryEmbedding

    pos = torch.arange(offset, offset + n)[None]
    return GemmaRotaryEmbedding(config=cfg)(torch.zeros(1, n, cfg.head_dim), pos)


class VlmLayer(torch.nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)

    def forward(self, x, cos, sin, mask):
        for layer in self.layers:
            x = layer(x, attention_mask=mask, position_embeddings=(cos, sin))
        return x


class ExpertStep(torch.nn.Module):
    """One action-expert layer for one denoising step, as LeRobot's compute_layer_complete runs the action stream
    against cached prefix keys/values (already rotated)."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, h, cond, k_prefix, v_prefix, cos, sin, mask):
        from lerobot.policies.pi05.modeling_pi05 import _gated_residual, layernorm_forward
        from transformers.models.gemma import modeling_gemma

        layer = self.layer
        x, gate = layernorm_forward(layer.input_layernorm, h, cond)
        shape = (*x.shape[:-1], -1, layer.self_attn.head_dim)
        q = layer.self_attn.q_proj(x).view(shape).transpose(1, 2)
        k = layer.self_attn.k_proj(x).view(shape).transpose(1, 2)
        v = layer.self_attn.v_proj(x).view(shape).transpose(1, 2)
        q, k = modeling_gemma.apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
        k = torch.cat([k_prefix, k], dim=2).expand(-1, q.shape[1], -1, -1)
        v = torch.cat([v_prefix, v], dim=2).expand(-1, q.shape[1], -1, -1)
        scores = torch.matmul(q, k.transpose(2, 3)) * layer.self_attn.scaling + mask
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        att = torch.matmul(probs, v).transpose(1, 2).reshape(h.shape[0], h.shape[1], -1)
        out = _gated_residual(h, layer.self_attn.o_proj(att), gate)
        res = out
        out, gate = layernorm_forward(layer.post_attention_layernorm, out, cond)
        return _gated_residual(res, layer.mlp(out), gate)


class ExpertStack(torch.nn.Module):
    """All 18 action-expert layers for one denoising step, each over its own cached prefix keys/values (stacked on
    dim 0). For the memory-fit test of a full fp16 TensorRT pipeline (`--expert-stack`)."""

    def __init__(self, layers):
        super().__init__()
        self.steps = torch.nn.ModuleList(ExpertStep(l) for l in layers)

    def forward(self, h, cond, k_prefix, v_prefix, cos, sin, mask):
        for i, step in enumerate(self.steps):
            h = step(h, cond, k_prefix[i], v_prefix[i], cos, sin, mask)
        return h


class Siglip(torch.nn.Module):
    def __init__(self, tower, projector):
        super().__init__()
        self.tower, self.projector = tower, projector

    def forward(self, images):
        return self.projector(self.tower(images).last_hidden_state)


def export(module, args, names, path: Path, external: bool = False) -> None:
    module = module.half().eval()
    args = tuple(a.half() if a.is_floating_point() else a for a in args)
    with torch.no_grad():
        torch.onnx.export(module, args, str(path), input_names=names, output_names=["out"], opset_version=17,
                          dynamo=False, do_constant_folding=True, external_data=external)
    print("wrote", path, flush=True)


def checkpoint_root() -> str:
    """Key prefix of the checkpoint: pi05_base has none, the LIBERO fine-tune nests everything under `model.`."""
    from safetensors import safe_open

    from brain_ref.export_inventory import checkpoint_dir

    with safe_open(str(checkpoint_dir() / "model.safetensors"), framework="pt") as f:
        return "model." if any(k.startswith("model." + VISION_PREFIX) for k in f.keys()) else ""


def main(out: Path, full: bool, siglip_only: bool = False, cameras: int = CAMERAS, expert_stack: bool = False) -> None:
    from lerobot.policies.pi_gemma import _get_pi_gemma_decoder_layer_base
    from transformers.models.auto import CONFIG_MAPPING
    from transformers.models.paligemma.modeling_paligemma import PaliGemmaMultiModalProjector
    from transformers.models.siglip.modeling_siglip import SiglipVisionModel

    out.mkdir(parents=True, exist_ok=True)
    layer_cls = _get_pi_gemma_decoder_layer_base()
    vcfg = vlm_text_config()
    neg = torch.finfo(torch.float16).min

    # SigLIP + projector, 3 images
    pcfg = CONFIG_MAPPING["paligemma"]()
    pcfg.text_config.hidden_size = 2048
    pcfg.vision_config.image_size, pcfg.vision_config.intermediate_size = 224, 4304
    pcfg.vision_config.projection_dim, pcfg.vision_config.projector_hidden_act = 2048, "gelu_fast"
    pcfg.vision_config._attn_implementation = "eager"
    tower, projector = SiglipVisionModel(pcfg.vision_config).eval(), PaliGemmaMultiModalProjector(pcfg).eval()
    root = checkpoint_root()
    load_prefixed(tower, root + VISION_PREFIX)
    load_prefixed(projector, root + PROJECTOR_PREFIX)
    name = f"siglip_{cameras}cam.onnx" if siglip_only else "siglip.onnx"
    if not expert_stack:
        export(Siglip(tower, projector), (torch.rand(cameras, 3, 224, 224) * 2 - 1,), ["images"], out / name)
    if siglip_only:
        return

    # One PaliGemma layer over the prefix (bidirectional: every prefix token is real after Anvil's trim)
    cos, sin = rotary(vcfg, PREFIX)
    mask = torch.zeros(1, 1, PREFIX, PREFIX)
    vlm = layer_cls(vcfg, layer_idx=0).eval()
    load_prefixed(vlm, VLM_PREFIX + "layers.0.")
    if not expert_stack:
        export(VlmLayer([vlm]), (torch.randn(1, PREFIX, 2048), cos, sin, mask), ["x", "cos", "sin", "mask"], out / "vlm_layer.onnx")

    # One action-expert layer, one denoising step
    ecfg = expert_config()
    expert = layer_cls(ecfg, layer_idx=0).eval()
    load_prefixed(expert, EXPERT_PREFIX + "layers.0.")
    scos, ssin = rotary(ecfg, SUFFIX, offset=PREFIX)
    smask = torch.zeros(1, 1, SUFFIX, PREFIX + SUFFIX)
    smask[..., PREFIX:] = torch.where(torch.ones(SUFFIX, SUFFIX, dtype=torch.bool), 0.0, neg)
    if not expert_stack:
        export(ExpertStep(expert), (torch.randn(1, SUFFIX, 1024), torch.randn(1, 1024), torch.randn(1, 1, PREFIX, 256),
                                    torch.randn(1, 1, PREFIX, 256), scos, ssin, smask),
               ["h", "cond", "k_prefix", "v_prefix", "cos", "sin", "mask"], out / "expert_step.onnx")

    if expert_stack:
        layers = []
        for i in range(18):
            layer = layer_cls(ecfg, layer_idx=i).eval()
            load_prefixed(layer, EXPERT_PREFIX + f"layers.{i}.")
            layers.append(layer)
        export(ExpertStack(layers), (torch.randn(1, SUFFIX, 1024), torch.randn(1, 1024), torch.randn(18, 1, 1, PREFIX, 256),
                                     torch.randn(18, 1, 1, PREFIX, 256), scos, ssin, smask),
               ["h", "cond", "k_prefix", "v_prefix", "cos", "sin", "mask"], out / "expert_stack.onnx", external=True)
        return

    if full:
        layers = []
        for i in range(18):
            layer = layer_cls(vcfg, layer_idx=i).eval()
            load_prefixed(layer, VLM_PREFIX + f"layers.{i}.")
            layers.append(layer)
        export(VlmLayer(layers), (torch.randn(1, PREFIX, 2048), cos, sin, mask), ["x", "cos", "sin", "mask"],
               out / "vlm_stack.onnx", external=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    cams = int(args[args.index("--cameras") + 1]) if "--cameras" in args else CAMERAS
    main(Path(args[0]), "--full" in args, "--siglip-only" in args, cams, "--expert-stack" in args)
