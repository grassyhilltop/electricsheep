"""Low-rank adapters for the generation tower: train them (train/distill.py), save them, merge them at load.

A LoRA file holds, for each adapted linear layer `name`, `name.lora_A` [r, in] and `name.lora_B` [out, r]; the merged
weight is W + B @ A. Metadata carries the settings the adapter was trained for (noise level, steps, window, layers),
which the engines apply when the file is loaded.
"""
from __future__ import annotations

import json

import torch
import torch.nn as nn

ATTN = ("self_attn.add_q_proj", "self_attn.add_k_proj", "self_attn.add_v_proj", "self_attn.to_add_out")
MLP = ("mlp_moe_gen.up_proj", "mlp_moe_gen.down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.A = nn.Parameter(torch.randn(rank, base.in_features, device=dev) * (1.0 / rank))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev))

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.t()) @ self.B.t()).to(x.dtype)


def _get(root, path):
    for part in path.split("."):
        root = getattr(root, part)
    return root


def _set(root, path, value):
    parts = path.split(".")
    for part in parts[:-1]:
        root = getattr(root, part)
    setattr(root, parts[-1], value)


def add_lora(transformer, layer_ids, rank_attn: int = 32, rank_mlp: int = 16) -> list[nn.Parameter]:
    """Wrap the generation-tower linears of the given layers. Returns the trainable parameters."""
    params = []
    for i in layer_ids:
        for names, rank in ((ATTN, rank_attn), (MLP, rank_mlp)):
            if rank <= 0:
                continue
            for n in names:
                path = f"layers.{i}.{n}"
                mod = LoRALinear(_get(transformer, path), rank)
                _set(transformer, path, mod); params += [mod.A, mod.B]
    return params


def lora_state(transformer) -> dict[str, torch.Tensor]:
    out = {}
    for name, mod in transformer.named_modules():
        if isinstance(mod, LoRALinear):
            out[name + ".lora_A"] = mod.A.detach().to(torch.float16).cpu().contiguous()
            out[name + ".lora_B"] = mod.B.detach().to(torch.float16).cpu().contiguous()
    return out


def save_lora(transformer, path: str, meta: dict):
    from safetensors.torch import save_file
    save_file(lora_state(transformer), path, metadata={"electric_sheep": json.dumps(meta)})


def read_meta(path: str) -> dict:
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        return json.loads((f.metadata() or {}).get("electric_sheep", "{}"))


def merge_lora(transformer, path: str) -> dict:
    """Fold a saved adapter into the transformer's weights (W += B @ A, computed in float32). Returns its metadata."""
    from safetensors.torch import load_file
    sd = load_file(path)
    with torch.no_grad():
        for key in [k for k in sd if k.endswith(".lora_A")]:
            name = key[: -len(".lora_A")]
            lin = _get(transformer, name)
            w = lin.weight
            delta = sd[name + ".lora_B"].to(w.device, torch.float32) @ sd[key].to(w.device, torch.float32)
            w.copy_((w.float() + delta).to(w.dtype))
    return read_meta(path)


def apply_meta(cfg, meta: dict, steps: int = 1, cache: str = "last_step"):
    """Set a StreamConfig to what an adapter was trained for: its noise levels, short window and (pruned) layers."""
    if not meta:
        return cfg
    cfg.sigmas = list(meta["sigmas_2step" if steps >= 2 else "sigmas_1step"])
    cfg.steps = len(cfg.sigmas)
    cfg.sampler = meta.get("sampler", "renoise")
    cfg.window, cfg.sink = meta.get("window", 2), meta.get("sink", 1)
    cfg.layers = meta.get("layers")
    cfg.cache = cache
    # The stream's first latent is pinned as context for everything after it. A lower noise level keeps it close to
    # the camera (identity, layout); measured on a held-out clip it lowers flicker from 1.30 to 1.16.
    cfg.key_steps, cfg.key_strength, cfg.key_guidance = 1, float(meta.get("key_sigma", 0.5)), 1.0
    cfg.guidance, cfg.feedback = 1.0, 0.0
    return cfg
