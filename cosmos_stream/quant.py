"""Weight quantization of the generation tower, for measuring what it costs in picture quality.

The Mac engine (mlx_engine.py, quant="8" / "4" / "mxfp8" / ...) stores the tower's big matrices with MLX's own
schemes. `requantize_gen_tower` puts exactly those quantized-then-restored values into the PyTorch engine, so a GPU
without MLX's kernels can show what the Mac would compute. It changes values only: the tensors stay floating point,
so this measures quality, not speed or memory.
"""
from __future__ import annotations

import numpy as np
import torch

GEN_LINEARS = ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")
GEN_MLP = ("up_proj", "down_proj", "gate_proj")


def gen_linears(tr):
    """(name, nn.Linear) for the generation tower's attention and MLP matrices."""
    for i, layer in enumerate(tr.layers):
        for n in GEN_LINEARS:
            yield f"layers.{i}.self_attn.{n}", getattr(layer.self_attn, n)
        for n in GEN_MLP:
            m = getattr(layer.mlp_moe_gen, n, None)
            if m is not None:
                yield f"layers.{i}.mlp_moe_gen.{n}", m


def mlx_roundtrip(w: torch.Tensor, quant: str) -> torch.Tensor:
    """Quantize and restore one matrix with MLX (on its default device), keeping dtype and device."""
    import mlx.core as mx
    mode, bits, group = ("affine", int(quant), 64) if quant.isdigit() else (quant, None, None)
    a = mx.array(w.detach().float().cpu().numpy())
    parts = mx.quantize(a, group_size=group, bits=bits, mode=mode)
    back = mx.dequantize(parts[0], scales=parts[1], biases=parts[2] if len(parts) > 2 else None, group_size=group, bits=bits, mode=mode)
    return torch.from_numpy(np.array(back.astype(mx.float32))).to(w.device, w.dtype)


@torch.no_grad()
def snapshot_gen_tower(tr) -> dict:
    return {n: m.weight.detach().cpu().clone() for n, m in gen_linears(tr)}


@torch.no_grad()
def requantize_gen_tower(tr, quant: str | None, original: dict) -> float:
    """Set the tower's matrices to `original` (quant None) or to its MLX-quantized version. Returns the mean relative weight error."""
    errs = []
    for n, m in gen_linears(tr):
        w0 = original[n]
        if quant is None:
            m.weight.copy_(w0.to(m.weight.device)); continue
        wq = mlx_roundtrip(w0, quant)
        errs.append(((wq.float() - w0.float()).norm() / w0.float().norm()).item())
        m.weight.copy_(wq.to(m.weight.device))
    return float(np.mean(errs)) if errs else 0.0
