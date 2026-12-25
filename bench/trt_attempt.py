"""One generation-tower pass as a TensorRT engine (Torch-TensorRT, bf16), timed against eager and torch.compile.

Runs in its own environment, because torch-tensorrt pins a PyTorch release (bench/trt_env.sh). Shapes are fixed, as a
TensorRT engine with CUDA graphs needs: N new tokens, M context tokens (text + sink + window frames).

    python bench/trt_attempt.py --width 448 --height 256 --layers all
"""
import argparse, json, sys, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.engine import CosmosStream, StreamConfig
from cosmos_stream.prompts import structured_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/content/models/Cosmos3-Edge"); ap.add_argument("--taehv", default="/content/models/taehv")
ap.add_argument("--width", type=int, default=448); ap.add_argument("--height", type=int, default=256)
ap.add_argument("--layers", default="all"); ap.add_argument("--out", default="/content/out/trt")
ap.add_argument("--skip-trt", action="store_true"); ap.add_argument("--skip-compile", action="store_true")
ap.add_argument("--manual-attn", action="store_true", help="write attention out as matmul + softmax")
a = ap.parse_args()
out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
eng = CosmosStream(a.model, a.taehv, StreamConfig(width=a.width, height=a.height, window=2, sink=1))
ids = list(range(len(eng.tr.layers))) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
eng.set_prompt(structured_prompt("A person at a desk, seen by a webcam.", "anime", a.width, a.height))
N, L, hd, Hkv, H = eng.tokens_per_frame, eng._text[2], eng.hd, eng.tr.config.num_key_value_heads, eng.tr.config.num_attention_heads
M = L + 3 * N


class GenCore(nn.Module):
    """x [N,192], temb [1,D], cos/sin [N,1,hd], ctx_k/ctx_v [layers,Hkv,M,hd] -> velocity [N,192], keys, values."""
    def __init__(self, tr, ids, g, manual=False):
        super().__init__(); self.tr, self.ids, self.g, self.hd, self.manual = tr, ids, g, tr.config.head_dim, manual

    @staticmethod
    def rot(x, cos, sin):
        half = x.shape[-1] // 2
        return x * cos + torch.cat((-x[..., half:], x[..., :half]), -1) * sin

    def forward(self, x, temb, cos, sin, ctx_k, ctx_v):
        tr, hd = self.tr, self.hd
        h = tr.proj_in(x) + temb
        ks, vs = [], []
        for j, i in enumerate(self.ids):
            layer = tr.layers[i]; at = layer.self_attn
            g = layer.input_layernorm_moe_gen(h)
            k = at.norm_added_k(at.add_k_proj(g).unflatten(-1, (-1, hd)))
            v = at.add_v_proj(g).unflatten(-1, (-1, hd)).transpose(0, 1)
            ks.append(k.transpose(0, 1)); vs.append(v)
            q = self.rot(at.norm_added_q(at.add_q_proj(g).unflatten(-1, (-1, hd))), cos, sin).transpose(0, 1)
            kk = torch.cat([ctx_k[j], self.rot(k, cos, sin).transpose(0, 1)], 1).repeat_interleave(self.g, 0)
            vv = torch.cat([ctx_v[j], v], 1).repeat_interleave(self.g, 0)
            if self.manual:     # written out, so TensorRT cannot map it to its fused attention layer (needs Ampere+)
                w = torch.softmax((q @ kk.transpose(-1, -2)) * (hd ** -0.5), dim=-1)
                o = (w @ vv).transpose(0, 1).flatten(-2)
            else:
                o = F.scaled_dot_product_attention(q[None], kk[None], vv[None])[0].transpose(0, 1).flatten(-2)
            h = h + at.to_add_out(o)
            h = h + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(h))
        return tr.proj_out(tr.norm_moe_gen(h)), torch.stack(ks), torch.stack(vs)


core = GenCore(eng.tr, ids, H // Hkv, a.manual_attn).eval()
dt, dev = eng.dtype, eng.device
g = torch.Generator().manual_seed(0)
x = torch.randn(N, 192, generator=g).to(dev, dt); temb = torch.randn(1, eng.tr.config.hidden_size, generator=g).to(dev, dt) * 0.1
cos, sin = eng._rope(eng._positions([3], L))
ctx_k = torch.randn(len(ids), Hkv, M, hd, generator=g).to(dev, dt); ctx_v = torch.randn(len(ids), Hkv, M, hd, generator=g).to(dev, dt)
inputs = (x, temb, cos, sin, ctx_k, ctx_v)


def bench(fn, n=40):
    with torch.no_grad():
        for _ in range(8):
            fn(*inputs)
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n):
            fn(*inputs)
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "manual_attention": a.manual_attn, "tokens": N, "context_tokens": M, "layers": len(ids), "dtype": str(dt)}
with torch.no_grad():
    ref = core(*inputs)[0].float()
res["eager_ms"] = round(bench(core), 2); print(res, flush=True)
try:
    if a.skip_compile:
        raise RuntimeError("skipped")
    t = time.time(); cc = torch.compile(core, mode="reduce-overhead", fullgraph=True)
    res["compile_ms"] = round(bench(cc), 2); res["compile_build_s"] = round(time.time() - t, 1)
    with torch.no_grad():
        res["compile_rel_err"] = float((cc(*inputs)[0].float() - ref).norm() / ref.norm())
except Exception as e:
    res["compile_error"] = f"{type(e).__name__}: {str(e)[:300]}"
print(res, flush=True)
if not a.skip_trt:
    try:
        import torch_tensorrt
        res["torch_tensorrt"] = torch_tensorrt.__version__
        t = time.time()
        ep = torch.export.export(core, inputs)
        trt = torch_tensorrt.dynamo.compile(ep, inputs=list(inputs), use_explicit_typing=True, min_block_size=1,
                                            truncate_double=True, immutable_weights=True, optimization_level=3)
        res["trt_build_s"] = round(time.time() - t, 1)
        try:
            torch_tensorrt.runtime.set_cudagraphs_mode(True)
        except Exception as e:
            res["trt_cudagraphs_note"] = str(e)[:120]
        res["trt_ms"] = round(bench(trt), 2)
        with torch.no_grad():
            res["trt_rel_err"] = float((trt(*inputs)[0].float() - ref).norm() / ref.norm())
    except Exception as e:
        import traceback
        res["trt_error"] = f"{type(e).__name__}: {str(e)[:600]}"; (out_dir / "trt_traceback.txt").write_text(traceback.format_exc())
print(json.dumps(res, indent=1), flush=True)
(out_dir / f"trt_{a.width}x{a.height}_{len(ids)}L{'_manual' if a.manual_attn else ''}.json").write_text(json.dumps(res, indent=1))
print("TRT_DONE", flush=True)
