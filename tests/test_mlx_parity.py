"""The MLX engine must compute what the PyTorch engine computes.

Builds a small Cosmos3OmniTransformer with random weights (same architecture switches as Cosmos3-Edge), saves it in
the checkpoint layout, loads it into both engines and compares: the text-tower cache, one generation-tower pass with
context, and a whole stream of latent frames (keyframe, cached history, guidance, feedback). MLX runs on Linux too,
so this does not need a Mac.

    python tests/test_mlx_parity.py --tokenizer-from <dir holding text_tokenizer/ and vae/config.json> --taehv <taehv dir>
"""
import argparse, json, shutil, sys, tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer-from", required=True)
ap.add_argument("--taehv", required=True)
ap.add_argument("--model", default=None, help="a real checkpoint directory instead of the small random model")
ap.add_argument("--dtype", default="fp32")
ap.add_argument("--no-compile", action="store_true")
ap.add_argument("--student", action="store_true", help="test a pruned student with a merged adapter")
ap.add_argument("--lora", default=None, help="a trained adapter to test with (uses its own settings, 2 steps)")
args = ap.parse_args()

from diffusers import Cosmos3OmniTransformer
from cosmos_stream.engine import CosmosStream, StreamConfig
from cosmos_stream.mlx_engine import CosmosStreamMLX
import mlx.core as mx

if args.model:
    model_dir = Path(args.model)
else:
    model_dir = Path(tempfile.mkdtemp(prefix="tinycosmos_"))
    src = Path(args.tokenizer_from)
    shutil.copytree(src / "text_tokenizer", model_dir / "text_tokenizer")
    (model_dir / "vae").mkdir(); shutil.copy(src / "vae" / "config.json", model_dir / "vae" / "config.json")
    torch.manual_seed(0)
    tr = Cosmos3OmniTransformer(hidden_size=64, head_dim=16, num_attention_heads=4, num_key_value_heads=2, intermediate_size=96,
                                num_hidden_layers=3, vocab_size=131072, hidden_act="relu2", qk_norm_for_text=False,
                                use_und_k_norm_for_gen=True, rope_axes_dim=[2, 2, 2], rope_theta=1e8, rms_norm_eps=1e-5,
                                latent_channel=48, latent_patch_size=2, patch_latent_dim=192, action_gen=True, action_dim=64,
                                timestep_scale=0.001, unified_3d_mrope_temporal_modality_margin=15000, base_fps=24)
    with torch.no_grad():
        for n, p in tr.named_parameters():
            if p.ndim == 1 and ("norm" in n):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) * (0.6 / max(p.shape[-1], 1) ** 0.5 if p.ndim > 1 else 0.1))
    tr.save_pretrained(model_dir / "transformer")

cfg = dict(width=128, height=64, steps=3, strength=0.7, window=2, sink=1, key_steps=3, key_guidance=2.0, guidance=1.5, feedback=0.4)
lora = None
if args.student:      # a pruned, adapter-merged, 2-step student as the distillation produces it
    from safetensors.torch import save_file
    n_layers = json.loads((model_dir / "transformer" / "config.json").read_text())["num_hidden_layers"]
    keep = [i for i in range(n_layers) if i % 3 != 1]
    c = json.loads((model_dir / "transformer" / "config.json").read_text())
    H, I, kv = c["hidden_size"], c["intermediate_size"], c["num_key_value_heads"] * c["head_dim"]
    shapes = {"self_attn.add_q_proj": (c["num_attention_heads"] * c["head_dim"], H), "self_attn.add_k_proj": (kv, H), "self_attn.add_v_proj": (kv, H),
              "self_attn.to_add_out": (H, c["num_attention_heads"] * c["head_dim"]), "mlp_moe_gen.up_proj": (I, H), "mlp_moe_gen.down_proj": (H, I)}
    g = torch.Generator().manual_seed(3); sd = {}
    for i in keep:
        for n, (o, inp) in shapes.items():
            sd[f"layers.{i}.{n}.lora_A"] = (torch.randn(4, inp, generator=g) * 0.05).half()
            sd[f"layers.{i}.{n}.lora_B"] = (torch.randn(o, 4, generator=g) * 0.05).half()
    lora = str(Path(tempfile.mkdtemp(prefix="lora_")) / "student.safetensors")
    meta = {"sigmas_1step": [0.75], "sigmas_2step": [0.75, 0.35], "sampler": "renoise", "window": 2, "sink": 1, "layers": keep}
    save_file(sd, lora, metadata={"electric_sheep": json.dumps(meta)})
    cfg = dict(width=128, height=64, sigmas=[0.75, 0.35], sampler="euler", window=2, sink=1, cache="last_step", layers=keep, motion_noise=0.0)
if args.lora:
    from cosmos_stream.lora import read_meta
    lora, m = args.lora, read_meta(args.lora); keep = m.get("layers")
    cfg = dict(width=448, height=256, sigmas=list(m["sigmas_2step"]), sampler="euler", window=m["window"], sink=m["sink"], cache="last_step", layers=keep)
tdtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
te = CosmosStream(str(model_dir), args.taehv, StreamConfig(**cfg), device="cuda" if torch.cuda.is_available() else "cpu", dtype=tdtype, lora=lora)
me = CosmosStreamMLX(str(model_dir), args.taehv, StreamConfig(**cfg), dtype=args.dtype, compile=not args.no_compile, lora=lora)
if lora:
    assert te.lora_meta == me.lora_meta and te.lora_meta.get("layers") == keep
prompt, negative = "A cat walks across a lawn, watercolor painting", "blurry, flickering"
te.set_prompt(prompt, negative); me.set_prompt(prompt, negative)


def rel(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12))


tn = lambda t: t.detach().float().cpu().numpy()
mn = lambda a: np.array(a.astype(mx.float32))
res = {"dtype": args.dtype, "model": "real" if args.model else "small random", "variant": ("trained adapter " + Path(args.lora).name) if args.lora else ("pruned student with adapter" if args.student else "full"), "text_tokens": te._text[2]}
assert te._text[2] == me._text[2]
res["text_tower_keys_rel_err"] = max(rel(tn(a), mn(b)) for a, b in zip(te._text[0], me._text[0]))
res["text_tower_values_rel_err"] = max(rel(tn(a), mn(b)) for a, b in zip(te._text[1], me._text[1]))

rng = np.random.default_rng(1)
N = te.tokens_per_frame
x = rng.standard_normal((2 * N, 192), dtype=np.float32)
pos_t = te._positions([0, 1], te._text[2]); pos_m = me._positions([0, 1], me._text[2])
res["positions_max_abs_diff"] = float(np.abs(tn(pos_t) - mn(pos_m)).max())
vt, kvt = te._gen_forward(torch.from_numpy(x).to(te.device), N, 0.62, pos_t, te._text[0], te._text[1], want_kv=True)
vm, kvm = me._gen_forward(mx.array(x), N, 0.62, pos_m, me._text[0], me._text[1], want_kv=True)
res["gen_pass_rel_err"] = rel(tn(vt), mn(vm))
res["gen_pass_cache_rel_err"] = max(max(rel(tn(a[0]), mn(b[0])), rel(tn(a[1]), mn(b[1]))) for a, b in zip(kvt, kvm))

# a stream of 6 latent frames with identical camera latents and noise
errs = []
for i in range(6):
    z = rng.standard_normal((48, 1, cfg["height"] // 16, cfg["width"] // 16), dtype=np.float32)
    eps = rng.standard_normal(z.shape, dtype=np.float32)
    te._noise = lambda shape, e=eps: torch.from_numpy(e).to(te.device)
    zt = te.denoise_latent(torch.from_numpy(z).to(te.device))
    zm = me.denoise_latent(z, eps=eps)
    errs.append(rel(tn(zt), zm))
res["stream_latent_rel_err"] = [round(e, 7) for e in errs]
tol = 2e-4 if args.dtype == "fp32" else 6e-2
res["tolerance"] = tol
res["pass"] = bool(max(errs + [res["gen_pass_rel_err"], res["text_tower_keys_rel_err"]]) < tol)
print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
