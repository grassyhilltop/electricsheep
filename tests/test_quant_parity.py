"""The MLX engine with quantized weights against the PyTorch engine holding the same quantized-then-restored values,
on a small random model: they must agree, which shows the quantized matrices are wired into the right places.

    python tests/test_quant_parity.py --tokenizer-from <dir with text_tokenizer/ and vae/config.json> --taehv <taehv dir>
"""
import argparse, json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ap = argparse.ArgumentParser(); ap.add_argument("--tokenizer-from", required=True); ap.add_argument("--taehv", required=True)
a = ap.parse_args()
from diffusers import Cosmos3OmniTransformer
from cosmos_stream.engine import CosmosStream, StreamConfig
from cosmos_stream.mlx_engine import CosmosStreamMLX
from cosmos_stream.quant import snapshot_gen_tower, requantize_gen_tower

model_dir = Path(tempfile.mkdtemp(prefix="tinyq_")); src = Path(a.tokenizer_from)
shutil.copytree(src / "text_tokenizer", model_dir / "text_tokenizer"); (model_dir / "vae").mkdir(); shutil.copy(src / "vae" / "config.json", model_dir / "vae" / "config.json")
torch.manual_seed(0)
tr = Cosmos3OmniTransformer(hidden_size=128, head_dim=16, num_attention_heads=8, num_key_value_heads=4, intermediate_size=192, num_hidden_layers=3,
                            vocab_size=json.loads((src / "text_tokenizer" / "tokenizer_config.json").read_text()).get("vocab_size", 131072) if False else 131072,
                            rope_axes_dim=[4, 6, 6], action_gen=False)
with torch.no_grad():
    for n, p in tr.named_parameters():
        p.copy_(1.0 + 0.2 * torch.randn_like(p) if (p.ndim == 1 and "norm" in n) else torch.randn_like(p) * (0.6 / max(p.shape[-1], 1) ** 0.5 if p.ndim > 1 else 0.1))
tr.save_pretrained(model_dir / "transformer")
cfg = dict(width=128, height=64, steps=1, sigmas=[0.75], cache="last_step", window=2, sink=1, key_steps=0, feedback=0.0)
rel = lambda x, y: float(np.linalg.norm(np.asarray(x, np.float64) - np.asarray(y, np.float64)) / max(np.linalg.norm(np.asarray(x, np.float64)), 1e-12))
res = {}
te = CosmosStream(str(model_dir), a.taehv, StreamConfig(**cfg), device="cpu", dtype=torch.float32)
orig = snapshot_gen_tower(te.tr)
rng = np.random.default_rng(0)
cams = [rng.standard_normal((48, 1, 4, 8), dtype=np.float32) for _ in range(5)]
noises = [rng.standard_normal((48, 1, 4, 8), dtype=np.float32) for _ in range(5)]


def run_torch():
    te.reset(); te.set_prompt("a test"); outs = []
    for c, n in zip(cams, noises):
        te._noise = lambda shape, n=n: torch.from_numpy(n)
        outs.append(te.denoise_latent(torch.from_numpy(c)).numpy())
    return np.stack(outs)


def run_mlx(quant):
    me = CosmosStreamMLX(str(model_dir), a.taehv, StreamConfig(**cfg), dtype="fp32", compile=False, quant=quant)
    me.set_prompt("a test"); outs = []
    for c, n in zip(cams, noises):
        me._noise = lambda shape, n=n: n
        outs.append(np.array(me.denoise_latent(c)))
    return np.stack(outs), me.quant


ref = run_torch()
res["mlx_vs_torch_unquantized"] = rel(ref, run_mlx(None)[0])
for quant in ("8", "4", "mxfp8", "mxfp4"):
    werr = requantize_gen_tower(te.tr, quant, orig)
    t = run_torch(); m, info = run_mlx(quant)
    res[quant] = {"mlx_vs_torch_same_quantized_weights": round(rel(t, m), 8), "weight_rel_err": round(werr, 5),
                  "output_drift_vs_unquantized": round(rel(ref, t), 5), "gb_before_after": [info["gb_before"], info["gb_after"]]}
requantize_gen_tower(te.tr, None, orig)
res["restored"] = rel(ref, run_torch())
res["pass"] = bool(res["mlx_vs_torch_unquantized"] < 1e-4 and res["restored"] < 1e-9 and all(res[q]["mlx_vs_torch_same_quantized_weights"] < 2e-4 for q in ("8", "4", "mxfp8", "mxfp4")))
print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 1)
