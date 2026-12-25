"""Mechanics of the Nano-Sim-Transfer engines on a small random model with Nano's architecture switches (gated SiLU
MLP, query/key norm in the text tower, Qwen tokenizer): the prompt string, the PyTorch and MLX engines against each
other over a stream with history eviction, and the one-tower-in-memory loading. It cannot say anything about picture
quality: that needs the real weights (bench/transfer_bench.py).

    python tests/test_transfer_parity.py --tokenizer-from <dir with Nano's text_tokenizer/ and vae/config.json> --taehv <taehv dir>
"""
import argparse, json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ap = argparse.ArgumentParser(); ap.add_argument("--tokenizer-from", required=True); ap.add_argument("--taehv", required=True)
a = ap.parse_args()
from diffusers import Cosmos3OmniTransformer
from cosmos_stream.transfer_engine import TransferStream, TransferConfig
from cosmos_stream.mlx_transfer import TransferStreamMLX

model_dir = Path(tempfile.mkdtemp(prefix="tinynano_")); src = Path(a.tokenizer_from)
shutil.copytree(src / "text_tokenizer", model_dir / "text_tokenizer"); (model_dir / "vae").mkdir(); shutil.copy(src / "vae" / "config.json", model_dir / "vae" / "config.json")
torch.manual_seed(0)
tr = Cosmos3OmniTransformer(hidden_size=64, head_dim=16, num_attention_heads=4, num_key_value_heads=2, intermediate_size=96, num_hidden_layers=3,
                            vocab_size=151936, hidden_act="silu", qk_norm_for_text=True, use_und_k_norm_for_gen=False, rope_axes_dim=[2, 2, 2],
                            rope_theta=5e6, rms_norm_eps=1e-6, action_gen=False)
with torch.no_grad():
    for n, p in tr.named_parameters():
        p.copy_(1.0 + 0.2 * torch.randn_like(p) if (p.ndim == 1 and "norm" in n) else torch.randn_like(p) * (0.6 / max(p.shape[-1], 1) ** 0.5 if p.ndim > 1 else 0.1))
tr.save_pretrained(model_dir / "transformer")

cfg = dict(width=128, height=64, fps=30, steps=4, window=3, sink=1, control="given")
te = TransferStream(str(model_dir), a.taehv, TransferConfig(**cfg), device="cpu", dtype=torch.float32)
me = TransferStreamMLX(str(model_dir), a.taehv, TransferConfig(**cfg), dtype="fp32", compile=False, low_mem=True)
res = {}
want = ("<|im_start|>system\nYou are a helpful assistant that generates images or videos following the user's instructions and control signals "
        "(edge maps, blur, depth, or segmentation).<|im_end|>\n<|im_start|>user\nA robot arm picks up a red cube.\n\nMeta: The video is 4.0 seconds "
        "long and is of 30 FPS. This video is of 480x832 resolution.<|im_end|>\n<|im_start|>assistant\n<|im_end|><|vision_start|>")
te.cfg.width, te.cfg.height, te.cfg.template_seconds = 832, 480, 4.0
res["prompt_matches_reference"] = te.tok.decode(te._tokenize("A robot arm picks up a red cube.").tolist()) == want
te.cfg.width, te.cfg.height, te.cfg.template_seconds = 128, 64, 5.0
prompt = "A wooden room with a red ball on a table."
te.set_prompt(prompt); me.set_prompt(prompt)
res["text_tokens"] = [te._text[2], me._text[2]]
res["mlx_text_tower_dropped"] = not any(me._is_text_key(k) for k in me.w)
rel = lambda x, y: float(np.linalg.norm(np.asarray(x, np.float64) - np.asarray(y, np.float64)) / max(np.linalg.norm(np.asarray(x, np.float64)), 1e-12))
rng = np.random.default_rng(0); errs = []
shape = (48, 1, 4, 8)
for t in range(6):                                  # more latents than the window holds: history is evicted
    c = rng.standard_normal(shape, dtype=np.float32)
    noises = [rng.standard_normal(shape, dtype=np.float32) for _ in range(4)]
    zt = te.generate_latent(torch.from_numpy(c), noises=[torch.from_numpy(n) for n in noises])
    zm = me.generate_latent(c, noises=noises)
    errs.append(rel(zt.numpy(), zm))
res["stream_latent_rel_err"] = [round(e, 8) for e in errs]
res["history_entries_kept"] = [len(te.hist.index), len(me.hist.index)]
res["history_slots"] = list(te.hist.index)
# end to end through the autoencoder: control frames in, frames out
te.reset(); o1, _ = te.step(None, control=torch.rand(1, 3, 64, 128)); o2, tm = te.step(None, control=torch.rand(4, 3, 64, 128))
res["frames_out"] = [int(o1.shape[0]), int(o2.shape[0])]; res["passes_per_latent"] = tm.passes
res["pass"] = bool(res["prompt_matches_reference"] and max(errs) < 2e-4 and res["frames_out"] == [1, 4] and res["passes_per_latent"] == 6
                   and res["mlx_text_tower_dropped"] and res["history_slots"] == [0, 0, 5, 5] and res["text_tokens"][0] == res["text_tokens"][1])
print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 1)
