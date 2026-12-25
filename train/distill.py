"""Distil the slow guided stream into a causal 1-2 step student (a LoRA on the generation tower).

Teacher (train/make_teacher.py): 20 Euler steps with classifier-free guidance per latent frame, starting from the
camera latent plus noise. Student: the same network with low-rank adapters, trained to land on the teacher's output
in ONE pass from the same start (camera latent + the same noise), or in two (predict, re-noise, predict).

Training runs each clip as the stream runs at inference ("self-forcing"): the student's own passes fill the rolling
KV cache that the next frame attends to, with the same short window (1 pinned frame + `window` recent ones) and the
same cache mode it will use live. Two cache modes are mixed:
  last_step  the cache is the keys/values of the student's own denoising pass: ONE pass per frame group
  replay     one extra clean pass over the finished frame fills the cache: two passes, cleaner context
A pruned student (`--layers`) trains the adapters for a subset of the 28 layers.

    python train/distill.py --data /content/data/teacher --out /content/out/lora/full.safetensors --iters 4000
"""
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.engine import CosmosStream, StreamConfig
from cosmos_stream.lora import add_lora, save_lora

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default="/content/models/Cosmos3-Edge"); ap.add_argument("--taehv", default="/content/models/taehv")
ap.add_argument("--iters", type=int, default=4000, help="frame groups seen")
ap.add_argument("--rank-attn", type=int, default=32); ap.add_argument("--rank-mlp", type=int, default=16)
ap.add_argument("--layers", default="all", help="'all' or a comma list of generation-tower layers to keep")
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--sigma1", type=float, default=0.35, help="noise level of the second step of a 2-step student")
ap.add_argument("--p-two", type=float, default=0.3, help="share of clips trained as 2-step rollouts")
ap.add_argument("--p-replay", type=float, default=0.5, help="share of clips trained with the replay cache")
ap.add_argument("--hist-noise", type=float, default=0.05, help="noise added to replayed history (robustness to drift)")
ap.add_argument("--window", type=int, default=2); ap.add_argument("--sink", type=int, default=1)
ap.add_argument("--holdout", default="", help="comma list of substrings; matching records are not trained on")
ap.add_argument("--sizes", default="", help="comma list like 448x256 to restrict the training sizes")
ap.add_argument("--device", default=None); ap.add_argument("--dtype", default=None)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--save-every", type=int, default=1000)
a = ap.parse_args()

random.seed(a.seed); torch.manual_seed(a.seed)
records = sorted(Path(a.data).glob("*.npz"))
hold = [h for h in a.holdout.split(",") if h]
records = [r for r in records if not any(h in r.name for h in hold)]
if a.sizes:
    records = [r for r in records if any(s in r.name for s in a.sizes.split(","))]
assert records, "no training records"
dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, None: None}[a.dtype]
eng = CosmosStream(a.model, a.taehv, StreamConfig(window=a.window, sink=a.sink), device=a.device, dtype=dtype)
n_layers = len(eng.tr.layers)
layer_ids = list(range(n_layers)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
for p in eng.tr.parameters():
    p.requires_grad_(False)
params = add_lora(eng.tr, layer_ids, a.rank_attn, a.rank_mlp)
n_train = sum(p.numel() for p in params)
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
# Half-precision weights (GPUs without bfloat16, e.g. a T4): scale the loss so small gradients do not underflow.
scaler = torch.amp.GradScaler("cuda", enabled=eng.dtype == torch.float16 and eng.device.type == "cuda")
steps_total = max(1, a.iters // a.accum)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps_total) / steps_total))))
print(f"{len(records)} records, layers {len(layer_ids)}/{n_layers}, trainable {n_train / 1e6:.1f} M, device {eng.device} {eng.dtype}", flush=True)

meta = None
it, t0, ema, log = 0, time.time(), None, []
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)


def save(path):
    save_lora(eng.tr, str(path), dict(meta, iters=it, loss=ema, records=len(records)))


while it < a.iters:
    rec = np.load(random.choice(records), allow_pickle=False)
    z_cam = torch.from_numpy(rec["z_cam"].astype(np.float32)).to(eng.device)
    eps = torch.from_numpy(rec["eps"].astype(np.float32)).to(eng.device)
    z_tea = torch.from_numpy(rec["z_out"].astype(np.float32)).to(eng.device)
    sigma0 = float(rec["strength"])
    sigma_key = float(rec["key_strength"]) if "key_strength" in rec.files else sigma0     # the first latent's own level
    if meta is None:
        meta = {"sigmas_1step": [sigma0], "sigmas_2step": [sigma0, a.sigma1], "key_sigma": sigma_key, "sampler": "renoise", "window": a.window, "sink": a.sink,
                "layers": layer_ids if a.layers != "all" else None, "rank_attn": a.rank_attn, "rank_mlp": a.rank_mlp,
                "teacher": {"steps": int(rec["steps"]), "guidance": float(rec["guidance"]), "strength": sigma0}, "base": "nvidia/Cosmos3-Edge"}
    two = random.random() < a.p_two
    mode = "replay" if random.random() < a.p_replay else "last_step"
    eng.cfg.width, eng.cfg.height, eng.cfg.cache = int(rec["width"]), int(rec["height"]), mode
    eng.cfg.layers = layer_ids if a.layers != "all" else None
    eng.reset()
    with torch.no_grad():
        eng._text = eng._run_text_tower(eng._tokenize(str(rec["prompt"])))
    L = eng._text[2]
    for t in range(z_cam.shape[1]):
        slots_hist, slot_new = eng._slots()
        ctx = eng._context(eng._text, slots_hist)
        pos = eng._positions([slot_new], L)
        target = eng._patchify(z_tea[:, t:t + 1])
        s0 = sigma_key if t == 0 else sigma0
        x = eng._patchify((1 - s0) * z_cam[:, t:t + 1] + s0 * eps[:, t:t + 1])
        want = mode == "last_step" and not two
        v, kv = eng._gen_impl(x, 0, s0, pos, ctx[0], ctx[1], want_kv=want)
        x0 = x - s0 * v
        loss = (x0 - target).pow(2).mean()
        if two:      # second step from the student's own first prediction, re-noised
            x1 = (1 - a.sigma1) * x0.detach() + a.sigma1 * torch.randn_like(x0)
            v1, kv = eng._gen_impl(x1, 0, a.sigma1, pos, ctx[0], ctx[1], want_kv=mode == "last_step")
            x0b = x1 - a.sigma1 * v1
            loss = 0.5 * loss + (x0b - target).pow(2).mean()
            x0 = x0b
        scaler.scale(loss / a.accum).backward()
        with torch.no_grad():
            if mode == "replay":   # the student's own output becomes the history, slightly noised
                h = x0.detach() + a.hist_noise * torch.randn_like(x0)
                _, kv = eng._gen_impl(h, h.shape[0], 0.0, pos, ctx[0], ctx[1], want_kv=True, want_out=False)
            eng._push_history([(k.detach(), vv.detach()) for k, vv in kv], x0.detach())
        it += 1
        lv = loss.item(); ema = lv if ema is None else 0.98 * ema + 0.02 * lv
        if it % a.accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        if it % 100 == 0:
            log.append({"it": it, "loss": round(ema, 5), "lr": sched.get_last_lr()[0], "s": round(time.time() - t0, 1)})
            print(json.dumps(log[-1]), flush=True)
        if it % a.save_every == 0:
            save(out)
        if it >= a.iters:
            break
save(out)
out.with_suffix(".log.json").write_text(json.dumps({"args": vars(a), "meta": meta, "log": log}, indent=1))
print("DISTILL_DONE", out, flush=True)
