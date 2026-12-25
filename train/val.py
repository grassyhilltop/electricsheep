"""How close does a student land to the teacher on records it was not trained on?

For each held-out record: run the stream from the recorded camera latents and starting noise, 1 step (or 2), with the
model's own history, and report the mean squared error against the teacher's latents (0 = identical; the latents have
variance of about 1.5). Run without --lora for the plain model's number.

    python train/val.py --data /content/data/teacher --only clip_000 [--lora student.safetensors]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.engine import CosmosStream, StreamConfig
from cosmos_stream.lora import apply_meta

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--only", required=True); ap.add_argument("--lora", default=None)
ap.add_argument("--model", default="/content/models/Cosmos3-Edge"); ap.add_argument("--taehv", default="/content/models/taehv")
ap.add_argument("--layers", default=None); ap.add_argument("--out", default=None)
a = ap.parse_args()
recs = [r for r in sorted(Path(a.data).glob("*.npz")) if any(o in r.name for o in a.only.split(","))]
eng = CosmosStream(a.model, a.taehv, StreamConfig(), lora=a.lora)
meta = eng.lora_meta or {"sigmas_1step": [0.75], "sigmas_2step": [0.75, 0.35], "sampler": "renoise", "window": 2, "sink": 1,
                         "layers": [int(x) for x in a.layers.split(",")] if a.layers else None}
res = {"lora": Path(a.lora).name if a.lora else None, "records": [r.name for r in recs], "runs": {}}
for steps in (1, 2):
    for cache in ("last_step", "replay"):
        errs, first, rest = [], [], []
        for r in recs:
            d = np.load(r)
            zc, eps, zt = (torch.from_numpy(d[k].astype(np.float32)).to(eng.device) for k in ("z_cam", "eps", "z_out"))
            eng.cfg = apply_meta(StreamConfig(width=int(d["width"]), height=int(d["height"])), meta, steps, cache)
            eng.cfg.sigmas[0] = float(d["strength"])
            eng.reset(); eng.set_prompt(str(d["prompt"]))
            for t in range(zc.shape[1]):
                eng._noise = lambda shape, e=eps[:, t:t + 1]: e
                z = eng.denoise_latent(zc[:, t:t + 1])
                e = (z - zt[:, t:t + 1]).pow(2).mean().item()
                errs.append(e); (first if t == 0 else rest).append(e)
        res["runs"][f"{steps}step_{cache}"] = {"mse": round(float(np.mean(errs)), 4), "mse_first_frame": round(float(np.mean(first)), 4),
                                               "mse_later_frames": round(float(np.mean(rest)), 4)}
        print(steps, cache, res["runs"][f"{steps}step_{cache}"], flush=True)
print(json.dumps(res))
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1))
