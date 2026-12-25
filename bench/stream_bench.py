"""Run CosmosStream over a recorded clip as if it were a live camera, and measure it.

    python bench/stream_bench.py --video clip.mp4 --out out_dir --sweep sweeps/first.json

Each sweep entry overrides StreamConfig fields (plus "name", "prompt"). For every entry this writes the output
video, per-stage timings and two temporal numbers:
  flicker  = mean |out[t] - out[t-1]| / mean |in[t] - in[t-1]|   (1.0 = output changes exactly as much as the input)
  follow   = correlation between input and output luma, a crude check that the output still tracks the camera
"""
import argparse, json, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.engine import CosmosStream, StreamConfig
from cosmos_stream.video_io import read_video, write_video, contact_sheet
from cosmos_stream.prompts import structured_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/content/models/Cosmos3-Edge")
ap.add_argument("--taehv", default="/content/models/taehv")
ap.add_argument("--video", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--sweep", required=True, help="JSON list of config overrides")
ap.add_argument("--prompt", default="A watercolor painting, soft washes of colour, visible paper texture")
ap.add_argument("--scene", default="A cat walks across a lawn of green grass.")
ap.add_argument("--frames", type=int, default=81)
ap.add_argument("--dtype", default=None)
ap.add_argument("--device", default=None)
ap.add_argument("--save-video", type=int, default=1)
ap.add_argument("--lora", default=None, help="distilled adapter to merge into the weights")
ap.add_argument("--compile", action="store_true", help="torch.compile the generation pass (CUDA graphs)")
ap.add_argument("--tag", default="")
args = ap.parse_args()

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
sweep = json.loads(Path(args.sweep).read_text())
dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, None: None}[args.dtype]
eng = None
results = []
sheets: dict[str, list] = {}


def luma(x):
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


for entry in sweep:
    entry = dict(entry)
    name = entry.pop("name"); prompt = entry.pop("prompt", args.prompt); negative = entry.pop("negative", "")
    style, scene = entry.pop("style", None), entry.pop("scene", args.scene)
    if style:      # structured JSON caption, the form the model was trained on
        prompt = structured_prompt(scene, style, entry.get("width", 448), entry.get("height", 256), entry.get("fps", 24.0))
    if negative == "default":
        negative = json.dumps(json.loads((Path(args.model) / "assets/negative_prompt.json").read_text()))
    group = entry.pop("group", "main")
    student = entry.pop("student", 0)     # 1 or 2: run as the distilled 1- or 2-step student (needs --lora)
    cfg = StreamConfig(**entry)
    if eng is None:
        t0 = time.time()
        eng = CosmosStream(args.model, args.taehv, cfg, device=args.device, dtype=dtype, lora=args.lora)
        if args.compile:
            eng.compile()
        print(f"loaded on {eng.device} {eng.dtype} in {time.time() - t0:.1f}s", flush=True)
    if student:        # the settings the adapter was trained for (noise levels, window, layers), then the entry's own
        from cosmos_stream.lora import apply_meta
        cfg = apply_meta(cfg, eng.lora_meta, steps=student, cache=entry.get("cache", "last_step"))
        for k2, v2 in entry.items():
            if k2 in ("window", "sink", "layers", "motion_noise", "skip_static", "sigmas", "sampler", "key_steps", "key_strength", "key_guidance"):
                setattr(cfg, k2, v2)
    eng.cfg = cfg
    if args.compile:
        eng.set_prompt(prompt, negative); t0 = time.time(); eng.warmup(); print(f"compiled/warmed in {time.time() - t0:.1f}s", flush=True)
    eng.reset()
    t0 = time.time(); eng.set_prompt(prompt, negative); eng._sync(); prompt_s = time.time() - t0
    n_frames = 1 + 4 * ((args.frames - 1) // 4)
    src = read_video(args.video, cfg.width, cfg.height, max_frames=n_frames)
    n_frames = 1 + 4 * ((src.shape[0] - 1) // 4); src = src[:n_frames]
    if eng.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    outs, tms = [], []
    step_frames = 4 * cfg.chunk
    chunks = [src[:1]] + [src[i:i + step_frames] for i in range(1, n_frames, step_frames)]
    for c in chunks:
        o, tm = eng.step(c)
        if o is not None:
            outs.append(o.cpu()); tms.append(tm)
    video = torch.cat(outs)
    skip = (cfg.sink + cfg.window) // cfg.chunk + 1      # time only once the context window is full
    warm = tms[skip:] if len(tms) > skip + 2 else tms[1:]
    mean = lambda k: sum(getattr(t, k) for t in warm) / len(warm) / cfg.chunk
    per_latent = mean("total")
    n = min(video.shape[0], src.shape[0])
    d_out = (luma(video[1:n]) - luma(video[:n - 1])).abs().mean().item()
    d_in = (luma(src[1:n]) - luma(src[:n - 1])).abs().mean().item()
    a, b = luma(src[:n]).flatten(), luma(video[:n]).flatten()
    follow = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    r = {"name": name + args.tag, "group": group, "student_steps": student, "lora": Path(args.lora).name if args.lora else None, "compiled": args.compile, "prompt": prompt if len(prompt) < 200 else f"[structured: {style}] {scene}", "config": entry, "device": str(eng.device), "dtype": str(eng.dtype).replace("torch.", ""),
         "tokens_per_latent": eng.tokens_per_frame, "text_tokens": eng._text[2], "prompt_cache_ms": round(prompt_s * 1000, 1),
         "ms_per_latent": round(per_latent * 1000, 1), "fps": round(4 / per_latent, 2),
         "ms": {k: round(mean(k) * 1000, 2) for k in ("encode", "denoise", "replay", "decode")},
         "passes_per_call": warm[-1].passes, "frames": int(video.shape[0]),
         "flicker": round(d_out / max(d_in, 1e-6), 3), "follow": round(follow, 3),
         "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if eng.device.type == "cuda" else None}
    results.append(r); print(json.dumps(r), flush=True)
    if args.save_video:
        write_video(str(out / f"{name}{args.tag}.mp4"), video, cfg.fps)
    sheets.setdefault(group, [("input", src)]).append((f"{name}{args.tag} {r['fps']}fps", video))
    (out / f"results{args.tag}.json").write_text(json.dumps(results, indent=2))

for group, rows in sheets.items():
    contact_sheet(rows, str(out / f"sheet_{group}{args.tag}.jpg"))
print("BENCH_DONE", flush=True)
