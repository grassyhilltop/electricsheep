"""Run SDTurboStream over a recorded clip as if it were a live camera, and measure it (the SD-Turbo twin of stream_bench).

    python bench/sd_bench.py --video clip.mp4 [--depth-video depth.mp4] --out out_dir --sweep bench/sweeps/sd.json

Sweep entries override SDConfig fields, plus "name", "group", "style", "scene" or "prompt". With --depth-video the depth
map comes from that clip (e.g. the exact depth of a 3D scene) instead of the depth estimator.
"""
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.sd_engine import SDTurboStream, SDConfig, style_prompt
from cosmos_stream.video_io import read_video, write_video, contact_sheet

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True); ap.add_argument("--depth-video", default=None)
ap.add_argument("--out", required=True); ap.add_argument("--sweep", required=True)
ap.add_argument("--scene", default="a person sitting at a desk in a room")
ap.add_argument("--frames", type=int, default=61); ap.add_argument("--save-video", type=int, default=1); ap.add_argument("--tag", default="")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
luma = lambda x: 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
eng, results, sheets = None, [], {}
for entry in json.loads(Path(args.sweep).read_text()):
    entry = dict(entry)
    name, group = entry.pop("name"), entry.pop("group", "main")
    style, scene = entry.pop("style", "photo"), entry.pop("scene", args.scene)
    prompt = entry.pop("prompt", None) or style_prompt(scene, style)
    use_depth_video = entry.pop("depth_video", True)
    cfg = SDConfig(**entry)
    if eng is None:
        t0 = time.time(); eng = SDTurboStream(cfg); print(f"loaded on {eng.device} in {time.time() - t0:.1f}s", flush=True)
    eng.cfg = cfg; eng.reset(); eng.set_prompt(prompt)
    src = read_video(args.video, cfg.width, cfg.height, max_frames=args.frames)
    dep = read_video(args.depth_video, cfg.width, cfg.height, max_frames=args.frames) if (args.depth_video and use_depth_video) else None
    eng.step(src[:1], None if dep is None else dep[:1]); eng.reset()           # warm-up
    if eng.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    outs, tms = [], []
    for i in range(0, src.shape[0], 4):
        o, tm = eng.step(src[i:i + 4], None if dep is None else dep[i:i + 4])
        outs.append(o.cpu()); tms.append((tm, o.shape[0]))
    video = torch.cat(outs)
    warm = tms[2:] if len(tms) > 4 else tms
    per_frame = sum(t.total for t, _ in warm) / sum(n for _, n in warm)
    pick = lambda k: round(sum(getattr(t, k) for t, _ in warm) / sum(n for _, n in warm) * 1000, 2)
    n = min(video.shape[0], src.shape[0])
    d_out = (luma(video[1:n]) - luma(video[:n - 1])).abs().mean().item(); d_in = (luma(src[1:n]) - luma(src[:n - 1])).abs().mean().item()
    follow = torch.corrcoef(torch.stack([luma(src[:n]).flatten(), luma(video[:n]).flatten()]))[0, 1].item()
    r = {"name": name + args.tag, "group": group, "engine": "sd-turbo", "prompt": prompt, "config": entry, "device": str(eng.device),
         "fps": round(1 / per_frame, 2), "ms_per_frame": round(per_frame * 1000, 1),
         "ms": {"encode_and_depth": pick("encode"), "unet_and_controlnet": pick("denoise"), "decode": pick("decode")},
         "frames": int(video.shape[0]), "flicker": round(d_out / max(d_in, 1e-6), 3), "follow": round(follow, 3),
         "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if eng.device.type == "cuda" else None}
    results.append(r); print(json.dumps(r), flush=True)
    if args.save_video:
        write_video(str(out / f"{name}{args.tag}.mp4"), video, cfg.fps)
    sheets.setdefault(group, [("input", src)]).append((f"{name} {r['fps']}fps", video))
    (out / f"results{args.tag}.json").write_text(json.dumps(results, indent=2))
for group, rows in sheets.items():
    contact_sheet(rows, str(out / f"sheet_{group}{args.tag}.jpg"))
print("BENCH_DONE", flush=True)
