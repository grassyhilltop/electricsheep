"""Run SDTurboStream over a recorded clip as if it were a live camera, and measure it (the SD-Turbo twin of stream_bench).

    python bench/sd_bench.py --video clip.mp4 [--depth-video depth.mp4] --out out_dir --sweep bench/sweeps/sd.json

Sweep entries override SDConfig fields, plus "name", "group", "style", "scene", "prompt" or "note". With --depth-video the depth
map comes from that clip (e.g. the exact depth of a 3D scene) instead of the depth estimator.

The speed options are SDConfig fields too (preset, compile, channels_last, bank_fill, bank_kv, bank_pool, control_every,
control_half, depth_every, depth_size, skip_similar), so bench/sweeps/sd_speed.json is just a list of them, one per
line, after a baseline. A preset only fills in fields that are still at their default, so a line cannot switch one of a
preset's options off by naming it: leave the preset out and list the options instead. Per entry the result then also has: warmup_s (first frames, with any compilation), p50 and p95
milliseconds of a 4-frame call per frame, compiled (false when torch.compile was asked for but failed or is not used), the counts of skipped frames, ControlNet passes and depth estimates, and
psnr_vs_first: how far the output is from the first entry of the same group (the baseline), in dB. That number says
how much an option changed the picture, not whether the change is for the worse; look at the sheet for that.

Softness in numbers (added for bench/sweeps/sd_speed2.json; see sharpness() below): sharp is the mean gradient
magnitude of the output's brightness, sharp_ratio the same divided by the input's, sharp_at_edges the output's mean
gradient on the tenth of the pixels where the input's gradient is strongest (how crisp the output is where the
camera has an edge), sharp_rms the root mean square of the output's gradient (the mean gradient of a clean edge
stays the same when the edge blurs, the RMS falls, so this is the number that shows a widened edge), and edge_corr the correlation of the two gradient maps (how well the output's edges sit on the
camera's). A softer option lowers sharp and sharp_at_edges; an option that follows the camera less lowers edge_corr
and follow. Compare them with the baseline of the same group, at the same output size.
The second set of options also reports ms.post (flow, warping, change detection, compositing) and the counts
warped_frames, roi_frames and shallow_passes.
"""
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

luma = lambda x: 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


def grad_mag(y: torch.Tensor) -> torch.Tensor:
    """[T,H,W] brightness -> [T,H-1,W-1] gradient magnitude (forward differences)."""
    return ((y[:, 1:, :-1] - y[:, :-1, :-1]) ** 2 + (y[:, :-1, 1:] - y[:, :-1, :-1]) ** 2).sqrt()


def sharpness(video: torch.Tensor, src: torch.Tensor) -> dict:
    """Sharpness of the output [T,3,H,W] and how it sits on the input's edges (see the module text)."""
    n = min(video.shape[0], src.shape[0])
    go, gi = grad_mag(luma(video[:n].float())), grad_mag(luma(src[:n].float()))
    k = max(1, gi[0].numel() // 10)
    at = sum(go[t].flatten()[gi[t].flatten().topk(k).indices].mean().item() for t in range(n)) / n
    corr = torch.corrcoef(torch.stack([go.flatten(), gi.flatten()]))[0, 1].item()
    return {"sharp": round(go.mean().item(), 5), "sharp_ratio": round(go.mean().item() / max(gi.mean().item(), 1e-8), 3),
            "sharp_rms": round(go.pow(2).mean().sqrt().item(), 5), "sharp_at_edges": round(at, 5),
            "edge_corr": round(corr if corr == corr else 0.0, 3)}


def main():
    from cosmos_stream.sd_engine import SDTurboStream, SDConfig, style_prompt
    from cosmos_stream.video_io import read_video, write_video, contact_sheet
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--depth-video", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--sweep", required=True)
    ap.add_argument("--scene", default="a person sitting at a desk in a room")
    ap.add_argument("--frames", type=int, default=61); ap.add_argument("--save-video", type=int, default=1); ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    eng, results, sheets = None, [], {}
    for entry in json.loads(Path(args.sweep).read_text()):
        entry = dict(entry)
        name, group = entry.pop("name"), entry.pop("group", "main")
        style, scene = entry.pop("style", "photo"), entry.pop("scene", args.scene)
        prompt = entry.pop("prompt", None) or style_prompt(scene, style)
        use_depth_video = entry.pop("depth_video", True)
        note = entry.pop("note", "")                       # what the entry is expected to do; copied into the result
        cfg = SDConfig(**entry)
        if eng is None:
            t0 = time.time(); eng = SDTurboStream(cfg); print(f"loaded on {eng.device} in {time.time() - t0:.1f}s", flush=True)
        eng.cfg = cfg; eng.reset(); eng.set_prompt(prompt)
        if hasattr(eng, "_compiled"):          # a compile that failed in an earlier entry must not switch it off for this one
            eng._compile_failed = False; eng._compiled.clear()
        src = read_video(args.video, cfg.width, cfg.height, max_frames=args.frames)
        dep = read_video(args.depth_video, cfg.width, cfg.height, max_frames=args.frames) if (args.depth_video and use_depth_video) else None
        t0 = time.time()
        eng.step(src[:1], None if dep is None else dep[:1]); eng.reset()           # warm-up
        if hasattr(eng, "warmup"):                                                  # compiles every path the options use
            eng.warmup()
        warmup_s = round(time.time() - t0, 1)
        if eng.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        outs, tms = [], []
        for i in range(0, src.shape[0], 4):
            o, tm = eng.step(src[i:i + 4], None if dep is None else dep[i:i + 4])
            outs.append(o.cpu()); tms.append((tm, o.shape[0]))
        video = torch.cat(outs)
        warm = tms[2:] if len(tms) > 4 else tms
        per_frame = sum(t.total for t, _ in warm) / sum(n for _, n in warm)
        pick = lambda k: round(sum(getattr(t, k, 0.0) for t, _ in warm) / sum(n for _, n in warm) * 1000, 2)
        n = min(video.shape[0], src.shape[0])
        d_out = (luma(video[1:n]) - luma(video[:n - 1])).abs().mean().item(); d_in = (luma(src[1:n]) - luma(src[:n - 1])).abs().mean().item()
        follow = torch.corrcoef(torch.stack([luma(src[:n]).flatten(), luma(video[:n]).flatten()]))[0, 1].item()
        count = lambda k: int(sum(getattr(t, k, 0) for t, _ in tms))
        calls = sorted(t.total / n_ * 1000 for t, n_ in warm)
        base = sheets[group][1][2] if group in sheets and len(sheets[group]) > 1 else None
        psnr = None
        if base is not None and base.shape == video.shape:
            psnr = round(-10 * torch.log10((video - base).pow(2).mean().clamp_min(1e-10)).item(), 2)
        r = {"name": name + args.tag, "group": group, "engine": "sd-turbo", "note": note, "prompt": prompt, "config": entry, "device": str(eng.device),
             "fps": round(1 / per_frame, 2), "ms_per_frame": round(per_frame * 1000, 1),
             "ms": {"encode_and_depth": pick("encode"), "unet_and_controlnet": pick("denoise"), "decode": pick("decode"), "post": pick("post")},
             "ms_p50": round(calls[len(calls) // 2], 1), "ms_p95": round(calls[min(len(calls) - 1, int(len(calls) * 0.95))], 1),
             "warmup_s": warmup_s, "compiled": bool(eng._compile_mode()) if hasattr(eng, "_compile_mode") else False,
             "skipped_frames": count("skips"), "controlnet_passes": count("control"), "depth_estimates": count("depth"),
             "warped_frames": count("warps"), "roi_frames": count("rois"), "shallow_passes": count("shallow"), **sharpness(video, src),
             "psnr_vs_first": psnr, "frames": int(video.shape[0]), "flicker": round(d_out / max(d_in, 1e-6), 3), "follow": round(follow, 3),
             "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if eng.device.type == "cuda" else None}
        results.append(r); print(json.dumps(r), flush=True)
        if args.save_video:
            write_video(str(out / f"{name}{args.tag}.mp4"), video, cfg.fps)
        sheets.setdefault(group, [("input", src, None)]).append((f"{name} {r['fps']}fps", video, video))
        (out / f"results{args.tag}.json").write_text(json.dumps(results, indent=2))
    for group, rows in sheets.items():
        contact_sheet([r[:2] for r in rows], str(out / f"sheet_{group}{args.tag}.jpg"))
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
