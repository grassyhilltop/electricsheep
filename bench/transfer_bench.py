"""Run TransferStream (Cosmos3-Nano-Sim-Transfer) over a recorded clip as if it were live, and measure it.

    python bench/transfer_bench.py --model <Cosmos3-Nano-Sim-Transfer dir> --taehv <taehv dir> --video clip.mp4 \
        [--depth-video depth.mp4] --out out_dir --sweep bench/sweeps/transfer.json

The model takes no picture: each run turns the clip into a control signal ("control": "depth" from Depth Anything V2
Small, "edge" from Canny, or "given" = the --depth-video as it is) and generates the video from noise. Sweep entries
override TransferConfig fields, plus "name", "group", "prompt", "note" (kept in the result). The clip's own frames are
only used for the sheet and for the numbers.

Speed work: bench/sweeps/transfer_speed.json has one entry per speed option of the engine (fewer steps, smaller
canvases, merged forwards, padded context, shorter windows) and the combinations worth a look. Each result says how
many forwards a latent took, how many token-passes (frames of tokens through the tower: this, not the forward count,
is the arithmetic), and how many context keys a denoise pass attends to. With --compile every entry is warmed up
first, so compile time is not in the numbers; use it with the entries that set pad_context.
"fps" counts the control encode, the passes and the decode. It does not count making the control from the clip
(Depth Anything, Canny): that is "control_prep_ms_per_4_frames", and "fps_with_control_prep" adds it.
In a merged forward the time is split between the two pass columns by token count.

Second round (bench/sweeps/transfer_speed2*.json, docs/NANO_SPEED.md): entries may set the history options, reuse_static,
out_width / out_height and quant. An entry with another "quant" than the engine has reloads the engine (quantisation
cannot be undone). For reuse_static the clip matters: --static-from K holds the control still from frame K on, and
--static-outside x0,y0,x1,y1 (fractions of the frame) lets it keep moving inside that box only, which is what a still
camera on a 3D scene with one moving object gives. A sweep entry can set "static_from" / "static_outside" for itself. The result then has the mean share of tokens regenerated.
"delay_ms" is the live delay this speed implies when frames arrive at the rate the engine makes them: a group of four
must be complete before it is encoded, so the oldest frame of a group waits three frame times, then the latent time.
"""
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.transfer_engine import TransferStream, TransferConfig
from cosmos_stream.video_io import read_video, write_video, contact_sheet

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--taehv", required=True)
ap.add_argument("--video", required=True); ap.add_argument("--depth-video", default=None)
ap.add_argument("--out", required=True); ap.add_argument("--sweep", required=True)
ap.add_argument("--prompt", default="A person sits at a desk in a room and waves at the camera, daylight, realistic.")
ap.add_argument("--frames", type=int, default=61); ap.add_argument("--tag", default="")
ap.add_argument("--low-vram", type=int, default=1)
ap.add_argument("--low-ram", type=int, default=0, help="1: never hold the checkpoint in CPU memory; weights go from the files straight to "
                "the device, the text tower one layer at a time (for a Colab T4: 12.9 GB of RAM against a 30 GB checkpoint)")
ap.add_argument("--device", default=None); ap.add_argument("--dtype", default=None)
ap.add_argument("--compile", action="store_true"); ap.add_argument("--compile-mode", default="reduce-overhead")
ap.add_argument("--static-from", type=int, default=0, help="hold the control video still from this frame on (0 = off)")
ap.add_argument("--static-outside", default="", help="with --static-from: x0,y0,x1,y1 in fractions; the control keeps moving inside this box")
ap.add_argument("--wan-vae", action="store_true", help="also run each entry with the real Wan 2.2 VAE for the control latents and the "
                "decode (slow, whole clip at once): tells an engine problem from a TAEHV one. Needs vae/ weights in the model folder")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
luma = lambda x: 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, None: None}[args.dtype]
eng, results, sheets = None, [], {}
for entry in json.loads(Path(args.sweep).read_text()):
    entry = dict(entry)
    name, group, prompt, note = entry.pop("name"), entry.pop("group", "main"), entry.pop("prompt", args.prompt), entry.pop("note", None)
    static_from, static_outside = int(entry.pop("static_from", args.static_from)), entry.pop("static_outside", args.static_outside)
    cfg = TransferConfig(**entry)
    if eng is not None and getattr(eng, "quant_applied", "") != cfg.quant:      # other arithmetic: load the weights again
        del eng; eng = None
        import gc
        gc.collect()        # the engine holds reference cycles; without this its GPU memory can outlive the del
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if eng is None:
        t0 = time.time()
        try:
            eng = TransferStream(args.model, args.taehv, cfg, device=args.device, dtype=dtype, low_vram=bool(args.low_vram), full_vae=args.wan_vae,
                                 low_ram=bool(args.low_ram))
        except RuntimeError as e:
            if not cfg.quant:
                raise
            r = {"name": name + args.tag, "group": group, "config": entry, "skipped": str(e), "note": note}   # e.g. no FP8 kernels on this GPU
            results.append(r); print(json.dumps(r), flush=True)
            (out / f"results{args.tag}.json").write_text(json.dumps(results, indent=2)); continue
        print(f"loaded on {eng.device} ({eng.dtype}) in {time.time() - t0:.1f}s", flush=True)
    if args.compile:        # graphs of the entry before are of no use to this one: start clean
        import torch._dynamo
        torch._dynamo.reset(); eng.compile(args.compile_mode)
    eng.cfg = cfg; eng.reset()
    t0 = time.time(); eng.set_prompt(prompt); t_prompt = time.time() - t0
    src = read_video(args.video, cfg.width, cfg.height, max_frames=args.frames)
    given = read_video(args.depth_video, cfg.width, cfg.height, max_frames=args.frames) if (args.depth_video and cfg.control == "given") else None
    if given is None and cfg.control == "depth":
        eng.make_control(src[:1])                      # load the depth model outside the timing
    eng._sync(); t0 = time.perf_counter()
    control = given if given is not None else eng.make_control(src)
    eng._sync(); prep_ms = 0.0 if given is not None else (time.perf_counter() - t0) / src.shape[0] * 4000
    if static_from > 0 and control.shape[0] > static_from:
        K = static_from; still = control[K:K + 1].expand(control.shape[0] - K, -1, -1, -1).clone()
        if static_outside:
            x0, y0, x1, y1 = (float(v) for v in static_outside.split(","))
            H, W = control.shape[-2:]; ys, xs = slice(int(y0 * H), int(y1 * H)), slice(int(x0 * W), int(x1 * W))
            still[:, :, ys, xs] = control[K:, :, ys, xs]
        control = torch.cat([control[:K], still])
    if getattr(eng, "depth", None) is not None:
        eng.depth.reset()
    if args.compile:
        t0 = time.time(); eng.warmup(); print(f"{name}: warmed up in {time.time() - t0:.1f}s", flush=True)
    if eng.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    outs, tms, costs = [], [], []
    for i in [0] + list(range(1, src.shape[0] - 3, 4)):
        n_in = 1 if i == 0 else 4
        o, tm = eng.step(None, control=control[i:i + n_in])
        if o is not None:
            outs.append(o.cpu()); tms.append((tm, o.shape[0])); costs.append(dict(eng.last))
    video = torch.cat(outs)
    warm = tms[cfg.window + 1:] if len(tms) > cfg.window + 3 else tms[1:]      # steady state: the history is full
    per_frame = sum(t.total for t, _ in warm) / sum(n for _, n in warm)
    pick = lambda k: round(sum(getattr(t, k) for t, _ in warm) / len(warm) * 1000, 1)
    n = min(video.shape[0], src.shape[0])
    if video.shape[-2:] != src.shape[-2:]:                 # out_width / out_height: compare and show at the output size
        src = torch.nn.functional.interpolate(src, size=video.shape[-2:], mode="bilinear", align_corners=False)
        control = torch.nn.functional.interpolate(control.float(), size=video.shape[-2:], mode="bilinear", align_corners=False)
    wc = costs[cfg.window + 1:] if len(costs) > cfg.window + 3 else costs[1:]
    mean = lambda k: round(sum(float(c.get(k, 0) or 0) for c in wc) / max(len(wc), 1), 3)
    d_out = (luma(video[1:n]) - luma(video[:n - 1])).abs().mean().item(); d_in = (luma(src[1:n]) - luma(src[:n - 1])).abs().mean().item()
    r = {"name": name + args.tag, "group": group, "engine": "nano-sim-transfer", "prompt": prompt, "config": entry, "device": str(eng.device),
         "dtype": str(eng.dtype), "fps": round(1 / per_frame, 2), "ms_per_4_frames": round(per_frame * 4000, 1),
         "ms_per_group": {"control_encode": pick("encode"), "control_and_replay_passes": pick("replay"), "denoise_passes": pick("denoise"), "decode": pick("decode")},
         "passes_per_group": warm[-1][0].passes, "forwards_per_latent": costs[-1].get("forwards"),
         "token_passes_per_latent": costs[-1].get("token_passes"), "tokens_per_latent": costs[-1].get("tokens"),
         "context_keys": costs[-1].get("context_keys"), "context_slots": costs[-1].get("context_slots"),
         "control_prep_ms_per_4_frames": round(prep_ms, 1), "fps_with_control_prep": round(4 / (per_frame * 4 + prep_ms / 1000), 2),
         "token_passes_mean": mean("token_passes"), "forwards_mean": mean("forwards"),
         "changed_fraction_mean": mean("changed_fraction") if cfg.reuse_static else None,
         "quant": getattr(eng, "quant_applied", ""), "out_size": [int(video.shape[-1]), int(video.shape[-2])],
         "delay_ms": {"newest_frame_of_a_group": round(per_frame * 4000, 1), "oldest_frame_of_a_group": round(per_frame * 7000, 1)},
         "static_from": static_from, "static_outside": static_outside,
         "compiled": bool(args.compile), "note": note, "set_prompt_s": round(t_prompt, 2), "frames": int(video.shape[0]),
         "flicker_vs_clip": round(d_out / max(d_in, 1e-6), 3),
         "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if eng.device.type == "cuda" else None}
    results.append(r); print(json.dumps(r), flush=True)
    print(f"{r['name']}: {r['fps']} fps, {r['ms_per_4_frames']} ms per latent, {r['forwards_per_latent']} forwards = "
          f"{r['token_passes_per_latent']} token-passes of {r['tokens_per_latent']} tokens, {r['context_keys']} context keys", flush=True)
    write_video(str(out / f"{name}{args.tag}.mp4"), video, cfg.fps)
    sheets.setdefault(group, [("clip (not shown to the model)", src), ("control", control[:n])]).append((f"{name} {r['fps']}fps", video))
    if args.wan_vae:
        with torch.no_grad():
            eng.reset(); nf = 1 + 4 * ((src.shape[0] - 1) // 4); mean, std = eng.lat_mean.view(1, -1, 1, 1, 1), eng.lat_std.view(1, -1, 1, 1, 1)
            c = control[:nf]
            if cfg.control != "edge":
                c = ((c - c.amin()) / (c.amax() - c.amin()).clamp(min=1e-6)).expand(-1, 3, -1, -1)
            x = (c * 2 - 1).permute(1, 0, 2, 3).unsqueeze(0).to(eng.device, torch.float32)
            zc = ((eng.vae.encode(x).latent_dist.mode() - mean) / std)[0]                     # [C, T', h, w], the space the model works in
            zr = torch.cat([eng.generate_latent(zc[:, j:j + 1]) for j in range(zc.shape[1])], 1)
            d = eng.vae.decode(zr[None].float() * std + mean).sample
            wv = ((d[0].permute(1, 0, 2, 3) + 1) / 2).clamp(0, 1).cpu()
        write_video(str(out / f"{name}{args.tag}_wanvae.mp4"), wv, cfg.fps)
        sheets[group].append((f"{name} with the Wan VAE", wv))
    (out / f"results{args.tag}.json").write_text(json.dumps(results, indent=2))
for group, rows in sheets.items():
    contact_sheet(rows, str(out / f"sheet_{group}{args.tag}.jpg"))
print("BENCH_DONE", flush=True)
