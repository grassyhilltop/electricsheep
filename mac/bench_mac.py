"""Time the engines on this machine with the repository's demo clip. No camera. mac/Benchmark.command runs it.

    python mac/bench_mac.py --only-sd                    SD-Turbo alone (downloads its models if they are not cached)
    python mac/bench_mac.py --sd --model ~/devlocal/models/nvidia/Cosmos3-Edge --taehv ~/devlocal/models/madebyollin/taehv

SD-Turbo runs in PyTorch (on a Mac: its GPU backend, "mps"). Cosmos3-Edge runs in MLX by default, with PyTorch only
for the small autoencoder. So PyTorch is needed on a Mac for both, and the launchers install it into .venv.

After the four SD-Turbo settings comes a sweep over the speed modes (docs/SD_SPEED.md, docs/COREML.md) at 512x512:
first in PyTorch, then, if the Core ML graphs are on this Mac, on those. It ends with one table of both.
    python mac/bench_mac.py --only-sd --no-sweep         without it
    python mac/bench_mac.py --only-sd --sweep-only       only the sweep
    python mac/bench_mac.py --only-sd --sweep-frames 60  more frames per mode (default 40, after 5 warm-up frames)
Loads Cosmos3-Edge once per weight set (plain, distilled student, pruned student), times a few settings each, prints
a table and writes results/mac_bench.json plus one output clip per setting.
"""
import argparse, json, platform, subprocess, sys, time
from pathlib import Path

try:
    import torch
except ImportError:
    sys.exit(f"The Python that runs this ({sys.executable}) has no PyTorch, so it is not the repository's .venv, or .venv is "
             "incomplete.\nStart mac/Benchmark.command instead: it builds .venv and then runs this file with it.")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cosmos_stream.engine import StreamConfig
from cosmos_stream.lora import apply_meta
from cosmos_stream.prompts import structured_prompt
from cosmos_stream.video_io import read_video, write_video

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="none", help="the Cosmos3-Edge folder; none = time SD-Turbo only")
ap.add_argument("--taehv", default="none")
ap.add_argument("--video", default=str(ROOT / "docs/media/demo_input.mp4"))
ap.add_argument("--engine", default="mlx", choices=("mlx", "torch"), help="for Cosmos3-Edge: MLX (default) or PyTorch"); ap.add_argument("--dtype", default="fp16")
ap.add_argument("--frames", type=int, default=65)
ap.add_argument("--quick", action="store_true", help="448x256 only")
ap.add_argument("--sd", action="store_true", help="also time the SD-Turbo engine (downloads about 4.5 GB if not cached)")
ap.add_argument("--only-sd", action="store_true")
ap.add_argument("--no-sweep", action="store_true", help="skip the sweep over the SD-Turbo speed modes")
ap.add_argument("--sweep-only", action="store_true", help="SD-Turbo: only the sweep over the speed modes")
ap.add_argument("--sweep-frames", type=int, default=40, help="frames timed per speed mode, after 5 warm-up frames")
args = ap.parse_args()
if args.model == "none" or args.sweep_only:
    args.only_sd = True

# The speed modes timed in PyTorch on this Mac. compile and channels_last do nothing on MPS, so "fast" differs from
# base only when frames stand still. The Core ML rows are sd_coreml.SWEEP (the modes its graphs can run).
SD_SWEEP = [
    ("base (memory on)", {}),
    ("base, memory off", {"bank": "none"}),
    ("fast: still frames skipped", {"preset": "fast"}),
    ("faster: ControlNet every 2nd frame, pooled memory", {"preset": "faster"}),
    ("key_every 2: paint every 2nd frame, warp between", {"key_every": 2}),
    ("paint at 384 px, guided upscale", {"gen_scale": 0.75, "upscale": "guided"}),
    ("deep_every 2: inner UNet blocks every 2nd frame", {"deep_every": 2, "control_every": 2}),
    ("fastest", {"preset": "fastest"}),
    ("fastest + key_every 2", {"preset": "fastest", "key_every": 2}),
]


def sweep_table(blocks):
    """blocks: [(backend label, rows from sd_coreml.sweep)] -> the lines of one table. "x base" is against the first
    row of the same backend."""
    lines = [f"{'backend':10s} {'mode':52s} {'fps':>6s} {'ms':>7s} {'x base':>7s}  painted/warped/skipped  note"]
    for name, rows in blocks:
        base = next((r["fps"] for r in rows if "fps" in r), 0.0)
        for r in rows:
            if "skipped" in r:
                lines.append(f"{name:10s} {r['label']:52s} {'-':>6s} {'-':>7s} {'-':>7s}  {'-':22s}  {r['skipped']}")
                continue
            note = ("without " + ", ".join(r["dropped"])) if r.get("dropped") else ""
            ratio = f"{r['fps'] / base:.2f}" if base else "-"
            lines.append(f"{name:10s} {r['label']:52s} {r['fps']:6.1f} {r['mean_ms']:7.1f} {ratio:>7s}  "
                         f"{str(r['passes']) + '/' + str(r['warps']) + '/' + str(r['skips']):22s}  {note}")
    return lines

SIZES = [(448, 256)] + ([] if args.quick else [(640, 352), (832, 480)])
W = ROOT / "weights"
# (label, adapter, quantization of the generation tower): the 8- and 4-bit rows answer "is it faster in fewer bits on this Mac?"
SETS = [("student", W / "edge_student.safetensors", None), ("student, 8-bit weights", W / "edge_student.safetensors", "8"),
        ("student, 4-bit weights", W / "edge_student.safetensors", "4"),
        ("pruned student", W / "edge_student_pruned16.safetensors", None), ("plain model", None, None)]
if args.engine != "mlx":
    SETS = [s for s in SETS if s[2] is None]
neg = Path(args.model) / "assets/negative_prompt.json"
negative = json.dumps(json.loads(neg.read_text())) if neg.exists() else ""
chip = ""
try:
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
except Exception:
    pass
results = {"machine": platform.platform(), "chip": chip, "torch": torch.__version__, "python": platform.python_version(), "engine": args.engine, "dtype": args.dtype, "runs": []}
try:
    import mlx.core as mx
    results["mlx"] = getattr(mx, "__version__", "?")
except Exception:
    pass
out_dir = ROOT / "results"; out_dir.mkdir(exist_ok=True)


def settings(kind, meta):
    """(label, config edits) for one weight set."""
    if meta:
        return [("1 pass per 4 frames", lambda c: apply_meta(c, meta, 1, "last_step")),
                ("1 step + cache pass", lambda c: apply_meta(c, meta, 1, "replay")),
                ("2 steps", lambda c: apply_meta(c, meta, 2, "last_step"))]
    def fast(c):
        c.sigmas, c.cache, c.window, c.key_steps = [0.5], "last_step", 2, 0
        return c
    def two(c):
        c.steps, c.strength, c.cache, c.window, c.feedback, c.key_steps, c.key_strength, c.key_guidance = 2, 0.55, "replay", 2, 0.3, 20, 0.7, 4.0
        return c
    return [("1 pass per 4 frames (soft)", fast), ("2 steps + cache pass, keyframe", two)]


if args.sd or args.only_sd:
    # SD-Turbo + depth ControlNet + feature bank, one pass per camera frame. PyTorch: on a Mac its GPU backend ("mps").
    # Timed first: it is the engine in daily use.
    sd = None
    try:
        from cosmos_stream.sd_engine import SDTurboStream, SDConfig, style_prompt
        t0 = time.time(); sd = SDTurboStream(SDConfig()); print(f"\nSD-Turbo: loaded on {sd.device} in {time.time() - t0:.1f} s", flush=True)
        for (w, h), label, edits in [] if args.sweep_only else [
                ((512, 512), "depth + fixed noise + memory", {}), ((512, 512), "the same, memory off", {"bank": "none"}),
                ((512, 512), "2 passes per frame", {"steps": 2}), ((640, 384), "depth + fixed noise + memory", {})]:
            try:
                sd.cfg = SDConfig(width=w, height=h, **edits); sd.reset(); sd.set_prompt(style_prompt("a person sitting at a desk in a room", "anime"))
                src = read_video(args.video, w, h, max_frames=min(args.frames, 49))
                sd.step(src[:1]); sd.reset()
                outs, tms = [], []
                for i in range(src.shape[0]):
                    o, tm = sd.step(src[i:i + 1]); outs.append(o.cpu()); tms.append(tm)
                warm = tms[3:]; per = sum(t.total for t in warm) / len(warm)
                pick = lambda k: round(sum(getattr(t, k) for t in warm) / len(warm) * 1000, 1)
                r = {"weights": "SD-Turbo", "size": f"{w}x{h}", "setting": label, "fps": round(1 / per, 1), "ms_per_frame": round(per * 1000, 1),
                     "encode_and_depth_ms": pick("encode"), "unet_and_controlnet_ms": pick("denoise"), "decode_ms": pick("decode")}
                results["runs"].append(r)
                print(f"  {w}x{h}  {label:32s} {r['fps']:6.1f} fps   {r['ms_per_frame']:6.1f} ms per frame "
                      f"(encode + depth {r['encode_and_depth_ms']}, UNet + ControlNet {r['unet_and_controlnet_ms']}, decode {r['decode_ms']})", flush=True)
                write_video(str(out_dir / f"mac_bench_sd_{w}x{h}_{label.replace(' ', '_').replace(',', '').replace('+', 'and')}.mp4"), torch.cat(outs), 24)
            except Exception as e:
                import traceback; traceback.print_exc()
                results["runs"].append({"weights": "SD-Turbo", "size": f"{w}x{h}", "setting": label, "error": f"{type(e).__name__}: {e}"})
            (out_dir / "mac_bench.json").write_text(json.dumps(results, indent=1))
    except Exception as e:
        import traceback; traceback.print_exc()
        results["runs"].append({"weights": "SD-Turbo", "error": f"{type(e).__name__}: {e}"})
        (out_dir / "mac_bench.json").write_text(json.dumps(results, indent=1))
    if not args.no_sweep:
        # The speed modes, 512x512, the same clip for every mode and both backends. Depth is estimated on every frame
        # that needs it, as with a camera. Means over all timed frames, so warped and skipped frames count.
        from cosmos_stream import sd_coreml
        from cosmos_stream.sd_engine import SDConfig, style_prompt
        prompt = style_prompt("a person sitting at a desk in a room", "anime")
        blocks = []
        try:
            clip = read_video(args.video, 512, 512, max_frames=args.sweep_frames + 5)
            frames = [(clip[i:i + 1], None) for i in range(clip.shape[0])]
            if sd is not None:
                print(f"\nSD-Turbo speed modes, PyTorch on {sd.device}, 512x512, {len(frames) - 5} frames each:", flush=True)
                sd.cfg = SDConfig(); sd.reset(); sd.set_prompt(prompt)
                blocks.append(("PyTorch", sd_coreml.sweep(sd, args.sweep_frames, estimate_depth=True, rows=SD_SWEEP, frames=frames)))
        except Exception as e:
            import traceback; traceback.print_exc()
            results["runs"].append({"weights": "SD-Turbo", "setting": "speed sweep, PyTorch", "error": f"{type(e).__name__}: {e}"})
        sd = None                  # let go of its memory before the Core ML graphs load
        import gc; gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        ok, why = sd_coreml.available()
        if ok:
            try:
                t0 = time.time(); cm = sd_coreml.SDTurboCoreML(SDConfig())
                print(f"\nSD-Turbo speed modes, Core ML graphs ({why}), loaded in {time.time() - t0:.1f} s, frame work on {cm.ops.device}:", flush=True)
                for k, v in cm.speed_notes().items():
                    print(f"    {k:14s} {v}")
                cm.set_prompt(prompt)
                blocks.append(("Core ML", sd_coreml.sweep(cm, args.sweep_frames, estimate_depth=True, frames=frames)))
                cm = None; gc.collect()
            except Exception as e:
                import traceback; traceback.print_exc()
                results["runs"].append({"weights": "SD-Turbo", "setting": "speed sweep, Core ML", "error": f"{type(e).__name__}: {e}"})
        else:
            print(f"\nCore ML graphs: not timed ({why}).", flush=True)
        if blocks:
            table = sweep_table(blocks)
            print("\nSD-Turbo speed modes on this machine (512x512, one pass per painted frame; Core ML has no memory):")
            print("\n".join(table), flush=True)
            results["sd_sweep"] = {name: rows for name, rows in blocks}
            results["sd_sweep_table"] = table
            (out_dir / "mac_bench.json").write_text(json.dumps(results, indent=1))
    sd = None                      # let go of its memory before the next engine loads
    import gc; gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
for kind, lora, quant in SETS:
    if args.only_sd or (lora is not None and not lora.exists()):
        continue
    try:
        t0 = time.time()
        if args.engine == "mlx":
            from cosmos_stream.mlx_engine import CosmosStreamMLX
            eng = CosmosStreamMLX(args.model, args.taehv, StreamConfig(), dtype=args.dtype, lora=str(lora) if lora else None, quant=quant)
        else:
            from cosmos_stream.engine import CosmosStream
            eng = CosmosStream(args.model, args.taehv, StreamConfig(), dtype={"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype],
                               lora=str(lora) if lora else None)
        print(f"\n{kind}: loaded on {eng.device} in {time.time() - t0:.1f} s", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        results["runs"].append({"weights": kind, "error": f"{type(e).__name__}: {e}"}); continue
    for (w, h) in SIZES:
        for label, edit in settings(kind, eng.lora_meta)[:1 if quant else None]:
            try:
                eng.cfg = edit(StreamConfig(width=w, height=h)); eng.reset()
                eng.set_prompt(structured_prompt("A person at a desk, seen by a webcam.", "anime", w, h), negative)
                if hasattr(eng, "warmup"):
                    eng.warmup()
                n = 1 + 4 * ((args.frames - 1) // 4)
                src = read_video(args.video, w, h, max_frames=n)
                outs, tms = [], []
                for c in [src[:1]] + [src[i:i + 4] for i in range(1, src.shape[0], 4)]:
                    o, tm = eng.step(c)
                    if o is not None:
                        outs.append(o.cpu()); tms.append(tm)
                skip = eng.cfg.sink + eng.cfg.window + 1
                warm = tms[skip:] if len(tms) > skip + 1 else tms[1:]
                per = sum(t.total for t in warm) / len(warm)
                pick = lambda k: round(sum(getattr(t, k) for t in warm) / len(warm) * 1000, 1)
                r = {"weights": kind, "size": f"{w}x{h}", "setting": label, "layers": len(eng.layer_ids), "fps": round(4 / per, 1),
                     "ms_per_4_frames": round(per * 1000, 1), "encode_ms": pick("encode"), "denoise_ms": pick("denoise"),
                     "cache_ms": pick("replay"), "decode_ms": pick("decode"), "first_frame_s": round(tms[0].total, 2)}
                results["runs"].append(r)
                print(f"  {w}x{h}  {label:32s} {r['fps']:6.1f} fps   {r['ms_per_4_frames']:6.1f} ms per 4 frames "
                      f"(encode {r['encode_ms']}, model {r['denoise_ms']}+{r['cache_ms']}, decode {r['decode_ms']})", flush=True)
                tag = f"{kind.replace(' ', '_')}_{w}x{h}_{label.split(' (')[0].replace(' ', '_').replace('+', 'and')}"
                write_video(str(out_dir / f"mac_bench_{tag}.mp4"), torch.cat(outs), 24)
            except Exception as e:
                import traceback; traceback.print_exc()
                results["runs"].append({"weights": kind, "size": f"{w}x{h}", "setting": label, "error": f"{type(e).__name__}: {e}"})
            (out_dir / "mac_bench.json").write_text(json.dumps(results, indent=1))
    del eng
print(f"\nSaved {out_dir / 'mac_bench.json'}. A camera gives 30 fps, so anything above that is headroom for a larger size or a second step.")
