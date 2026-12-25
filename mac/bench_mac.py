"""Time CosmosStream on this machine with the repository's demo clip. No camera, no network.

    python mac/bench_mac.py --model ~/devlocal/models/nvidia/Cosmos3-Edge --taehv ~/devlocal/models/madebyollin/taehv

Loads the model once per weight set (plain, distilled student, pruned student), times a few settings each, prints a
table and writes results/mac_bench.json plus one output clip per setting.
"""
import argparse, json, platform, subprocess, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cosmos_stream.engine import StreamConfig
from cosmos_stream.lora import apply_meta
from cosmos_stream.prompts import structured_prompt
from cosmos_stream.video_io import read_video, write_video

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--taehv", required=True)
ap.add_argument("--video", default=str(ROOT / "docs/media/demo_input.mp4"))
ap.add_argument("--engine", default="mlx", choices=("mlx", "torch")); ap.add_argument("--dtype", default="fp16")
ap.add_argument("--frames", type=int, default=65)
ap.add_argument("--quick", action="store_true", help="448x256 only")
args = ap.parse_args()

SIZES = [(448, 256)] + ([] if args.quick else [(832, 480)])
W = ROOT / "weights"
SETS = [("student", W / "edge_student.safetensors"), ("pruned student", W / "edge_student_pruned16.safetensors"), ("plain model", None)]
neg = Path(args.model) / "assets/negative_prompt.json"
negative = json.dumps(json.loads(neg.read_text())) if neg.exists() else ""
chip = ""
try:
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
except Exception:
    pass
results = {"machine": platform.platform(), "chip": chip, "torch": torch.__version__, "engine": args.engine, "dtype": args.dtype, "runs": []}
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


for kind, lora in SETS:
    if lora is not None and not lora.exists():
        continue
    try:
        t0 = time.time()
        if args.engine == "mlx":
            from cosmos_stream.mlx_engine import CosmosStreamMLX
            eng = CosmosStreamMLX(args.model, args.taehv, StreamConfig(), dtype=args.dtype, lora=str(lora) if lora else None)
        else:
            from cosmos_stream.engine import CosmosStream
            eng = CosmosStream(args.model, args.taehv, StreamConfig(), dtype={"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype],
                               lora=str(lora) if lora else None)
        print(f"\n{kind}: loaded on {eng.device} in {time.time() - t0:.1f} s", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        results["runs"].append({"weights": kind, "error": f"{type(e).__name__}: {e}"}); continue
    for (w, h) in SIZES:
        for label, edit in settings(kind, eng.lora_meta):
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
