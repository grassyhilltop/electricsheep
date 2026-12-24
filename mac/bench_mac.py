"""Time CosmosStream on this machine with the repository's demo clip. No camera, no network.

    python mac/bench_mac.py --model ~/devlocal/models/nvidia/Cosmos3-Edge --taehv ~/devlocal/models/madebyollin/taehv
"""
import argparse, json, platform, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cosmos_stream.engine import StreamConfig
from cosmos_stream.prompts import structured_prompt
from cosmos_stream.video_io import read_video, write_video

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--taehv", required=True)
ap.add_argument("--video", default=str(ROOT / "docs/media/demo_input.mp4"))
ap.add_argument("--engines", default="mlx:fp16,torch:fp16")
ap.add_argument("--frames", type=int, default=49)
ap.add_argument("--quick", action="store_true", help="256p only")
args = ap.parse_args()

KEY = dict(key_steps=20, key_strength=0.7, key_guidance=4.0)
RUNS = [("256p, 2 steps", dict(width=448, height=256, steps=2, strength=0.55, feedback=0.6, **KEY)),
        ("256p, 4 steps", dict(width=448, height=256, steps=4, strength=0.6, feedback=0.6, **KEY)),
        ("256p, 4 steps, 2 groups per pass", dict(width=448, height=256, steps=4, strength=0.6, feedback=0.6, chunk=2, **KEY))]
if not args.quick:
    RUNS += [("480p, 2 steps", dict(width=832, height=480, steps=2, strength=0.55, feedback=0.6, **KEY)),
             ("480p, 4 steps", dict(width=832, height=480, steps=4, strength=0.6, feedback=0.6, **KEY))]
neg = Path(args.model) / "assets/negative_prompt.json"
negative = json.dumps(json.loads(neg.read_text())) if neg.exists() else ""
results = {"machine": platform.platform(), "processor": platform.processor(), "torch": torch.__version__, "runs": []}
out_dir = ROOT / "results"; out_dir.mkdir(exist_ok=True)

for spec in args.engines.split(","):
    kind, dtype = spec.split(":")
    try:
        t0 = time.time()
        if kind == "mlx":
            from cosmos_stream.mlx_engine import CosmosStreamMLX
            eng = CosmosStreamMLX(args.model, args.taehv, StreamConfig(), dtype=dtype)
        else:
            from cosmos_stream.engine import CosmosStream
            eng = CosmosStream(args.model, args.taehv, StreamConfig(), dtype={"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[dtype])
        print(f"\n{spec}: loaded on {eng.device} in {time.time() - t0:.1f} s", flush=True)
    except Exception as e:
        print(f"\n{spec}: could not load ({type(e).__name__}: {e})"); results["runs"].append({"engine": spec, "error": str(e)}); continue
    for label, over in RUNS:
        try:
            eng.cfg = StreamConfig(**over); eng.reset()
            t0 = time.time(); eng.set_prompt(structured_prompt("A person at a desk, seen by a webcam.", "anime", over["width"], over["height"]), negative)
            prompt_s = time.time() - t0
            n = 1 + 4 * ((args.frames - 1) // 4)
            src = read_video(args.video, over["width"], over["height"], max_frames=n)
            step = 4 * eng.cfg.chunk
            chunks = [src[:1]] + [src[i:i + step] for i in range(1, src.shape[0], step)]
            outs, tms = [], []
            for c in chunks:
                o, tm = eng.step(c)
                if o is not None:
                    outs.append(o.cpu()); tms.append(tm)
            key_s = tms[0].total
            skip = (eng.cfg.sink + eng.cfg.window) // eng.cfg.chunk + 1
            warm = tms[skip:] if len(tms) > skip + 1 else tms[1:]
            per_latent = sum(t.total for t in warm) / len(warm) / eng.cfg.chunk
            pick = lambda k: round(sum(getattr(t, k) for t in warm) / len(warm) / eng.cfg.chunk * 1000, 1)
            r = {"engine": spec, "run": label, "fps": round(4 / per_latent, 2), "ms_per_frame_group": round(per_latent * 1000, 1),
                 "encode_ms": pick("encode"), "denoise_ms": pick("denoise"), "cache_ms": pick("replay"), "decode_ms": pick("decode"),
                 "keyframe_s": round(key_s, 2), "prompt_s": round(prompt_s, 2)}
            results["runs"].append(r)
            print(f"  {label:34s} {r['fps']:6.2f} fps   {r['ms_per_frame_group']:7.1f} ms per 4 frames   keyframe {r['keyframe_s']} s", flush=True)
            write_video(str(out_dir / f"mac_bench_{kind}_{label.split(',')[0]}_{eng.cfg.steps}s.mp4"), torch.cat(outs), 24)
        except Exception as e:
            import traceback; traceback.print_exc()
            results["runs"].append({"engine": spec, "run": label, "error": f"{type(e).__name__}: {e}"})
        (out_dir / "mac_bench.json").write_text(json.dumps(results, indent=1))
    del eng
print(f"\nSaved {out_dir / 'mac_bench.json'} (send this file back to compare with the Colab numbers).")
