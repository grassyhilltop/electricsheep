"""Teacher targets for the distillation: run the slow, guided stream (20 steps, guidance) over each training clip and
record, per latent frame, the camera latent, the starting noise and the teacher's output latent.

The teacher denoises 3 latent frames jointly with the full context re-run at every step. One latent at a time (the
student's regime) makes a poor teacher: its frames after the first smear even at 20 guided steps.

    python train/make_teacher.py --clips /content/data/clips --out /content/data/teacher --shard 0/3
    python train/make_teacher.py --clips ... --out ... --grid            # only a style sheet of first frames
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.engine import CosmosStream, StreamConfig
from cosmos_stream.prompts import structured_prompt
from cosmos_stream.video_io import read_video, write_video, contact_sheet

ap = argparse.ArgumentParser()
ap.add_argument("--clips", required=True); ap.add_argument("--out", required=True); ap.add_argument("--shard", default="0/1")
ap.add_argument("--styles", default="anime,pixar,comic,clay,watercolor,pencil")
ap.add_argument("--styles-per-clip", type=int, default=2)
ap.add_argument("--sizes", default="448x256,832x480")
ap.add_argument("--steps", type=int, default=20); ap.add_argument("--strength", type=float, default=0.75)
ap.add_argument("--guidance", type=float, default=5.0); ap.add_argument("--window", type=int, default=4)
ap.add_argument("--key-strength", type=float, default=0.55, help="noise level of the stream's first latent: lower keeps the person's identity")
ap.add_argument("--chunk", type=int, default=3, help="latent frames the teacher denoises jointly (it may look ahead; the student may not)")
ap.add_argument("--cache", default="exact"); ap.add_argument("--frames", type=int, default=37)
ap.add_argument("--grid", action="store_true"); ap.add_argument("--save-video", type=int, default=4)
ap.add_argument("--scenes", default="generic", choices=("generic", "clip"),
                help="generic: short scene sentences like the live server's, so the style words dominate (a detailed description "
                     "of the clip pulls the teacher back to a photographic look); clip: each clip's own description")
ap.add_argument("--model", default="/content/models/Cosmos3-Edge"); ap.add_argument("--taehv", default="/content/models/taehv")
a = ap.parse_args()
k, n = map(int, a.shard.split("/"))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
styles = a.styles.split(",")
sizes = [tuple(map(int, s.split("x"))) for s in a.sizes.split(",")]
negative = json.dumps(json.loads((Path(a.model) / "assets/negative_prompt.json").read_text()))
cfg = StreamConfig(steps=a.steps, strength=a.strength, guidance=a.guidance, window=a.window, sink=1, cache=a.cache, chunk=a.chunk,
                   key_steps=a.steps, key_strength=a.key_strength, key_guidance=a.guidance)
eng = CosmosStream(a.model, a.taehv, cfg)
clips = sorted(Path(a.clips).glob("clip_*.mp4"))
GENERIC = ["A person in a room, seen by a webcam.", "A person sits facing the camera in a room, as seen by a webcam.",
           "A person at a desk, seen by a webcam.", "A person talking to the camera indoors."]

if a.grid:      # which styles can the teacher actually produce? first frame of a few clips, every style
    rows = []
    for (w, h) in sizes[-1:]:
        eng.cfg.width, eng.cfg.height = w, h
        for c in clips[:3]:
            meta = json.loads(c.with_suffix(".json").read_text())
            src = read_video(str(c), w, h, max_frames=1)
            tiles = [src[0]]
            for st in styles:
                eng.reset(); eng.set_prompt(structured_prompt(meta["scene"], st, w, h), negative)
                o, _ = eng.step(src[:1]); tiles.append(o[0].cpu())
            rows.append((c.stem + ": input | " + " | ".join(styles), torch.stack(tiles)))
    contact_sheet(rows, str(out / "style_grid.jpg"), picks=len(styles) + 1)
    print("GRID_DONE"); sys.exit()

done = 0
for ci, c in enumerate(clips):
    if ci % n != k:
        continue
    meta = json.loads(c.with_suffix(".json").read_text())
    for si in range(a.styles_per_clip):
        st = styles[(ci + si) % len(styles)]
        for (w, h) in sizes:
            name = f"{c.stem}_{st}_{w}x{h}"
            if (out / f"{name}.npz").exists():
                continue
            eng.cfg.width, eng.cfg.height = w, h
            scene = GENERIC[(ci + si) % len(GENERIC)] if a.scenes == "generic" else meta["scene"]
            prompt = structured_prompt(scene, st, w, h)
            eng.reset(); eng.gen = torch.Generator(device="cpu").manual_seed(1000 + ci * 10 + si); eng.set_prompt(prompt, negative)
            nf = 1 + 4 * ((a.frames - 1) // 4)
            src = read_video(str(c), w, h, max_frames=nf)
            noises = []
            orig = eng._noise
            def rec(shape, _o=orig):
                e = _o(shape); noises.append(e.float().cpu()); return e
            eng._noise = rec
            zc, zo, frames = [], [], []
            t0 = time.time()
            step = 4 * a.chunk
            for ch in [src[:1]] + [src[i:i + step] for i in range(1, src.shape[0], step)]:
                if eng.stae.n_frames_encoded == 0 and ch.shape[0] % 4:
                    ch = torch.cat([ch[:1].expand(4 - ch.shape[0] % 4, -1, -1, -1), ch], 0)
                z = eng.encode_frames(ch)
                z_out = eng.denoise_latent(z)
                zc.append(z.float().cpu()); zo.append(z_out.float().cpu())
                if ci < a.save_video * n:
                    frames.append(eng.decode_latent(z_out).cpu())
            eng._noise = orig
            np.savez(out / f"{name}.npz", z_cam=torch.cat(zc, 1).numpy().astype(np.float16), eps=torch.cat(noises, 1).numpy().astype(np.float16),
                     z_out=torch.cat(zo, 1).numpy().astype(np.float16), prompt=prompt, style=st, scene=scene, width=w, height=h,
                     strength=a.strength, steps=a.steps, guidance=a.guidance, window=a.window, chunk=a.chunk, key_strength=a.key_strength)
            if frames:
                write_video(str(out / f"{name}.mp4"), torch.cat(frames), 24)
            done += 1
            print(f"{name} {time.time() - t0:.1f}s ({done})", flush=True)
print("TEACHER_DONE", flush=True)
