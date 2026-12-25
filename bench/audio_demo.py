"""SD-Turbo driven by a 3D scene's depth and by audio features, offline: what the studio's Sound mode does live.

    python bench/audio_demo.py --colour scene_c.mp4 --depth scene_d.mp4 --audio audio.json --out out.mp4 \
        --prompt "glowing jellyfish in a deep ocean" --prompt-b "a field of giant flowers"

audio.json is a list with one entry per frame: {level, bass, beat, hue, ...} in 0..1 (hue in degrees). Each frame:
strength follows loudness, depth control follows bass, the prompt leans toward --prompt-b on beats, and the pitch's
hue names a colour that is added to the prompt with emphasis marks. Also writes a row of stills for --emphasis.
"""
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.sd_engine import SDTurboStream, SDConfig
from cosmos_stream.video_io import read_video, write_video

ap = argparse.ArgumentParser()
ap.add_argument("--colour", required=True); ap.add_argument("--depth", default=None); ap.add_argument("--audio", default=None)
ap.add_argument("--out", required=True); ap.add_argument("--prompt", required=True); ap.add_argument("--prompt-b", default="")
ap.add_argument("--width", type=int, default=640); ap.add_argument("--height", type=int, default=384); ap.add_argument("--frames", type=int, default=96)
ap.add_argument("--strength", type=float, default=0.85); ap.add_argument("--steps", type=int, default=1)
ap.add_argument("--bank", default="anchor+prev"); ap.add_argument("--noise", default="fixed"); ap.add_argument("--colours", type=int, default=1)
ap.add_argument("--emph-up", type=float, default=None, help="weight per plus sign (the engine default if not given)")
ap.add_argument("--emphasis", default="", help="word to show at 0, 2 and 4 plus signs on the middle frame, written beside --out as a jpg")
a = ap.parse_args()
HUES = ["red", "orange", "yellow", "lime green", "green", "turquoise", "cyan", "sky blue", "blue", "violet", "magenta", "pink"]
eng = SDTurboStream(SDConfig(width=a.width, height=a.height, steps=a.steps, strength=a.strength, bank=a.bank, noise=a.noise))
if a.emph_up:
    eng.cfg.emph_up = a.emph_up
eng.set_prompt(a.prompt)
src = read_video(a.colour, a.width, a.height, max_frames=a.frames)
dep = read_video(a.depth, a.width, a.height, max_frames=a.frames) if a.depth else None
feats = json.loads(Path(a.audio).read_text()) if a.audio else None
outs, ms, name = [], [], None
for i in range(src.shape[0]):
    if feats:
        f = feats[min(i, len(feats) - 1)]
        if i % 6 == 0 or name is None:                       # the colour word changes a few times a second at most
            name = HUES[int(f["hue"] / 30) % 12]
        mod = {"strength": min(0.98, a.strength - 0.12 + 0.2 * f["level"]), "control_scale": 0.8 + 0.5 * f["bass"]}
        if a.prompt_b:
            mod.update(prompt_b=a.prompt_b, mix=round(min(1.0, 0.9 * f["beat"]) * 8) / 8)      # eighths: the lerp is cached per value
        if a.colours:
            mod["suffix"] = f"vivid {name}++ light"
        eng.apply_mod(mod)
    t0 = time.perf_counter(); o, tm = eng.step(src[i:i + 1], None if dep is None else dep[i:i + 1]); ms.append(tm.total * 1000)
    outs.append(o.float().cpu())
video = torch.cat(outs); write_video(a.out, video, 24)
r = {"out": a.out, "frames": int(video.shape[0]), "ms_per_frame": round(sum(ms[5:]) / max(1, len(ms) - 5), 1), "prompt": a.prompt, "prompt_b": a.prompt_b}
if a.emphasis:
    from PIL import Image
    k = src.shape[0] // 2; tiles = []
    for marks in ("", "++", "++++"):
        eng.apply_mod({}); eng.reset(); eng.set_prompt(f"{a.prompt}, {a.emphasis}{marks}")
        o, _ = eng.step(src[k:k + 1], None if dep is None else dep[k:k + 1]); tiles.append((o[0].clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy())
    row = Image.new("RGB", (a.width * 3, a.height)); [row.paste(Image.fromarray(t), (j * a.width, 0)) for j, t in enumerate(tiles)]
    row.save(str(Path(a.out).with_suffix("")) + "_emphasis.jpg", quality=88); r["emphasis"] = a.emphasis
print(json.dumps(r), flush=True)
