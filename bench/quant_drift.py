"""What quantizing the generation tower's weights costs in picture quality, on the real weights.

    python bench/quant_drift.py --model <Cosmos3-Edge> --taehv <taehv> --lora weights/edge_student.safetensors \
        --video bench/clips/webcam_person.mp4 --out out_dir

Runs the one-pass student over the clip once in half precision and once per quantization scheme, with the same
noise, and reports how far each stream drifts from the unquantized one. The quantized values are the ones the Mac
engine would hold (MLX's own schemes, see cosmos_stream/quant.py); the GPU still computes in floating point, so
this says nothing about speed.
"""
import argparse, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.engine import CosmosStream, StreamConfig
from cosmos_stream.lora import apply_meta
from cosmos_stream.prompts import structured_prompt
from cosmos_stream.quant import snapshot_gen_tower, requantize_gen_tower
from cosmos_stream.video_io import read_video, write_video, contact_sheet

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/content/models/Cosmos3-Edge"); ap.add_argument("--taehv", default="/content/models/taehv")
ap.add_argument("--lora", required=True); ap.add_argument("--video", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--width", type=int, default=640); ap.add_argument("--height", type=int, default=352); ap.add_argument("--frames", type=int, default=61)
ap.add_argument("--style", default="pixar"); ap.add_argument("--modes", default="8,6,5,4,3,mxfp8,mxfp4,nvfp4")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
luma = lambda x: 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
cfg = StreamConfig(width=a.width, height=a.height)
eng = CosmosStream(a.model, a.taehv, cfg, lora=a.lora)
apply_meta(eng.cfg, eng.lora_meta, 1, "last_step")
eng.set_prompt(structured_prompt("A person in a room, seen by a webcam.", a.style, a.width, a.height))
orig = snapshot_gen_tower(eng.tr)
n_weights = sum(w.numel() for w in orig.values())
src = read_video(a.video, a.width, a.height, max_frames=1 + 4 * ((a.frames - 1) // 4))
decode = eng.decode_latent


def run():
    lat = []
    eng.decode_latent = lambda z: (lat.append(z.detach().float().cpu()), decode(z))[1]
    eng.reset(); eng.gen = torch.Generator(device="cpu").manual_seed(123)
    frames = [eng.step(c)[0] for c in [src[:1]] + [src[i:i + 4] for i in range(1, src.shape[0], 4)]]
    return torch.cat(lat, 1), torch.cat([f.float().cpu() for f in frames if f is not None])


ref_lat, ref_vid = run()
rel = lambda x, y: ((x - y).norm() / y.norm()).item()
bits_per_weight = {"8": 8.5, "6": 6.5, "5": 5.5, "4": 4.5, "3": 3.5, "2": 2.5, "mxfp8": 8.25, "mxfp4": 4.25, "nvfp4": 4.5}
d_in = (luma(src[1:]) - luma(src[:-1])).abs().mean().item()
rows, results = [("camera", src), ("16-bit (reference)", ref_vid)], {"model": a.model, "lora": a.lora, "size": [a.width, a.height],
    "generation_tower_matrix_weights": n_weights, "gb_at_16_bits": round(n_weights * 2 / 2**30, 2), "runs": {}}
results["runs"]["16"] = {"flicker": round((luma(ref_vid[1:]) - luma(ref_vid[:-1])).abs().mean().item() / d_in, 3)}
write_video(str(out / "q16.mp4"), ref_vid, 24)
for mode in a.modes.split(","):
    werr = requantize_gen_tower(eng.tr, mode, orig)
    lat, vid = run()
    n = min(vid.shape[0], ref_vid.shape[0]); T = lat.shape[1]
    r = {"weight_rel_err": round(werr, 4), "latent_rel_err": round(rel(lat, ref_lat), 4),
         "latent_rel_err_first_3": round(rel(lat[:, :3], ref_lat[:, :3]), 4), "latent_rel_err_last_3": round(rel(lat[:, T - 3:], ref_lat[:, T - 3:]), 4),
         "psnr_vs_16bit_db": round((-10 * torch.log10((vid[:n] - ref_vid[:n]).pow(2).mean())).item(), 2),
         "flicker": round((luma(vid[1:]) - luma(vid[:-1])).abs().mean().item() / d_in, 3),
         "approx_bits_per_weight": bits_per_weight.get(mode), "gb": round(n_weights * bits_per_weight.get(mode, 16) / 8 / 2**30, 2)}
    results["runs"][mode] = r; print(mode, json.dumps(r), flush=True)
    write_video(str(out / f"q{mode}.mp4"), vid, 24); rows.append((f"{mode}: {r['psnr_vs_16bit_db']} dB vs 16-bit", vid))
    (out / "quant_drift.json").write_text(json.dumps(results, indent=1))
requantize_gen_tower(eng.tr, None, orig)
contact_sheet(rows, str(out / "sheet_quant.jpg"))
print("QUANT_DONE", flush=True)
