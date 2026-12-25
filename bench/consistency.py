"""Temporal consistency of a restyled video, net of the motion that is really there: the warp error.

Optical flow is estimated on the INPUT video (RAFT-small). Each output frame is warped to the next frame along that
flow and compared with the actual next output frame, over pixels that are visible in both (forward-backward check).
A perfectly consistent restyle moves exactly as its input does and scores near the input's own number.

    python bench/consistency.py --input in.mp4 --outputs a.mp4 b.mp4 ... [--json out.json]

Reports per video: warp_error (mean absolute difference, 0-255 scale), and the plain frame-difference flicker ratio.
"""
import argparse, json, sys
from pathlib import Path
import torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.video_io import read_video

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True); ap.add_argument("--outputs", nargs="+", required=True)
ap.add_argument("--width", type=int, default=448); ap.add_argument("--height", type=int, default=256)
ap.add_argument("--json", default=None); ap.add_argument("--skip", type=int, default=1, help="leading frames to ignore (the keyframe)")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
raft = raft_small(weights=Raft_Small_Weights.DEFAULT).to(dev).eval()


def warp(img, flow):
    """Sample img at (x + u, y + v)."""
    B, _, H, W = img.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=img.device), torch.arange(W, device=img.device), indexing="ij")
    gx = (xs[None] + flow[:, 0]) / (W - 1) * 2 - 1; gy = (ys[None] + flow[:, 1]) / (H - 1) * 2 - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border", align_corners=True)


src = read_video(a.input, a.width, a.height).to(dev)
with torch.no_grad():
    f = src * 2 - 1
    bwd, fwd = [], []
    for i in range(0, src.shape[0] - 1, 8):
        x0, x1 = f[i:i + 8], f[i + 1:i + 9]; n = min(x0.shape[0], x1.shape[0])
        bwd.append(raft(x1[:n], x0[:n])[-1]); fwd.append(raft(x0[:n], x1[:n])[-1])      # t+1 -> t, and t -> t+1
    bwd, fwd = torch.cat(bwd), torch.cat(fwd)
    back = bwd + warp(fwd, bwd)                                                           # ~0 where visible in both
    valid = (back.pow(2).sum(1, keepdim=True) < 0.01 * (bwd.pow(2).sum(1, keepdim=True) + warp(fwd, bwd).pow(2).sum(1, keepdim=True)) + 0.5).float()


def score(v):
    n = min(v.shape[0], src.shape[0]); v = v[:n]; s = a.skip
    w = warp(v[:n - 1], bwd[:n - 1])
    m = valid[:n - 1]
    err = ((v[1:] - w).abs().mean(1, keepdim=True) * m)[s:].sum() / m[s:].sum().clamp(min=1)
    lum = lambda x: 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    flick = (lum(v[1:]) - lum(v[:-1]))[s:].abs().mean() / (lum(src[1:n]) - lum(src[:n - 1]))[s:].abs().mean().clamp(min=1e-6)
    return round(err.item() * 255, 3), round(flick.item(), 3)


res = {"input": a.input, "frames": int(src.shape[0]), "size": [a.width, a.height], "valid_fraction": round(valid.mean().item(), 3), "videos": {}}
res["videos"]["(the input itself)"] = dict(zip(("warp_error", "flicker"), score(src)))
for o in a.outputs:
    try:
        res["videos"][Path(o).stem] = dict(zip(("warp_error", "flicker"), score(read_video(o, a.width, a.height).to(dev))))
    except Exception as e:
        res["videos"][Path(o).stem] = {"error": str(e)[:100]}
for k, v in res["videos"].items():
    print(f"{k[:46]:46s} {v}", flush=True)
if a.json:
    Path(a.json).write_text(json.dumps(res, indent=1))
