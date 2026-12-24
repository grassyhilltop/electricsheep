"""Small video helpers shared by the benchmarks and the servers (imageio + ffmpeg)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def read_video(path: str, width: int, height: int, max_frames: int | None = None, every: int = 1) -> torch.Tensor:
    """Read a clip as [T, 3, H, W] float in [0, 1], centre-cropped and resized to width x height."""
    import imageio.v3 as iio
    frames = []
    for i, f in enumerate(iio.imiter(path)):
        if i % every:
            continue
        frames.append(torch.from_numpy(np.ascontiguousarray(f[..., :3])))
        if max_frames and len(frames) >= max_frames:
            break
    x = torch.stack(frames).permute(0, 3, 1, 2).float() / 255.0
    return fit(x, width, height)


def fit(x: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Centre-crop [T, 3, h, w] to the target aspect ratio, then resize."""
    h, w = x.shape[-2:]
    scale = max(width / w, height / h)
    nh, nw = math_ceil(h * scale), math_ceil(w * scale)
    if (nh, nw) != (h, w):
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    top, left = (nh - height) // 2, (nw - width) // 2
    return x[..., top:top + height, left:left + width].clamp(0, 1)


def math_ceil(v: float) -> int:
    import math
    return int(math.ceil(v - 1e-6))


def write_video(path: str, frames: torch.Tensor, fps: float):
    """frames: [T, 3, H, W] float in [0, 1]."""
    import imageio.v3 as iio
    arr = (frames.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    iio.imwrite(path, arr, fps=fps, codec="libx264", macro_block_size=1, output_params=["-crf", "18", "-pix_fmt", "yuv420p"])


def contact_sheet(rows: list[tuple[str, torch.Tensor]], path: str, picks: int = 6):
    """Save a labelled grid: one row per (label, frames [T,3,H,W]), `picks` evenly spaced frames per row."""
    from PIL import Image, ImageDraw
    tiles = []
    for label, fr in rows:
        idx = np.linspace(0, fr.shape[0] - 1, picks).round().astype(int)
        row = torch.cat([fr[i] for i in idx], dim=2)
        img = Image.fromarray((row.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())
        d = ImageDraw.Draw(img); d.rectangle([0, 0, 8 + 7 * len(label), 14], fill=(0, 0, 0)); d.text((4, 2), label, fill=(255, 255, 255))
        tiles.append(img)
    W = max(t.width for t in tiles); H = sum(t.height for t in tiles)
    sheet = Image.new("RGB", (W, H)); y = 0
    for t in tiles:
        sheet.paste(t, (0, y)); y += t.height
    sheet.save(path, quality=88)
