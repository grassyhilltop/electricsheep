"""Depth and edge maps from camera frames, as control signals (near = bright, the convention both the SD 2.1 depth
ControlNet and Cosmos3-Nano-Sim-Transfer's depth videos use)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


class DepthEstimator:
    """Depth Anything V2 Small. One instance keeps a smoothed value range, so the map does not pulse frame to frame."""

    def __init__(self, device, dtype, model: str = "depth-anything/Depth-Anything-V2-Small-hf", ema: float = 0.6):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        proc = AutoImageProcessor.from_pretrained(model)
        self.device, self.dtype, self.ema, self.range = torch.device(device), dtype, ema, None
        self.size = 0               # short side of the network's input; 0 = pick 266 or 364 from the frame size
        self.mean = torch.tensor(proc.image_mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(proc.image_std, device=self.device).view(1, 3, 1, 1)
        self.net = AutoModelForDepthEstimation.from_pretrained(model, torch_dtype=dtype).to(self.device).eval()

    def reset(self):
        self.range = None

    @torch.no_grad()
    def __call__(self, frame: torch.Tensor) -> torch.Tensor:
        """frame [3,H,W] in [0,1] on the device -> [1,3,H,W] in [0,1]."""
        H, W = frame.shape[-2:]
        size = 266 if min(H, W) <= 384 else 364                      # multiples of 14 for the ViT
        if self.size:                                                # a smaller input is a cheaper, blurrier map
            size = max(14, int(self.size) // 14 * 14)
        x = F.interpolate(frame[None].float(), size=(size, int(round(size * W / H / 14)) * 14), mode="bilinear",
                          antialias=self.device.type != "mps")       # antialiased resize is not implemented on MPS
        d = self.net(pixel_values=((x - self.mean) / self.std).to(self.dtype)).predicted_depth.float()[:, None]
        lo, hi = d.amin().item(), d.amax().item()
        if self.range is not None and self.ema > 0:
            lo, hi = self.ema * self.range[0] + (1 - self.ema) * lo, self.ema * self.range[1] + (1 - self.ema) * hi
        self.range = (lo, hi)
        d = ((d - lo) / max(hi - lo, 1e-6)).clamp(0, 1)
        return F.interpolate(d, size=(H, W), mode="bilinear").expand(-1, 3, -1, -1)


def canny_edges(frames: torch.Tensor, lo: int = 100, hi: int = 200) -> torch.Tensor:
    """frames [T,3,H,W] in [0,1] -> white-on-black edge maps [T,3,H,W] (cv2.Canny 100/200, as Cosmos Transfer trains on)."""
    import cv2
    import numpy as np
    arr = (frames.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    out = np.stack([cv2.Canny(a, lo, hi) for a in arr])
    return torch.from_numpy(out).float().div(255.0)[:, None].expand(-1, 3, -1, -1).contiguous()
