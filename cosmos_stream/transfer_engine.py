"""TransferStream: NVIDIA's distilled causal Cosmos 3 (Cosmos3-Nano-Sim-Transfer) as a live stream.

This model takes NO picture as input. It takes a control video (depth, edges, blur or segmentation) and a caption,
and generates the RGB video from noise, one latent frame (4 video frames) at a time, in 4 distilled steps. So a
camera or a 3D engine drives it through structure only, and the look comes entirely from the caption: the
"3D scene drives the model, the model dreams the surface" arrangement.

Per latent frame t (docs/NANO_SIM_TRANSFER_SPEC.md has the references into NVIDIA's code):
  1. control pass   the control latent C_t as clean tokens, attending to text + history   -> cache C_t
  2. four denoise passes from pure noise at sigma 1, 15/16, 5/6, 5/8 (predict x0, re-noise), attending to
     text + history + C_t; nothing is cached from them
  3. replay pass    the finished frame R_t as clean tokens, attending to text + history + C_t  -> cache R_t
History is pairs (C_j, R_j): the first `sink` pairs pinned plus the most recent ones. Control and target share
positions; the temporal index keeps counting up when history is evicted.

The weights load into the same transformer class as Cosmos3-Edge, so this reuses CosmosStream's verified passes
(`_run_text_tower`, `_gen_impl`, `_context`); only the call sequence, the history and the prompt differ.

STATUS: written from NVIDIA's reference code and tested for mechanics on a small random model. It has not yet been run
with the real 30 GB weights (no GPU large enough was available); bench/transfer_bench.py is the first real test.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .engine import CosmosStream, StreamConfig, Timings

SYSTEM_PROMPT = ("You are a helpful assistant that generates images or videos following the user's instructions and "
                 "control signals (edge maps, blur, depth, or segmentation).")
SIGMAS = [1.0, 15 / 16, 5 / 6, 5 / 8]


@dataclass
class TransferConfig(StreamConfig):
    width: int = 832
    height: int = 480
    fps: float = 24.0
    steps: int = 4                    # 1 to 4 of the distilled schedule (fewer steps is untested by NVIDIA)
    window: int = 6                   # W: latent frames of history including the pinned ones and the current one
    sink: int = 1                     # S: first pairs kept for good
    control: str = "depth"            # what the incoming frames are turned into: "depth", "edge", or "given"
    reindex: bool = False             # positions stay absolute
    template_seconds: float = 5.0


class TransferStream(CosmosStream):
    def __init__(self, model_dir: str, taehv_dir: str, config: TransferConfig | None = None, **kw):
        super().__init__(model_dir, taehv_dir, config or TransferConfig(), **kw)
        self.depth = None

    # ------------------------------------------------------------------ prompt
    def _tokenize(self, text: str) -> torch.Tensor:
        cfg = self.cfg
        if not text.lstrip().startswith("{"):
            text = (f"{text.strip()}\n\nMeta: The video is {cfg.template_seconds:.1f} seconds long and is of {cfg.fps:.0f} FPS. "
                    f"This video is of {cfg.height}x{cfg.width} resolution.")
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
        enc = self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True)
        ids = list(enc["input_ids"]) + [self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|vision_start|>")]
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    # ------------------------------------------------------------------ history of (control, rgb) pairs
    def reset(self):
        super().reset()
        self.cstae = self._taehv_mod.StreamingTAEHV(self.tae)     # a second encoder state for the control stream
        if getattr(self, "depth", None) is not None:
            self.depth.reset()

    def _push_pair(self, kv_c, kv_r):
        hst, cfg, t = self.hist, self.cfg, self.n_latents
        for kv in (kv_c, kv_r):
            hst.k.append([k for k, _ in kv]); hst.v.append([v for _, v in kv]); hst.index.append(t)
        keep_recent = max(cfg.window - cfg.sink - 1, 0)
        while len(hst.index) > 2 * (cfg.sink + keep_recent):
            j = 2 * cfg.sink                                   # the oldest pair that is not pinned
            for lst in (hst.k, hst.v, hst.index):
                del lst[j:j + 2]
        self.n_latents += 1

    def _ctx_with(self, base, kv, pos):
        """Context `base` followed by one more clean frame (its keys rotated to their positions)."""
        cos, sin = self._rope(pos)
        cos, sin = cos.transpose(0, 1), sin.transpose(0, 1)
        return ([torch.cat([bk, self._rot(k, cos, sin)], 1) for bk, (k, _) in zip(base[0], kv)],
                [torch.cat([bv, v], 1) for bv, (_, v) in zip(base[1], kv)])

    # ------------------------------------------------------------------ control signal
    @torch.no_grad()
    def make_control(self, frames: torch.Tensor) -> torch.Tensor:
        """Camera frames [T,3,H,W] in [0,1] -> control frames [T,3,H,W] in [0,1]."""
        mode = self.cfg.control
        if mode == "given":
            return frames
        if mode == "edge":
            from .depth import canny_edges
            return canny_edges(frames)
        if self.depth is None:
            from .depth import DepthEstimator
            self.depth = DepthEstimator(self.device, torch.float16 if self.device.type in ("cuda", "mps") else torch.float32)
        return torch.cat([self.depth(f.to(self.device)) for f in frames]).cpu()

    @torch.no_grad()
    def _encode_control(self, control: torch.Tensor):
        zs = []
        z = self.cstae.encode(control.to(self.device, self.tae_dtype).unsqueeze(0))
        while z is not None:
            zs.append(z[0, 0].float()); z = self.cstae.encode()
        return torch.stack(zs, 1) if zs else None

    # ------------------------------------------------------------------ one latent frame
    @torch.no_grad()
    def generate_latent(self, c_lat: torch.Tensor, tm: Timings | None = None, noises: list | None = None) -> torch.Tensor:
        """c_lat: control latent [C,1,h,w] -> generated RGB latent [C,1,h,w]."""
        cfg, tm = self.cfg, tm or Timings()
        assert self._text is not None, "call set_prompt() first"
        L, t = self._text[2], self.n_latents
        pos = self._positions([t], L)
        N = self.tokens_per_frame
        self._sync(); t0 = time.perf_counter()
        hist_ctx = self._context(self._text, list(self.hist.index))
        _, kv_c = self._gen_forward(self._patchify(c_lat), N, 0.0, pos, hist_ctx[0], hist_ctx[1], want_kv=True, want_out=False)
        ctx = self._ctx_with(hist_ctx, kv_c, pos)
        tm.passes += 1
        self._sync(); t1 = time.perf_counter(); tm.replay += t1 - t0

        sig = SIGMAS[:max(1, min(cfg.steps, 4))]
        shape = (self.zc, 1, cfg.height // 16, cfg.width // 16)
        draw = (lambda i: noises[i].to(self.device)) if noises is not None else (lambda i: torch.randn(shape, generator=self.gen).to(self.device))
        x = self._patchify(draw(0))
        for i, s in enumerate(sig):
            v, _ = self._gen_forward(x, 0, s, pos, ctx[0], ctx[1])
            x0 = x - s * v
            tm.passes += 1
            if i + 1 < len(sig):
                s_next = sig[i + 1]
                x = (1 - s_next) * x0 + s_next * self._patchify(draw(i + 1))
            else:
                x = x0
        self._sync(); t2 = time.perf_counter(); tm.denoise += t2 - t1

        _, kv_r = self._gen_forward(x, N, 0.0, pos, ctx[0], ctx[1], want_kv=True, want_out=False)
        tm.passes += 1
        self._push_pair(kv_c, kv_r)
        self._sync(); tm.replay += time.perf_counter() - t2
        return self._unpatchify(x)

    @torch.no_grad()
    def step(self, frames: torch.Tensor | None, control: torch.Tensor | None = None):
        """Feed 4 camera frames (the first call: 1) and get 4 generated frames (first call: 1).

        `control` [T,3,H,W] in [0,1], if given, is used as the control signal directly (e.g. a 3D engine's depth).
        """
        tm = Timings(); self._sync(); t0 = time.perf_counter()
        if control is not None:      # supplied depth (a 3D engine's): stretch it to the full range
            lo, hi = control.amin(), control.amax()
            control = ((control - lo) / (hi - lo).clamp(min=1e-6)).expand(-1, 3, -1, -1) if self.cfg.control != "edge" else control
        c = control if control is not None else self.make_control(frames)
        if self.cstae.n_frames_encoded == 0 and c.shape[0] % 4:
            c = torch.cat([c[:1].expand(4 - c.shape[0] % 4, -1, -1, -1), c], 0)
        z = self._encode_control(c)
        self._sync(); tm.encode = time.perf_counter() - t0
        if z is None:
            return None, tm
        outs = []
        for j in range(z.shape[1]):
            zr = self.generate_latent(z[:, j:j + 1], tm)
            self._sync(); t2 = time.perf_counter()
            outs.append(self.decode_latent(zr))
            self._sync(); tm.decode += time.perf_counter() - t2
        tm.total = time.perf_counter() - t0
        return torch.cat(outs), tm
