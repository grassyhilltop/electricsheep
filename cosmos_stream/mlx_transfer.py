"""TransferStreamMLX: Cosmos3-Nano-Sim-Transfer on MLX (Apple Silicon). The MLX twin of transfer_engine.TransferStream:
same call sequence per latent frame (control pass, 4 distilled steps from noise, replay), built on the generation and
text passes of CosmosStreamMLX. See transfer_engine.py for what the model is and docs/NANO_SIM_TRANSFER_SPEC.md for
the references. Checked against the PyTorch engine on a small random model (tests/test_transfer_parity.py); not yet
run with the real weights.

Of the PyTorch engine's speed options this twin takes the ones that remove work: `steps` / `sigmas` (fewer denoise
passes), smaller `width` / `height`, and not replaying a pair the window drops at once. It ignores merge_control,
merge_replay, pad_context, pad_text and attn_fold: those save launch overhead and compile shapes on CUDA, not
token-passes, and on a Mac the time is arithmetic (MLX already folds the query heads and builds its graph lazily).

The second-round options of the PyTorch engine (hist_stride, hist_pool, hist_control_keep, reuse_static, out_width,
the torchao `quant`) are NOT in this twin. They change the picture, so it refuses them rather than ignore them.
(This engine's own `quant=` argument, MLX 8- and 4-bit weights, is a different thing and still works.)"""
from __future__ import annotations

import time

import mlx.core as mx
import numpy as np

from .engine import Timings
from .mlx_engine import CosmosStreamMLX
from .transfer_engine import SYSTEM_PROMPT, TransferConfig, schedule


class TransferStreamMLX(CosmosStreamMLX):
    def __init__(self, model_dir: str, taehv_dir: str, config: TransferConfig | None = None, **kw):
        kw.setdefault("low_mem", True)
        super().__init__(model_dir, taehv_dir, config or TransferConfig(), **kw)
        self.depth = None

    def _tokenize(self, text: str) -> list[int]:
        cfg = self.cfg
        if not text.lstrip().startswith("{"):
            text = (f"{text.strip()}\n\nMeta: The video is {cfg.template_seconds:.1f} seconds long and is of {cfg.fps:.0f} FPS. "
                    f"This video is of {cfg.height}x{cfg.width} resolution.")
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
        enc = self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True)
        return list(enc["input_ids"]) + [self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|vision_start|>")]

    def reset(self):
        super().reset()
        self.cstae = self._taehv_mod.StreamingTAEHV(self.tae)
        if getattr(self, "depth", None) is not None:
            self.depth.reset()

    def _push_pair(self, kv_c, kv_r):
        hst, cfg, t = self.hist, self.cfg, self.n_latents
        for kv in (kv_c, kv_r):
            hst.k.append([k for k, _ in kv]); hst.v.append([v for _, v in kv]); hst.index.append(t)
        keep_recent = max(cfg.window - cfg.sink - 1, 0)
        while len(hst.index) > 2 * (cfg.sink + keep_recent):
            j = 2 * cfg.sink
            for lst in (hst.k, hst.v, hst.index):
                del lst[j:j + 2]
        self.n_latents += 1

    def _ctx_with(self, base, kv, pos):
        cos, sin = self._rope(pos)
        cos, sin = cos.transpose(1, 0, 2), sin.transpose(1, 0, 2)
        ks = [mx.concatenate([bk, self._rot(k, cos, sin)], axis=1) for bk, (k, _) in zip(base[0], kv)]
        vs = [mx.concatenate([bv, v], axis=1) for bv, (_, v) in zip(base[1], kv)]
        mx.eval(ks, vs)
        return ks, vs

    def make_control(self, frames):
        mode = self.cfg.control
        if mode == "given":
            return frames
        if mode == "edge":
            from .depth import canny_edges
            return canny_edges(frames)
        torch = self.torch
        if self.depth is None:
            from .depth import DepthEstimator
            self.depth = DepthEstimator(self.tae_device, self.tae_dtype)
        return torch.cat([self.depth(f.to(self.tae_device)) for f in frames]).cpu()

    def _encode_control(self, control):
        torch = self.torch
        with torch.no_grad():
            zs = []
            z = self.cstae.encode(control.to(self.tae_device, self.tae_dtype).unsqueeze(0))
            while z is not None:
                zs.append(z[0, 0].float().cpu().numpy()); z = self.cstae.encode()
        return np.stack(zs, 1) if zs else None

    def generate_latent(self, c_lat: np.ndarray, tm: Timings | None = None, noises: list | None = None) -> np.ndarray:
        cfg, tm = self.cfg, tm or Timings()
        assert self._text is not None, "call set_prompt() first"
        bad = [k for k, off in (("hist_stride", 1), ("hist_pool", 0), ("hist_control_keep", None), ("reuse_static", False),
                                ("out_width", 0), ("out_height", 0), ("quant", "")) if getattr(cfg, k, off) != off]
        if bad:
            raise NotImplementedError(f"the MLX Nano engine does not have {', '.join(bad)}; use the PyTorch engine or leave them off")
        L, t = self._text[2], self.n_latents
        pos = self._positions([t], L)
        N = self.tokens_per_frame
        t0 = time.perf_counter()
        hist_ctx = self._context(self._text, list(self.hist.index))
        _, kv_c = self._gen_forward(self._patchify(c_lat.astype(np.float32)), N, 0.0, pos, hist_ctx[0], hist_ctx[1], want_kv=True, want_out=False)
        ctx = self._ctx_with(hist_ctx, kv_c, pos)
        tm.passes += 1; t1 = time.perf_counter(); tm.replay += t1 - t0

        sig = schedule(cfg)
        shape = (self.zc, 1, cfg.height // 16, cfg.width // 16)
        draw = (lambda i: noises[i]) if noises is not None else (lambda i: self.rng.standard_normal(shape, dtype=np.float32))
        x = self._patchify(draw(0))
        for i, s in enumerate(sig):
            v, _ = self._gen_forward(x, 0, s, pos, ctx[0], ctx[1])
            x0 = x - s * v
            tm.passes += 1
            x = (1 - sig[i + 1]) * x0 + sig[i + 1] * self._patchify(draw(i + 1)) if i + 1 < len(sig) else x0
            mx.eval(x)
        t2 = time.perf_counter(); tm.denoise += t2 - t1
        keep_recent = max(cfg.window - cfg.sink - 1, 0)
        if cfg.skip_dead_replay and keep_recent == 0 and len(self.hist.index) >= 2 * cfg.sink:
            self.n_latents += 1       # the window would drop this pair at once: nothing ever reads its keys
        else:
            _, kv_r = self._gen_forward(x, N, 0.0, pos, ctx[0], ctx[1], want_kv=True, want_out=False)
            tm.passes += 1
            self._push_pair(kv_c, kv_r)
        tm.replay += time.perf_counter() - t2
        return self._unpatchify(x)

    def step(self, frames, control=None):
        torch = self.torch
        tm = Timings(); t0 = time.perf_counter()
        if control is not None and self.cfg.control != "edge":
            lo, hi = control.amin(), control.amax()
            control = ((control - lo) / (hi - lo).clamp(min=1e-6)).expand(-1, 3, -1, -1)
        c = control if control is not None else self.make_control(frames)
        if self.cstae.n_frames_encoded == 0 and c.shape[0] % 4:
            c = torch.cat([c[:1].expand(4 - c.shape[0] % 4, -1, -1, -1), c], 0)
        z = self._encode_control(c)
        tm.encode = time.perf_counter() - t0
        if z is None:
            return None, tm
        outs = []
        for j in range(z.shape[1]):
            zr = self.generate_latent(z[:, j:j + 1], tm)
            t2 = time.perf_counter()
            outs.append(self.decode_latent(zr)); tm.decode += time.perf_counter() - t2
        tm.total = time.perf_counter() - t0
        return torch.cat(outs), tm

    def warmup(self, groups: int | None = None):
        torch = self.torch
        self.reset(); g = torch.Generator().manual_seed(1)
        for i in range(groups or (self.cfg.window + 2)):
            self.step(None, control=torch.rand(1 if i == 0 else 4, 3, self.cfg.height, self.cfg.width, generator=g))
        self.reset()
