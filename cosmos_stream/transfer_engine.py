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

Speed options (all off by default; with the defaults the passes and the outputs are what they always were):
  steps / sigmas    fewer denoise passes. `steps` truncates the distilled schedule as NVIDIA's code does; `sigmas`
                    picks levels by hand, e.g. [1.0, 0.625] (first and last of the four).
  width / height    fewer tokens per latent: 390 at 832x480, 220 at 640x352, 112 at 448x256. The model was trained at
                    the 480 tier only, so anything smaller is outside what it has seen.
  merge_control     the control pass and the first denoise pass in one forward: [C_t clean, x_t noisy]. C_t does not
                    see x_t, x_t sees C_t, which is what the separate passes compute.
  merge_replay      the replay of latent t-1 waits and rides in the control forward of latent t: [R_t-1, C_t(, x_t)].
                    R_t-1 sees the history as it was for latent t-1 (including the pair that is evicted next), C_t
                    sees it after the eviction, plus R_t-1. The frames of latent t-1 are returned before its replay.
  Both merges give the same numbers as the separate passes up to rounding (tests/test_transfer_speed.py). They save
  forwards (launch overhead), not token-passes: a latent still pushes steps + 2 frames of tokens through the tower.
  pad_context       the history part of the context has its full length from the first latent (unused slots are
  pad_text          hidden by a mask), and the text part is padded to `pad_text` tokens. Every forward of one kind then
                    has one shape, so torch.compile makes a handful of graphs instead of one per fill level.
  attn_fold         grouped-query attention by folding the 4 query heads of a group into one long query, so keys and
                    values are never repeated.
A pair that the window would drop at once (window == sink + 1, after the pinned pairs are in) is not replayed at all:
the pass's result was never used.

Not implemented on purpose: a StreamDiffusion-style staggered batch (several latents, each at a different step, in one
forward). Latent t+1 must attend to the finished, clean R_t; in a staggered batch R_t is still noisy when t+1 starts,
which is the case NVIDIA's code warns "collapses to noise". It also saves no token-passes.

Second round of speed options (docs/NANO_SPEED.md has the reasoning and the sources). Unlike the ones above these
CHANGE THE PICTURE; all are off by default, and none has been looked at with the real weights:
  hist_stride       thin the history: of the recent latents only the newest and those whose index is a multiple of
                    `hist_stride` are kept, so a window of the same size reaches further back (or a smaller one as far).
  hist_pool         older history at lower resolution: keys and values of every history latent older than the newest
  hist_pool_keep    `hist_pool_keep` (and not pinned) are averaged over hist_pool x hist_pool tokens. A pooled key
  hist_pool_bias    stands for several tokens, so log(count) is added to its attention score (token merging's
                    "proportional attention"); that needs an attention mask, which costs the fastest kernel.
  hist_control_keep only the newest n history latents keep their control tokens in the context; older ones (the pinned
                    ones too) are seen through their RGB tokens alone. The current latent's control is always there.
  For these three the clean replay of latent t sees the history as latent t+1 will see it (so a merged and a separate
  replay are the same computation).
  reuse_static      regenerate only the tokens whose control latent changed (a still camera on a 3D scene: most of the
                    frame). Unchanged tokens keep the previous latent's values and its cached keys and values, moved to
                    the new time slot; the changed ones run the control, denoise and replay passes on their own,
                    attending to the history and to the reused tokens of their frame. Every `reuse_refresh`-th latent
                    is made in full (a stall of one full latent time), or with reuse_rolling each latent also redoes
                    the 1/reuse_refresh of the tokens that waited longest (even cost). A frame with clean and noisy tokens side by side is something the model was not
                    trained on (its conditioning is per frame), so this is an experiment. merge_replay is not used here.
  out_width/height  generate on the model canvas, show bigger: `upscale` "bicubic"/"bilinear" resizes the decoded
                    frames, "latent" resizes the latent and lets TAEHV decode at the larger size.
  quant             8-bit weights (and activations) for the generation tower's linear layers through torchao, if it is
                    installed: "fp8" (needs a GPU with FP8 kernels: L4, RTX 40/50, H100; not the A100), "fp8wo" and
                    "int8wo" (weights only: memory, not speed), "int8" (dynamic INT8). Applied once, when the engine is
                    built or by quantize(); it cannot be undone without reloading.

STATUS: the default path has run with the real weights on an A100 and an L4 (results/round3/nano_*.json). The speed
options are tested on a small random model on CPU (tests/test_transfer_speed.py): the first round for exact
equivalence, the second for wiring and for the identities that hold. On a GPU none of them is timed yet.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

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
    # ---- speed options; see the module text. `sigmas` (inherited) overrides `steps` when set; it must start at 1.0.
    merge_control: bool = False       # control pass + first denoise pass in one forward
    merge_replay: bool = False        # replay of latent t-1 inside the control forward of latent t
    merge_attention: str = "blocks"   # how a merged forward keeps the blocks apart: "blocks" = one attention call per
                                      # block over just the keys it may see (no mask); "mask" = one call with a mask
    pad_context: bool = False         # history padded to its full length from the start (static shapes for compile)
    pad_text: int = 0                 # > 0: text keys padded to this many tokens (a longer prompt is left unpadded)
    attn_fold: bool = False           # fold the query heads of a group instead of repeating keys and values
    skip_dead_replay: bool = True     # do not replay a pair the window drops at once (its result was never used)
    # ---- second round: these change the picture (see the module text). Defaults = off.
    hist_stride: int = 1              # > 1: of the recent latents keep the newest and every hist_stride-th index
    hist_pool: int = 0                # 2: 2x2-average the keys and values of older history latents
    hist_pool_keep: int = 1           # this many newest history latents stay at full resolution (at least 1)
    hist_pool_bias: bool = True       # add log(tokens merged) to the attention score of a pooled key
    hist_control_keep: int | None = None   # n >= 1: only the newest n history latents keep their control tokens
    reuse_static: bool = False        # regenerate only the tokens whose control latent changed
    reuse_threshold: float = 0.05     # a token changed if its control differs by more than this (RMS, relative to the
                                      # RMS of the whole control latent) from the control its cached keys were made with
    reuse_dilate: int = 1             # grow the changed region by this many tokens
    reuse_refresh: int = 8            # every n-th latent is made in full
    reuse_rolling: bool = False       # instead of a full latent every n-th: each latent also regenerates the 1/n of the
                                      # tokens that have gone longest without it (even cost, no periodic stall)
    reuse_max_fraction: float = 0.6   # more than this changed: make the latent in full
    reuse_bucket: float = 0.0         # > 0: round the changed count up to a multiple of this fraction of the frame
    out_width: int = 0                # > 0: size of the frames handed back (the model still works at width x height)
    out_height: int = 0
    upscale: str = "bicubic"          # "bicubic", "bilinear" (resize the decoded frames) or "latent" (resize the latent)
    upscale_sharpen: float = 0.0      # > 0: unsharp mask after a pixel upscale
    quant: str = ""                   # "", "fp8", "fp8wo", "int8", "int8wo": torchao quantisation of the generation tower
    quant_layers: str = "mlp"         # "mlp": the MLP linears (78% of the tower); "all": the attention projections too


def schedule(cfg) -> list[float]:
    """Noise levels of the denoise passes. Every latent starts from pure noise, so the first level must be 1."""
    if cfg.sigmas:
        sig = [float(x) for x in cfg.sigmas]
        if abs(sig[0] - 1.0) > 1e-6 or any(b >= a for a, b in zip(sig, sig[1:])) or sig[-1] <= 0:
            raise ValueError(f"sigmas must start at 1.0 and fall, e.g. [1.0, 0.625]; got {sig}")
        return sig
    return SIGMAS[:max(1, min(cfg.steps, 4))]


class TransferStream(CosmosStream):
    def __init__(self, model_dir: str, taehv_dir: str, config: TransferConfig | None = None, **kw):
        quant = getattr(config, "quant", "") if config is not None else ""
        if quant:           # the cheap checks first: a refusal must not cost a load of the 15 B weights
            dev = kw.get("device") or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
            self.quant_check(quant, torch.device(dev), kw.get("dtype"))
        super().__init__(model_dir, taehv_dir, config or TransferConfig(), **kw)
        self.depth = None
        self._compiled_blocks = None
        self.quant_applied = ""
        if getattr(self.cfg, "quant", ""):
            self.quantize(self.cfg.quant, self.cfg.quant_layers)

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
        self._text_padded = None
        self._held = None            # merge_replay: (clean tokens, control kv, slot) of the latent not yet replayed
        self._pooled = []            # hist_pool: per history entry, None or (factor, keys, values, rows/cols, log count)
        self._prev = None            # reuse_static: the previous latent's control tokens, tokens, keys and values
        self.last = {}               # what the latest latent cost: forwards, token_passes, context_keys, tokens
        self.cstae = self._taehv_mod.StreamingTAEHV(self.tae)     # a second encoder state for the control stream
        if getattr(self, "depth", None) is not None:
            self.depth.reset()

    def _push_pair(self, kv_c, kv_r, slot: int | None = None):
        """Add the pair of one latent to the history. Without `slot` it is the current latent, which is then done."""
        hst, cfg = self.hist, self.cfg
        t = self.n_latents if slot is None else slot
        for kv in (kv_c, kv_r):
            hst.k.append([k for k, _ in kv]); hst.v.append([v for _, v in kv]); hst.index.append(t); self._pooled.append(None)
        kept = set(self._kept(hst.index))
        for e in range(len(hst.index) - 1, -1, -1):
            if e not in kept:
                for lst in (hst.k, hst.v, hst.index, self._pooled):
                    del lst[e]
        if slot is None:
            self.n_latents += 1

    def _kept(self, index: list[int]) -> list[int]:
        """Which entries stay once the pair at the end of `index` (the slots of all entries) has been added.
        Entries come in pairs (control, RGB). The first `sink` pairs are pinned; with hist_stride > 1 a recent pair
        stays only if it is the newest or its slot is a multiple of the stride; then the oldest recent pairs go until
        the window holds."""
        cfg, pin = self.cfg, 2 * self.cfg.sink
        ids = list(range(len(index)))
        if cfg.hist_stride > 1 and index:
            ids = [e for e in ids if e < pin or index[e] == index[-1] or index[e] % cfg.hist_stride == 0]
        cap = self._cap()
        while len(ids) > cap:
            del ids[pin:pin + 2]                               # the oldest pair that is not pinned
        return ids

    def _cap(self) -> int:
        """Most history entries kept: a control and an RGB entry for each pinned and each recent latent."""
        return 2 * (self.cfg.sink + max(self.cfg.window - self.cfg.sink - 1, 0))

    def _after_push(self, slot: int | None = None) -> tuple[bool, list[int]]:
        """What pushing one more pair would do: (the new pair stays, which entries of today's history go)."""
        n = len(self.hist.index)
        slot = self.n_latents if slot is None else slot
        ids = self._kept(list(self.hist.index) + [slot, slot])
        return n in ids, [e for e in range(n) if e not in ids]

    # ------------------------------------------------------------------ context entries
    # An entry is (keys per layer [Hkv, n, hd] before rotation, values per layer, positions [3, n], log weight [n] or None).
    def _ent(self, kv, slot: int):
        return [k for k, _ in kv], [v for _, v in kv], self._positions([slot], self._text[2]), None

    def _shrinks(self) -> bool:
        return self.cfg.hist_pool > 1 or self.cfg.hist_control_keep is not None

    def _check(self):
        cfg = self.cfg
        if cfg.hist_pool > 1 and cfg.hist_pool_keep < 1:
            raise ValueError("hist_pool_keep must be at least 1: the newest history latent stays at full resolution")
        if cfg.hist_control_keep is not None and cfg.hist_control_keep < 1:
            raise ValueError("hist_control_keep must be at least 1 (or None to keep every control)")
        if cfg.hist_stride < 1:
            raise ValueError("hist_stride must be at least 1")

    def _pool_entry(self, e: int):
        """History entry e at 1/hist_pool of the resolution per side: mean keys and values, mean row and column, and
        the log of how many tokens each pooled token stands for (edge cells of an odd grid hold fewer)."""
        f, c = self.cfg.hist_pool, self._pooled[e]
        if c is not None and c[0] == f:
            return c
        gh, gw = self.grid
        def pool(a):                  # [H, gh*gw, hd] -> [H, n, hd]
            x = a.float().reshape(a.shape[0], gh, gw, a.shape[2]).permute(0, 3, 1, 2)
            return F.avg_pool2d(x, f, ceil_mode=True, count_include_pad=False).flatten(2).transpose(1, 2).to(a.dtype).contiguous()
        rows = torch.arange(gh, dtype=torch.float32, device=self.device).view(1, 1, gh, 1).expand(1, 1, gh, gw)
        cols = torch.arange(gw, dtype=torch.float32, device=self.device).view(1, 1, 1, gw).expand(1, 1, gh, gw)
        rc = F.avg_pool2d(torch.cat([rows, cols], 1), f, ceil_mode=True, count_include_pad=False).flatten(2)[0]      # [2, n]
        cnt = F.avg_pool2d(torch.ones(1, 1, gh, gw, device=self.device), f, ceil_mode=True, count_include_pad=False, divisor_override=1).flatten()
        c = self._pooled[e] = (f, [pool(k) for k in self.hist.k[e]], [pool(v) for v in self.hist.v[e]], rc, cnt.log())
        return c

    def _hent(self, e: int, as_of: int):
        """History entry e as the passes of latent `as_of` see it: full, pooled, or None (a dropped control)."""
        cfg, slot, L = self.cfg, self.hist.index[e], self._text[2]
        ck = cfg.hist_control_keep
        if e % 2 == 0 and ck is not None and slot < as_of - ck:
            return None
        if cfg.hist_pool > 1 and e >= 2 * cfg.sink and slot < as_of - cfg.hist_pool_keep:
            _, ks, vs, rc, logw = self._pool_entry(e)
            tpos = rc.new_full((1, rc.shape[1]), slot * (self.base_fps / cfg.fps) + (L + self.margin))
            return ks, vs, torch.cat([tpos, rc], 0), logw
        return self.hist.k[e], self.hist.v[e], self._positions([slot], L), None

    def _hist_ents(self, as_of: int, entries=None) -> list:
        ents = [self._hent(e, as_of) for e in (range(len(self.hist.index)) if entries is None else entries)]
        return [x for x in ents if x is not None]

    def _pad_keys(self, extra: int) -> int:
        """pad_context: the most history keys a context can hold, plus `extra` full frames."""
        cfg, N = self.cfg, self.tokens_per_frame
        r = max(cfg.window - cfg.sink - 1, 0)
        if not self._shrinks():
            return (2 * (cfg.sink + r) + extra) * N
        ck, f = cfg.hist_control_keep, cfg.hist_pool
        n_pool = math.ceil(self.grid[0] / f) * math.ceil(self.grid[1] / f) if f > 1 else N
        tot = cfg.sink * N * (2 if (ck is None or ck > r) else 1)
        for age in range(1, r + 1):                           # the i-th newest recent pair is at least i latents old
            size = n_pool if (f > 1 and age > cfg.hist_pool_keep) else N
            tot += size * (2 if (ck is None or age <= ck) else 1)
        return tot + extra * N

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
        if self._held is not None and not cfg.merge_replay:     # merge_replay was switched off mid-stream: the latent it
            self.flush()                                        # was holding is replayed now, or the history has a hole
        self._check()
        if cfg.reuse_static:
            return self._generate_reuse(c_lat, tm, noises)
        self._prev = None
        if (cfg.merge_control or cfg.merge_replay or cfg.pad_context or cfg.pad_text > 0 or cfg.attn_fold
                or cfg.hist_stride > 1 or self._shrinks()):
            return self._generate_fast(c_lat, tm, noises)
        L, t = self._text[2], self.n_latents
        pos = self._positions([t], L)
        N = self.tokens_per_frame
        self._sync(); t0 = time.perf_counter()
        hist_ctx = self._context(self._text, list(self.hist.index))
        _, kv_c = self._gen_forward(self._patchify(c_lat), N, 0.0, pos, hist_ctx[0], hist_ctx[1], want_kv=True, want_out=False)
        ctx = self._ctx_with(hist_ctx, kv_c, pos)
        tm.passes += 1
        self._sync(); t1 = time.perf_counter(); tm.replay += t1 - t0

        sig = schedule(cfg)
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

        dead = cfg.skip_dead_replay and not self._after_push()[0]
        if dead:                      # the window would drop this pair at once: nothing ever reads its keys
            self.n_latents += 1
        else:
            _, kv_r = self._gen_forward(x, N, 0.0, pos, ctx[0], ctx[1], want_kv=True, want_out=False)
            tm.passes += 1
            self._push_pair(kv_c, kv_r)
        self._sync(); tm.replay += time.perf_counter() - t2
        n_fwd = len(sig) + (1 if dead else 2)
        self.last = {"forwards": n_fwd, "token_passes": n_fwd, "tokens": N, "context_keys": int(ctx[0][0].shape[1]),
                     "context_slots": int(ctx[0][0].shape[1])}
        return self._unpatchify(x)

    # ------------------------------------------------------------------ the speed options
    def _text_keys(self):
        """Text keys and values of the layers that run, padded to cfg.pad_text tokens: (ks, vs, real length, length)."""
        ks, vs = self._text_ctx(self._text)
        L, P, ids = self._text[2], self.cfg.pad_text, tuple(self.layer_ids)
        if P <= L:                    # no padding asked, or the prompt is longer than the pad: leave it as it is
            return ks, vs, L, L
        c = self._text_padded
        if c is None or c[0] is not self._text or c[1] != (P, ids):
            pad = lambda a: torch.cat([a, a.new_zeros(a.shape[0], P - L, a.shape[2])], 1)
            c = self._text_padded = (self._text, (P, ids), [pad(k) for k in ks], [pad(v) for v in vs])
        return c[2], c[3], L, P

    def _ctx(self, ents: list, pad_to: int = 0, tail: list | None = None):
        """Context of one forward: the text, then the entries `ents` rotated to their positions, then (pad_context)
        zeros until the entries fill `pad_to` keys, then the entries `tail` (those only some blocks of the forward may
        see: the caller cuts them off for the others).
        Returns (keys per layer, values per layer, vis). vis is None when every key is real and plain; a bool [M]
        marking the real keys; or, when pooled keys carry a weight, a float [M] that is added to the attention score
        (log weight, 0, or -inf for a key that is not there)."""
        cfg = self.cfg
        ks, vs, L, P = self._text_keys()
        tail = tail or []
        n_e, n_t = sum(e[2].shape[1] for e in ents), sum(e[2].shape[1] for e in tail)
        n_pad = max(pad_to - n_e - n_t, 0) if cfg.pad_context else 0
        rot = []
        for group in (ents, tail):
            if group:
                cos, sin = self._rope(torch.cat([e[2] for e in group], 1))
                rot.append((cos.transpose(0, 1), sin.transpose(0, 1)))
            else:
                rot.append(None)
        out_k, out_v = [], []
        for j in range(len(ks)):
            pk, pv = [ks[j]], [vs[j]]
            if ents:
                pk.append(self._rot(torch.cat([e[0][j] for e in ents], 1), *rot[0])); pv += [e[1][j] for e in ents]
            if n_pad:
                z = ks[j].new_zeros(ks[j].shape[0], n_pad, ks[j].shape[2]); pk.append(z); pv.append(z)
            if tail:
                pk.append(self._rot(torch.cat([e[0][j] for e in tail], 1), *rot[1])); pv += [e[1][j] for e in tail]
            out_k.append(torch.cat(pk, 1) if len(pk) > 1 else pk[0]); out_v.append(torch.cat(pv, 1) if len(pv) > 1 else pv[0])
        M = P + n_e + n_pad + n_t
        vis = None
        if cfg.hist_pool_bias and any(e[3] is not None for e in ents + tail):
            vis = torch.zeros(M, dtype=torch.float32, device=self.device)
            o = P
            for e in ents:
                if e[3] is not None:
                    vis[o:o + e[2].shape[1]] = e[3]
                o += e[2].shape[1]
            o += n_pad
            for e in tail:
                if e[3] is not None:
                    vis[o:o + e[2].shape[1]] = e[3]
                o += e[2].shape[1]
            vis[L:P] = float("-inf"); vis[P + n_e:P + n_e + n_pad] = float("-inf")
            vis = vis.to(self.dtype)
        elif P > L or n_pad:
            vis = torch.ones(M, dtype=torch.bool, device=self.device)
            vis[L:P] = False; vis[P + n_e:P + n_e + n_pad] = False
        return out_k, out_v, vis

    @staticmethod
    def _n_real(ctx) -> int:
        vis = ctx[2]
        return int(ctx[0][0].shape[1] if vis is None else (vis.sum() if vis.dtype == torch.bool else torch.isfinite(vis.float()).sum()))

    def _attend_masked(self, q, k, v, mask, fold: bool):
        """q [H, n, hd]; k, v [Hkv, M, hd]; mask None, bool [n or 1, M] (True = may attend) or float (added to the
        score) -> [n, H*hd]."""
        if fold:                      # the g query heads that share a key head become one query of g*n rows
            H, n, hd = q.shape
            g = self.kv_groups
            if mask is not None and mask.shape[0] != 1:
                mask = mask.repeat(g, 1)
            o = F.scaled_dot_product_attention(q.reshape(H // g, g * n, hd)[None], k[None], v[None], attn_mask=mask)[0].reshape(H, n, hd)
        elif self.gqa_native:
            o = F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=mask, enable_gqa=True)[0]
        else:
            g = self.kv_groups
            o = F.scaled_dot_product_attention(q[None], k.repeat_interleave(g, 0)[None], v.repeat_interleave(g, 0)[None], attn_mask=mask)[0]
        return o.transpose(0, 1).flatten(-2)

    def _blocks_impl(self, x, pos, t_embed, sizes: tuple, cuts: tuple, ctx_k, ctx_v, vis, want_kv: bool, want_out: bool,
                     one_mask: bool, fold: bool):
        """The generation tower over several blocks of tokens in one forward. x [sum(sizes), patch_dim].

        Block b attends to the first cuts[b] context keys (those `vis` marks real), to the blocks before it and to
        itself; never to a later block. So each block gets exactly what it would get in a forward of its own that ran
        after the earlier blocks were cached. All blocks are clean tokens, except the last when `t_embed` is given
        (a [1] tensor, sigma * 1000 * timestep_scale; a tensor, so a compiled graph does not depend on its value).
        Returns (velocity of the last block or None, per-layer (keys before rotation, values) over all tokens or None).
        """
        tr, hd = self.tr, self.hd
        h = tr.proj_in(x.to(self.dtype))
        n_tot, n_last = h.shape[0], sizes[-1]
        if t_embed is not None:
            temb = tr.time_embedder(tr.time_proj(t_embed).to(self._temb_dtype)).to(self.dtype)
            h = torch.cat([h[:n_tot - n_last], h[n_tot - n_last:] + temb], 0) if len(sizes) > 1 else h + temb
        cos, sin = self._rope(pos)
        ends, e = [], 0
        for n in sizes:
            e += n; ends.append(e)
        M = ctx_k[0].shape[1]
        mask = None
        weighted = vis is not None and vis.dtype != torch.bool      # pooled keys: an additive score, not a yes/no
        if one_mask and (len(sizes) > 1 or vis is not None or cuts[0] < M):
            mask = (torch.full((n_tot, M + n_tot), float("-inf"), dtype=vis.dtype, device=h.device) if weighted
                    else torch.zeros(n_tot, M + n_tot, dtype=torch.bool, device=h.device))
            for b, end in enumerate(ends):
                rows = slice(end - sizes[b], end)
                mask[rows, :cuts[b]] = (0.0 if weighted else True) if vis is None else vis[:cuts[b]]
                mask[rows, M:M + end] = 0.0 if weighted else True
        own = [None if vis is None else torch.cat([vis[:cuts[b]], vis.new_zeros(end) if weighted else vis.new_ones(end)])[None]
               for b, end in enumerate(ends)]
        kv = [] if want_kv else None
        ids = self.layer_ids
        for j, i in enumerate(ids):
            layer = tr.layers[i]
            a = layer.self_attn
            g = layer.input_layernorm_moe_gen(h)
            k = a.norm_added_k(a.add_k_proj(g).unflatten(-1, (-1, hd)))
            v = a.add_v_proj(g).unflatten(-1, (-1, hd)).transpose(0, 1)
            if want_kv:
                kv.append((k.transpose(0, 1).contiguous(), v.contiguous()))
                if j == len(ids) - 1 and not want_out:
                    break
            q = self._rot(a.norm_added_q(a.add_q_proj(g).unflatten(-1, (-1, hd))), cos, sin).transpose(0, 1)
            k = self._rot(k, cos, sin).transpose(0, 1)
            if one_mask:
                o = self._attend_masked(q, torch.cat([ctx_k[j], k], 1), torch.cat([ctx_v[j], v], 1), mask, fold)
            else:
                o = [self._attend_masked(q[:, end - sizes[b]:end], torch.cat([ctx_k[j][:, :cuts[b]], k[:, :end]], 1),
                                         torch.cat([ctx_v[j][:, :cuts[b]], v[:, :end]], 1), own[b], fold) for b, end in enumerate(ends)]
                o = torch.cat(o, 0) if len(o) > 1 else o[0]
            h = h + a.to_add_out(o)
            h = h + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(h))
        out = tr.proj_out(tr.norm_moe_gen(h[n_tot - n_last:])).float() if (want_out and t_embed is not None) else None
        return out, kv

    @torch.no_grad()
    def _blocks(self, x, pos, sigma: float | None, sizes, cuts, ctx, want_kv: bool, want_out: bool):
        cfg = self.cfg
        t_embed = None if sigma is None else torch.tensor([sigma * 1000.0 * self.t_scale], device=self.device, dtype=torch.float32)
        args = (x, pos, t_embed, tuple(sizes), tuple(cuts), ctx[0], ctx[1], ctx[2], want_kv, want_out,
                cfg.merge_attention == "mask", cfg.attn_fold)
        if self._compiled_blocks is None:
            return self._blocks_impl(*args)
        out, kv = self._compiled_blocks(*args)      # CUDA-graph outputs are overwritten by the next call: copy them
        return (out.clone() if out is not None else None), ([(k.clone(), v.clone()) for k, v in kv] if kv is not None else None)

    def compile(self, mode: str = "reduce-overhead"):
        """Compile both forwards. With pad_context (and pad_text for prompts of different lengths) every forward of
        one kind has one shape, which is what CUDA graphs want; without them each fill level of the window is a new
        shape, and the default path also bakes each sigma into its own graph."""
        import torch._dynamo as dynamo
        for name in ("recompile_limit", "cache_size_limit"):      # the name changed between torch versions
            try:        # the default of 8 graphs per function is soon used up; past it torch runs eagerly without a word
                setattr(dynamo.config, name, max(int(getattr(dynamo.config, name)), 64))
            except Exception:
                pass
        super().compile(mode)
        self._compiled_blocks = torch.compile(self._blocks_impl, mode=mode, fullgraph=False)

    @torch.no_grad()
    def warmup(self, groups: int | None = None):
        """A throwaway stream on noise, long enough to fill the window, so every graph is compiled before real frames."""
        cfg = self.cfg
        self.reset(); g = torch.Generator().manual_seed(1)
        for i in range(groups or (cfg.window + 4)):
            self.step(None, control=torch.rand(1 if i == 0 else 4, 3, cfg.height, cfg.width, generator=g))
        self.reset()

    def _generate_fast(self, c_lat, tm, noises):
        """generate_latent with the speed options. Same arithmetic as the plain path, arranged in fewer forwards."""
        cfg, L, t, N = self.cfg, self._text[2], self.n_latents, self.tokens_per_frame
        sig = schedule(cfg)
        shape = (self.zc, 1, cfg.height // 16, cfg.width // 16)
        draw = (lambda i: noises[i].to(self.device)) if noises is not None else (lambda i: torch.randn(shape, generator=self.gen).to(self.device))
        part = lambda kv, a: [(k[:, a:a + N].clone(), v[:, a:a + N].clone()) for k, v in kv]
        c_tok, x = self._patchify(c_lat), self._patchify(draw(0))
        self._sync(); t0 = time.perf_counter()

        # ---- first forward: [R_t-1 held from the last call] + C_t + [x_t at the first noise level]
        held, self._held = self._held, None
        n = len(self.hist.index)
        toks, slots, cuts = [], [], []
        if held is not None:
            gone = self._after_push(held[2])[1]       # what R_t-1 still sees and C_t no longer does: at the very end
            tail = self._hist_ents(t, gone)
            ctx = self._ctx(self._hist_ents(t, [e for e in range(n) if e not in gone]) + [self._ent(held[1], held[2])],
                            self._pad_keys(1), tail)
            M = ctx[0][0].shape[1]
            toks.append(held[0]); slots.append(held[2]); cuts.append(M)
            cut = M - sum(e[2].shape[1] for e in tail)
        else:
            ctx = self._ctx(self._hist_ents(t), self._pad_keys(0))
            cut = ctx[0][0].shape[1]
        toks.append(c_tok); slots.append(t); cuts.append(cut)
        if cfg.merge_control:
            toks.append(x); slots.append(t); cuts.append(cut)
        v, kv = self._blocks(torch.cat(toks, 0) if len(toks) > 1 else toks[0], self._positions(slots, L),
                             sig[0] if cfg.merge_control else None, [N] * len(toks), cuts, ctx, True, cfg.merge_control)
        forwards, token_passes, o = 1, len(toks), 0
        if held is not None:
            self._push_pair(held[1], part(kv, 0), held[2]); o = N
        kv_c = part(kv, o)
        self._sync(); t1 = time.perf_counter()
        clean_share = (len(toks) - int(cfg.merge_control)) / len(toks)       # split the forward's time by its tokens
        tm.replay += (t1 - t0) * clean_share; tm.denoise += (t1 - t0) * (1 - clean_share)

        # ---- the remaining denoise passes: text + history + C_t
        pos = self._positions([t], L)
        ctx = self._ctx(self._hist_ents(t) + [self._ent(kv_c, t)], self._pad_keys(1))
        M = ctx[0][0].shape[1]
        for i, s in enumerate(sig):
            if i > 0 or not cfg.merge_control:
                v, _ = self._blocks(x, pos, s, [N], [M], ctx, False, True)
                forwards += 1; token_passes += 1
            x0 = x - s * v
            x = (1 - sig[i + 1]) * x0 + sig[i + 1] * self._patchify(draw(i + 1)) if i + 1 < len(sig) else x0
        self._sync(); t2 = time.perf_counter(); tm.denoise += t2 - t1

        # ---- the clean frame: skip it (never read), hold it for the next call, or replay it now
        kept = self._after_push()[0]
        if not kept and cfg.skip_dead_replay:
            pass
        elif kept and cfg.merge_replay:
            self._held = (x, kv_c, t)
        else:
            ctx_r = self._ctx(self._hist_ents(t + 1) + [self._ent(kv_c, t)], self._pad_keys(1)) if self._shrinks() else ctx
            _, kv = self._blocks(x, pos, None, [N], [ctx_r[0][0].shape[1]], ctx_r, True, False)
            forwards += 1; token_passes += 1
            self._push_pair(kv_c, kv, t)
        self.n_latents += 1
        self._sync(); tm.replay += time.perf_counter() - t2
        tm.passes += forwards
        self.last = {"forwards": forwards, "token_passes": token_passes, "tokens": N, "context_slots": int(M),
                     "context_keys": self._n_real(ctx)}
        return self._unpatchify(x)

    # ------------------------------------------------------------------ reuse_static: only the changed tokens
    def _changed(self, c_tok: torch.Tensor, c_prev: torch.Tensor) -> torch.Tensor:
        """Indices of the tokens whose control changed since their cached keys were made, grown by reuse_dilate."""
        cfg, N, (gh, gw) = self.cfg, self.tokens_per_frame, self.grid
        d = (c_tok.float() - c_prev.float()).pow(2).mean(1).sqrt() / c_tok.float().pow(2).mean().sqrt().clamp(min=1e-6)
        ch = d > cfg.reuse_threshold
        if cfg.reuse_dilate > 0 and bool(ch.any()):
            r = int(cfg.reuse_dilate)
            ch = F.max_pool2d(ch.float().view(1, 1, gh, gw), 2 * r + 1, 1, r).flatten() > 0
        n = int(ch.sum())
        if cfg.reuse_bucket > 0 and 0 < n < N:                 # a few sizes only, for compiled graphs
            unit = max(1, math.ceil(N * cfg.reuse_bucket))
            want = min(N, math.ceil(n / unit) * unit)
            if want > n:
                ch[d.masked_fill(ch, -1.0).topk(want - n).indices] = True
        return ch.nonzero().flatten()

    def _generate_reuse(self, c_lat, tm, noises):
        """One latent, regenerating only the tokens whose control changed (see the module text).

        Unchanged tokens u: the latent's values, the control keys/values and the RGB keys/values of the previous latent
        are reused at the new time slot. Changed tokens m run on their own:
          control  C[m] clean, sees history + C[u]                  (never the frame's own RGB, as in the full pass)
          denoise  x[m] noisy, sees history + C (all) + R[u]
          replay   x[m] clean, sees the same
        With nothing reused this is the plain engine's computation; with everything reused it is no forward at all."""
        cfg, L, t, N = self.cfg, self._text[2], self.n_latents, self.tokens_per_frame
        if self._held is not None:
            self.flush()
        sig = schedule(cfg)
        shape = (self.zc, 1, cfg.height // 16, cfg.width // 16)
        draw = (lambda i: noises[i].to(self.device)) if noises is not None else (lambda i: torch.randn(shape, generator=self.gen).to(self.device))
        c_tok, prev = self._patchify(c_lat), self._prev
        self._sync(); t0 = time.perf_counter()
        idx = None
        # latent 0 holds one frame and every other holds four, so latent 1 never reuses latent 0
        every = max(int(cfg.reuse_refresh), 1)
        if (prev is not None and t >= 2 and prev["slot"] == t - 1 and prev["text"] is self._text and prev["c"].shape == c_tok.shape
                and (cfg.reuse_rolling or prev["age"] + 1 < every)):
            idx = self._changed(c_tok, prev["c"])
            if cfg.reuse_rolling and idx.numel() < N:          # plus the tokens that have waited longest (ties: a fixed shuffle)
                wait = prev["wait"].clone().float(); wait[idx] = -1.0
                tie = torch.randperm(N, generator=torch.Generator().manual_seed(0)).to(wait.device).float() / N
                oldest = (wait + tie).topk(min(math.ceil(N / every), N)).indices
                idx = torch.cat([idx, oldest[wait[oldest] >= 0]]).unique()
            if idx.numel() > cfg.reuse_max_fraction * N:
                idx = None
        partial = idx is not None
        m = idx.numel() if partial else N
        pos_t = self._positions([t], L)
        forwards, tokens_run, ctx_keys, ctx_slots = 0, 0, 0, 0
        if partial and m == 0:                                 # nothing changed: the previous latent again
            kv_c, kv_r, x_full, c_eff = prev["kv_c"], prev["kv_r"], prev["x"], prev["c"]
        else:
            pick = lambda kv, i: ([k[:, i] for k, _ in kv], [v[:, i] for _, v in kv], pos_t[:, i], None)
            ext_c, ext_r, n_u = [], [], 0
            if partial:
                keep = torch.ones(N, dtype=torch.bool, device=idx.device); keep[idx] = False
                u = keep.nonzero().flatten(); n_u = u.numel()
                if n_u:
                    ext_c, ext_r = [pick(prev["kv_c"], u)], [pick(prev["kv_r"], u)]
            sel = (lambda a: a[idx]) if partial else (lambda a: a)
            pos_m = pos_t[:, idx] if partial else pos_t
            hist = self._hist_ents(t)
            c_m, x = sel(c_tok), sel(self._patchify(draw(0)))
            ctx = self._ctx(hist + ext_c, self._pad_keys(2), ext_r)
            M = ctx[0][0].shape[1]
            if cfg.merge_control:
                v, kv = self._blocks(torch.cat([c_m, x], 0), torch.cat([pos_m, pos_m], 1), sig[0], [m, m], [M - n_u, M], ctx, True, True)
                kv_cm = [(k[:, :m].clone(), vv[:, :m].clone()) for k, vv in kv]
                tokens_run += 2 * m
            else:
                _, kv_cm = self._blocks(c_m, pos_m, None, [m], [M - n_u], ctx, True, False)
                tokens_run += m
            forwards += 1

            def splice(old, new):                              # the changed tokens' keys/values into a copy of the old ones
                if not partial:
                    return new
                out = []
                for (ko, vo), (kn, vn) in zip(old, new):
                    k2, v2 = ko.clone(), vo.clone(); k2[:, idx] = kn; v2[:, idx] = vn; out.append((k2, v2))
                return out
            kv_c = splice(prev["kv_c"] if partial else None, kv_cm)
            self._sync(); t1 = time.perf_counter(); tm.replay += t1 - t0

            ctx = self._ctx(hist + [self._ent(kv_c, t)] + ext_r, self._pad_keys(2))
            M = ctx[0][0].shape[1]; ctx_keys, ctx_slots = self._n_real(ctx), int(M)
            for i, sg in enumerate(sig):
                if i > 0 or not cfg.merge_control:
                    v, _ = self._blocks(x, pos_m, sg, [m], [M], ctx, False, True)
                    forwards += 1; tokens_run += m
                x0 = x - sg * v
                x = (1 - sig[i + 1]) * x0 + sig[i + 1] * sel(self._patchify(draw(i + 1))) if i + 1 < len(sig) else x0
            self._sync(); t2 = time.perf_counter(); tm.denoise += t2 - t1

            ctx_r = self._ctx(self._hist_ents(t + 1) + [self._ent(kv_c, t)] + ext_r, self._pad_keys(2)) if self._shrinks() else ctx
            _, kv_rm = self._blocks(x, pos_m, None, [m], [ctx_r[0][0].shape[1]], ctx_r, True, False)
            forwards += 1; tokens_run += m
            kv_r = splice(prev["kv_r"] if partial else None, kv_rm)
            if partial:
                x_full = prev["x"].clone(); x_full[idx] = x.to(x_full.dtype)
                c_eff = prev["c"].clone(); c_eff[idx] = c_m          # unchanged tokens keep the control their keys were made with
            else:
                x_full, c_eff = x, c_tok
            self._sync(); tm.replay += time.perf_counter() - t2
        self._push_pair(kv_c, kv_r, t)
        self.n_latents += 1
        wait = prev["wait"] + 1 if partial else torch.zeros(N, dtype=torch.long, device=c_tok.device)
        if partial:
            wait[idx] = 0
        self._prev = {"slot": t, "text": self._text, "c": c_eff, "x": x_full, "kv_c": kv_c, "kv_r": kv_r,
                      "age": prev["age"] + 1 if partial else 0, "wait": wait}       # wait: latents since each token was made
        tm.passes += forwards
        self.last = {"forwards": forwards, "token_passes": round(tokens_run / N, 3), "tokens": N, "context_slots": ctx_slots,
                     "context_keys": ctx_keys, "changed_fraction": round(m / N, 3), "full": not partial}
        return self._unpatchify(x_full)

    @torch.no_grad()
    def flush(self):
        """merge_replay: replay the latent that is being held now, so the history is complete (set_prompt calls it,
        so the replay still runs under the prompt the frame was made with)."""
        held, self._held = self._held, None
        if held is None:
            return
        N = self.tokens_per_frame
        ctx = self._ctx(self._hist_ents(held[2] + 1) + [self._ent(held[1], held[2])], self._pad_keys(1))
        _, kv = self._blocks(held[0], self._positions([held[2]], self._text[2]), None, [N], [ctx[0][0].shape[1]], ctx, True, False)
        self._push_pair(held[1], kv, held[2])

    # ------------------------------------------------------------------ 8-bit arithmetic for the generation tower
    def quant_targets(self, layers: str = "mlp") -> list[tuple[str, torch.nn.Module]]:
        """The linear layers quantisation touches: the generation tower's MLPs ("mlp"), plus its attention projections
        ("all"). proj_in, proj_out and the timestep embedder stay as they are (small, and they set the scale of
        everything); the text tower is never touched (it runs once per prompt)."""
        if layers not in ("mlp", "all"):
            raise ValueError(f'quant_layers must be "mlp" or "all", got {layers!r}')
        out = []
        for i in self.layer_ids:
            layer = self.tr.layers[i]
            for n, mod in layer.mlp_moe_gen.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    out.append((f"layers.{i}.mlp_moe_gen.{n}", mod))
            if layers == "all":
                a = layer.self_attn
                for n in ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"):
                    for n2, mod in getattr(a, n).named_modules():
                        if isinstance(mod, torch.nn.Linear):
                            out.append((f"layers.{i}.self_attn.{n}" + (f".{n2}" if n2 else ""), mod))
        return out

    @staticmethod
    def quant_check(mode: str, device, dtype=None):
        """The checks for a quantisation mode that need no weights. -> torchao.quantization. Raises RuntimeError when
        torchao is missing, the GPU has no FP8 kernels, or (fp8) the working precision is not bfloat16.
        dtype None = not decided yet: not checked."""
        if mode not in ("fp8", "fp8wo", "int8", "int8wo"):
            raise ValueError(f'quant must be "fp8", "fp8wo", "int8" or "int8wo", got {mode!r}')
        try:
            import torchao.quantization as tq
        except Exception as e:
            raise RuntimeError(f"quant={mode!r} needs torchao (pip install torchao); nothing was changed ({type(e).__name__}: {e})") from e
        if mode == "fp8":
            cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else None
            if cap is None or cap < (8, 9):
                where = f"this GPU has compute capability {cap[0]}.{cap[1]}" if cap else f"the device is {device.type}"
                raise RuntimeError(f'quant="fp8" needs FP8 matmul kernels (CUDA compute capability 8.9 or more: L4, RTX 40/50, H100); '
                                   f'{where}. Nothing was changed. "int8" runs here; "fp8wo" saves memory only.')
            if dtype is not None and dtype != torch.bfloat16:
                raise RuntimeError(f'quant="fp8" needs the model in bfloat16 (torchao quantises per row only from bfloat16 weights); '
                                   f"the precision is {dtype}. Nothing was changed.")
        return tq

    def quantize(self, mode: str, layers: str = "mlp") -> dict:
        """Quantise the generation tower's linear layers in place with torchao. Raises RuntimeError, changing
        nothing, when torchao is missing or the GPU has no kernels for the mode. Returns what was done.

          fp8     FP8 weights and activations (dynamic, one scale per row); the matmul runs in FP8. Needs CUDA compute
                  capability 8.9 or more (L4, RTX 40/50, H100, B200). An A100 is 8.0: no FP8 matmul.
          fp8wo   FP8 weights, turned back to the working precision for the matmul: half the memory, no speed.
          int8    INT8 weights and activations (dynamic). Runs anywhere; without torch.compile it is slower than BF16.
          int8wo  INT8 weights only: half the memory, slower matmul in torchao's own figures.
        """
        if not mode:
            return {}
        if self.quant_applied:
            raise RuntimeError(f"the generation tower is already quantised ({self.quant_applied}); reload the engine to change it")
        tq = self.quant_check(mode, self.device, self.dtype)
        from torchao.quantization.granularity import PerRow
        conf = {"fp8": lambda: tq.Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()),
                "fp8wo": lambda: tq.Float8WeightOnlyConfig(),
                "int8": lambda: tq.Int8DynamicActivationInt8WeightConfig(),
                "int8wo": lambda: tq.Int8WeightOnlyConfig()}[mode]()
        targets = self.quant_targets(layers)
        ids = {id(mod) for _, mod in targets}
        n_par = sum(mod.weight.numel() for _, mod in targets)
        tower = sum(p_.numel() for mod in self._tower("gen") for p_ in mod.parameters()) or 1
        try:
            tq.quantize_(self.tr, conf, filter_fn=lambda mod, fqn: id(mod) in ids)
        except AssertionError as e:         # torchao refuses with asserts; some layers may already be changed: reload
            raise RuntimeError(f"quant={mode!r}: torchao refused ({e}). Reload the engine before using it.") from e
        # torchao leaves a weight as it is, without an error, when it cannot take it (e.g. a size that is not a multiple of 16)
        done = sum(type(mod.weight) is not torch.nn.Parameter for _, mod in targets)
        if not done:
            raise RuntimeError(f"quant={mode!r}: torchao changed none of the {len(targets)} layers; the model runs unquantised")
        self.quant_applied = mode
        return {"mode": mode, "layers": layers, "modules": len(targets), "quantized": done, "parameters": n_par,
                "share_of_tower": round(n_par / max(tower, n_par), 3)}

    @torch.no_grad()
    def set_prompt(self, prompt: str, negative_prompt: str = ""):
        if getattr(self, "_held", None) is not None and self._text is not None:
            self.flush()
        super().set_prompt(prompt, negative_prompt)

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
        cfg = self.cfg
        ow, oh = (cfg.out_width or cfg.width), (cfg.out_height or cfg.height)
        up = (ow, oh) != (cfg.width, cfg.height)
        for j in range(z.shape[1]):
            zr = self.generate_latent(z[:, j:j + 1], tm)
            self._sync(); t2 = time.perf_counter()
            if up and cfg.upscale == "latent":          # resize the latent; TAEHV is convolutional and decodes any size
                zr = F.interpolate(zr.permute(1, 0, 2, 3).float(), size=(math.ceil(oh / 16), math.ceil(ow / 16)), mode="bicubic",
                                   align_corners=False).permute(1, 0, 2, 3)
            o = self.decode_latent(zr)
            if up and o.shape[0] and tuple(o.shape[-2:]) != (oh, ow):
                o = F.interpolate(o.float(), size=(oh, ow), mode="bilinear" if cfg.upscale == "bilinear" else "bicubic",
                                  align_corners=False, antialias=False)
                if cfg.upscale_sharpen > 0 and cfg.upscale != "latent":
                    o = o + cfg.upscale_sharpen * (o - F.avg_pool2d(F.pad(o, (1, 1, 1, 1), mode="replicate"), 3, 1))
                o = o.clamp(0, 1)
            outs.append(o)
            self._sync(); tm.decode += time.perf_counter() - t2
        tm.total = time.perf_counter() - t0
        return torch.cat(outs), tm
