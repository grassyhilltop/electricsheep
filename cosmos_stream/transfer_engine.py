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

STATUS: the default path has run with the real weights on an A100 and an L4 (results/round3/nano_*.json). The speed
options are tested for exact equivalence on a small random model on CPU; on a GPU they are not yet timed.
"""
from __future__ import annotations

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
        super().__init__(model_dir, taehv_dir, config or TransferConfig(), **kw)
        self.depth = None
        self._compiled_blocks = None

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
        self.last = {}               # what the latest latent cost: forwards, token_passes, context_keys, tokens
        self.cstae = self._taehv_mod.StreamingTAEHV(self.tae)     # a second encoder state for the control stream
        if getattr(self, "depth", None) is not None:
            self.depth.reset()

    def _push_pair(self, kv_c, kv_r, slot: int | None = None):
        """Add the pair of one latent to the history. Without `slot` it is the current latent, which is then done."""
        hst, cfg = self.hist, self.cfg
        t = self.n_latents if slot is None else slot
        for kv in (kv_c, kv_r):
            hst.k.append([k for k, _ in kv]); hst.v.append([v for _, v in kv]); hst.index.append(t)
        while len(hst.index) > self._cap():
            j = 2 * cfg.sink                                   # the oldest pair that is not pinned
            for lst in (hst.k, hst.v, hst.index):
                del lst[j:j + 2]
        if slot is None:
            self.n_latents += 1

    def _cap(self) -> int:
        """Most history entries kept: a control and an RGB entry for each pinned and each recent latent."""
        return 2 * (self.cfg.sink + max(self.cfg.window - self.cfg.sink - 1, 0))

    def _after_push(self) -> tuple[bool, list[int]]:
        """What pushing one more pair would do: (the new pair stays, which entries of today's history go)."""
        n, cap, j = len(self.hist.index), self._cap(), 2 * self.cfg.sink
        ids = list(range(n + 2))
        while len(ids) > cap:
            del ids[j:j + 2]
        return n in ids, [e for e in range(n) if e not in ids]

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
        if cfg.merge_control or cfg.merge_replay or cfg.pad_context or cfg.pad_text > 0 or cfg.attn_fold:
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

    def _ctx(self, ents: list, n_slots: int):
        """Context of one forward: the text, then `ents` [(keys per layer, values per layer, time slot)] rotated to
        their positions, then (pad_context) zeros up to `n_slots` entries.
        Returns (keys per layer, values per layer, vis): vis [M] marks the real keys, None when all are real."""
        cfg, N = self.cfg, self.tokens_per_frame
        ks, vs, L, P = self._text_keys()
        n_pad = max(n_slots - len(ents), 0) * N if cfg.pad_context else 0
        if ents:
            cos, sin = self._rope(self._positions([e[2] for e in ents], L))
            cos, sin = cos.transpose(0, 1), sin.transpose(0, 1)
        out_k, out_v = [], []
        for j in range(len(ks)):
            pk, pv = [ks[j]], [vs[j]]
            if ents:
                pk.append(self._rot(torch.cat([e[0][j] for e in ents], 1), cos, sin)); pv += [e[1][j] for e in ents]
            if n_pad:
                z = ks[j].new_zeros(ks[j].shape[0], n_pad, ks[j].shape[2]); pk.append(z); pv.append(z)
            out_k.append(torch.cat(pk, 1) if len(pk) > 1 else pk[0]); out_v.append(torch.cat(pv, 1) if len(pv) > 1 else pv[0])
        vis = None
        if P > L or n_pad:
            vis = torch.ones(P + len(ents) * N + n_pad, dtype=torch.bool, device=self.device)
            vis[L:P] = False
            if n_pad:
                vis[-n_pad:] = False
        return out_k, out_v, vis

    def _attend_masked(self, q, k, v, mask, fold: bool):
        """q [H, n, hd]; k, v [Hkv, M, hd]; mask None or bool [n or 1, M] (True = may attend) -> [n, H*hd]."""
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
        if one_mask and (len(sizes) > 1 or vis is not None or cuts[0] < M):
            mask = torch.zeros(n_tot, M + n_tot, dtype=torch.bool, device=h.device)
            for b, end in enumerate(ends):
                rows = slice(end - sizes[b], end)
                mask[rows, :cuts[b]] = True if vis is None else vis[:cuts[b]]
                mask[rows, M:M + end] = True
        own = [None if vis is None else torch.cat([vis[:cuts[b]], vis.new_ones(end)])[None] for b, end in enumerate(ends)]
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
        cfg, L, t, N, cap = self.cfg, self._text[2], self.n_latents, self.tokens_per_frame, self._cap()
        sig = schedule(cfg)
        shape = (self.zc, 1, cfg.height // 16, cfg.width // 16)
        draw = (lambda i: noises[i].to(self.device)) if noises is not None else (lambda i: torch.randn(shape, generator=self.gen).to(self.device))
        ent = lambda kv, slot: ([k for k, _ in kv], [v for _, v in kv], slot)
        hent = lambda e: (self.hist.k[e], self.hist.v[e], self.hist.index[e])
        part = lambda kv, a: [(k[:, a:a + N].clone(), v[:, a:a + N].clone()) for k, v in kv]
        c_tok, x = self._patchify(c_lat), self._patchify(draw(0))
        self._sync(); t0 = time.perf_counter()

        # ---- first forward: [R_t-1 held from the last call] + C_t + [x_t at the first noise level]
        held, self._held = self._held, None
        n = len(self.hist.index)
        toks, slots, cuts = [], [], []
        if held is not None:
            gone = self._after_push()[1]              # the pair that R_t-1 still sees and C_t no longer does: put last
            ctx = self._ctx([hent(e) for e in range(n) if e not in gone] + [ent(held[1], held[2])] + [hent(e) for e in gone], cap + 1)
            M = ctx[0][0].shape[1]
            toks.append(held[0]); slots.append(held[2]); cuts.append(M)
            cut = M - len(gone) * N
        else:
            ctx = self._ctx([hent(e) for e in range(n)], cap)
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
        ctx = self._ctx([hent(e) for e in range(len(self.hist.index))] + [ent(kv_c, t)], cap + 1)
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
            _, kv = self._blocks(x, pos, None, [N], [M], ctx, True, False)
            forwards += 1; token_passes += 1
            self._push_pair(kv_c, kv, t)
        self.n_latents += 1
        self._sync(); tm.replay += time.perf_counter() - t2
        tm.passes += forwards
        self.last = {"forwards": forwards, "token_passes": token_passes, "tokens": N, "context_slots": int(M),
                     "context_keys": int(M if ctx[2] is None else ctx[2].sum())}
        return self._unpatchify(x)

    @torch.no_grad()
    def flush(self):
        """merge_replay: replay the latent that is being held now, so the history is complete (set_prompt calls it,
        so the replay still runs under the prompt the frame was made with)."""
        held, self._held = self._held, None
        if held is None:
            return
        N, n = self.tokens_per_frame, len(self.hist.index)
        ctx = self._ctx([(self.hist.k[e], self.hist.v[e], self.hist.index[e]) for e in range(n)]
                        + [([k for k, _ in held[1]], [v for _, v in held[1]], held[2])], self._cap() + 1)
        _, kv = self._blocks(held[0], self._positions([held[2]], self._text[2]), None, [N], [ctx[0][0].shape[1]], ctx, True, False)
        self._push_pair(held[1], kv, held[2])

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
        for j in range(z.shape[1]):
            zr = self.generate_latent(z[:, j:j + 1], tm)
            self._sync(); t2 = time.perf_counter()
            outs.append(self.decode_latent(zr))
            self._sync(); tm.decode += time.perf_counter() - t2
        tm.total = time.perf_counter() - t0
        return torch.cat(outs), tm
