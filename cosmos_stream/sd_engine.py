"""SDTurboStream: frame-by-frame StreamDiffusion on SD-Turbo, with structure control and a temporal memory.

The other direction from cosmos_stream.engine: start from an image model with a strong style prior and add what a
video model has. One UNet pass per camera frame, plus:

  * depth ControlNet        structure comes from a depth map (estimated from the camera, or exact from a 3D engine),
                            so the picture can be repainted freely (high noise) without the scene moving
  * feature bank            self-attention layers (by default those with at most 1,024 tokens) also attend to the keys/values of a pinned anchor frame and
                            of the previous frame (StreamV2V's "extended self-attention"; the same idea as the sink +
                            recent-frame KV cache of the Cosmos engine). Training-free. This is what carries
                            appearance from frame to frame.
  * fixed noise, latent feedback, tiny autoencoder (TAESD)   from StreamDiffusion / streamdiffusion-mac

Runs on CUDA, MPS and CPU with diffusers. Same `step(frames)` contract as CosmosStream, one output frame per input frame.

Speed options (SDConfig, "speed" block; all off by default, and off means the old code path, bit for bit):
compile, channels_last, bank_fill, bank_kv, bank_pool, control_every, control_half, depth_every, depth_size,
skip_similar, and the presets. Timed on a T4 on 31 Dec 2026 (results/round6/sd_speed_t4.json).

Second set (docs/SD_SPEED.md; none of it has run on a GPU or on real weights yet, bench/sweeps/sd_speed2.json is the
sweep): gen_scale + upscale (paint small, enlarge with the camera frame as a guide), sharpen, key_every (paint key
frames, move the picture with optical flow in between), roi (repaint only the square that changed), deep_every (reuse
the UNet's inner blocks from the previous frame), attn_down (fewer keys in the largest self-attention layers),
bank_pick, and the control softness options control_soft, control_blur, control_fine and control_blocks.
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import astuple, dataclass, fields
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .depth import blur_map
from .emphasis import has_emphasis, parse_emphasis, plain_text
from .engine import Timings

STYLE_PROMPTS = {
    "photo": "a photograph, natural light, sharp focus, realistic",
    "anime": "anime film still, studio ghibli style, cel shading, clean line art, vibrant colors",
    "pixar": "3d animated film still, pixar style, soft lighting, expressive, highly detailed render",
    "comic": "comic book illustration, bold ink outlines, halftone shading, flat colors",
    "watercolor": "watercolor painting, soft washes, paper texture, loose brushwork",
    "oil": "oil painting, thick impasto brush strokes, post-impressionist, canvas texture",
    "pencil": "graphite pencil sketch, cross hatching, monochrome drawing on paper",
    "clay": "claymation, plasticine stop motion, handmade clay figures, studio lighting",
    "cyberpunk": "cyberpunk, neon lights, rain, night city, cinematic, volumetric light",
    "lego": "made of lego bricks, toy photography, macro, plastic",
}


def style_prompt(scene: str, style: str) -> str:
    return f"{STYLE_PROMPTS.get(style, style)}, {scene}".strip(", ")


@dataclass
class SDConfig:
    width: int = 512
    height: int = 512
    steps: int = 1                    # UNet passes per frame
    strength: float = 0.8             # starting noise level (timestep = strength * 999); 1.0 ignores the camera's colours
    control: str = "depth"            # "depth" or "none"
    control_scale: float = 1.0
    bank: str = "anchor+prev"         # frames whose self-attention features are attended to: "none", "prev", "anchor", "anchor+prev"
    bank_max_tokens: int = 1024       # use the bank in layers with at most this many tokens (1024 = 32x32 and coarser at 512 px)
    bank_bias: float = 0.0            # <= 0: attention bias on banked tokens (negative = trust the current frame more)
    anchor_every: int = 0             # refresh the anchor every N frames (0 = keep the first frame)
    noise: str = "fixed"              # same noise every frame (steadier) or "fresh"
    feedback: float = 0.0             # blend of the previous output latent into the camera latent
    depth_ema: float = 0.6            # temporal smoothing of the estimated depth's range (ignored for supplied depth)
    emph_up: float = 1.2              # prompt emphasis: weight per "+" (red++ = 1.2 * 1.2 = 1.44; capped at 1.7) ...
    emph_down: float = 0.9            # ... and per "-". Untested on SD-Turbo images; these may need to be stronger
    seed: int = 0
    chunk: int = 1                    # for the shared benchmark code
    window: int = 1
    sink: int = 1
    fps: float = 24.0
    # ---- speed (all off by default; with all of them off step() runs the old code path and gives the same tensors)
    preset: str = ""                  # "fast" or "faster": fills in the speed fields below that are still at their default.
                                      # A field given its default value counts as not given: to switch one of a preset's
                                      # options off, leave the preset out and name the options that are wanted
    compile: str = ""                 # torch.compile mode for UNet, ControlNet and the autoencoder: "default",
                                      # "reduce-overhead" (CUDA graphs) or "max-autotune". Turns bank_fill on. Ignored on MPS
    channels_last: bool = False       # NHWC memory layout for the conv nets (CUDA and CPU; left alone on MPS)
    bank_fill: bool = False           # fill anchor and previous-frame slots from frame 0 at once (one extra pass at the
                                      # start), so the attention context has the same length on every frame
    bank_kv: bool = False             # bank each layer's projected keys and values, not its hidden states
    bank_pool: int = 1                # 2: average banked tokens 2x2 (a quarter of the banked context); 1: off
    control_every: int = 1            # run the ControlNet every Nth frame and reuse its residuals in between
    control_half: bool = False        # run the ControlNet on a half-resolution latent and upsample its residuals
    depth_every: int = 1              # estimate depth every Nth frame and hold the map in between (supplied depth is free)
    depth_size: int = 0               # short side of the depth estimator's input, a multiple of 14 (0 = 266 or 364 as before)
    skip_similar: float = 0.0         # > 0: if no 16-pixel block of the input changed by more than this since the last
                                      # processed frame, return the previous output without a pass
    skip_max: int = 8                 # ... but never skip more than this many frames in a row
    bank_pick: bool = False           # with bank_pool 2: keep one token of each 2x2 cell, not their average (sharper values)
    attn_down: int = 1                # 2: self-attention layers with at least attn_down_tokens tokens take their keys and
                                      # values from every other token in each direction (ToDo, arXiv 2402.13573)
    attn_down_tokens: int = 2048      # ... 2048 = only the largest layers at 384 px and up (48x48 and 64x64 tokens)
    deep_every: int = 1               # N > 1: the UNet's inner blocks run on every Nth frame; in between only the first
                                      # down block and the last up block run, on the inner features of the last full
                                      # frame (DeepCache, arXiv 2312.00858, across frames, not across steps)
    # ---- control softness (off by default). These loosen the depth map's hold so the prompt can add shape.
    control_soft: float = 0.0         # one knob, 0..1: blurs the map and the start image (16 px at 1) and fades the
                                      # fine residuals (to mid block only at 1). Also live: apply_mod({"control_soft": ..})
    control_blur: float = 0.0         # Gaussian blur of the depth map, sigma in pixels of a 512 px wide frame
    control_fine: float = 1.0         # weight of the finest ControlNet residual; the others rise geometrically to 1 at
                                      # the mid block. 0.1 = the weights of diffusers' guess_mode; 0 = mid block only
    control_blocks: str = ""          # "" = all, "down" = no mid block, "mid" = mid block only, "coarse" = the mid block
                                      # and the residuals at a quarter of the latent's resolution and below
    control_grow: float = 0.0         # grow near (bright) things in the depth map by this many pixels of a 512 px frame,
                                      # before the blur: thin limbs become thicker blobs
    start_blur: float = 0.0           # Gaussian blur, same units, of the camera frame that the picture is started from
                                      # (not of the frame the depth estimate or the guided upscaler see): at strength
                                      # 0.8 a fifth of the start is the camera frame, hard outlines included
    # ---- paint small, show large (off by default)
    gen_scale: float = 1.0            # < 1: encode, UNet, ControlNet and decode run at this fraction of width x height
                                      # (0.75 = 384 px for a 512 px stream); the result is enlarged to width x height
    upscale: str = ""                 # how: "" or "bilinear", "bicubic", "latent" (enlarge the latent, decode at full size),
                                      # "guided" (bilinear plus the camera frame's fine detail, scaled per place by how
                                      # the painted picture follows the camera there), "model" (upscale_model)
    upscale_guide: str = ""           # for "guided": "" = the camera frame, "depth" = the supplied depth map
    upscale_radius: int = 2           # for "guided": window radius, in pixels of the small picture
    upscale_eps: float = 0.002        # for "guided": smaller follows the camera's detail more (and its noise)
    upscale_model: str = ""           # for "model": path of an SRVGGNetCompact checkpoint (Real-ESRGAN "compact" family)
    sharpen: float = 0.0              # unsharp mask on the final picture (0.3 to 0.6 is mild)
    # ---- key frames and warping (off by default)
    key_every: int = 1                # N > 1: paint every Nth frame; the others are the last painted frame moved along
                                      # the camera's optical flow, with a local colour fit where the flow fails
    flow: str = "fast"                # OpenCV DIS preset on the CPU: "ultrafast", "fast", "medium"; "none" = no flow,
                                      # the local colour fit everywhere (follows the camera exactly, loses painted texture)
    flow_size: int = 256              # short side of the frames the flow is computed on
    warp_tol: float = 0.06            # where the warped camera frame differs from the real one by more than this
                                      # (0..1 luma) the warp is not trusted and the colour fit takes over
    # ---- region of interest (off by default)
    roi: int = 0                      # > 0: side, in pixels (a multiple of 64), of the square that is repainted when
                                      # everything that changed since the cached picture fits inside it; else a full pass
    roi_thresh: float = 0.04          # a 16-pixel block counts as changed above this mean difference (0..1)
    roi_pad: int = 32                 # pixels repainted around the changed blocks; the outer roi_feather fade out
    roi_feather: int = 16
    roi_refresh: int = 30             # a full pass at least every this many frames

    def __post_init__(self):
        if self.preset:
            if self.preset not in PRESETS:
                raise ValueError(f"unknown preset {self.preset!r} (have: {', '.join(PRESETS)})")
            default = {f.name: f.default for f in fields(self)}
            for k, v in PRESETS[self.preset].items():
                if getattr(self, k) == default[k]:        # a field the caller set to something else wins over the preset
                    setattr(self, k, v)


# "fast": the options that add no lag. The ControlNet still sees every frame, at half resolution; the depth estimator
# runs at 266 px, which is all a half-resolution ControlNet can use; banked tokens are pooled; still frames are skipped.
# "faster" also reuses the ControlNet residuals (and so the depth map) on every other frame, which can lag one frame
# behind fast motion. `compile` is separate (--compile / cfg.compile) because of its warm-up. All untested on real weights.
# Redefined 31 Dec 2026 after the T4 run (results/round6/sd_speed_t4.json, docs/SD_SPEED.md):
#   control_half alone took "follow" from 0.83 to 0.75 and saved 4 ms of 109, so it is in no preset any more;
#   bank_pool and depth_size were never measured alone and both remove fine detail by construction, so they moved
#   out of "fast".
# "fast" now holds only options whose arithmetic is the same as the plain engine's (bank_kv, channels_last) or that
# act only when the camera is still (skip_similar): its picture is the plain picture. "faster" accepts small costs:
# pooled bank, a smaller depth input, the ControlNet on every other frame (one frame of lag in structure).
# "fastest" adds the second set: paint at 3/4 size and enlarge with the camera as guide, inner UNet blocks on every
# other frame, fewer keys in the largest attention layers. "fastest" has never run on real weights.
# The old "fast" and "faster" are kept as "fast-r6" and "faster-r6": the same options as in round 6. They do NOT give
# round 6's picture exactly, because control_half's sampling was corrected afterwards (_half_latent) for every preset.
PRESETS = {
    "fast": dict(channels_last=True, bank_kv=True, skip_similar=0.02),
    "faster": dict(channels_last=True, bank_kv=True, skip_similar=0.02, bank_pool=2, depth_size=266, control_every=2),
    "fastest": dict(channels_last=True, bank_kv=True, skip_similar=0.02, bank_pool=2, depth_size=266, control_every=2,
                    gen_scale=0.75, upscale="guided", deep_every=2, attn_down=2),
    "fast-r6": dict(channels_last=True, bank_kv=True, bank_pool=2, control_half=True, depth_size=266, skip_similar=0.02),
    "faster-r6": dict(channels_last=True, bank_kv=True, bank_pool=2, control_half=True, depth_size=266, skip_similar=0.02,
                      control_every=2),
}
SPEED_FIELDS = ("compile", "channels_last", "bank_fill", "bank_kv", "bank_pool", "control_every", "control_half",
                "depth_every", "depth_size", "skip_similar",
                "bank_pick", "attn_down", "deep_every", "gen_scale", "upscale", "sharpen", "key_every", "roi")
CUBIC = "bicubic"       # mps-guarded: _upscale uses it only off MPS (bilinear there)


def parse_opts(pairs) -> dict:
    """["gen_scale=0.75", "upscale=guided", "bank_kv=1"] -> {"gen_scale": 0.75, ...}, typed by SDConfig's fields
    (the server's --sd-opt). An unknown field or a value that does not parse is a ValueError naming it."""
    kinds = {f.name: type(f.default) for f in fields(SDConfig)}
    out = {}
    for pair in pairs or ():
        k, sep, v = str(pair).partition("=")
        k = k.strip().replace("-", "_")
        if not sep or k not in kinds:
            raise ValueError(f"--sd-opt {pair!r}: want FIELD=VALUE with FIELD one of SDConfig's ({', '.join(sorted(kinds))})")
        try:
            if kinds[k] is bool:
                if v.strip().lower() not in ("1", "0", "true", "false", "yes", "no", "on", "off"):
                    raise ValueError(v)
                out[k] = v.strip().lower() in ("1", "true", "yes", "on")
            else:
                out[k] = kinds[k](v.strip())
        except ValueError:
            raise ValueError(f"--sd-opt {pair!r}: {v!r} is not a {kinds[k].__name__}") from None
    return out


# ---- live switching (docs/SD_SPEED.md, "What each mode does"). The page changes these while the stream runs:
# a preset, and a few single options. Everything else stays what the server was started with.
LIVE_PRESETS = ("base", "fast", "faster", "fastest")          # "base" = every speed option off
PRESET_FIELDS = tuple(sorted({k for p in LIVE_PRESETS for k in PRESETS.get(p, {})}))      # what choosing a preset sets
LIVE_OPTS = {                                                 # option -> the values the page may ask for
    "gen_scale": (1.0, 0.75, 0.625),
    "upscale": ("guided", "bilinear", CUBIC, "latent"),
    "key_every": (1, 2, 3),
    "deep_every": (1, 2, 3),
    "control_every": (1, 2, 3),
    "roi": (0, 256),
    "control_soft": (0.0, 1.0),                               # a range, not a list
}
_STRUCT = PRESET_FIELDS + ("key_every", "roi")                # a change in any of these starts the stream afresh


def clean_speed(want) -> dict:
    """The usable part of a speed request from the page: {"preset": one of LIVE_PRESETS, option: allowed value}.
    Anything else is dropped. A list-valued option takes only the listed values; control_soft is clamped to 0..1."""
    out = {}
    if not isinstance(want, dict):
        return out
    if want.get("preset") in LIVE_PRESETS:
        out["preset"] = want["preset"]
    for k, allowed in LIVE_OPTS.items():
        v = want.get(k)
        if k == "upscale":
            if v in allowed:
                out[k] = v
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            continue
        if k == "control_soft":
            out[k] = round(min(max(float(v), allowed[0]), allowed[1]), 3)
        else:
            hit = [a for a in allowed if abs(a - v) < 1e-6]
            if hit:
                out[k] = hit[0]
    return out


def apply_speed(cfg, want: dict) -> dict:
    """Write a cleaned speed request into an SDConfig. A preset sets every field any preset touches (PRESET_FIELDS),
    to the preset's value or to the default, so going from "fastest" to "base" switches all of it off; single options
    then go on top. -> the request as cleaned."""
    want = clean_speed(want)
    p = want.get("preset")
    if p:
        for k in PRESET_FIELDS:
            setattr(cfg, k, PRESETS.get(p, {}).get(k, _DEFAULTS[k]))
        cfg.preset = "" if p == "base" else p
    for k in LIVE_OPTS:
        if k in want:
            setattr(cfg, k, want[k])
    if cfg.gen_scale >= 1:
        cfg.upscale = ""                    # nothing to enlarge
    elif not cfg.upscale:
        cfg.upscale = "guided"
    if cfg.roi and not (64 <= cfg.roi <= min(cfg.width, cfg.height) and cfg.roi < max(cfg.width, cfg.height)):
        cfg.roi = 0                         # the square has to be smaller than the picture
    return want


def speed_view(cfg, preset: str = "") -> dict:
    """What the page needs to draw its Speed group for an SDConfig: the presets (as the options the page shows), the
    values each option may take, the values now, and which preset they are.
    preset: the one last chosen, used as the name when the options no longer match any preset exactly."""
    shown = [k for k in LIVE_OPTS if k in PRESET_FIELDS]
    full = lambda p: {k: PRESETS.get(p, {}).get(k, _DEFAULTS[k]) for k in PRESET_FIELDS}
    exact = [p for p in LIVE_PRESETS if all(getattr(cfg, k) == v for k, v in full(p).items())]
    name = exact[0] if exact else (preset if preset in LIVE_PRESETS else "custom")
    opts = {k: list(v) for k, v in LIVE_OPTS.items()}
    if not (256 <= min(cfg.width, cfg.height) and 256 < max(cfg.width, cfg.height)):
        opts["roi"] = [0]
    return {"presets": {p: {k: full(p)[k] for k in shown} for p in LIVE_PRESETS}, "options": opts,
            "preset": name, "modified": not exact, "state": {k: getattr(cfg, k) for k in LIVE_OPTS}}


SOFT_FIELDS = ("control_soft", "control_blur", "control_fine", "control_blocks", "control_grow", "start_blur")


@dataclass
class SDTimings(Timings):
    skips: int = 0                    # frames answered with the previous output (skip_similar)
    control: int = 0                  # ControlNet passes run
    depth: int = 0                    # depth estimates run
    report: bool = False              # add the counters to as_ms() (set when a speed option is on)
    warps: int = 0                    # frames made by moving the last painted frame (key_every)
    rois: int = 0                     # frames where only a square was repainted (roi)
    shallow: int = 0                  # UNet passes that reused the inner blocks (deep_every)
    post: float = 0.0                 # seconds in flow, warping, change detection and compositing

    def as_ms(self) -> dict:
        d = super().as_ms()
        if not self.report:
            return d
        d |= {"skips": self.skips, "control": self.control, "depth": self.depth}
        if self.warps or self.rois or self.shallow or self.post:
            d |= {"warps": self.warps, "rois": self.rois, "shallow": self.shallow, "post": round(self.post * 1000, 2)}
        return d


class _Bank:
    """Self-attention features of the anchor frame and the previous frame, per layer."""

    def __init__(self):
        self.anchor: dict = {}
        self.prev: dict = {}
        self.new: dict = {}
        self.mode, self.max_tokens, self.bias, self.record = "anchor+prev", 1024, 0.0, True
        self.bias_t = None      # the bias as a 0-dim tensor, set for a compiled pass: a compiled graph must not read the float
        # the fast path (speed options): entries are tuples, (hidden,) or (keys, values), maybe pooled
        self.fast, self.kv, self.pool, self.dedupe, self.aspect, self.primed = False, False, 1, True, 1.0, False
        self.pick, self.down, self.down_min = False, 1, 2048     # bank_pick, attn_down, attn_down_tokens

    def extra(self, name):
        out = []
        if "anchor" in self.mode and name in self.anchor:
            out.append(self.anchor[name])
        if "prev" in self.mode and name in self.prev and self.prev[name] is not self.anchor.get(name):
            out.append(self.prev[name])
        return out

    def extra_fast(self, name):
        out = []
        a = self.anchor.get(name) if "anchor" in self.mode else None
        p = self.prev.get(name) if "prev" in self.mode else None
        if a is not None:
            out.append(a)
        # dedupe: as in extra() above, a previous frame that is also the anchor is used once (even in "prev" mode)
        if p is not None and not (self.dedupe and p is self.anchor.get(name)):
            out.append(p)
        return out

    def pooled(self, t: torch.Tensor) -> torch.Tensor:
        """[B,N,C] tokens of an h x w grid -> 2x2 averages [B,N/4,C]. Left alone if the grid is odd or unknown."""
        p = self.pool
        if p <= 1:
            return t
        B, N, C = t.shape
        h = int(round(math.sqrt(N * self.aspect)))
        w = N // h if h else 0
        if h * w != N or h % p or w % p:
            return t
        if self.pick:               # one real token per cell: values stay as sharp as the frame they come from
            return t.reshape(B, h, w, C)[:, ::p, ::p].reshape(B, -1, C)
        return F.avg_pool2d(t.transpose(1, 2).reshape(B, C, h, w), p).flatten(2).transpose(1, 2)

    def strided(self, t: torch.Tensor) -> torch.Tensor:
        """[B,N,C] tokens of an h x w grid -> every `down`-th token in each direction (ToDo's key/value downsampling)."""
        p = self.down
        B, N, C = t.shape
        h = int(round(math.sqrt(N * self.aspect)))
        w = N // h if h else 0
        if p <= 1 or h * w != N or h < 2 * p or w < 2 * p:
            return t
        return t.reshape(B, h, w, C)[:, ::p, ::p].reshape(B, -1, C)

    def commit(self, refresh_anchor: bool):
        if self.fast and not self.dedupe:
            # Constant context length: anchor and prev are always two separate entries. The anchor is a copy, so the
            # two are never the same tensor (a compiled graph would be rebuilt when its inputs start or stop aliasing).
            if refresh_anchor or not self.anchor:
                self.anchor = {n: tuple(t.clone() for t in e) for n, e in self.new.items()}
            self.prev, self.new = dict(self.new), {}
            return
        if refresh_anchor or not self.anchor:
            self.anchor = dict(self.new)
        self.prev = dict(self.new)
        self.new = {}

    def clear(self):
        self.anchor, self.prev, self.new, self.primed = {}, {}, {}, False


class BankAttnProcessor:
    """Self-attention that also attends to banked features of other frames (cross-attention is left as it is)."""

    def __init__(self, bank: _Bank, name: str):
        self.bank, self.name = bank, name

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        if self.bank.fast:
            return self._fast(attn, hidden_states, encoder_hidden_states)
        B, N, _ = hidden_states.shape
        ctx = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        mask = None
        if encoder_hidden_states is None:
            bank = self.bank
            if bank.record:
                bank.new[self.name] = hidden_states
            if bank.mode != "none" and N <= bank.max_tokens:
                extra = [e for e in bank.extra(self.name) if e.shape[0] == B and e.shape[-1] == hidden_states.shape[-1]]
                if extra:
                    ctx = torch.cat([hidden_states] + extra, dim=1)
                    if bank.bias != 0.0:
                        mask = hidden_states.new_zeros(1, 1, 1, ctx.shape[1]); mask[..., N:] = bank.bias
        q, k, v = attn.to_q(hidden_states), attn.to_k(ctx), attn.to_v(ctx)
        h, d = attn.heads, q.shape[-1] // attn.heads
        q, k, v = (t.view(B, -1, h, d).transpose(1, 2) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, -1, h * d)
        return attn.to_out[1](attn.to_out[0](o))

    def _fast(self, attn, hidden_states, encoder_hidden_states):
        """The same attention for the speed options. Differences from the path above: only layers that use the bank
        record into it; an entry is (hidden,) or, with bank_kv, (keys, values), so banked tokens are projected once,
        in the frame they come from; entries may be pooled 2x2, and a pooled token then gets +log(4) on its attention
        logit so that it weighs as much as the four tokens it stands for (ToMe's proportional attention)."""
        B, N, _ = hidden_states.shape
        bank, mask = self.bank, None
        q = attn.to_q(hidden_states)
        if encoder_hidden_states is not None:
            k, v = attn.to_k(encoder_hidden_states), attn.to_v(encoder_hidden_states)
        else:
            use = bank.mode != "none" and N <= bank.max_tokens
            extra = [e for e in bank.extra_fast(self.name) if e[0].shape[0] == B] if use else []
            if bank.kv:
                src = bank.strided(hidden_states) if (bank.down > 1 and not use and N >= bank.down_min) else hidden_states
                k, v = attn.to_k(src), attn.to_v(src)
                if use:
                    bank.new[self.name] = (bank.pooled(k), bank.pooled(v))
                if extra:
                    k = torch.cat([k] + [e[0] for e in extra], dim=1)
                    v = torch.cat([v] + [e[1] for e in extra], dim=1)
            else:
                if use:
                    bank.new[self.name] = (bank.pooled(hidden_states),)
                if extra:
                    ctx = torch.cat([hidden_states] + [e[0] for e in extra], dim=1)
                elif bank.down > 1 and not use and N >= bank.down_min:
                    ctx = bank.strided(hidden_states)       # attn_down: full-resolution queries, a quarter of the keys
                else:
                    ctx = hidden_states
                k, v = attn.to_k(ctx), attn.to_v(ctx)
            # In a compiled pass the bias comes as a tensor and the mask is always built: reading the float there would
            # make torch.compile build a new graph for every new value of the slider.
            bt = bank.bias_t
            if extra and (bt is not None or bank.bias != 0.0 or any(e[0].shape[1] < N for e in extra)):
                parts = [hidden_states.new_zeros(N)]
                for e in extra:
                    n = e[0].shape[1]
                    add = math.log(N / n) if n < N else 0.0
                    parts.append(bt.to(hidden_states.dtype).expand(n) + add if bt is not None else hidden_states.new_full((n,), bank.bias + add))
                mask = torch.cat(parts).view(1, 1, 1, -1)
        h, d = attn.heads, q.shape[-1] // attn.heads
        q, k, v = (t.view(B, -1, h, d).transpose(1, 2) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, -1, h * d)
        return attn.to_out[1](attn.to_out[0](o))


class PromptEncoder:
    """Prompt text -> [1,77,D] text embedding, with emphasis marks (see emphasis.py) and a cache.

    A weighted token is moved along the line from the empty prompt's embedding through its own:
    out = E0 + w * (E - E0), compel's formula. It costs no extra encoder pass: E0 is encoded once. Rows with weight 1
    (and the start, end and padding rows) are copied untouched, and a prompt without marks takes the plain path, so it
    gives the same tensor as before emphasis existed.
    """

    def __init__(self, tok, text, device, dtype, size: int = 64):
        self.tok, self.text, self.device, self.dtype, self.size = tok, text, device, dtype, size
        self.cache: OrderedDict = OrderedDict()
        self._empty = None
        self.passes = 0                 # encoder passes run (for tests: cached texts must not add any)

    def _run(self, ids: torch.Tensor) -> torch.Tensor:
        self.passes += 1
        return self.text(ids.to(self.device))[0].to(self.dtype)

    def _plain(self, text: str):
        ids = self.tok(text, padding="max_length", max_length=self.tok.model_max_length, truncation=True, return_tensors="pt").input_ids
        row = ids[0].tolist()
        # Count up to the end token. Counting non-pad ids is wrong here: sd-turbo pads with "!" (id 0).
        n = row.index(self.tok.eos_token_id, 1) + 1 if self.tok.eos_token_id in row[1:] else len(row)
        return self._run(ids), n

    @torch.no_grad()
    def __call__(self, prompt: str, up: float = 1.1, down: float = 0.9):
        """-> (embedding, number of tokens with start and end)."""
        key = (prompt, up, down)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        pieces = parse_emphasis(prompt, up, down)
        if not has_emphasis(pieces):
            # Marks that add up to weight 1 ("(cat:1.0)", emph_up 1) and escapes ("c\+\+") must still leave the text.
            # A prompt the parser did not touch goes to the tokenizer exactly as typed.
            plain = plain_text(pieces)
            res = self._plain(plain if plain != " ".join(prompt.split()) else prompt)
        else:
            L, ids, ws = self.tok.model_max_length, [], []
            for text, w in pieces:      # piece by piece, so each token's weight is known without character offsets
                f = self.tok(text, add_special_tokens=False).input_ids
                ids += f; ws += [w] * len(f)
            ids, ws = ids[:L - 2], ws[:L - 2]
            n = len(ids)
            full = [self.tok.bos_token_id] + ids + [self.tok.eos_token_id] + [self.tok.pad_token_id] * (L - 2 - n)
            e = self._run(torch.tensor([full], dtype=torch.long))
            if self._empty is None:
                self._empty = self._plain("")[0]
            # Measured on one-step SD-Turbo (T4, 25 Dec): up to about 1.5 nothing visible changes, around 1.7 the word
            # clearly takes over, above about 2 the picture breaks. So weights are capped at 1.7.
            ws = [min(x, 1.7) for x in ws]
            w = torch.tensor([1.0] + ws + [1.0] * (L - 1 - n), dtype=torch.float32, device=e.device).view(1, L, 1)
            e0 = self._empty.float()
            mixed = (e0 + w * (e.float() - e0)).to(e.dtype)
            res = torch.where(w != 1.0, mixed, e), n + 2     # where(): unweighted rows stay bit-exact
        self.cache[key] = res
        while len(self.cache) > self.size:
            self.cache.popitem(last=False)
        return res


class SDTurboStream:
    def __init__(self, config: SDConfig | None = None, device: str | None = None, model: str = "stabilityai/sd-turbo",
                 controlnet: str = "thibaud/controlnet-sd21-depth-diffusers", taesd: str = "madebyollin/taesd",
                 depth_model: str | None = "depth-anything/Depth-Anything-V2-Small-hf"):
        from diffusers import AutoencoderTiny, ControlNetModel, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        cfg = config or SDConfig()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        device = torch.device(device)
        dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
        kw = dict(torch_dtype=dtype)
        try:
            unet = UNet2DConditionModel.from_pretrained(model, subfolder="unet", variant="fp16", **kw)
        except Exception:
            unet = UNet2DConditionModel.from_pretrained(model, subfolder="unet", **kw)
        unet = unet.to(device).eval()
        tok = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer")
        try:
            text = CLIPTextModel.from_pretrained(model, subfolder="text_encoder", variant="fp16", **kw)
        except Exception:
            text = CLIPTextModel.from_pretrained(model, subfolder="text_encoder", **kw)
        text = text.to(device).eval()
        vae = AutoencoderTiny.from_pretrained(taesd, **kw).to(device).eval()
        cn = ControlNetModel.from_pretrained(controlnet, **kw).to(device).eval() if controlnet else None
        import json
        from huggingface_hub import hf_hub_download
        sc = json.load(open(hf_hub_download(model, "scheduler/scheduler_config.json")))
        pred = sc.get("prediction_type", "epsilon")
        betas = torch.linspace(sc["beta_start"] ** 0.5, sc["beta_end"] ** 0.5, sc["num_train_timesteps"]) ** 2 \
            if sc.get("beta_schedule") == "scaled_linear" else torch.linspace(sc["beta_start"], sc["beta_end"], sc["num_train_timesteps"])
        depth = None
        if depth_model and controlnet:
            from .depth import DepthEstimator
            depth = DepthEstimator(device, dtype, depth_model, cfg.depth_ema)
        self._setup(cfg, device, dtype, unet, cn, vae, tok, text, depth, torch.cumprod(1 - betas, 0), pred)

    @classmethod
    def from_parts(cls, config, device, dtype, unet, cn, vae, tok, text, depth, acp, pred="epsilon"):
        """An engine from models that are already built (tests use tiny random ones). Nothing is downloaded."""
        self = cls.__new__(cls)
        self._setup(config or SDConfig(), torch.device(device), dtype, unet, cn, vae, tok, text, depth, acp, pred)
        return self

    def _setup(self, cfg, device, dtype, unet, cn, vae, tok, text, depth, acp, pred):
        self.cfg, self.device, self.dtype = cfg, device, dtype
        self.unet, self.cn, self.vae, self.tok, self.text, self.depth = unet, cn, vae, tok, text, depth
        self.acp, self.pred = acp.to(device), pred
        self.bank = _Bank()
        procs = {}
        for name, p in self.unet.attn_processors.items():
            procs[name] = BankAttnProcessor(self.bank, name) if name.endswith("attn1.processor") else p
        self.unet.set_attn_processor(procs)
        self.lora_meta, self.prompt, self._emb = {}, "", None
        self.encode = PromptEncoder(self.tok, self.text, self.device, self.dtype)
        self._mod: dict = {}            # live modulation (apply_mod); survives reset()
        self._mix_key, self._mix_emb = None, None
        self.last_control = None        # the depth map the last pass used, [1,3,H,W] in 0..1 (the page can show it)
        self._compiled: dict = {}       # torch.compile'd callables, by (name, mode)
        self._compile_failed = False
        self._nhwc = False              # whether the conv nets are in channels_last now
        self._bank_sig = None
        self._cw, self._blur_px, self._start_px = None, 0.0, 0.0     # control softness in force: residual weights (None = all 1), blurs
        self._half_hw = None            # control_half: the full latent size the residuals are enlarged to
        self._upnet, self._upnet_path, self._dis = None, None, None
        self._speed_preset = cfg.preset if cfg.preset in LIVE_PRESETS else ""     # the preset last chosen (live switching)
        self._warm: set = set()         # option sets whose compiled graphs exist (see _graph_sig)
        u = self.unet                   # deep_every needs the plain SD layout (no class or added embeddings)
        self._deep_ok = bool(
            hasattr(u, "get_time_embed") and len(getattr(u, "down_blocks", ())) >= 2 and getattr(u, "mid_block", None) is not None
            and getattr(u, "class_embedding", None) is None and getattr(u, "encoder_hid_proj", None) is None
            and getattr(u, "time_embed_act", None) is None and getattr(getattr(u, "config", None), "addition_embed_type", None) is None)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.bank.clear()
        self.n_latents = 0
        self.gen = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        self._noise_fixed = None
        self._prev_out = None
        self._drange = None
        if getattr(self, "depth", None) is not None:
            self.depth.reset()
        # speed options
        self._res, self._res_n = None, -1           # ControlNet residuals (unscaled) and the frame they are from
        self._cond, self._cond_n = None, -1         # the held depth map and its frame
        self._skip_ref, self._skip_img, self._skip_emb, self._skip_key, self._skip_run = None, None, None, None, 0
        # second set
        self._deep, self._deep_n = None, -1         # inner UNet features of the last full pass (deep_every)
        self._key = None                            # the last painted frame, for warping (key_every)
        self._roi = None                            # the cached picture and the camera frame it shows (roi)
        self._guide_d = None                        # the supplied depth map at full size (upscale_guide "depth")

    @property
    def layer_ids(self):
        return []

    @property
    def tokens_per_frame(self):
        return (self.cfg.width // 8) * (self.cfg.height // 8)

    def frames_needed(self) -> int:
        return 1

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

    @torch.no_grad()
    def set_prompt(self, prompt: str, negative_prompt: str = ""):
        """The prompt may carry emphasis marks (red++, +++red, (wet street)-); self.prompt keeps the text as typed."""
        self.prompt = prompt
        self._emb, n = self.encode(prompt, self.cfg.emph_up, self.cfg.emph_down)
        self._text = (None, None, n)

    def apply_mod(self, mod: dict):
        """Live modulation for the next passes, without a reset. `mod` is the whole current state; {} removes it.
        strength, control_scale, control_soft: used in place of the config values. suffix: text added after the prompt.
        prompt_b, mix: the embedding is lerp(E(prompt + suffix), E(prompt_b + suffix), mix)."""
        m = {}
        for k, (lo, hi) in (("strength", (0.0, 1.0)), ("control_scale", (0.0, 2.0)), ("mix", (0.0, 1.0)), ("control_soft", (0.0, 1.0))):
            v = mod.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                m[k] = min(max(float(v), lo), hi)
        for k in ("prompt_b", "suffix"):
            if isinstance(mod.get(k), str) and mod[k].strip():
                m[k] = mod[k].strip()
        self._mod = m

    @torch.no_grad()
    def _cond_emb(self):
        """The text embedding for this pass. Texts are cached, so a moving `mix` costs one lerp and no encoder pass."""
        m = self._mod
        suffix, b = m.get("suffix", ""), m.get("prompt_b", "")
        mix = m.get("mix", 0.0) if b else 0.0
        if not suffix and mix <= 0:
            return self._emb
        up, down = self.cfg.emph_up, self.cfg.emph_down
        key = (self.prompt, b if mix > 0 else "", suffix, mix, up, down)
        if key != self._mix_key:
            join = lambda p: f"{p}, {suffix}".strip(", ") if suffix else p
            e = self.encode(join(b), up, down)[0] if mix >= 1 else self.encode(join(self.prompt), up, down)[0]
            if 0 < mix < 1:
                eb = self.encode(join(b), up, down)[0]
                e = (e.float() + mix * (eb.float() - e.float())).to(e.dtype)
            self._mix_key, self._mix_emb = key, e
        return self._mix_emb

    # ------------------------------------------------------------------ one frame
    def _noise(self, shape):
        if self.cfg.noise == "fixed":
            if self._noise_fixed is None or self._noise_fixed.shape != tuple(shape):
                self._noise_fixed = torch.randn(shape, generator=self.gen).to(self.device, self.dtype)
            return self._noise_fixed
        return torch.randn(shape, generator=self.gen).to(self.device, self.dtype)

    # ------------------------------------------------------------------ speed options
    def _compile_mode(self) -> str:
        """The torch.compile mode in force, or "". Not on MPS (untested there), and not after a failed compile."""
        if not self.cfg.compile or self._compile_failed or self.device.type == "mps":
            return ""
        return self.cfg.compile

    def _call(self, name: str, fn, *args):
        """fn(*args), through torch.compile when cfg.compile is set. A failure falls back to the plain call for good."""
        mode = self._compile_mode()
        if not mode:
            return fn(*args)
        key = (name, mode)
        try:
            if key not in self._compiled:
                kw = {} if mode == "default" else ({"backend": mode[8:]} if mode.startswith("backend:") else {"mode": mode})
                # Fixed shapes only. Without this, the second size a graph meets (a live switch of gen_scale) would
                # be compiled as one graph for any size, which is slower and has never been run here.
                kw["dynamic"] = False
                if mode.startswith("backend:") and "tensorrt" in mode:
                    # NVIDIA's TensorRT as a torch.compile backend ("backend:torch_tensorrt", pip install torch-tensorrt).
                    # Never run in this project: if anything in it fails, the except below goes back to plain PyTorch.
                    import torch_tensorrt  # noqa: F401  (importing it registers the backend)
                    kw["options"] = {"enabled_precisions": {torch.float16, torch.float32}, "truncate_double": True, "min_block_size": 8}
                # Every paint size and memory layout is its own fixed-shape graph of the same function. torch keeps 8
                # per function by default and past that runs the function uncompiled without raising, so raise the limit.
                dyn = getattr(torch, "_dynamo", None)
                for lim in ("recompile_limit", "cache_size_limit"):
                    if dyn is not None and hasattr(dyn.config, lim):
                        setattr(dyn.config, lim, max(int(getattr(dyn.config, lim)), 64))
                        break
                self._compiled[key] = torch.compile(fn, **kw)
            out = self._compiled[key](*args)
        except Exception as e:      # noqa: BLE001 - whatever the compiler raised, the stream should go on
            print(f"sd_engine: torch.compile ({mode}) failed in {name}, running uncompiled from here: {type(e).__name__}: {e}", flush=True)
            self._compile_failed = True
            return fn(*args)
        # With CUDA graphs the outputs live in memory that the next run overwrites; the bank and reused residuals
        # outlive the run, so they are copied out.
        return _clone(out) if mode in ("reduce-overhead", "max-autotune") else out

    def _enc_fn(self, img):
        return self.vae.encode(img).latents

    def _dec_fn(self, z):
        return self.vae.decode(z).sample

    def _res_sizes(self, H: int, W: int):
        """Spatial sizes of the ControlNet's down residuals and of its mid residual (last) for an H x W latent."""
        cur, sizes = (H, W), [(H, W)]
        for blk in self.cn.down_blocks:
            sizes += [cur] * len(blk.resnets)
            if getattr(blk, "downsamplers", None):
                cur = ((cur[0] - 1) // 2 + 1, (cur[1] - 1) // 2 + 1)
                sizes.append(cur)
        return sizes + [cur]

    def _cn_fn(self, x, tt, emb, cond):
        """ControlNet residuals at scale 1 (the caller multiplies by control_scale, so reused ones follow the slider).
        control_half: x is the half-size latent the caller made (see _half_latent) and self._half_hw the full latent
        size; the map is halved to match and the residuals are enlarged to the sizes the UNet expects."""
        if self._half_hw is None:
            down, mid = self.cn(x, tt, encoder_hidden_states=emb, controlnet_cond=cond, conditioning_scale=1.0, return_dict=False)
            return list(down), mid
        H, W = self._half_hw
        f = cond.shape[-1] // W
        cs = F.interpolate(cond, size=(x.shape[-2] * f, x.shape[-1] * f), mode="bilinear")
        down, mid = self.cn(x, tt, encoder_hidden_states=emb, controlnet_cond=cs, conditioning_scale=1.0, return_dict=False)
        sizes = self._res_sizes(H, W)
        return [F.interpolate(d, size=sz, mode="bilinear") for d, sz in zip(down, sizes[:-1])], F.interpolate(mid, size=sizes[-1], mode="bilinear")

    @staticmethod
    def _half_latent(x0, eps, a):
        """The noisy latent at half size for control_half. The clean part is averaged 2x2, so it lines up with the
        halved depth map and with the enlarged residuals; the noise is every other sample, so its level stays what
        the timestep says. (Until 31 Dec 2026 the noisy latent itself was taken at every other sample: the same noise
        level, but the picture part aliased and sat half a latent, 4 pixels, up and left of the map.)"""
        if x0.shape[-2] % 2 or x0.shape[-1] % 2:
            return (a.sqrt() * x0 + (1 - a).sqrt() * eps)[..., ::2, ::2]
        return a.sqrt() * F.avg_pool2d(x0, 2) + (1 - a).sqrt() * eps[..., ::2, ::2]

    @staticmethod
    def _scaled(res, scale):
        """ControlNet residuals times the control scale: one number, or one per residual with the mid block's last."""
        if scale.dim() == 0:
            return [d * scale for d in res[0]], res[1] * scale
        return [d * scale[i] for i, d in enumerate(res[0])], res[1] * scale[-1]

    def _unet_fn(self, x, tt, emb, scale, bias, res, anchor, prev):
        """One UNet pass with the bank passed in and its new entries passed out, so the whole thing is one function of
        tensors with fixed shapes (what torch.compile wants)."""
        bank = self.bank
        bank.anchor, bank.prev, bank.new, bank.bias_t = anchor, prev, {}, bias
        kw = {}
        if res is not None:
            down, mid = self._scaled(res, scale)
            kw = dict(down_block_additional_residuals=down, mid_block_additional_residual=mid)
        out = self.unet(x, tt, encoder_hidden_states=emb, **kw).sample
        return out, bank.new

    def _unet2_fn(self, x, tt, emb, scale, bias, res, anchor, prev, deep):
        """The UNet pass for deep_every, written out block by block (the same arithmetic as unet(...) for the plain SD
        layout; tests/test_sd_speed.py checks it). deep None: a full pass, which also returns the input of the last
        up block. deep given: only conv_in, the first down block, the last up block and conv_out run, on that input."""
        bank, u = self.bank, self.unet
        bank.anchor, bank.prev, bank.new, bank.bias_t = anchor, prev, {}, bias
        temb = u.time_embedding(u.get_time_embed(sample=x, timestep=tt), None)
        h = u.conv_in(x)
        skips = (h,)
        for blk in (u.down_blocks if deep is None else u.down_blocks[:1]):
            if getattr(blk, "has_cross_attention", False):
                h, r = blk(hidden_states=h, temb=temb, encoder_hidden_states=emb)
            else:
                h, r = blk(hidden_states=h, temb=temb)
            skips += tuple(r)
        if res is not None:
            down, mid = self._scaled(res, scale)
            skips = tuple(sk + d for sk, d in zip(skips, down))       # a shallow pass has, and uses, only the first few
        if deep is None:
            if getattr(u.mid_block, "has_cross_attention", False):
                h = u.mid_block(h, temb, encoder_hidden_states=emb)
            else:
                h = u.mid_block(h, temb)
            if res is not None:
                h = h + mid
            for blk in u.up_blocks[:-1]:
                n = len(blk.resnets)
                rs, skips = skips[-n:], skips[:-n]
                kw = dict(hidden_states=h, temb=temb, res_hidden_states_tuple=rs, upsample_size=skips[-1].shape[2:])
                if getattr(blk, "has_cross_attention", False):
                    kw["encoder_hidden_states"] = emb
                h = blk(**kw)
            deep = h
        last = u.up_blocks[-1]
        kw = dict(hidden_states=deep, temb=temb, res_hidden_states_tuple=skips[:len(last.resnets)])
        if getattr(last, "has_cross_attention", False):
            kw["encoder_hidden_states"] = emb
        h = last(**kw)
        if u.conv_norm_out is not None:
            h = u.conv_act(u.conv_norm_out(h))
        return u.conv_out(h), bank.new, deep

    def _control_weights(self, soft: float):
        """Per-residual weights for the control softness options, or None when every weight is 1 (the plain engine).
        Down residuals from finest to coarsest, then the mid block."""
        cfg = self.cfg
        fine = min(max(min(cfg.control_fine, (1.0 - soft) ** 2), 0.0), 1.0)
        blocks = cfg.control_blocks or "all"
        if self.cn is None or (fine >= 1.0 and blocks == "all"):
            return None
        sizes = self._res_sizes(64, 64)
        n = len(sizes) - 1
        w = [fine ** ((n - i) / n) for i in range(n)] + [1.0]         # fine 0.1: torch.logspace(-1, 0, n + 1), guess_mode
        if blocks == "down":
            w[-1] = 0.0
        elif blocks == "mid":
            w[:n] = [0.0] * n
        elif blocks == "coarse":
            w = [0.0 if sizes[i][0] > 16 and i < n else w[i] for i in range(n + 1)]
        elif blocks != "all":
            raise ValueError(f"control_blocks {blocks!r}: use '', 'down', 'mid' or 'coarse'")
        return w

    def _prepare(self, cfg) -> bool:
        """Apply channels_last and the bank's layout. -> whether the denoising passes take the fast path."""
        nhwc = bool(cfg.channels_last) and self.device.type != "mps"
        if nhwc != self._nhwc:
            fmt = torch.channels_last if nhwc else torch.contiguous_format
            for m in (self.unet, self.cn, self.vae):
                if isinstance(m, torch.nn.Module):
                    m.to(memory_format=fmt)
            self._nhwc = nhwc
        mode = self._compile_mode()
        fast = bool(mode) or cfg.bank_fill or cfg.bank_kv or cfg.bank_pool > 1 or cfg.control_every > 1 or cfg.control_half
        fast = fast or cfg.attn_down > 1 or cfg.deep_every > 1
        # Control softness (self._cw) does not choose the path: it can change live, and a change of path clears the bank.
        fill = fast and (cfg.bank_fill or bool(mode)) and cfg.bank != "none"
        sig = (fast, cfg.bank_kv, cfg.bank_pool, fill) + ((cfg.width, cfg.height) if fast else ())
        if cfg.bank_pick or cfg.gen_scale < 1:
            sig += (bool(cfg.bank_pick), self._gen_hw(cfg.height, cfg.width))
        if sig != self._bank_sig:
            if self._bank_sig is not None:          # the options changed mid-stream: banked entries have the wrong layout
                self.bank.clear(); self._res = None
            self._bank_sig = sig
        b = self.bank
        b.fast, b.kv, b.pool, b.dedupe, b.aspect = fast, bool(cfg.bank_kv), int(cfg.bank_pool), not fill, cfg.height / cfg.width
        b.pick, b.down, b.down_min = bool(cfg.bank_pick), int(cfg.attn_down), int(cfg.attn_down_tokens)
        self._fill = fill
        return fast

    def _similar(self, f, emb, key) -> bool:
        """skip_similar: has no 16-pixel block of the frame moved since the last frame that got a pass?"""
        cfg = self.cfg
        thumb = F.avg_pool2d(f[None].float(), max(1, min(f.shape[-2:]) // 32))
        ref = self._skip_ref
        if (ref is not None and self._skip_img is not None and self._skip_run < cfg.skip_max and emb is self._skip_emb
                and key == self._skip_key and ref.shape == thumb.shape and (thumb - ref).abs().amax().item() < cfg.skip_similar):
            self._skip_run += 1
            return True
        self._skip_ref, self._skip_emb, self._skip_key, self._skip_run = thumb, emb, key, 0
        return False

    def _denoise_fast(self, z, eps, ts, emb, cond, control_scale, tm, prime: bool = False, keep: bool = False):
        """The denoising passes for the speed options. -> clean latent. Commits the bank.
        keep: a pass on a crop (roi). It reads the bank and leaves it, the held residuals and the inner features alone."""
        cfg, bank, n = self.cfg, self.bank, self.n_latents
        if self._fill and not prime and not bank.primed and not keep:
            # First frame: one run without the bank only to fill both of its slots, then the real run below sees the
            # same context length as every later frame. Uncompiled (its shapes are used once).
            self._denoise_fast(z, eps, ts, emb, cond, control_scale, tm, prime=True)
        scale = torch.tensor(control_scale, device=self.device, dtype=self.dtype)
        if self._cw is not None:                    # control softness: one weight per residual
            scale = scale * torch.tensor(self._cw, device=self.device, dtype=self.dtype)
        elif cond is not None and self._compile_mode():
            # compiled: always one scale per residual, so that turning softness on later does not change a shape
            scale = scale.expand(len(self._res_sizes(64, 64)))
        self._half_hw = tuple(z.shape[-2:]) if cfg.control_half else None
        deep_on = cfg.deep_every > 1 and self._deep_ok and not prime
        deeps = self._deep
        shallow = (deep_on and not keep and deeps is not None and len(deeps) == len(ts) and n - self._deep_n < cfg.deep_every
                   and deeps[0].shape[0] == z.shape[0] and deeps[0].shape[-2:] == z.shape[-2:])
        new_deeps = []
        # bank_bias goes into a compiled pass as a tensor, like the scale; uncompiled, the bank's float is used as before
        bias = torch.tensor(float(cfg.bank_bias), device=self.device, dtype=self.dtype) if self._compile_mode() and not prime else None
        held = self._res
        reuse = (cond is not None and not prime and not keep and cfg.control_every > 1 and held is not None and len(held) == len(ts)
                 and n - self._res_n < cfg.control_every and held[0][1].shape[0] == z.shape[0]
                 and held[0][0][0].shape[-2:] == z.shape[-2:])
        fresh, x0, new = [], z, {}
        for k, t in enumerate(ts):
            a = self.acp[t]
            x = a.sqrt() * x0 + (1 - a).sqrt() * eps
            tt = torch.tensor([t], device=self.device)
            res = None
            if cond is not None:
                if reuse:
                    res = held[k]
                else:
                    xc = self._half_latent(x0, eps, a) if cfg.control_half else x
                    res = self._cn_fn(xc, tt, emb, cond) if prime else self._call("cn", self._cn_fn, xc, tt, emb, cond)
                    fresh.append(res); tm.control += 1
            if prime:
                out, new = self._unet_fn(x, tt, emb, scale, None, res, {}, {})
            elif shallow:
                out, new, _ = self._call("unet_shallow", self._unet2_fn, x, tt, emb, scale, bias, res, bank.anchor, bank.prev, deeps[k])
                tm.shallow += 1
            elif deep_on:
                out, new, d = self._call("unet_deep", self._unet2_fn, x, tt, emb, scale, bias, res, bank.anchor, bank.prev, None)
                new_deeps.append(d)
            else:
                out, new = self._call("unet", self._unet_fn, x, tt, emb, scale, bias, res, bank.anchor, bank.prev)
            x0 = (x - (1 - a).sqrt() * out) / a.sqrt() if self.pred == "epsilon" else a.sqrt() * x - (1 - a).sqrt() * out
            tm.passes += 1
        bank.bias_t = None
        if keep:
            bank.new = {}
            return x0
        if fresh and not prime:
            self._res, self._res_n = fresh, n
        if new_deeps:
            self._deep, self._deep_n = new_deeps, n
        if shallow:                                 # the inner layers did not run: their banked entries stay as they are
            new = {**bank.prev, **new}
        bank.new = new
        if prime:
            bank.anchor, bank.prev, bank.primed = {}, {}, True
        bank.commit(refresh_anchor=prime or (cfg.anchor_every > 0 and n % cfg.anchor_every == 0))
        return x0

    def compile(self, mode: str = "default", warmup: bool = True):
        """Turn torch.compile on and, with warmup, pay for the compilation now, not on the first camera frame. The
        server's --compile calls this with warmup=False and runs the warm-up itself. Modes: "default",
        "reduce-overhead" (CUDA graphs), "max-autotune"."""
        if type(self).step is not SDTurboStream.step:      # a subclass with its own step (Core ML): nothing here to compile
            return
        self.cfg.compile = mode
        if warmup:
            self.warmup()

    @torch.no_grad()
    def warmup(self, frames: int = 3):
        """Run a few random frames through step() so that everything is compiled and cached, then reset."""
        cfg, emb = self.cfg, self._emb
        if emb is None:
            self._emb = self.encode("")[0]
        g = torch.Generator().manual_seed(0)
        f = None
        # Key frames off for the warm-up: with them on, the in-between frames are moved, not painted, so the shallow
        # UNet pass (deep_every) and the crop pass (roi) would never run here and would compile later, inside the
        # stream, when key frames are switched off. Moving a frame is not compiled, so nothing is lost.
        key_every, cfg.key_every = cfg.key_every, 1
        try:
            for i in range(max(frames, cfg.control_every + 1, cfg.deep_every + 1)):
                if i == 1 and cfg.roi > 0:      # the same frame with one corner changed: a pass on a crop, so that is compiled too
                    f = f.clone(); f[..., :32, :32] = 1 - f[..., :32, :32]
                else:
                    f = torch.rand(1, 3, cfg.height, cfg.width, generator=g)
                self.step(f, torch.rand(1, 1, cfg.height, cfg.width, generator=g) if self.depth is None else None)
        finally:
            cfg.key_every = key_every
        self._emb = emb
        self._warm.add(self._graph_sig())
        self.reset()

    # ------------------------------------------------------------------ live switching
    def _graph_sig(self):
        """Everything that decides the shapes and the layers of the compiled passes. Two option sets with the same
        signature run the same graphs; key_every, control_every and control_soft are not in it (no new graph)."""
        c = self.cfg
        return (c.width, c.height, self._gen_hw(c.height, c.width), c.upscale == "latent", c.bank != "none", c.bank_kv, c.bank_pool,
                c.bank_pick, c.attn_down, c.deep_every > 1, c.roi, c.control_half, c.channels_last, c.control)

    def speed_info(self) -> dict:
        """For the server's hello and config answers: which presets and options this engine can switch while it
        streams, and where they stand. A backend with its own step() (Core ML: fixed compiled graphs) has none."""
        own_step = type(self).step is not SDTurboStream.step
        d = {"backend": getattr(self, "backend", "torch"), "memory": bool(getattr(self, "memory_available", True))}
        if own_step:
            return d | {"presets": {}, "options": {}, "preset": "", "modified": False, "state": {}, "compile": ""}
        return d | speed_view(self.cfg, self._speed_preset) | {"compile": self._compile_mode()}

    def set_speed(self, want: dict) -> dict:
        """Change the preset and the single speed options between two frames (clean_speed says what is taken).
        If anything but control_soft changed, the stream starts afresh: the feature bank, the held ControlNet
        residuals and depth map, the inner UNet features, the key frame, the cached picture and the fixed noise are
        dropped (reset()), so the next frame is painted as the first frame of a stream with the new options. The
        models stay loaded. -> {"changed", "reset", "compile"}; compile says that torch.compile is on and this call
        chose an option set that has not been warmed up yet, so the next pass (or warmup(), which the server calls and
        times) compiles."""
        if type(self).step is not SDTurboStream.step:
            return {"changed": False, "reset": False, "compile": False}
        cfg = self.cfg
        before, soft, sig0 = tuple(getattr(cfg, k) for k in _STRUCT), cfg.control_soft, self._graph_sig()
        want = apply_speed(cfg, want)
        if want.get("preset"):
            self._speed_preset = want["preset"]
        reset = tuple(getattr(cfg, k) for k in _STRUCT) != before
        if reset:
            self.reset()
        return {"changed": reset or cfg.control_soft != soft, "reset": reset,
                # only when this call changed the graphs: a size or memory change made through the ordinary config
                # message compiles in the stream as before, and must not make a later softness change start a warm-up
                "compile": bool(self._compile_mode()) and self._graph_sig() != sig0 and self._graph_sig() not in self._warm}

    # ------------------------------------------------------------------ second set: one painted picture
    def _gen_hw(self, H: int, W: int):
        """The size the model works at for an H x W picture (gen_scale), a multiple of 16 pixels."""
        g = self.cfg.gen_scale
        if g >= 1 or g <= 0:
            return H, W
        return max(16, int(round(H * g / 16)) * 16), max(16, int(round(W * g / 16)) * 16)

    def _cond_for(self, f, d, size, tm):
        """The control map [1,3,h,w] for a frame: the supplied depth d stretched to the full range, or an estimate
        from the frame f, or the held map (control_every, depth_every); then blurred if control softness asks."""
        cfg, n = self.cfg, self.n_latents
        # frames on which the ControlNet does not run (control_every) need no new depth map either
        held = self._cond if self._cond is not None and self._cond.shape[-2:] == size else None
        hold = held is not None and (
            (cfg.control_every > 1 and self._res is not None and n - self._res_n < cfg.control_every)
            or (cfg.depth_every > 1 and n - self._cond_n < cfg.depth_every))
        self._guide_d = None
        if d is not None:
            d = d.to(self.device).float()
            d = d.expand(3, -1, -1)[None] if d.shape[0] == 1 else d[None]
            lo, hi = d.amin().item(), d.amax().item()      # stretch supplied depth to the full range, smoothly
            if self._drange is not None and cfg.depth_ema > 0:
                lo, hi = cfg.depth_ema * self._drange[0] + (1 - cfg.depth_ema) * lo, cfg.depth_ema * self._drange[1] + (1 - cfg.depth_ema) * hi
            self._drange = (lo, hi)
            dn = ((d - lo) / max(hi - lo, 1e-6)).clamp(0, 1)
            if tuple(dn.shape[-2:]) != tuple(size) and cfg.upscale_guide == "depth":
                self._guide_d = dn
            shrink = dn.shape[-1] > size[1] and self.device.type != "mps"
            cond = F.interpolate(dn, size=size, mode="bilinear", antialias=shrink)
        elif hold:
            cond = held
        else:
            self.depth.ema = cfg.depth_ema
            self.depth.size = cfg.depth_size
            cond = self.depth(f); tm.depth += 1
            if tm.report:
                self._cond, self._cond_n = cond, n
        cond = cond.to(self.dtype)
        if cfg.control_grow > 0:
            r = max(1, int(round(cfg.control_grow * size[1] / 512.0)))
            cond = F.max_pool2d(cond.float(), 2 * r + 1, 1, r).to(self.dtype)
        if self._blur_px > 0:
            cond = blur_map(cond.float(), self._blur_px * size[1] / 512.0).to(self.dtype)
        return cond

    def _paint(self, f, d, P, tm, crop=None):
        """One picture through the model: f [3,H,W] on the device (the frame, or a crop of it) -> [3,H,W].
        crop: (control map, noise) for a crop, both already cut to it; such a pass leaves all stream state alone."""
        cfg = self.cfg
        H, W = f.shape[-2:]
        gh, gw = self._gen_hw(H, W)
        small, full = (gh, gw) != (H, W), f
        self._sync(); t0 = time.perf_counter()
        if small:           # paint small: everything up to the decoder works on fewer pixels
            f = F.interpolate(f[None].float(), size=(gh, gw), mode="bilinear", antialias=self.device.type != "mps")[0]
        fe = f if self._start_px <= 0 else blur_map(f[None].float(), self._start_px * gw / 512.0)[0]
        if P.mode:
            z = self._call("enc", self._enc_fn, (fe[None] * 2 - 1).to(self.dtype))
        else:
            z = self.vae.encode((fe[None] * 2 - 1).to(self.dtype)).latents
        cond = None
        if self.cn is not None and cfg.control != "none" and P.control_scale > 0:
            cond = crop[0] if crop is not None else self._cond_for(f, d, (gh, gw), tm)
        if crop is None:
            self.last_control = cond
        self._sync(); t1 = time.perf_counter(); tm.encode += t1 - t0
        if cfg.feedback > 0 and self._prev_out is not None and crop is None and self._prev_out.shape == z.shape:
            z = (1 - cfg.feedback) * z + cfg.feedback * self._prev_out
        eps = crop[1] if crop is not None else self._noise(z.shape)
        ts = [int(round(999 * P.strength * (1 - k / cfg.steps))) for k in range(cfg.steps)]
        x0 = z
        self.bank.aspect = z.shape[-2] / z.shape[-1]
        if P.fast:
            x0 = self._denoise_fast(z, eps, ts, P.emb, cond, P.control_scale, tm, keep=crop is not None)
        else:
            for k, t in enumerate(ts):
                a = self.acp[t]
                x = a.sqrt() * x0 + (1 - a).sqrt() * eps
                tt = torch.tensor([t], device=self.device)
                self.bank.record = k == len(ts) - 1 and crop is None
                extra = {}
                if cond is not None:
                    down, mid = self.cn(x, tt, encoder_hidden_states=P.emb, controlnet_cond=cond, conditioning_scale=P.control_scale,
                                        return_dict=False)
                    if self._cw is not None:        # control softness: one weight per residual, the mid block's last
                        down, mid = [r * w for r, w in zip(down, self._cw)], mid * self._cw[-1]
                    extra = dict(down_block_additional_residuals=down, mid_block_additional_residual=mid)
                    tm.control += 1
                out = self.unet(x, tt, encoder_hidden_states=P.emb, **extra).sample
                x0 = (x - (1 - a).sqrt() * out) / a.sqrt() if self.pred == "epsilon" else a.sqrt() * x - (1 - a).sqrt() * out
                tm.passes += 1
            if crop is None:
                self.bank.commit(refresh_anchor=cfg.anchor_every > 0 and self.n_latents % cfg.anchor_every == 0)
            else:
                self.bank.new, self.bank.record = {}, True
        if crop is None:
            self._prev_out = x0
        self._sync(); t2 = time.perf_counter(); tm.denoise += t2 - t1
        zz = x0
        if small and cfg.upscale == "latent":       # enlarge the latent, let the decoder draw the detail
            k = max(1, gh // z.shape[-2])
            zz = F.interpolate(x0.float(), size=(H // k, W // k), mode="bilinear").to(x0.dtype)
        if P.mode:
            img = (self._call("dec", self._dec_fn, zz).float() / 2 + 0.5).clamp(0, 1)[0]
        else:
            img = (self.vae.decode(zz).sample.float() / 2 + 0.5).clamp(0, 1)[0]
        if img.shape[-2:] != (H, W):
            img = self._upscale(img, full)
        if cfg.sharpen > 0:
            img = (img + cfg.sharpen * (img - F.avg_pool2d(img[None], 3, 1, 1, count_include_pad=False)[0])).clamp(0, 1)
        self._sync(); tm.decode += time.perf_counter() - t2
        return img

    def _upscale(self, img, full):
        """The small painted picture img [3,h,w] at the size of the frame full [3,H,W] (see SDConfig.upscale)."""
        cfg = self.cfg
        H, W = full.shape[-2:]
        mode = cfg.upscale or "bilinear"
        if mode not in ("bilinear", CUBIC, "latent", "guided", "model"):
            raise ValueError(f"upscale {cfg.upscale!r}: use bilinear, bicubic, latent, guided or model")
        mps = self.device.type == "mps"
        if mode == "model":
            net = self._upscaler()
            if net is not None:
                y = net(img[None].to(self.dtype)).float()
                if y.shape[-2:] != (H, W):
                    y = F.interpolate(y, size=(H, W), mode="bilinear", antialias=y.shape[-1] > W and not mps)
                return y.clamp(0, 1)[0]
        if mode in (CUBIC, "model") and not mps:
            return F.interpolate(img[None], size=(H, W), mode=CUBIC, align_corners=False).clamp(0, 1)[0]
        up = F.interpolate(img[None], size=(H, W), mode="bilinear")[0]
        if mode != "guided":
            return up
        # Guided: add back the fine detail the guide lost when it was made small, times a local gain per colour
        # channel: the slope of painted colour against guide brightness in a small window (the guided filter's "a").
        # Where the painted picture does not follow the guide the slope is near 0 and nothing is added, so painted
        # texture is never blurred or replaced; where both have the same edge, the edge gets the guide's sharpness.
        g = self._guide_d[0, :1] if (self._guide_d is not None and self._guide_d.shape[-2:] == (H, W)) else _luma(full.float())[None]
        gs = F.interpolate(g[None], size=img.shape[-2:], mode="bilinear", antialias=not mps)
        a, _ = _local_affine(gs[0], img, cfg.upscale_radius, cfg.upscale_eps)
        detail = g - F.interpolate(gs, size=(H, W), mode="bilinear")[0]
        return (up + F.interpolate(a.clamp(-2, 2)[None], size=(H, W), mode="bilinear")[0] * detail).clamp(0, 1)

    def _upscaler(self):
        """The learned upscaler for upscale "model", loaded once; None (and a note) if there is no usable file."""
        path = self.cfg.upscale_model
        if path != self._upnet_path:
            self._upnet_path, self._upnet = path, None
            try:
                self._upnet = load_upscaler(path).to(self.device, self.dtype).eval()
            except Exception as e:      # noqa: BLE001
                print(f"sd_engine: upscale_model {path!r} not usable ({type(e).__name__}: {e}); using bicubic", flush=True)
        return self._upnet

    # ------------------------------------------------------------------ second set: key frames and warping
    def _flow(self, cur, ref):
        """Optical flow [2,H,W] (x, y, in pixels) such that cur(p) looks like ref(p + flow(p)). OpenCV's DIS on the
        CPU, on frames with a short side of cfg.flow_size."""
        import cv2
        cfg = self.cfg
        H, W = cur.shape[-2:]
        k = min(1.0, cfg.flow_size / min(H, W))
        h, w = max(16, int(round(H * k))), max(16, int(round(W * k)))
        g = torch.stack([_luma(cur.float()), _luma(ref.float())])[None]
        if (h, w) != (H, W):
            g = F.interpolate(g, size=(h, w), mode="bilinear", antialias=self.device.type != "mps")
        g = (g[0].clamp(0, 1) * 255).round().byte().cpu().numpy()
        if self._dis is None or self._dis[0] != cfg.flow:
            preset = {"ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST, "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
                      "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM}.get(cfg.flow)
            if preset is None:
                raise ValueError(f"flow {cfg.flow!r}: use ultrafast, fast, medium or none")
            self._dis = (cfg.flow, cv2.DISOpticalFlow_create(preset))
        fl = torch.from_numpy(self._dis[1].calc(g[0], g[1], None)).permute(2, 0, 1).to(self.device)
        if (h, w) != (H, W):
            fl = F.interpolate(fl[None], size=(H, W), mode="bilinear")[0] * torch.tensor([W / w, H / h], device=self.device).view(2, 1, 1)
        return fl

    def _key_store(self, f, img, P):
        """Remember a painted frame for warp_to: the camera frame, the picture, and a local fit picture = a * luma + b."""
        q = 4 if min(f.shape[-2:]) >= 128 else 1
        a, b = _local_affine(F.avg_pool2d(_luma(f.float())[None, None], q)[0], F.avg_pool2d(img[None].float(), q)[0], 3, 1e-3)
        self._key = dict(f=f, img=img, a=a, b=b, n=self.n_latents, emb=P.emb, sig=P.sig)

    @torch.no_grad()
    def warp_to(self, f):
        """The last painted frame moved to where the camera frame f [3,H,W] is now, without a model pass (None if
        there is no painted frame yet). It only reads the stored key frame, so another thread may call it while
        step() runs: that is how a server can show in-between frames at an even pace (docs/SD_SPEED.md).

        Each pixel comes from the painted key frame along the optical flow between the two camera frames. Where the
        key camera frame, moved the same way, does not match f (something new came into view, or the flow is wrong),
        the pixel is instead a * luma(f) + b with the key frame's local colour fit: right shapes, less texture."""
        key, cfg = self._key, self.cfg
        if key is None or key["f"].shape != f.shape:
            return None
        H, W = f.shape[-2:]
        f = f.to(self.device).float()
        I = _luma(f)[None]
        a = F.interpolate(key["a"][None], size=(H, W), mode="bilinear")[0]
        b = F.interpolate(key["b"][None], size=(H, W), mode="bilinear")[0]
        if cfg.flow == "none":
            return (a * I + b).clamp(0, 1).to(key["img"].dtype)
        w = _warp(torch.cat([key["img"].float(), a, b, _luma(key["f"].float())[None]]), self._flow(f, key["f"]))
        err = F.avg_pool2d((w[9:10] - I).abs()[None], 5, 1, 2, count_include_pad=False)[0]
        m = (2 - err / max(cfg.warp_tol, 1e-6)).clamp(0, 1)                     # 1 up to the tolerance, 0 from twice it
        return (m * w[:3] + (1 - m) * (w[3:6] * I + w[6:9])).clamp(0, 1).to(key["img"].dtype)

    # ------------------------------------------------------------------ second set: region of interest
    def _roi_frame(self, f, d, P, tm):
        """roi: repaint only a square around what changed, and put it into the cached picture; a full pass when there
        is no cached picture, when too much changed, when a setting changed, or every roi_refresh frames."""
        cfg, st = self.cfg, self._roi
        H, W = f.shape[-2:]
        r, g = int(cfg.roi), (cfg.gen_scale if 0 < cfg.gen_scale < 1 else 1.0)
        box = None
        t0 = time.perf_counter()
        exact = lambda v: abs(v * g / 16 - round(v * g / 16)) < 1e-6          # the crop must land on whole latents
        if (st is not None and st["emb"] is P.emb and st["sig"] == P.sig and st["ref"].shape == f.shape and st["age"] < cfg.roi_refresh
                and cfg.noise == "fixed" and cfg.feedback <= 0 and r % 64 == 0 and 64 <= r < max(H, W) and r <= min(H, W)
                and H % 64 == 0 and W % 64 == 0 and exact(r) and exact(H) and exact(W)):
            B = 16
            ch = F.avg_pool2d((f.float() - st["ref"].float()).abs().mean(0, keepdim=True)[None], B)[0, 0] > cfg.roi_thresh
            if not bool(ch.any()):                      # nothing changed: the cached picture, no pass
                st["age"] += 1; tm.skips += 1; tm.post += time.perf_counter() - t0
                return st["img"]
            ys, xs = torch.nonzero(ch, as_tuple=True)
            pad = max(int(cfg.roi_pad), int(cfg.roi_feather))
            y0, y1 = max(0, int(ys.min()) * B - pad), min(H, (int(ys.max()) + 1) * B + pad)
            x0, x1 = max(0, int(xs.min()) * B - pad), min(W, (int(xs.max()) + 1) * B + pad)
            snap = next(k for k in (8, 16, 32, 64) if abs(k * g / 8 - round(k * g / 8)) < 1e-6)
            oy, ox = _place(y0, y1, r, H, snap), _place(x0, x1, r, W, snap)
            if oy is not None and ox is not None:
                box = (oy, ox, y0, y1, x0, x1, pad)
        if box is None:
            tm.post += time.perf_counter() - t0
            img = self._paint(f, d, P, tm)
            self._roi = dict(ref=f, img=img, age=0, emb=P.emb, sig=P.sig, z=tuple(self._prev_out.shape))
            return img
        oy, ox, y0, y1, x0, x1, pad = box
        # the control map and the noise of the whole frame, cut to the square: the crop is painted as part of the frame
        GH, GW = self._gen_hw(H, W)
        fg = f if (GH, GW) == (H, W) else F.interpolate(f[None].float(), size=(GH, GW), mode="bilinear", antialias=self.device.type != "mps")[0]
        gy, gx, gr = int(round(oy * g)), int(round(ox * g)), int(round(r * g))
        cond = None
        if self.cn is not None and cfg.control != "none" and P.control_scale > 0:
            cond = self._cond_for(fg, d, (GH, GW), tm)
            self.last_control = cond
            cond = cond[..., gy:gy + gr, gx:gx + gr]
        k = max(1, GH // st["z"][-2])
        eps = self._noise(st["z"])[..., gy // k:(gy + gr) // k, gx // k:(gx + gr) // k]
        tm.post += time.perf_counter() - t0
        part = self._paint(f[:, oy:oy + r, ox:ox + r], None, P, tm, crop=(cond, eps))
        t0 = time.perf_counter()
        # 1 on the changed blocks and most of the padding, fading to 0 over the last roi_feather pixels of it
        fe = max(1, int(cfg.roi_feather))
        yy = torch.arange(oy, oy + r, device=self.device).view(-1, 1).float()
        xx = torch.arange(ox, ox + r, device=self.device).view(1, -1).float()
        cy0, cy1 = (y0 + fe if y0 > 0 else -1e6), (y1 - fe if y1 < H else 1e6)       # no fade at the edge of the frame
        cx0, cx1 = (x0 + fe if x0 > 0 else -1e6), (x1 - fe if x1 < W else 1e6)
        dist = torch.maximum(torch.maximum(cy0 - yy, yy - (cy1 - 1)), torch.maximum(cx0 - xx, xx - (cx1 - 1))).clamp_min(0)
        m = (1 - dist / fe).clamp(0, 1)[None]
        img, ref = st["img"].clone(), st["ref"].clone()
        img[:, oy:oy + r, ox:ox + r] = (st["img"][:, oy:oy + r, ox:ox + r] * (1 - m) + part.to(img.dtype) * m).to(img.dtype)
        ref[:, oy:oy + r, ox:ox + r] = torch.where(m >= 1, f[:, oy:oy + r, ox:ox + r], ref[:, oy:oy + r, ox:ox + r])
        st["img"], st["ref"], st["age"] = img, ref, st["age"] + 1
        tm.rois += 1; tm.post += time.perf_counter() - t0
        return img

    @torch.no_grad()
    def step(self, frames: torch.Tensor, depth: torch.Tensor | None = None):
        """frames [T,3,H,W] in [0,1] (and optional depth [T,1 or 3,H,W] in [0,1], near = bright) -> (frames, Timings)."""
        assert self._emb is not None, "call set_prompt() first"
        cfg, tm = self.cfg, SDTimings()
        self._sync(); t_all = time.perf_counter()
        self.bank.mode, self.bank.max_tokens, self.bank.bias = cfg.bank, cfg.bank_max_tokens, cfg.bank_bias
        strength, control_scale = self._mod.get("strength", cfg.strength), self._mod.get("control_scale", cfg.control_scale)
        soft = min(max(float(self._mod.get("control_soft", cfg.control_soft)), 0.0), 1.0)
        self._cw, self._blur_px = self._control_weights(soft), max(float(cfg.control_blur), 16.0 * soft)
        self._start_px = max(float(cfg.start_blur), 16.0 * soft)
        emb = self._cond_emb()
        fast = self._prepare(cfg)
        mode = self._compile_mode()
        tm.report = any(getattr(cfg, k) != _DEFAULTS[k] for k in SPEED_FIELDS)
        skip = cfg.skip_similar > 0 and cfg.noise == "fixed" and cfg.feedback <= 0
        key = (strength, control_scale, soft, astuple(cfg)) if (skip or cfg.key_every > 1 or cfg.roi > 0) else None
        P = SimpleNamespace(emb=emb, strength=strength, control_scale=control_scale, fast=fast, mode=mode, sig=key)
        if mode in ("reduce-overhead", "max-autotune") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()
        outs = []
        for i in range(frames.shape[0]):
            f = frames[i]
            if f.shape[-2:] != (cfg.height, cfg.width):      # resize on the CPU, before the frame goes to the GPU
                f = F.interpolate(f[None].float().cpu(), size=(cfg.height, cfg.width), mode="bilinear", antialias=True)[0]
            f = f.to(self.device)
            if skip and self._similar(f, emb, key):          # nothing moved: the previous output again, state untouched
                outs.append(self._skip_img); tm.skips += 1; self.n_latents += 1
                continue
            d = depth[i] if depth is not None else None
            k = self._key
            if (cfg.key_every > 1 and k is not None and k["emb"] is emb and k["sig"] == key and k["f"].shape == f.shape
                    and self.n_latents - k["n"] < cfg.key_every):
                t0 = time.perf_counter()                     # an in-between frame: the last painted one, moved
                img = self.warp_to(f)
                self._sync(); tm.warps += 1; tm.post += time.perf_counter() - t0
            else:
                img = self._roi_frame(f, d, P, tm) if cfg.roi > 0 else self._paint(f, d, P, tm)
                if cfg.key_every > 1:
                    self._key_store(f, img, P)
            if skip:
                self._skip_img = img
            outs.append(img); self.n_latents += 1
        self._sync(); tm.total = time.perf_counter() - t_all
        return torch.stack(outs), tm


_DEFAULTS = {f.name: f.default for f in fields(SDConfig)}


def _clone(o):
    if torch.is_tensor(o):
        return o.clone()
    if isinstance(o, dict):
        return {k: _clone(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(_clone(v) for v in o)
    return o


def _luma(x: torch.Tensor) -> torch.Tensor:
    """[3,H,W] -> [H,W]."""
    return 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]


def _box(x: torch.Tensor, r: int) -> torch.Tensor:
    """Mean over a (2r+1) square around each pixel of [C,H,W]; at the border, over the part inside the picture."""
    return F.avg_pool2d(x[None], 2 * r + 1, 1, r, count_include_pad=False)[0]


def _local_affine(g: torch.Tensor, p: torch.Tensor, r: int, eps: float):
    """The guided filter's local linear fit (He, Sun, Tang 2013): per pixel and per channel of p [C,H,W], the a and b
    for which p is about a * g + b in a window of radius r, with g [1,H,W] the guide. Both are smoothed over the
    window, as in the filter. eps keeps a near 0 where the guide is flat."""
    g, p = g.float(), p.float()
    mg, mp = _box(g, r), _box(p, r)
    a = (_box(g * p, r) - mg * mp) / (_box(g * g, r) - mg * mg + eps)
    return _box(a, r), _box(mp - a * mg, r)


def _warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """x [C,H,W] sampled at p + flow(p), bilinear, clamped at the border. Written with gather, which runs everywhere."""
    C, H, W = x.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=x.device, dtype=torch.float32),
                            torch.arange(W, device=x.device, dtype=torch.float32), indexing="ij")
    sx, sy = (xs + flow[0].float()).clamp(0, W - 1), (ys + flow[1].float()).clamp(0, H - 1)
    x0, y0 = sx.floor(), sy.floor()
    wx, wy = (sx - x0)[None], (sy - y0)[None]
    x0, y0 = x0.long(), y0.long()
    x1, y1 = (x0 + 1).clamp_max(W - 1), (y0 + 1).clamp_max(H - 1)
    flat = x.float().reshape(C, H * W)
    take = lambda yy, xx: flat.gather(1, (yy * W + xx).reshape(1, -1).expand(C, -1)).reshape(C, H, W)
    return (take(y0, x0) * (1 - wx) + take(y0, x1) * wx) * (1 - wy) + (take(y1, x0) * (1 - wx) + take(y1, x1) * wx) * wy


def _place(lo: int, hi: int, r: int, size: int, snap: int):
    """Where to put a window of r pixels so that it covers [lo, hi) inside [0, size), on a grid of snap pixels:
    centred on the span if it can be. None if the span does not fit."""
    if hi - lo > r:
        return None
    o = int(round(((lo + hi) / 2 - r / 2) / snap)) * snap
    o = min(max(o, 0), size - r)
    if o > lo:
        o = lo // snap * snap
    if o + r < hi:
        o = -((r - hi) // snap) * snap
    return o if (0 <= o <= size - r and o <= lo and o + r >= hi and o % snap == 0) else None


class SRVGGCompact(torch.nn.Module):
    """Real-ESRGAN's compact upscaler (SRVGGNetCompact, BSD-3-Clause, github.com/xinntao/Real-ESRGAN): a plain stack
    of 3x3 convolutions at the input's size, a pixel shuffle, plus the input enlarged by nearest neighbour. The layer
    names match the released checkpoints (realesr-animevideov3, realesr-general-x4v3 and the community's 2x models)."""

    def __init__(self, num_feat: int = 64, num_conv: int = 16, upscale: int = 2, prelu: bool = True):
        super().__init__()
        act = (lambda: torch.nn.PReLU(num_feat)) if prelu else (lambda: torch.nn.ReLU(inplace=True))
        body = [torch.nn.Conv2d(3, num_feat, 3, 1, 1), act()]
        for _ in range(num_conv):
            body += [torch.nn.Conv2d(num_feat, num_feat, 3, 1, 1), act()]
        body.append(torch.nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
        self.body, self.upscale = torch.nn.ModuleList(body), upscale

    def forward(self, x):
        out = x
        for m in self.body:
            out = m(out)
        return F.pixel_shuffle(out, self.upscale) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


def load_upscaler(path: str) -> SRVGGCompact:
    """An SRVGGCompact from a checkpoint file; its width, depth and scale are read from the weights."""
    if not path:
        raise ValueError("no file given")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("params_ema", "params", "state_dict"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
            break
    last = max(int(k.split(".")[1]) for k in sd if k.startswith("body.") and k.endswith(".weight") and sd[k].dim() == 4)
    feat, out_ch = sd["body.0.weight"].shape[0], sd[f"body.{last}.weight"].shape[0]
    scale = int(round(math.sqrt(out_ch / 3)))
    net = SRVGGCompact(feat, (last - 2) // 2, scale, prelu="body.1.weight" in sd)
    net.load_state_dict(sd)
    return net
