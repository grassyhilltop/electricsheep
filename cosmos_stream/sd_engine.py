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
skip_similar, and the presets "fast" and "faster". None of them has been timed on a GPU or looked at on real weights
yet; bench/sweeps/sd_speed.json has one line per option for bench/sd_bench.py.
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import astuple, dataclass, fields

import torch
import torch.nn.functional as F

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
PRESETS = {
    "fast": dict(channels_last=True, bank_kv=True, bank_pool=2, control_half=True, depth_size=266, skip_similar=0.02),
    "faster": dict(channels_last=True, bank_kv=True, bank_pool=2, control_half=True, depth_size=266, skip_similar=0.02,
                   control_every=2),
}
SPEED_FIELDS = ("compile", "channels_last", "bank_fill", "bank_kv", "bank_pool", "control_every", "control_half",
                "depth_every", "depth_size", "skip_similar")


@dataclass
class SDTimings(Timings):
    skips: int = 0                    # frames answered with the previous output (skip_similar)
    control: int = 0                  # ControlNet passes run
    depth: int = 0                    # depth estimates run
    report: bool = False              # add the three counters to as_ms() (set when a speed option is on)

    def as_ms(self) -> dict:
        d = super().as_ms()
        return d | {"skips": self.skips, "control": self.control, "depth": self.depth} if self.report else d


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
        return F.avg_pool2d(t.transpose(1, 2).reshape(B, C, h, w), p).flatten(2).transpose(1, 2)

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
                k, v = attn.to_k(hidden_states), attn.to_v(hidden_states)
                if use:
                    bank.new[self.name] = (bank.pooled(k), bank.pooled(v))
                if extra:
                    k = torch.cat([k] + [e[0] for e in extra], dim=1)
                    v = torch.cat([v] + [e[1] for e in extra], dim=1)
            else:
                if use:
                    bank.new[self.name] = (bank.pooled(hidden_states),)
                ctx = torch.cat([hidden_states] + [e[0] for e in extra], dim=1) if extra else hidden_states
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
        strength, control_scale: used in place of the config values. suffix: text added after the prompt.
        prompt_b, mix: the embedding is lerp(E(prompt + suffix), E(prompt_b + suffix), mix)."""
        m = {}
        for k, (lo, hi) in (("strength", (0.0, 1.0)), ("control_scale", (0.0, 2.0)), ("mix", (0.0, 1.0))):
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
        """ControlNet residuals at scale 1 (the caller multiplies by control_scale, so reused ones follow the slider)."""
        if not self.cfg.control_half:
            down, mid = self.cn(x, tt, encoder_hidden_states=emb, controlnet_cond=cond, conditioning_scale=1.0, return_dict=False)
            return list(down), mid
        H, W = x.shape[-2:]
        xs = x[..., ::2, ::2]                       # every other latent: keeps the noise level the ControlNet expects
        f = cond.shape[-1] // W
        cs = F.interpolate(cond, size=(xs.shape[-2] * f, xs.shape[-1] * f), mode="bilinear")
        down, mid = self.cn(xs, tt, encoder_hidden_states=emb, controlnet_cond=cs, conditioning_scale=1.0, return_dict=False)
        sizes = self._res_sizes(H, W)
        return [F.interpolate(d, size=sz, mode="bilinear") for d, sz in zip(down, sizes[:-1])], F.interpolate(mid, size=sizes[-1], mode="bilinear")

    def _unet_fn(self, x, tt, emb, scale, bias, res, anchor, prev):
        """One UNet pass with the bank passed in and its new entries passed out, so the whole thing is one function of
        tensors with fixed shapes (what torch.compile wants)."""
        bank = self.bank
        bank.anchor, bank.prev, bank.new, bank.bias_t = anchor, prev, {}, bias
        kw = {}
        if res is not None:
            kw = dict(down_block_additional_residuals=[d * scale for d in res[0]], mid_block_additional_residual=res[1] * scale)
        out = self.unet(x, tt, encoder_hidden_states=emb, **kw).sample
        return out, bank.new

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
        fill = fast and (cfg.bank_fill or bool(mode)) and cfg.bank != "none"
        sig = (fast, cfg.bank_kv, cfg.bank_pool, fill) + ((cfg.width, cfg.height) if fast else ())
        if sig != self._bank_sig:
            if self._bank_sig is not None:          # the options changed mid-stream: banked entries have the wrong layout
                self.bank.clear(); self._res = None
            self._bank_sig = sig
        b = self.bank
        b.fast, b.kv, b.pool, b.dedupe, b.aspect = fast, bool(cfg.bank_kv), int(cfg.bank_pool), not fill, cfg.height / cfg.width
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

    def _denoise_fast(self, z, eps, ts, emb, cond, control_scale, tm, prime: bool = False):
        """The denoising passes for the speed options. -> clean latent. Commits the bank."""
        cfg, bank, n = self.cfg, self.bank, self.n_latents
        if self._fill and not prime and not bank.primed:
            # First frame: one run without the bank only to fill both of its slots, then the real run below sees the
            # same context length as every later frame. Uncompiled (its shapes are used once).
            self._denoise_fast(z, eps, ts, emb, cond, control_scale, tm, prime=True)
        scale = torch.tensor(control_scale, device=self.device, dtype=self.dtype)
        # bank_bias goes into a compiled pass as a tensor, like the scale; uncompiled, the bank's float is used as before
        bias = torch.tensor(float(cfg.bank_bias), device=self.device, dtype=self.dtype) if self._compile_mode() and not prime else None
        held = self._res
        reuse = (cond is not None and not prime and cfg.control_every > 1 and held is not None and len(held) == len(ts)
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
                    res = self._cn_fn(x, tt, emb, cond) if prime else self._call("cn", self._cn_fn, x, tt, emb, cond)
                    fresh.append(res); tm.control += 1
            if prime:
                out, new = self._unet_fn(x, tt, emb, scale, None, res, {}, {})
            else:
                out, new = self._call("unet", self._unet_fn, x, tt, emb, scale, bias, res, bank.anchor, bank.prev)
            x0 = (x - (1 - a).sqrt() * out) / a.sqrt() if self.pred == "epsilon" else a.sqrt() * x - (1 - a).sqrt() * out
            tm.passes += 1
        if fresh and not prime:
            self._res, self._res_n = fresh, n
        bank.new, bank.bias_t = new, None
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
        for _ in range(max(frames, cfg.control_every + 1)):
            f = torch.rand(1, 3, cfg.height, cfg.width, generator=g)
            self.step(f, torch.rand(1, 1, cfg.height, cfg.width, generator=g) if self.depth is None else None)
        self._emb = emb
        self.reset()

    @torch.no_grad()
    def step(self, frames: torch.Tensor, depth: torch.Tensor | None = None):
        """frames [T,3,H,W] in [0,1] (and optional depth [T,1 or 3,H,W] in [0,1], near = bright) -> (frames, Timings)."""
        assert self._emb is not None, "call set_prompt() first"
        cfg, tm = self.cfg, SDTimings()
        self._sync(); t_all = time.perf_counter()
        self.bank.mode, self.bank.max_tokens, self.bank.bias = cfg.bank, cfg.bank_max_tokens, cfg.bank_bias
        strength, control_scale = self._mod.get("strength", cfg.strength), self._mod.get("control_scale", cfg.control_scale)
        emb = self._cond_emb()
        fast = self._prepare(cfg)
        mode = self._compile_mode()
        tm.report = any(getattr(cfg, k) != _DEFAULTS[k] for k in SPEED_FIELDS)
        skip = cfg.skip_similar > 0 and cfg.noise == "fixed" and cfg.feedback <= 0
        key = (strength, control_scale, astuple(cfg)) if skip else None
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
            self._sync(); t0 = time.perf_counter()
            if mode:
                z = self._call("enc", self._enc_fn, (f[None] * 2 - 1).to(self.dtype))
            else:
                z = self.vae.encode((f[None] * 2 - 1).to(self.dtype)).latents
            cond = None
            if self.cn is not None and cfg.control != "none" and control_scale > 0:
                # frames on which the ControlNet does not run (control_every) need no new depth map either
                held = self._cond if self._cond is not None and self._cond.shape[-2:] == (cfg.height, cfg.width) else None
                hold = held is not None and (
                    (cfg.control_every > 1 and self._res is not None and self.n_latents - self._res_n < cfg.control_every)
                    or (cfg.depth_every > 1 and self.n_latents - self._cond_n < cfg.depth_every))
                if depth is not None:
                    d = depth[i].to(self.device).float()
                    d = d.expand(3, -1, -1)[None] if d.shape[0] == 1 else d[None]
                    lo, hi = d.amin().item(), d.amax().item()      # stretch supplied depth to the full range, smoothly
                    if self._drange is not None and cfg.depth_ema > 0:
                        lo, hi = cfg.depth_ema * self._drange[0] + (1 - cfg.depth_ema) * lo, cfg.depth_ema * self._drange[1] + (1 - cfg.depth_ema) * hi
                    self._drange = (lo, hi)
                    cond = F.interpolate(((d - lo) / max(hi - lo, 1e-6)).clamp(0, 1), size=(cfg.height, cfg.width), mode="bilinear")
                elif hold:
                    cond = held
                else:
                    self.depth.ema = cfg.depth_ema
                    self.depth.size = cfg.depth_size
                    cond = self.depth(f); tm.depth += 1
                    if tm.report:
                        self._cond, self._cond_n = cond, self.n_latents
                cond = cond.to(self.dtype)
            self.last_control = cond
            self._sync(); t1 = time.perf_counter(); tm.encode += t1 - t0
            if cfg.feedback > 0 and self._prev_out is not None:
                z = (1 - cfg.feedback) * z + cfg.feedback * self._prev_out
            eps = self._noise(z.shape)
            ts = [int(round(999 * strength * (1 - k / cfg.steps))) for k in range(cfg.steps)]
            x0 = z
            if fast:
                x0 = self._denoise_fast(z, eps, ts, emb, cond, control_scale, tm)
            else:
                for k, t in enumerate(ts):
                    a = self.acp[t]
                    x = a.sqrt() * x0 + (1 - a).sqrt() * eps
                    tt = torch.tensor([t], device=self.device)
                    self.bank.record = k == len(ts) - 1
                    extra = {}
                    if cond is not None:
                        down, mid = self.cn(x, tt, encoder_hidden_states=emb, controlnet_cond=cond, conditioning_scale=control_scale,
                                            return_dict=False)
                        extra = dict(down_block_additional_residuals=down, mid_block_additional_residual=mid)
                        tm.control += 1
                    out = self.unet(x, tt, encoder_hidden_states=emb, **extra).sample
                    x0 = (x - (1 - a).sqrt() * out) / a.sqrt() if self.pred == "epsilon" else a.sqrt() * x - (1 - a).sqrt() * out
                    tm.passes += 1
                self.bank.commit(refresh_anchor=cfg.anchor_every > 0 and self.n_latents % cfg.anchor_every == 0)
            self._prev_out = x0
            self._sync(); t2 = time.perf_counter(); tm.denoise += t2 - t1
            if mode:
                img = (self._call("dec", self._dec_fn, x0).float() / 2 + 0.5).clamp(0, 1)[0]
            else:
                img = (self.vae.decode(x0).sample.float() / 2 + 0.5).clamp(0, 1)[0]
            self._sync(); tm.decode += time.perf_counter() - t2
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
