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
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass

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


class _Bank:
    """Self-attention features of the anchor frame and the previous frame, per layer."""

    def __init__(self):
        self.anchor: dict = {}
        self.prev: dict = {}
        self.new: dict = {}
        self.mode, self.max_tokens, self.bias, self.record = "anchor+prev", 1024, 0.0, True

    def extra(self, name):
        out = []
        if "anchor" in self.mode and name in self.anchor:
            out.append(self.anchor[name])
        if "prev" in self.mode and name in self.prev and self.prev[name] is not self.anchor.get(name):
            out.append(self.prev[name])
        return out

    def commit(self, refresh_anchor: bool):
        if refresh_anchor or not self.anchor:
            self.anchor = dict(self.new)
        self.prev = dict(self.new)
        self.new = {}

    def clear(self):
        self.anchor, self.prev, self.new = {}, {}, {}


class BankAttnProcessor:
    """Self-attention that also attends to banked features of other frames (cross-attention is left as it is)."""

    def __init__(self, bank: _Bank, name: str):
        self.bank, self.name = bank, name

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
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

        self.cfg = config or SDConfig()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type in ("cuda", "mps") else torch.float32
        kw = dict(torch_dtype=self.dtype)
        try:
            self.unet = UNet2DConditionModel.from_pretrained(model, subfolder="unet", variant="fp16", **kw)
        except Exception:
            self.unet = UNet2DConditionModel.from_pretrained(model, subfolder="unet", **kw)
        self.unet = self.unet.to(self.device).eval()
        self.tok = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer")
        try:
            self.text = CLIPTextModel.from_pretrained(model, subfolder="text_encoder", variant="fp16", **kw)
        except Exception:
            self.text = CLIPTextModel.from_pretrained(model, subfolder="text_encoder", **kw)
        self.text = self.text.to(self.device).eval()
        self.vae = AutoencoderTiny.from_pretrained(taesd, **kw).to(self.device).eval()
        self.cn = ControlNetModel.from_pretrained(controlnet, **kw).to(self.device).eval() if controlnet else None
        import json
        from huggingface_hub import hf_hub_download
        sc = json.load(open(hf_hub_download(model, "scheduler/scheduler_config.json")))
        self.pred = sc.get("prediction_type", "epsilon")
        betas = torch.linspace(sc["beta_start"] ** 0.5, sc["beta_end"] ** 0.5, sc["num_train_timesteps"]) ** 2 \
            if sc.get("beta_schedule") == "scaled_linear" else torch.linspace(sc["beta_start"], sc["beta_end"], sc["num_train_timesteps"])
        self.acp = torch.cumprod(1 - betas, 0).to(self.device)

        self.depth = None
        if depth_model and controlnet:
            from .depth import DepthEstimator
            self.depth = DepthEstimator(self.device, self.dtype, depth_model, self.cfg.depth_ema)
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

    @torch.no_grad()
    def step(self, frames: torch.Tensor, depth: torch.Tensor | None = None):
        """frames [T,3,H,W] in [0,1] (and optional depth [T,1 or 3,H,W] in [0,1], near = bright) -> (frames, Timings)."""
        assert self._emb is not None, "call set_prompt() first"
        cfg, tm = self.cfg, Timings()
        self._sync(); t_all = time.perf_counter()
        self.bank.mode, self.bank.max_tokens, self.bank.bias = cfg.bank, cfg.bank_max_tokens, cfg.bank_bias
        strength, control_scale = self._mod.get("strength", cfg.strength), self._mod.get("control_scale", cfg.control_scale)
        emb = self._cond_emb()
        outs = []
        for i in range(frames.shape[0]):
            f = frames[i]
            if f.shape[-2:] != (cfg.height, cfg.width):      # resize on the CPU, before the frame goes to the GPU
                f = F.interpolate(f[None].float().cpu(), size=(cfg.height, cfg.width), mode="bilinear", antialias=True)[0]
            f = f.to(self.device)
            self._sync(); t0 = time.perf_counter()
            z = self.vae.encode((f[None] * 2 - 1).to(self.dtype)).latents
            cond = None
            if self.cn is not None and cfg.control != "none" and control_scale > 0:
                if depth is not None:
                    d = depth[i].to(self.device).float()
                    d = d.expand(3, -1, -1)[None] if d.shape[0] == 1 else d[None]
                    lo, hi = d.amin().item(), d.amax().item()      # stretch supplied depth to the full range, smoothly
                    if self._drange is not None and cfg.depth_ema > 0:
                        lo, hi = cfg.depth_ema * self._drange[0] + (1 - cfg.depth_ema) * lo, cfg.depth_ema * self._drange[1] + (1 - cfg.depth_ema) * hi
                    self._drange = (lo, hi)
                    cond = F.interpolate(((d - lo) / max(hi - lo, 1e-6)).clamp(0, 1), size=(cfg.height, cfg.width), mode="bilinear")
                else:
                    self.depth.ema = cfg.depth_ema
                    cond = self.depth(f)
                cond = cond.to(self.dtype)
            self.last_control = cond
            self._sync(); t1 = time.perf_counter(); tm.encode += t1 - t0
            if cfg.feedback > 0 and self._prev_out is not None:
                z = (1 - cfg.feedback) * z + cfg.feedback * self._prev_out
            eps = self._noise(z.shape)
            ts = [int(round(999 * strength * (1 - k / cfg.steps))) for k in range(cfg.steps)]
            x0 = z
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
                out = self.unet(x, tt, encoder_hidden_states=emb, **extra).sample
                x0 = (x - (1 - a).sqrt() * out) / a.sqrt() if self.pred == "epsilon" else a.sqrt() * x - (1 - a).sqrt() * out
                tm.passes += 1
            self.bank.commit(refresh_anchor=cfg.anchor_every > 0 and self.n_latents % cfg.anchor_every == 0)
            self._prev_out = x0
            self._sync(); t2 = time.perf_counter(); tm.denoise += t2 - t1
            img = (self.vae.decode(x0).sample.float() / 2 + 0.5).clamp(0, 1)[0]
            self._sync(); tm.decode += time.perf_counter() - t2
            outs.append(img); self.n_latents += 1
        self._sync(); tm.total = time.perf_counter() - t_all
        return torch.stack(outs), tm
