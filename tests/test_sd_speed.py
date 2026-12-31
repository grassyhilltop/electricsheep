"""The SD-Turbo engine's speed options (cosmos_stream/sd_engine.py, the "speed" block of SDConfig).

    python tests/test_sd_speed.py [--no-inductor]

Needs torch, diffusers and transformers. No model weights, no GPU: the UNet and ControlNet are tiny random diffusers
models built here, the text encoder is a tiny random CLIP, the autoencoder and the depth estimator are stand-ins.
So this checks the plumbing and the arithmetic, on the CPU in float32:

  * with every speed option off, step() gives exactly the tensors the engine gave before the options existed
    (the old bank, attention processor and step are kept below, word for word, as the reference)
  * each option runs, does what it says (passes skipped, residuals reused, context length constant ...), and where
    the maths is unchanged the result matches the reference
  * torch.compile works on the fixed-shape callables and does not recompile from frame to frame (inductor on the
    CPU needs a C++ compiler; --no-inductor uses the aot_eager backend only)

Not covered, and not claimed: speed (nothing here is timed), picture quality of any option on real weights, fp16,
CUDA, CUDA graphs ("reduce-overhead"), TensorRT, and MPS. For MPS there is only a source scan for operations known
not to run there.
"""
import argparse, copy, math, re, sys, time, zlib
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream import sd_engine                                               # noqa: E402
from cosmos_stream.depth import DepthEstimator                                    # noqa: E402
from cosmos_stream.engine import Timings                                          # noqa: E402
from cosmos_stream.sd_engine import PRESETS, SPEED_FIELDS, SDConfig, SDTurboStream  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--no-inductor", action="store_true")
args = ap.parse_args()
FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"   {detail}" if detail and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- the engine as it was (reference, do not edit)
class OldBank:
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


class OldBankAttnProcessor:
    def __init__(self, bank, name: str):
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


class OldEngine:
    """reset(), _noise() and step() of SDTurboStream before the speed options, on the same kind of parts."""

    def __init__(self, cfg, unet, cn, vae, depth, acp, emb):
        self.cfg, self.unet, self.cn, self.vae, self.depth, self.acp, self._emb = cfg, unet, cn, vae, depth, acp, emb
        self.device, self.dtype, self.pred, self._mod = torch.device("cpu"), torch.float32, "epsilon", {}
        self.bank = OldBank()
        procs = {}
        for name, p in unet.attn_processors.items():
            procs[name] = OldBankAttnProcessor(self.bank, name) if name.endswith("attn1.processor") else p
        unet.set_attn_processor(procs)
        self.last_control = None
        self.reset()

    def reset(self):
        self.bank.clear()
        self.n_latents = 0
        self.gen = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        self._noise_fixed = None
        self._prev_out = None
        self._drange = None
        if getattr(self, "depth", None) is not None:
            self.depth.reset()

    def _sync(self):
        pass

    def _cond_emb(self):
        return self._emb

    def _noise(self, shape):
        if self.cfg.noise == "fixed":
            if self._noise_fixed is None or self._noise_fixed.shape != tuple(shape):
                self._noise_fixed = torch.randn(shape, generator=self.gen).to(self.device, self.dtype)
            return self._noise_fixed
        return torch.randn(shape, generator=self.gen).to(self.device, self.dtype)

    @torch.no_grad()
    def step(self, frames, depth=None):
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


# ---------------------------------------------------------------- tiny parts
from diffusers import ControlNetModel, UNet2DConditionModel      # noqa: E402
from transformers import CLIPTextConfig, CLIPTextModel            # noqa: E402

D = 32


class StubTok:
    model_max_length, bos_token_id, eos_token_id, pad_token_id = 77, 1, 2, 0

    def __call__(self, text, padding=None, max_length=None, truncation=None, return_tensors=None, add_special_tokens=True):
        ids = [3 + zlib.crc32(w.encode()) % 900 for w in re.findall(r"[a-z]+|\d|[^\sa-z\d]+", text.lower())]
        if add_special_tokens:
            ids = [1] + ids[:75] + [2]
            ids += [0] * (77 - len(ids))
        return SimpleNamespace(input_ids=torch.tensor([ids]) if return_tensors == "pt" else ids)


class StubVAE(torch.nn.Module):
    """8x down to 4 channels and back, like TAESD's interface (encode().latents, decode().sample)."""

    def __init__(self):
        super().__init__()
        self.enc = torch.nn.Conv2d(3, 4, 8, stride=8)
        self.dec = torch.nn.ConvTranspose2d(4, 3, 8, stride=8)

    def encode(self, x):
        return SimpleNamespace(latents=self.enc(x))

    def decode(self, z):
        return SimpleNamespace(sample=self.dec(z))


class StubDepth:
    """A deterministic 'depth map' from the frame, with the estimator's interface. Counts its calls."""

    def __init__(self):
        self.ema, self.size, self.calls, self.sizes = 0.6, 0, 0, []

    def reset(self):
        pass

    def __call__(self, frame):
        self.calls += 1; self.sizes.append(self.size)
        d = F.avg_pool2d(frame.mean(0, keepdim=True)[None], 5, stride=1, padding=2)
        return d.expand(-1, 3, -1, -1)


def build_parts(seed=0):
    torch.manual_seed(seed)
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, block_out_channels=(32, 64), layers_per_block=1,
                                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                                cross_attention_dim=D, attention_head_dim=8, norm_num_groups=8, use_linear_projection=True).eval()
    cn = ControlNetModel(in_channels=4, block_out_channels=(32, 64), layers_per_block=1, down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                         cross_attention_dim=D, attention_head_dim=8, norm_num_groups=8, use_linear_projection=True,
                         conditioning_embedding_out_channels=(8, 16, 16, 32)).eval()
    # a fresh ControlNet ends in zero-initialised convs (all residuals 0): give them weights so control does something
    for m in list(cn.controlnet_down_blocks) + [cn.controlnet_mid_block, cn.controlnet_cond_embedding.conv_out]:
        torch.nn.init.normal_(m.weight, std=0.2)
    text = CLIPTextModel(CLIPTextConfig(vocab_size=1000, hidden_size=D, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                        max_position_embeddings=77, bos_token_id=1, eos_token_id=2, pad_token_id=0)).eval()
    vae = StubVAE().eval()
    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2
    return unet, cn, vae, text, torch.cumprod(1 - betas, 0)


PARTS = build_parts()
TOK = StubTok()
PROMPT = "a clay figure on a desk"


def new_engine(**cfg):
    unet, cn, vae, text, acp = (copy.deepcopy(p) for p in PARTS)
    cfg = SDConfig(**({"width": 64, "height": 64} | cfg))
    eng = SDTurboStream.from_parts(cfg, "cpu", torch.float32, unet, cn, vae, TOK, text, StubDepth(), acp)
    eng.set_prompt(PROMPT)
    return eng


def old_engine(**cfg):
    unet, cn, vae, text, acp = (copy.deepcopy(p) for p in PARTS)
    cfg = SDConfig(**({"width": 64, "height": 64} | cfg))
    emb = sd_engine.PromptEncoder(TOK, text, torch.device("cpu"), torch.float32)(PROMPT, cfg.emph_up, cfg.emph_down)[0]
    return OldEngine(cfg, unet, cn, vae, StubDepth(), acp, emb)


def clip(n=6, size=64, seed=1, static=False):
    """A blob moving over a fixed random background; static=True repeats the first frame."""
    g = torch.Generator().manual_seed(seed)
    bg = F.interpolate(torch.rand(1, 3, 8, 8, generator=g), size=(size, size), mode="bilinear")[0]
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    out = []
    for i in range(n):
        j = 0 if static else i
        blob = (((xx - 12 - 6 * j) ** 2 + (yy - 20 - 3 * j) ** 2) < 60).float()
        out.append((bg * (1 - blob) + blob * torch.tensor([0.9, 0.2, 0.1]).view(3, 1, 1)).clamp(0, 1))
    return torch.stack(out)


def run(eng, frames, depth=None, per=1):
    outs, tms = [], []
    for i in range(0, frames.shape[0], per):
        o, tm = eng.step(frames[i:i + per], None if depth is None else depth[i:i + per])
        outs.append(o.clone()); tms.append(tm)
    return torch.cat(outs), tms


def maxdiff(a, b):
    return (a - b).abs().max().item()


MOVING, STATIC = clip(), clip(static=True)
DEPTH = clip(seed=5).mean(1, keepdim=True)

# ---------------------------------------------------------------- 1. everything off = the old engine, bit for bit
cases = {
    "defaults, estimated depth": ({}, None),
    "supplied depth": ({}, DEPTH),
    "two steps": ({"steps": 2}, None),
    "bank prev, bias -1": ({"bank": "prev", "bank_bias": -1.0}, None),
    "bank anchor, refreshed every 2": ({"bank": "anchor", "anchor_every": 2}, DEPTH),
    "bank none": ({"bank": "none"}, None),
    "no control": ({"control": "none"}, None),
    "feedback and fresh noise": ({"feedback": 0.3, "noise": "fresh"}, None),
    "small bank_max_tokens": ({"bank_max_tokens": 16}, None),
}
for name, (cfg, dep) in cases.items():
    a, tms = run(new_engine(**cfg), MOVING, dep, per=2)
    b, _ = run(old_engine(**cfg), MOVING, dep, per=2)
    check(f"all options off = old engine, exactly: {name}", torch.equal(a, b), f"max diff {maxdiff(a, b):.3g}")
check("the reference output is not trivial (control and bank change the picture)",
      maxdiff(run(old_engine(), MOVING)[0], run(old_engine(control="none"), MOVING)[0]) > 1e-3
      and maxdiff(run(old_engine(), MOVING)[0], run(old_engine(bank="none"), MOVING)[0]) > 1e-4)
check("all options off: timings report the same keys as before", set(tms[0].as_ms()) == set(Timings().as_ms()) and isinstance(tms[0], Timings))
check("defaults: every speed field is off", all(getattr(SDConfig(), k) in ("", False, 1, 0, 0.0) for k in SPEED_FIELDS) and SDConfig().preset == "")
REF = run(old_engine(), MOVING)[0]
REF_STATIC = run(old_engine(), STATIC)[0]

# ---------------------------------------------------------------- 2. the fast path with unchanged maths
# On a still input with fixed noise, a reused residual or a held depth map is the same tensor a new one would be, so
# these must reproduce the old engine exactly. That checks the fast path's bank bookkeeping and residual scaling.
for name, cfg in {"control_every=2": {"control_every": 2}, "control_every=3": {"control_every": 3},
                  "depth_every=2": {"depth_every": 2}, "control_every=2, bank prev, bias": {"control_every": 2, "bank": "prev", "bank_bias": -0.5},
                  "control_every=2, anchor refreshed": {"control_every": 2, "anchor_every": 3},
                  "control_every=2, control_scale 0.6": {"control_every": 2, "control_scale": 0.6}}.items():
    base = {k: v for k, v in cfg.items() if k not in ("control_every", "depth_every")}
    a, b = run(new_engine(**cfg), STATIC)[0], run(old_engine(**base), STATIC)[0]
    check(f"still input: {name} = old engine, exactly", torch.equal(a, b), f"max diff {maxdiff(a, b):.3g}")

# bank_kv: same maths, projections done one frame earlier (not guaranteed bit-equal, so a tolerance)
a = run(new_engine(bank_kv=True), MOVING)[0]
check("bank_kv: matches the old engine on a moving clip (1e-5)", maxdiff(a, REF) < 1e-5, f"max diff {maxdiff(a, REF):.3g}")
a = run(new_engine(bank_kv=True, bank_bias=-1.0, steps=2, anchor_every=2), MOVING)[0]
b = run(old_engine(bank_bias=-1.0, steps=2, anchor_every=2), MOVING)[0]
check("bank_kv with bias, two steps, anchor refresh: matches (1e-5)", maxdiff(a, b) < 1e-5, f"max diff {maxdiff(a, b):.3g}")
eng = new_engine(bank_kv=True); run(eng, MOVING[:2])
e = next(iter(eng.bank.prev.values()))
check("bank_kv: entries are (keys, values) pairs", isinstance(e, tuple) and len(e) == 2 and e[0].shape == e[1].shape)

# channels_last
eng = new_engine(channels_last=True)
a = run(eng, MOVING)[0]
check("channels_last: matches the old engine (1e-5)", maxdiff(a, REF) < 1e-5, f"max diff {maxdiff(a, REF):.3g}")
check("channels_last: conv weights are NHWC", eng.unet.conv_in.weight.is_contiguous(memory_format=torch.channels_last) and eng._nhwc)
eng.cfg.channels_last = False; eng.reset()
a = run(eng, MOVING)[0]
check("channels_last switched off again: exact old output", torch.equal(a, REF) and not eng._nhwc, f"max diff {maxdiff(a, REF):.3g}")

# ---------------------------------------------------------------- 3. options that change the maths
# bank_pool
eng = new_engine(bank_pool=2)
a = run(eng, MOVING)[0]
shapes = sorted(e[0].shape[1] for e in eng.bank.prev.values())
check("bank_pool=2: banked layers hold a quarter of their tokens (8x8 -> 16, 4x4 -> 4)", shapes == [4, 16, 16, 16], str(shapes))
check("bank_pool=2: output is finite and close to, not equal to, the unpooled one", bool(torch.isfinite(a).all()) and 0 < maxdiff(a, REF) < 0.5,
      f"max diff {maxdiff(a, REF):.3g}")
eng = new_engine(bank_pool=2, bank_kv=True); a2 = run(eng, MOVING)[0]
check("bank_pool=2 with bank_kv: same result as pooling hidden states (1e-5)", maxdiff(a, a2) < 1e-5, f"{maxdiff(a, a2):.3g}")
b = sd_engine._Bank(); b.pool, b.aspect = 2, 48 / 80
t = torch.arange(1 * 15 * 2, dtype=torch.float32).view(1, 15, 2)
check("bank_pool: an odd token grid is left unpooled", b.pooled(t) is t)
t = torch.rand(1, 48 * 80 // 64, 3)          # a 640x384 frame's 6 x 10 layer
check("bank_pool: a non-square grid pools by its true shape", b.pooled(t).shape == (1, 15, 3)
      and torch.allclose(b.pooled(t)[0, 0], t[0].view(6, 10, 3)[:2, :2].mean((0, 1)), atol=1e-6))

# count the self-attention context length of every call, per frame
ctx_log = []
real_sdpa = F.scaled_dot_product_attention


def spy(q, k, v, attn_mask=None, **kw):
    ctx_log.append((q.shape[2], k.shape[2], None if attn_mask is None else round(attn_mask[..., -1].item(), 4)))
    return real_sdpa(q, k, v, attn_mask=attn_mask, **kw)


def ctx_per_frame(eng, frames):
    per = []
    sd_engine.F.scaled_dot_product_attention = spy
    try:
        for i in range(frames.shape[0]):
            ctx_log.clear(); eng.step(frames[i:i + 1]); per.append([c for c in ctx_log if c[1] != 77])
    finally:
        sd_engine.F.scaled_dot_product_attention = real_sdpa
    return per


per = ctx_per_frame(new_engine(), MOVING[:4])
check("without bank_fill the context grows over the first frames (N, 2N, 3N): what a static engine cannot take",
      [p[-1][1] for p in per] == [64, 128, 192, 192], str([p[-1][1] for p in per]))
eng = new_engine(bank_fill=True)
per = ctx_per_frame(eng, MOVING[:4])
# frame 0 = the fill run (no bank) followed by the real run; compare the real runs
real = [p[len(p) // 2:] if i == 0 else p for i, p in enumerate(per)]
check("bank_fill: the context length is the same on every frame from the first", all(r == real[0] for r in real) and real[0][-1][1] == 192, str(real))
a, tms = run(new_engine(bank_fill=True), MOVING)
check("bank_fill: one extra pass on the first frame only", [t.passes for t in tms] == [2, 1, 1, 1, 1, 1], str([t.passes for t in tms]))
check("bank_fill: later frames stay close to the old engine", bool(torch.isfinite(a).all()) and maxdiff(a[2:], REF[2:]) < 0.2, f"{maxdiff(a[2:], REF[2:]):.3g}")
eng = new_engine(bank_fill=True, anchor_every=2); run(eng, MOVING)
check("bank_fill: anchor and previous are never the same tensor", all(eng.bank.anchor[n][0] is not eng.bank.prev[n][0] for n in eng.bank.prev))
eng = new_engine(bank_fill=True, bank="none"); _, tms = run(eng, MOVING[:2])
check("bank_fill with the bank off: no fill pass", [t.passes for t in tms] == [1, 1])
eng = new_engine(bank_fill=True, bank_max_tokens=1); _, tms = run(eng, MOVING[:3])
check("bank_fill when no layer banks: the fill pass runs once, not on every frame", [t.passes for t in tms] == [2, 1, 1])
per = ctx_per_frame(new_engine(bank_fill=True, bank_pool=2, bank_kv=True), MOVING[:3])
check("bank_pool=2 + bank_fill: context is N + 2 * N/4, pooled tokens carry +log(4)", per[1][-1] == (64, 96, round(math.log(4), 4)) and per[2] == per[1], str(per[1]))

# control_half
eng = new_engine(control_half=True)
a, tms = run(eng, MOVING)
check("control_half: runs, output finite, differs from full-resolution control", bool(torch.isfinite(a).all()) and 0 < maxdiff(a, REF) < 1.0, f"{maxdiff(a, REF):.3g}")
nc = run(old_engine(control="none"), MOVING)[0]
check("control_half: the control still acts (differs from no control)", maxdiff(a, nc) > 1e-3)
for (h, w) in ((8, 8), (9, 7), (12, 10), (6, 5)):
    eng = new_engine(width=w * 8, height=h * 8)
    x, tt, cond = torch.randn(1, 4, h, w), torch.tensor([500]), torch.rand(1, 3, h * 8, w * 8)
    full = eng._cn_fn(x, tt, eng._emb, cond)
    eng.cfg.control_half = True
    half = eng._cn_fn(x, tt, eng._emb, cond)
    ok = [d.shape for d in full[0]] == [d.shape for d in half[0]] and full[1].shape == half[1].shape
    check(f"control_half: upsampled residuals have the full-resolution shapes ({h}x{w} latent)", ok)
    if (h, w) == (9, 7):
        eng.cfg.control_half = True; eng.set_prompt(PROMPT)
        o, _ = eng.step(torch.rand(2, 3, h * 8, w * 8))
        check("control_half: a whole step on an odd-sized latent", o.shape == (2, 3, h * 8, w * 8) and bool(torch.isfinite(o).all()))

# control_every on a moving clip
eng = new_engine(control_every=3)
a, tms = run(eng, MOVING)
check("control_every=3: the ControlNet runs on frames 0 and 3 only", [t.control for t in tms] == [1, 0, 0, 1, 0, 0], str([t.control for t in tms]))
check("control_every=3: the depth estimator runs only on those frames", eng.depth.calls == 2 and [t.depth for t in tms] == [1, 0, 0, 1, 0, 0])
check("control_every=3: frame 0 exact, later frames close to the old engine", torch.equal(a[0], REF[0]) and 0 < maxdiff(a, REF) < 0.5, f"{maxdiff(a, REF):.3g}")
check("control_every: timings report the counters", tms[0].as_ms().get("control") == 1 and tms[1].as_ms().get("control") == 0 and "skips" in tms[0].as_ms())
e1, e2 = new_engine(control_every=4), new_engine(control_every=4)
run(e1, MOVING[:1]); run(e2, MOVING[:1])
e2.apply_mod({"control_scale": 0.3})
o1, o2 = e1.step(MOVING[1:2])[0], e2.step(MOVING[1:2])[0]
o3 = old_engine(); o3.step(MOVING[:1]); o3._mod = {"control_scale": 0.3}; o3 = o3.step(MOVING[1:2])[0]
check("control_every: reused residuals follow the control_scale slider", maxdiff(o1, o2) > 1e-4 and maxdiff(o2, o3) < maxdiff(o1, o3))
e1.apply_mod({"control_scale": 0.0}); o0, tm = e1.step(MOVING[2:3])
check("control_every: control_scale 0 still means no ControlNet", tm.control == 0 and e1.last_control is None)
a, tms = run(new_engine(control_every=2), MOVING, DEPTH)
check("control_every with supplied depth: runs, ControlNet on every other frame", [t.control for t in tms] == [1, 0, 1, 0, 1, 0] and bool(torch.isfinite(a).all()))
a, tms = run(new_engine(control_every=2, control_half=True, bank_kv=True, bank_pool=2, steps=2), MOVING)
check("control_every + control_half + bank_kv + bank_pool, two steps", [t.control for t in tms] == [2, 0, 2, 0, 2, 0] and bool(torch.isfinite(a).all()))

# depth_every and depth_size
eng = new_engine(depth_every=2)
a, tms = run(eng, MOVING)
check("depth_every=2: the estimator runs on every other frame", eng.depth.calls == 3 and [t.depth for t in tms] == [1, 0, 1, 0, 1, 0], str(eng.depth.calls))
check("depth_every=2: the ControlNet still runs on every frame", [t.control for t in tms] == [1] * 6)
check("depth_every=2: frames with a new map are exact, the others are close", torch.equal(a[0], REF[0]) and 0 < maxdiff(a, REF) < 0.5)
eng = new_engine(depth_size=266); run(eng, MOVING[:2])
check("depth_size reaches the estimator", eng.depth.sizes == [266, 266])
eng = new_engine(); run(eng, MOVING[:1])
check("depth_size off: the estimator is told 0 (its own choice)", eng.depth.sizes == [0])


class _Net:
    def __init__(self):
        self.shapes = []

    def __call__(self, pixel_values):
        self.shapes.append(tuple(pixel_values.shape[-2:]))
        return SimpleNamespace(predicted_depth=pixel_values.mean(1))


de = DepthEstimator.__new__(DepthEstimator)
de.device, de.dtype, de.ema, de.range, de.size, de.net = torch.device("cpu"), torch.float32, 0.6, None, 0, _Net()
de.mean, de.std = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
f512, f384 = torch.rand(3, 512, 512), torch.rand(3, 384, 640)
o = de(f512); de(f384); de.size = 266; de(f512); de.size = 200; de(f512)
check("DepthEstimator: size 0 keeps 364 (512 px) and 266 (384 px); 266 and 200 -> 266 and 196",
      de.net.shapes == [(364, 364), (266, 448), (266, 266), (196, 196)] and o.shape == (1, 3, 512, 512), str(de.net.shapes))

# ---------------------------------------------------------------- 4. similarity skip
eng = new_engine(skip_similar=0.02)
frames = torch.cat([STATIC[:4], MOVING[3:5], MOVING[4:5].repeat(2, 1, 1, 1)])
a, tms = run(eng, frames)
check("skip_similar: still frames are skipped, moving ones are not", [t.skips for t in tms] == [0, 1, 1, 1, 0, 0, 1, 1], str([t.skips for t in tms]))
check("skip_similar: a skipped frame costs no pass and no depth estimate", [t.passes for t in tms] == [1, 0, 0, 0, 1, 1, 0, 0] and eng.depth.calls == 3)
check("skip_similar: a skipped frame is the previous output", all(torch.equal(a[i], a[0]) for i in (1, 2, 3)) and torch.equal(a[6], a[5]) and not torch.equal(a[4], a[3]))
check("skip_similar: frames are still counted, and the skips are in the timings", eng.n_latents == 8 and tms[1].as_ms()["skips"] == 1 and tms[1].as_ms()["passes"] == 0)
b = old_engine(); ob = torch.cat([b.step(frames[i:i + 1])[0] for i in (0, 4, 5)])
check("skip_similar: processed frames equal the old engine fed only those frames", torch.equal(a[[0, 4, 5]], ob), f"{maxdiff(a[[0, 4, 5]], ob):.3g}")
big = F.interpolate(STATIC[:1], size=(256, 256), mode="bilinear") * 0.9 + 0.05
noisy = big + 0.01 * torch.randn(5, 3, 256, 256, generator=torch.Generator().manual_seed(3))
_, tms = run(new_engine(skip_similar=0.02, width=256, height=256), noisy)
check("skip_similar: independent pixel noise (sigma 0.01, 256 px frame, 8 px blocks) on a still scene is still skipped",
      [t.skips for t in tms] == [0, 1, 1, 1, 1], str([t.skips for t in tms]))
small = STATIC[:1].repeat(2, 1, 1, 1); small[1, :, 30:36, 30:36] = 1 - small[1, :, 30:36, 30:36]
_, tms = run(new_engine(skip_similar=0.02), small)
check("skip_similar: a 6-pixel change is not skipped", [t.skips for t in tms] == [0, 0])
_, tms = run(new_engine(skip_similar=0.02, skip_max=2), STATIC)
check("skip_max=2: at most two skips in a row", [t.skips for t in tms] == [0, 1, 1, 0, 1, 1], str([t.skips for t in tms]))
eng = new_engine(skip_similar=0.02); eng.step(STATIC[:1]); eng.set_prompt("an oil painting"); _, t1 = eng.step(STATIC[:1])
eng.apply_mod({"strength": 0.5}); _, t2 = eng.step(STATIC[:1]); _, t3 = eng.step(STATIC[:1])
eng.cfg.control_scale = 0.5; _, t4 = eng.step(STATIC[:1])
check("skip_similar: a new prompt, a moved slider or a changed setting forces a pass", (t1.skips, t2.skips, t3.skips, t4.skips) == (0, 0, 1, 0))
_, tms = run(new_engine(skip_similar=0.02, noise="fresh"), STATIC[:3])
check("skip_similar: off with fresh noise (the picture is meant to change)", [t.skips for t in tms] == [0, 0, 0])
o, tm = new_engine(skip_similar=0.02).step(STATIC[:4])
check("skip_similar inside one multi-frame call", tm.skips == 3 and tm.passes == 1 and o.shape[0] == 4)

# ---------------------------------------------------------------- 5. presets
c = SDConfig(preset="fast")
check("preset fast sets its fields", all(getattr(c, k) == v for k, v in PRESETS["fast"].items()) and c.control_every == 1 and c.compile == "")
c = SDConfig(preset="faster", skip_similar=0.05, bank_pool=4)
check("preset: a field the caller set to a non-default value wins", c.skip_similar == 0.05 and c.bank_pool == 4 and c.control_every == 2)
c = SDConfig(preset="faster", control_every=1, skip_similar=0.0)
check("preset: a field given its default value counts as not given (documented in SDConfig)", c.control_every == 2 and c.skip_similar == 0.02)
try:
    SDConfig(preset="warp"); ok = False
except ValueError:
    ok = True
check("preset: an unknown name is an error", ok)
check("presets only touch speed fields", all(k in SPEED_FIELDS for p in PRESETS.values() for k in p))
for p in PRESETS:
    eng = new_engine(preset=p)
    a, tms = run(eng, torch.cat([MOVING, MOVING[-1:]]))
    check(f"preset {p}: runs on the tiny models, output finite, last (repeated) frame skipped",
          bool(torch.isfinite(a).all()) and tms[-1].skips == 1 and a.shape == (7, 3, 64, 64))
    a, tms = run(new_engine(preset=p, width=96, height=64), F.interpolate(MOVING, size=(64, 96)), per=3)
    check(f"preset {p}: non-square frame", bool(torch.isfinite(a).all()) and a.shape == (6, 3, 64, 96))

# options changed in the middle of a stream (the page's sliders): the bank is rebuilt, nothing crashes
eng = new_engine()
run(eng, MOVING[:2])
for k, v in (("bank_kv", True), ("bank_pool", 2), ("control_half", True), ("bank_fill", True), ("bank_kv", False), ("bank_pool", 1),
             ("control_half", False), ("bank_fill", False)):
    setattr(eng.cfg, k, v); o, _ = eng.step(MOVING[2:3])
    if not bool(torch.isfinite(o).all()):
        check(f"mid-stream change of {k}", False)
eng.reset(); a = run(eng, MOVING)[0]
check("options switched on and off mid-stream, then reset: exact old output again", torch.equal(a, REF), f"{maxdiff(a, REF):.3g}")

# ---------------------------------------------------------------- 6. torch.compile
import torch._dynamo as dynamo      # noqa: E402

OPTS = dict(bank_kv=True, bank_pool=2, control_every=2, control_half=True)
PLAIN = run(new_engine(bank_fill=True, **OPTS), MOVING)[0]
backends = ["backend:aot_eager"] + ([] if args.no_inductor else ["default"])
for mode in backends:
    dynamo.reset()
    t0 = time.time()
    eng = new_engine(compile=mode, **OPTS)
    try:
        a, tms = run(eng, MOVING[:3])
        first = time.time() - t0
        check(f"compile {mode}: compiled without falling back ({first:.0f} s for the tiny models)", not eng._compile_failed and len(eng._compiled) == 4,
              str(sorted(eng._compiled)))
        dynamo.config.error_on_recompile = True          # from here on, a new graph is a failure
        try:
            eng.apply_mod({"control_scale": 0.7, "strength": 0.6})      # sliders must not cost a recompile
            b, _ = run(eng, MOVING[3:])
            for bias in (-0.5, -1.0, 0.0):                              # nor the bank_bias setting (0.0 last: PLAIN has none)
                eng.cfg.bank_bias = bias; eng.step(MOVING[3:4])
            eng.apply_mod({})
            eng.reset(); c, tms2 = run(eng, MOVING)                     # and neither must a reset (new first frame)
        finally:
            dynamo.config.error_on_recompile = False
        check(f"compile {mode}: no recompile over later frames, moved sliders, bank_bias, or a reset", not eng._compile_failed)
        check(f"compile {mode}: same output as the uncompiled engine with the same options (1e-4)", maxdiff(c, PLAIN) < 1e-4, f"{maxdiff(c, PLAIN):.3g}")
        check(f"compile {mode}: turns bank_fill on (two passes on the first frame)", [t.passes for t in tms2] == [2, 1, 1, 1, 1, 1])
    except Exception as e:      # noqa: BLE001
        check(f"compile {mode}", False, f"{type(e).__name__}: {e}")
dynamo.reset()
eng = new_engine(compile="backend:aot_eager")
a = run(eng, STATIC)[0]
b = run(new_engine(bank_fill=True), STATIC)[0]
check("compile alone (no other option): equals bank_fill uncompiled (1e-4)", not eng._compile_failed and maxdiff(a, b) < 1e-4, f"{maxdiff(a, b):.3g}")
eng = new_engine(compile="backend:this_backend_does_not_exist")
a = run(eng, MOVING)[0]
eng.reset(); b = run(eng, MOVING)[0]
check("compile that fails: the engine says so, carries on, and after a reset is the plain engine exactly",
      eng._compile_failed and bool(torch.isfinite(a).all()) and torch.equal(b, REF), f"{maxdiff(b, REF):.3g}")
dynamo.reset()
eng = new_engine(); eng._emb = None
eng.compile("backend:aot_eager")
check("compile(): warms up without a prompt, then leaves a clean state", eng.cfg.compile == "backend:aot_eager" and eng.n_latents == 0
      and not eng.bank.anchor and eng._emb is None and len(eng._compiled) == 4 and not eng._compile_failed)
eng.set_prompt(PROMPT)
a = run(eng, MOVING)[0]
b = run(new_engine(bank_fill=True), MOVING)[0]
check("after compile(): same output as an engine that was never warmed up (1e-4)", maxdiff(a, b) < 1e-4, f"{maxdiff(a, b):.3g}")
check("_clone copies every tensor in a nested result", (lambda o, c: c[0] is not o[0] and c[1]["a"][0] is not o[1]["a"][0] and torch.equal(c[1]["a"][0], o[1]["a"][0]))(
    *(lambda o: (o, sd_engine._clone(o)))((torch.ones(2), {"a": (torch.zeros(1),)}))))
dynamo.reset()

# ---------------------------------------------------------------- 7. MPS (source scan only: there is no Mac here)
eng = new_engine(compile="default", channels_last=True)
eng.device = torch.device("mps")
check("on MPS: compile is ignored and channels_last is left alone", eng._compile_mode() == "" and eng._prepare(eng.cfg) is False and not eng._nhwc)
src = Path(sd_engine.__file__).read_text()
dsrc = (Path(sd_engine.__file__).parent / "depth.py").read_text()
bad = []
for label, text in (("sd_engine.py", src), ("depth.py", dsrc)):
    for n, line in enumerate(text.splitlines(), 1):
        code = line.split("#")[0]
        if "antialias=True" in code and ".cpu()" not in code:
            bad.append(f"{label}:{n} antialias on a device tensor")
        for pat in ("adaptive_avg_pool", "adaptive_max_pool", '"bicubic"', '"area"', "float64", ".double()", "torch.fft", "grid_sample", "unfold(",
                    "ceil_mode", "torch.linalg", "cumsum(", "torch.median", "torch.quantile"):
            if pat in code:
                bad.append(f"{label}:{n} {pat}")
check("no operation known to fail on MPS in sd_engine.py and depth.py (a scan, not a run)", not bad, "; ".join(bad))

print()
print("FAILED: " + ", ".join(FAILS) if FAILS else "all passed")
sys.exit(1 if FAILS else 0)
