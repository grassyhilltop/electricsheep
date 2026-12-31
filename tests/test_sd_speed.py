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

  * the second set (docs/SD_SPEED.md): the redefined presets, control_half's sampling, control softness, bank_pick,
    attn_down, deep_every, gen_scale with each upscaler, key frames with flow and warping, roi compositing on moving
    squares, the bench's sharpness numbers, --sd-opt, and every entry of bench/sweeps/sd_speed2.json as a short stream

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
torch.set_num_threads(1)        # the models are tiny: one thread is fastest, and a busy machine cannot stall the thread pool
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

# ---------------------------------------------------------------- 8. second set (docs/SD_SPEED.md)
from cosmos_stream.depth import blur_map                                          # noqa: E402
from cosmos_stream.sd_engine import SOFT_FIELDS, SRVGGCompact, _local_affine, _luma, _place, _warp, load_upscaler  # noqa: E402

BIG = clip(n=6, size=128, seed=3)
BIG_STATIC = clip(n=4, size=128, seed=3, static=True)
grad = lambda x: ((x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()).item()
grad2 = lambda x: ((x[..., 1:, :] - x[..., :-1, :]).pow(2).mean() + (x[..., :, 1:] - x[..., :, :-1]).pow(2).mean()).sqrt().item()   # falls when an edge widens

# --- presets after round 6
a = run(new_engine(preset="fast"), MOVING)[0]
check("preset fast: the plain engine's picture on a moving clip (1e-5): no option in it changes the arithmetic", maxdiff(a, REF) < 1e-5, f"{maxdiff(a, REF):.3g}")
check("preset fast has no control_half, bank_pool or depth_size; the round 6 presets are kept under their own names",
      not SDConfig(preset="fast").control_half and SDConfig(preset="fast").bank_pool == 1 and SDConfig(preset="fast").depth_size == 0
      and not SDConfig(preset="faster").control_half and SDConfig(preset="fast-r6").control_half and SDConfig(preset="faster-r6").control_every == 2)
check("the new fields are off by default and the softness fields are neutral",
      all(getattr(SDConfig(), k) in ("", False, 1, 0, 0.0) for k in SPEED_FIELDS + SOFT_FIELDS))

# --- control_half: how the half-size latent is made
x0, eps, al = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8), torch.tensor(0.3)
h = SDTurboStream._half_latent(x0, eps, al)
check("control_half: clean part averaged 2x2, noise taken at every other sample", torch.allclose(h, al.sqrt() * F.avg_pool2d(x0, 2) + (1 - al).sqrt() * eps[..., ::2, ::2]))
big_eps = torch.randn(1, 4, 64, 64)
h = SDTurboStream._half_latent(torch.zeros(1, 4, 64, 64), big_eps, al)
check("control_half: the noise level is the full-size one (averaging the noisy latent would halve it)",
      abs(h.std().item() / (1 - al).sqrt().item() - 1) < 0.1 and F.avg_pool2d((1 - al).sqrt() * big_eps, 2).std().item() < 0.6 * h.std().item())
ramp = torch.arange(8.0).view(1, 1, 1, 8).expand(1, 4, 8, 8)
h = SDTurboStream._half_latent(ramp, torch.zeros(1, 4, 8, 8), torch.tensor(1.0))
check("control_half: the clean part is centred like the halved depth map (0.5, 2.5, ... not 0, 2, ...)", torch.allclose(h[0, 0, 0], torch.tensor([0.5, 2.5, 4.5, 6.5])))
check("control_half: an odd latent falls back to every other sample", SDTurboStream._half_latent(torch.randn(1, 4, 7, 9), torch.randn(1, 4, 7, 9), al).shape == (1, 4, 4, 5))

# --- control softness
eng = new_engine()
n_res = len(eng.cn.controlnet_down_blocks)
check("softness off: no weights (the plain path)", eng._control_weights(0.0) is None and not eng._prepare(eng.cfg))
eng.cfg.control_fine = 0.1
check("control_fine 0.1 = diffusers' guess_mode weights (logspace(-1, 0))",
      torch.allclose(torch.tensor(eng._control_weights(0.0)), torch.logspace(-1, 0, n_res + 1), atol=1e-6))
eng.cfg.control_fine = 1.0
w = eng._control_weights(1.0)
check("control_soft 1: mid block only; 0.5: fine residuals at a quarter", w[:-1] == [0.0] * n_res and w[-1] == 1.0 and abs(eng._control_weights(0.5)[0] - 0.25) < 1e-9)
eng.cfg.control_blocks = "down"; wd = eng._control_weights(0.0)
eng.cfg.control_blocks = "mid"; wm = eng._control_weights(0.0)
eng.cfg.control_blocks = "coarse"; wc = eng._control_weights(0.0)
check("control_blocks: down drops the mid block, mid drops the rest, coarse drops the residuals above 1/4 resolution",
      wd == [1.0] * n_res + [0.0] and wm == [0.0] * n_res + [1.0] and wc[-1] == 1.0 and wc[0] == 0.0)
eng.cfg.control_blocks = "sideways"
try:
    eng._control_weights(0.0); ok = False
except ValueError:
    ok = True
check("control_blocks: an unknown name is an error", ok)
r = ([torch.ones(1, 2, 2, 2), 2 * torch.ones(1, 2, 2, 2)], 3 * torch.ones(1, 2, 1, 1))
dn, md = SDTurboStream._scaled(r, torch.tensor([0.5, 0.25, 2.0]))
check("per-residual scale: each residual times its own weight, the mid block's last", dn[0].mean() == 0.5 and dn[1].mean() == 0.5 and md.mean() == 6.0)
a = run(new_engine(control_fine=0.0, control_blocks="down"), MOVING)[0]
nc = run(old_engine(control="none"), MOVING)[0]
check("softness: all weights 0 is the picture without control (1e-5), through the weighted path", maxdiff(a, nc) < 1e-5, f"{maxdiff(a, nc):.3g}")
a = run(new_engine(control_soft=0.5), MOVING)[0]
b = run(new_engine(control_soft=1.0), MOVING)[0]
check("control_soft: 0.5 and 1 both change the picture, and 1 is further from the plain one and nearer to no control",
      0 < (a - REF).abs().mean() < (b - REF).abs().mean() and (b - nc).abs().mean() < (REF - nc).abs().mean(),
      f"{(a - REF).abs().mean():.3g} {(b - REF).abs().mean():.3g} {(b - nc).abs().mean():.3g} {(REF - nc).abs().mean():.3g}")
eng = new_engine(control_blur=24.0)       # 24 px at 512 = 3 px on this 64 px frame
seen = []
hk = eng.cn.register_forward_pre_hook(lambda m, a_, kw: seen.append(kw["controlnet_cond"]), with_kwargs=True)
a = run(eng, MOVING[:2])[0]; hk.remove()
plain = new_engine(); run(plain, MOVING[:2])
check("control_blur: the ControlNet gets the blurred map (smoother, same mean), the page can show it, and the picture changes",
      torch.equal(seen[-1], eng.last_control) and torch.allclose(eng.last_control, blur_map(plain.last_control, 3.0), atol=1e-6)
      and grad2(eng.last_control.float()) < 0.6 * grad2(plain.last_control.float())
      and abs(eng.last_control.float().mean().item() - plain.last_control.float().mean().item()) < 0.02 and not torch.equal(a, REF[:2]))
d = torch.zeros(1, 1, 32, 32); d[..., 16:] = 1
bl = blur_map(d, 3.0)
check("blur_map: sigma 0 is the same tensor; a step edge becomes a ramp; a flat map stays flat (edges repeated)",
      blur_map(d, 0.0) is d and 0.4 < bl[0, 0, 5, 15].item() < 0.5 and 0.02 < bl[0, 0, 5, 12].item() < 0.2
      and torch.allclose(blur_map(torch.full((1, 3, 9, 9), 0.7), 5.0), torch.full((1, 3, 9, 9), 0.7), atol=1e-6))
eng = new_engine()
o1, _ = eng.step(MOVING[:1]); eng.apply_mod({"control_soft": 0.8}); o2, _ = eng.step(MOVING[:1])
eng.apply_mod({}); eng.reset(); o3, _ = eng.step(MOVING[:1])
check("control_soft is live (apply_mod), clamped to 0..1, and gone again when the modulation is cleared",
      maxdiff(o1, o2) > 1e-4 and torch.equal(o3, REF[:1]) and (eng.apply_mod({"control_soft": 7}) or eng._mod["control_soft"] == 1.0))
eng = new_engine(start_blur=24.0)
enc_in = []
hk = eng.vae.enc.register_forward_pre_hook(lambda m, a_: enc_in.append(a_[0]))
a = run(eng, MOVING[:1])[0]; hk.remove()
want = blur_map(MOVING[:1], 3.0) * 2 - 1
check("start_blur: the picture is started from a blurred camera frame; the depth estimate still sees the sharp one",
      torch.allclose(enc_in[0], want, atol=1e-6) and torch.equal(eng.last_control, new_engine(control_scale=1.0)._cond_for(MOVING[0], None, (64, 64), sd_engine.SDTimings()))
      and not torch.equal(a, REF[:1]))
eng = new_engine(control_grow=16.0)          # 16 px at 512 = 2 px here
run(eng, MOVING[:1], DEPTH[:1])
plain = new_engine(); run(plain, MOVING[:1], DEPTH[:1])
check("control_grow: near (bright) regions of the map grow, nothing gets darker", bool((eng.last_control >= plain.last_control - 1e-6).all())
      and eng.last_control.mean() > plain.last_control.mean() + 1e-3 and torch.allclose(eng.last_control, F.max_pool2d(plain.last_control, 5, 1, 2)))
eng = new_engine(control_soft=0.5)
enc_in = []
hk = eng.vae.enc.register_forward_pre_hook(lambda m, a_: enc_in.append(a_[0]))
run(eng, MOVING[:1]); hk.remove()
check("control_soft also blurs the start image (8 px at 0.5, 1 px on this frame)", torch.allclose(enc_in[0], blur_map(MOVING[:1], 1.0) * 2 - 1, atol=1e-6))
a = run(new_engine(control_soft=0.6, control_every=2, bank_kv=True, steps=2), MOVING, DEPTH)[0]
check("control_soft with reused residuals, banked keys, two steps, supplied depth: runs", bool(torch.isfinite(a).all()))

# --- bank_pick and attn_down
eng = new_engine(bank_pool=2, bank_pick=True, bank_kv=True)
a = run(eng, MOVING)[0]
b = run(new_engine(bank_pool=2, bank_kv=True), MOVING)[0]
t = torch.arange(1 * 16 * 3, dtype=torch.float32).view(1, 16, 3)
eng.bank.aspect = 1.0
check("bank_pick: a banked token is a real token of its 2x2 cell, not the average; same token count as pooling",
      torch.equal(eng.bank.pooled(t)[0], t[0].view(4, 4, 3)[::2, ::2].reshape(4, 3)) and 0 < maxdiff(a, b) < 0.5 and bool(torch.isfinite(a).all()))
per = ctx_per_frame(new_engine(attn_down=2, attn_down_tokens=64, bank_max_tokens=16, control="none"), MOVING[:3])
base_per = ctx_per_frame(new_engine(bank_max_tokens=16, control="none"), MOVING[:3])
check("attn_down=2: the largest self-attention layers (64 tokens) keep all queries and a quarter of the keys; banked layers are untouched",
      sorted(set((q, k) for q, k, _ in per[2])) == [(16, 48), (64, 16)] and sorted(set((q, k) for q, k, _ in base_per[2])) == [(16, 48), (64, 64)], str(per[2]))
a = run(new_engine(attn_down=2, attn_down_tokens=64, bank_max_tokens=16), MOVING)[0]
b = run(old_engine(bank_max_tokens=16), MOVING)[0]
a2 = run(new_engine(attn_down=2, attn_down_tokens=64, bank_max_tokens=16, bank_kv=True), MOVING)[0]
check("attn_down=2: finite, close to and not equal to the full attention; same with banked keys", 0 < maxdiff(a, b) < 0.5 and maxdiff(a, a2) < 1e-5, f"{maxdiff(a, b):.3g} {maxdiff(a, a2):.3g}")
a = run(new_engine(attn_down=2), MOVING)[0]
check("attn_down with its default threshold (2048 tokens) leaves a 64-token model alone (1e-5)", maxdiff(a, REF) < 1e-5)

# --- deep_every
eng = new_engine()
x, tt = torch.randn(1, 4, 8, 8), torch.tensor([500])
res = eng._cn_fn(x, tt, eng._emb, torch.rand(1, 3, 64, 64))
sc = torch.tensor(0.8)
for label, r_ in (("with ControlNet residuals", res), ("without", None)):
    ref_out, _ = eng._unet_fn(x, tt, eng._emb, sc, None, r_, {}, {})
    out, _, deep = eng._unet2_fn(x, tt, eng._emb, sc, None, r_, {}, {}, None)
    out2, _, _ = eng._unet2_fn(x, tt, eng._emb, sc, None, r_, {}, {}, deep)
    check(f"deep_every: the UNet written out block by block equals unet(...) {label}, and a shallow pass on its own inner features equals the full pass (1e-6)",
          maxdiff(out, ref_out) < 1e-6 and maxdiff(out2, ref_out) < 1e-6, f"{maxdiff(out, ref_out):.3g} {maxdiff(out2, ref_out):.3g}")
x6 = torch.randn(1, 4, 6, 10)                    # a latent that is not a multiple of the UNet's stride
ref_out, _ = eng._unet_fn(x6, tt, eng._emb, sc, None, None, {}, {})
out, _, _ = eng._unet2_fn(x6, tt, eng._emb, sc, None, None, {}, {}, None)
check("deep_every: the written-out UNet also matches on an odd-sized latent", maxdiff(out, ref_out) < 1e-6)
eng = new_engine(deep_every=2)
a, tms = run(eng, MOVING)
check("deep_every=2: inner blocks run on frames 0, 2, 4; the others reuse them", [t.shallow for t in tms] == [0, 1, 0, 1, 0, 1] and tms[1].as_ms()["shallow"] == 1)
check("deep_every=2: full frames... frame 0 is the plain picture (1e-5), later frames are close, not equal", maxdiff(a[0], REF[0]) < 1e-5 and 0 < maxdiff(a, REF) < 0.5, f"{maxdiff(a, REF):.3g}")
calls = []
hk = eng.unet.mid_block.register_forward_hook(lambda *_: calls.append(1))
run(eng, MOVING[:4]); hk.remove()
check("deep_every=2: the mid block really runs on every other frame only", len(calls) == 2, str(len(calls)))
eng = new_engine(deep_every=3, bank="none")
a, tms = run(eng, STATIC)
check("deep_every=3 on a still scene: reused inner features are the right ones, so every frame equals the first (1e-5)",
      [t.shallow for t in tms] == [0, 1, 1, 0, 1, 1] and maxdiff(a, a[:1].expand_as(a)) < 1e-5, f"{maxdiff(a, a[:1].expand_as(a)):.3g}")
eng = new_engine(deep_every=2, bank_kv=True)
run(eng, MOVING[:2]); before = dict(eng.bank.prev); run(eng, MOVING[2:3]); n_full = len(eng.bank.prev)
run(eng, MOVING[3:4])
check("deep_every: a shallow frame keeps the inner layers' banked entries", len(before) == n_full == len(eng.bank.prev) > 0)
a, tms = run(new_engine(deep_every=2, control_every=2, bank_kv=True, bank_pool=2, steps=2), MOVING, DEPTH)
check("deep_every + control_every + pooled bank, two steps, supplied depth: runs; shallow frames run no ControlNet",
      bool(torch.isfinite(a).all()) and [t.shallow for t in tms] == [0, 2, 0, 2, 0, 2] and [t.control for t in tms] == [2, 0, 2, 0, 2, 0])
eng = new_engine(deep_every=2); eng._deep_ok = False
a = run(eng, MOVING)[0]
check("deep_every on a UNet it does not know: ignored, the plain picture (1e-5)", maxdiff(a, REF) < 1e-5)

# --- gen_scale and the upscalers
shapes = []
eng = new_engine(width=128, height=128, gen_scale=0.5)
hk = eng.unet.register_forward_pre_hook(lambda m, a_, kw=None: shapes.append(tuple(a_[0].shape[-2:])))
a, tms = run(eng, BIG[:3]); hk.remove()
check("gen_scale 0.5: the UNet works on a quarter of the latents, the picture comes out at full size",
      shapes == [(8, 8)] * 3 and a.shape == (3, 3, 128, 128) and bool(torch.isfinite(a).all()) and eng.last_control.shape[-2:] == (64, 64), str(shapes))
small = run(new_engine(), F.interpolate(BIG[:3], size=(64, 64), mode="bilinear", antialias=True))[0]
check("gen_scale 0.5, plain upscale: exactly the 64 px engine's picture, enlarged", maxdiff(a, F.interpolate(small, size=(128, 128), mode="bilinear")) < 1e-5,
      f"{maxdiff(a, F.interpolate(small, size=(128, 128), mode='bilinear')):.3g}")
a1 = run(new_engine(width=128, height=128, gen_scale=1.0, upscale="guided", upscale_guide="depth"), BIG[:2])[0]
b1 = run(old_engine(width=128, height=128), BIG[:2])[0]
check("gen_scale 1 with an upscaler named: nothing to enlarge, the plain picture exactly", torch.equal(a1, b1))
check("gen_scale picks sizes that are multiples of 16", new_engine(gen_scale=0.75)._gen_hw(512, 512) == (384, 384) and new_engine(gen_scale=0.6)._gen_hw(512, 448) == (304, 272)
      and new_engine()._gen_hw(500, 300) == (500, 300))
for up in ("bicubic", "latent", "guided", "model"):
    eng = new_engine(width=128, height=128, gen_scale=0.5, upscale=up)
    o, tms = run(eng, BIG[:3], DEPTH[:3] if up == "guided" else None)
    check(f"gen_scale 0.5, upscale {up}: a stream runs, full-size finite pictures" + (" (no model file: falls back to bicubic)" if up == "model" else ""),
          o.shape == (3, 3, 128, 128) and bool(torch.isfinite(o).all()) and 0 <= o.min() and o.max() <= 1)
dec_sizes = []
eng = new_engine(width=128, height=128, gen_scale=0.5, upscale="latent")
hk = eng.vae.dec.register_forward_pre_hook(lambda m, a_: dec_sizes.append(tuple(a_[0].shape[-2:])))
run(eng, BIG[:1]); hk.remove()
check("upscale latent: the decoder gets a full-size latent", dec_sizes == [(16, 16)], str(dec_sizes))
try:
    run(new_engine(width=128, height=128, gen_scale=0.5, upscale="magic"), BIG[:1]); ok = False
except ValueError:
    ok = True
check("upscale: an unknown name is an error", ok)

# the guided upscaler on pictures where the right answer is known
yy, xx = torch.meshgrid(torch.arange(128.0), torch.arange(128.0), indexing="ij")
guide_l = ((xx + 0.3 * yy) > 70).float() * 0.6 + 0.2 + 0.1 * torch.sin(yy / 9)          # a sharp slanted edge on a slow wave
guide = guide_l[None].expand(3, -1, -1).contiguous()
truth = torch.stack([0.9 - 0.8 * guide_l, 0.1 + 0.5 * guide_l, 0.5 * torch.ones_like(guide_l)])   # "painted": follows the guide, one channel inverted
shrink = lambda x: F.interpolate(x[None], size=(64, 64), mode="bilinear", antialias=True)[0]
eng = new_engine(width=128, height=128, gen_scale=0.5, upscale="guided")
g_up = eng._upscale(shrink(truth), guide)
eng.cfg.upscale = "bilinear"; b_up = eng._upscale(shrink(truth), guide)
eng.cfg.upscale = "bicubic"; c_up = eng._upscale(shrink(truth), guide)
err = lambda x: (x - truth).abs().mean().item()
check("guided upscale: where the painted picture follows the camera, edges come back (error under a third of bilinear's and under bicubic's), in a channel with inverted contrast too",
      err(g_up) < 0.34 * err(b_up) and err(g_up) < err(c_up) and (g_up[0] - truth[0]).abs().mean() < 0.34 * (b_up[0] - truth[0]).abs().mean(),
      f"guided {err(g_up):.4f} bilinear {err(b_up):.4f} bicubic {err(c_up):.4f}")
check("guided upscale: sharper than bilinear at the edge (RMS gradient; the mean gradient of a clean edge does not change when it blurs)",
      grad2(g_up) > 1.15 * grad2(b_up) and abs(grad2(g_up) / grad2(truth) - 1) < 0.2, f"{grad2(g_up):.4f} {grad2(b_up):.4f} truth {grad2(truth):.4f}")
g2 = torch.Generator().manual_seed(4)
texture = F.interpolate(torch.rand(1, 3, 32, 32, generator=g2), size=(64, 64), mode="bilinear")[0]     # painted texture the camera does not have
flat = torch.full((3, 128, 128), 0.5)
eng.cfg.upscale = "guided"
check("guided upscale: where the camera is flat, painted texture is left exactly as bilinear leaves it (nothing blurred, nothing added)",
      maxdiff(eng._upscale(texture, flat), F.interpolate(texture[None], size=(128, 128), mode="bilinear")[0]) < 1e-6)
noise_guide = (0.5 + 0.2 * torch.randn(3, 128, 128, generator=g2)).clamp(0, 1)
check("guided upscale: camera detail the painted picture does not follow is not copied in (within 0.02 of bilinear)",
      (eng._upscale(shrink(truth), noise_guide) - b_up).abs().mean() < 0.02, f"{(eng._upscale(shrink(truth), noise_guide) - b_up).abs().mean():.4f}")
eng.cfg.upscale_guide = "depth"
eng._guide_d = guide[None]
check("guided upscale with the supplied depth map as guide: same gain on the edge when the camera frame has none",
      err(eng._upscale(shrink(truth), flat)) < 0.34 * err(b_up))
eng._guide_d = None
aa, bb = _local_affine(guide_l[None], truth, 2, 1e-6)
check("the local fit recovers the slopes and offsets of an exact linear relation", abs(aa[0].median().item() + 0.8) < 0.02 and abs(aa[1].median().item() - 0.5) < 0.02
      and abs(bb[0].median().item() - 0.9) < 0.02 and aa[2].abs().max() < 1e-3)
import tempfile                                                                    # noqa: E402
tmpdir = Path(tempfile.mkdtemp(prefix="sd_speed_test_"))
torch.manual_seed(7)
net = SRVGGCompact(num_feat=8, num_conv=3, upscale=2)
torch.save({"params": net.state_dict()}, tmpdir / "up2.pth")
got = load_upscaler(str(tmpdir / "up2.pth"))
check("learned upscaler: an SRVGGNetCompact checkpoint loads with its width, depth and scale read from the weights",
      got.upscale == 2 and len(got.body) == len(net.body) and torch.equal(got(BIG[:1, :, :20, :24]), net(BIG[:1, :, :20, :24]))
      and got(BIG[:1, :, :20, :24]).shape == (1, 3, 40, 48))
check("learned upscaler: the layer names are Real-ESRGAN's (body.N.weight; PReLU weights at odd N)",
      sorted(net.state_dict())[:3] == ["body.0.bias", "body.0.weight", "body.1.weight"] and net.state_dict()["body.1.weight"].shape == (8,))
net4 = SRVGGCompact(num_feat=8, num_conv=2, upscale=4); torch.save(net4.state_dict(), tmpdir / "up4.pth")
eng = new_engine(width=128, height=128, gen_scale=0.5, upscale="model", upscale_model=str(tmpdir / "up4.pth"))
o = run(eng, BIG[:2])[0]
check("upscale model with a 4x checkpoint on a 2x job: runs, result brought down to the frame size", o.shape == (2, 3, 128, 128) and eng._upnet is not None and eng._upnet.upscale == 4
      and bool(torch.isfinite(o).all()))
a = run(new_engine(sharpen=0.5), MOVING)[0]
check("sharpen: more local contrast than the plain picture, still in 0..1", grad(a) > 1.05 * grad(REF) and 0 <= a.min() and a.max() <= 1, f"{grad(a):.4f} {grad(REF):.4f}")

# --- key frames and warping
g3 = torch.Generator().manual_seed(11)
tex = F.interpolate(torch.rand(1, 3, 40, 40, generator=g3), size=(160, 160), mode="bicubic", align_corners=False)[0].clamp(0, 1)
A_, B_ = tex[:, 16:144, 16:144], tex[:, 14:142, 13:141]             # B_(p) = A_(p + (-3, -2)): the content moved 3 right, 2 down
fl = torch.zeros(2, 128, 128); fl[0], fl[1] = -3.0, -2.0
check("_warp: a whole-pixel flow is an exact shift (inside the border)", maxdiff(_warp(A_, fl)[:, 8:-8, 8:-8], B_[:, 8:-8, 8:-8]) < 1e-6)
half = torch.zeros(2, 128, 128); half[0] = 0.5
check("_warp: half a pixel is the mean of two neighbours", torch.allclose(_warp(A_, half)[:, :, :-1], (A_[:, :, :-1] + A_[:, :, 1:]) / 2, atol=1e-6))
eng = new_engine(width=128, height=128, key_every=2, flow_size=128)
f_est = eng._flow(B_, A_)
check("flow (OpenCV DIS): finds a 3 by 2 pixel shift between two frames (median within half a pixel)",
      abs(f_est[0, 16:-16, 16:-16].median().item() + 3) < 0.5 and abs(f_est[1, 16:-16, 16:-16].median().item() + 2) < 0.5,
      f"{f_est[0].median().item():.2f} {f_est[1].median().item():.2f}")
eng.cfg.flow_size = 64
f_est = eng._flow(B_, A_)
check("flow at half size: the vectors are scaled back to full-size pixels", abs(f_est[0, 16:-16, 16:-16].median().item() + 3) < 0.8 and f_est.shape == (2, 128, 128))
check("warp_to before any painted frame: None", eng.warp_to(A_) is None)
eng.cfg.flow_size = 128
o0, _ = eng.step(A_[None])
painted = o0[0]
w1 = eng.warp_to(B_)
shifted = _warp(painted, fl)
check("warp_to: the painted picture moves with the camera (close to the painted picture shifted 3 by 2; far closer than not moving it)",
      (w1 - shifted)[:, 16:-16, 16:-16].abs().mean() < 0.35 * (painted - shifted)[:, 16:-16, 16:-16].abs().mean(),
      f"{(w1 - shifted)[:, 16:-16, 16:-16].abs().mean():.4f} vs {(painted - shifted)[:, 16:-16, 16:-16].abs().mean():.4f}")
check("warp_to on the key frame itself: the painted picture back (1e-3)", maxdiff(eng.warp_to(A_), painted) < 1e-3, f"{maxdiff(eng.warp_to(A_), painted):.3g}")
newobj = A_.clone(); newobj[:, 40:72, 40:72] = torch.tensor([1.0, 1.0, 1.0]).view(3, 1, 1)       # something appears that the key frame never saw
w2 = eng.warp_to(newobj)
k_ = eng._key
fit = (F.interpolate(k_["a"][None], size=(128, 128), mode="bilinear")[0] * _luma(newobj)[None] + F.interpolate(k_["b"][None], size=(128, 128), mode="bilinear")[0]).clamp(0, 1)
check("warp_to: where the camera shows something new the warp is not trusted: the local colour fit of the new camera pixels is shown there, the rest is still the painted picture",
      (w2 - fit)[:, 48:64, 48:64].abs().mean() < 0.25 * (w2 - painted)[:, 48:64, 48:64].abs().mean() + 1e-3 and (w2 - painted)[:, 96:, 96:].abs().mean() < 0.01,
      f"{(w2 - fit)[:, 48:64, 48:64].abs().mean():.4f} {(w2 - painted)[:, 48:64, 48:64].abs().mean():.4f} {(w2 - painted)[:, 96:, 96:].abs().mean():.4f}")
eng = new_engine(width=128, height=128, key_every=3)
a, tms = run(eng, BIG)
check("key_every=3: frames 0 and 3 are painted, the rest are warps with no model pass", [t.warps for t in tms] == [0, 1, 1, 0, 1, 1] and [t.passes for t in tms] == [1, 0, 0, 1, 0, 0]
      and eng.depth.calls == 2 and bool(torch.isfinite(a).all()) and tms[1].as_ms()["warps"] == 1 and tms[1].as_ms()["post"] > 0)
plain128 = run(old_engine(width=128, height=128), BIG[[0, 3]])[0]
check("key_every=3: the painted frames are the plain engine's, fed only those frames", torch.equal(a[[0, 3]], plain128))
a, tms = run(new_engine(width=128, height=128, key_every=2), BIG_STATIC)
check("key_every on a still scene: in-between frames equal the painted one (1e-3)", maxdiff(a[1], a[0]) < 1e-3 and maxdiff(a[3], a[2]) < 1e-3)
eng = new_engine(width=128, height=128, key_every=4)
_, t1 = eng.step(BIG[:1]); _, t2 = eng.step(BIG[1:2]); eng.set_prompt("another prompt"); _, t3 = eng.step(BIG[2:3])
eng.apply_mod({"strength": 0.5}); _, t4 = eng.step(BIG[3:4]); _, t5 = eng.step(BIG[4:5])
check("key_every: a new prompt or a moved slider paints a fresh frame at once", (t1.warps, t2.warps, t3.warps, t4.warps, t5.warps) == (0, 1, 0, 0, 1))
eng = new_engine(width=128, height=128, key_every=2, flow="none")
a, tms = run(eng, BIG[:2])
k_ = eng._key
fit = (F.interpolate(k_["a"][None], size=(128, 128), mode="bilinear")[0] * _luma(BIG[1])[None] + F.interpolate(k_["b"][None], size=(128, 128), mode="bilinear")[0]).clamp(0, 1)
check("flow none: an in-between frame is the key frame's local colour fit applied to the new camera frame", tms[1].warps == 1 and maxdiff(a[1], fit) < 1e-5)
o, tm = new_engine(width=128, height=128, key_every=2).step(BIG[:4])
check("key_every inside one multi-frame call", tm.warps == 2 and tm.passes == 2 and o.shape[0] == 4)
try:
    new_engine(width=128, height=128, key_every=2, flow="psychic").step(BIG[:2]); ok = False
except ValueError:
    ok = True
check("flow: an unknown name is an error", ok)

# --- region of interest: a small square moves over a still background
def squares(n=6, size=128, step=5, start=(20, 24), side=12, seed=9):
    g = torch.Generator().manual_seed(seed)
    bg = F.interpolate(torch.rand(1, 3, 8, 8, generator=g), size=(size, size), mode="bilinear")[0]
    out = []
    for i in range(n):
        f = bg.clone(); y, x = start[0], start[1] + step * i
        f[:, y:y + side, x:x + side] = torch.tensor([0.95, 0.9, 0.1]).view(3, 1, 1)
        out.append(f)
    return torch.stack(out)


SQ = squares()
ROI = dict(width=128, height=128, roi=64, roi_pad=8, roi_feather=4)
check("_place: centred when there is room, pushed inside at the border, on the grid, None when the span is too wide",
      _place(40, 72, 64, 128, 8) == 24 and _place(0, 30, 64, 128, 8) == 0 and _place(100, 128, 64, 128, 8) == 64 and _place(10, 90, 64, 128, 8) is None
      and _place(33, 95, 64, 128, 32) == 32 and _place(34, 97, 64, 128, 32) is None)
eng = new_engine(**ROI)
lat = []
hk = eng.unet.register_forward_pre_hook(lambda m, a_, kw=None: lat.append(tuple(a_[0].shape[-2:])))
a, tms = run(eng, SQ); hk.remove()
check("roi: the first frame is a full pass, later frames repaint a 64 px square (a quarter of the latents)",
      [t.rois for t in tms] == [0, 1, 1, 1, 1, 1] and lat == [(16, 16)] + [(8, 8)] * 5 and [t.passes for t in tms] == [1] * 6, f"{[t.rois for t in tms]} {lat}")
full = run(old_engine(width=128, height=128), SQ)[0]
changed = (a[1] - a[0]).abs().amax(0) > 0
ys, xs = torch.nonzero(changed, as_tuple=True)
check("roi: only pixels near the moving square change; everything else is the cached picture, bit for bit",
      torch.equal(a[0], full[0]) and 0 < changed.float().mean() < 0.25 and ys.min() >= 0 and ys.max() < 64 and xs.max() < 72 and bool(changed[20:32, 24:41].all()),
      f"{changed.float().mean():.3f} y {ys.min()}-{ys.max()} x {xs.min()}-{xs.max()}")
edge = (a[1] - a[0]).abs().amax(0)
ring = edge[ys.min():ys.max() + 1, xs.min()]                    # the outermost changed column: inside the fade, so the step there is small
check("roi: the square is blended in with a fade, not pasted (the outermost changed pixels differ by a fraction of the inner ones)",
      ring.max() < 0.5 * edge[20:32, 24:41].max() + 1e-6, f"{ring.max():.4f} {edge[20:32, 24:41].max():.4f}")
check("roi: the repainted square is close to what a full pass paints there (it sees the frame's noise, control map and bank)",
      (a[1] - full[1])[:, 20:32, 29:41].abs().mean() < 0.5 * (a[0] - full[1])[:, 20:32, 29:41].abs().mean() + 0.02,
      f"{(a[1] - full[1])[:, 20:32, 29:41].abs().mean():.4f} vs stale {(a[0] - full[1])[:, 20:32, 29:41].abs().mean():.4f}")
eng = new_engine(**ROI)
eps_seen = []
run(eng, SQ[:1])
bank_before = dict(eng.bank.prev)
real_paint = eng._paint
eng._paint = lambda f, d, P, tm, crop=None: (eps_seen.append(crop), real_paint(f, d, P, tm, crop))[1]
run(eng, SQ[1:2])
crop = eps_seen[0]
oy, ox = 0, _place(8, 56, 64, 128, 8)
check("roi: the crop gets the whole frame's noise and control map, cut at the square's place",
      crop is not None and torch.equal(crop[1], eng._noise_fixed[..., oy // 8:oy // 8 + 8, ox // 8:ox // 8 + 8]) and crop[0].shape[-2:] == (64, 64)
      and torch.equal(crop[0], eng.last_control[..., oy:oy + 64, ox:ox + 64]), f"ox {ox}")
check("roi: a crop pass leaves the feature bank as the last full pass left it", all(eng.bank.prev[k] is v for k, v in bank_before.items()) and len(bank_before) > 0)
eng = new_engine(**ROI)
a, tms = run(eng, torch.cat([SQ[:2], SQ[1:2], SQ[1:2]]))
check("roi: a frame in which nothing changed costs no pass", [t.passes for t in tms] == [1, 1, 0, 0] and [t.skips for t in tms] == [0, 0, 1, 1] and torch.equal(a[2], a[1]))
eng = new_engine(**ROI)
a, tms = run(eng, torch.cat([SQ[:2], BIG[:1], SQ[2:3]]))
check("roi: when too much changes (a camera move) the frame gets a full pass", [t.rois for t in tms] == [0, 1, 0, 0] and [t.passes for t in tms] == [1, 1, 1, 1], str([t.rois for t in tms]))
eng = new_engine(roi_refresh=3, **ROI)
a, tms = run(eng, SQ)
check("roi_refresh=3: a full pass at least every third frame", [t.rois for t in tms] == [0, 1, 1, 1, 0, 1], str([t.rois for t in tms]))
eng = new_engine(**ROI)
run(eng, SQ[:2]); eng.set_prompt("another prompt"); _, t3 = eng.step(SQ[2:3]); _, t4 = eng.step(SQ[3:4])
check("roi: a new prompt repaints the whole frame", (t3.rois, t4.rois) == (0, 1))
far = squares(n=3, step=45)
a, tms = run(new_engine(**ROI), far)
check("roi: a jump too far for one square is a full pass", [t.rois for t in tms] == [0, 0, 0])
a, tms = run(new_engine(noise="fresh", **ROI), SQ[:3])
check("roi: off with fresh noise (a crop could not match the frame's noise)", [t.rois for t in tms] == [0, 0, 0])
for label, extra, dep in (("banked keys, pooled", dict(bank_kv=True, bank_pool=2), None), ("reused residuals and inner blocks", dict(control_every=2, deep_every=2), None),
                          ("half-size generation with the guided upscaler", dict(gen_scale=0.5, upscale="guided"), None),
                          ("supplied depth, soft control", dict(control_soft=0.5), SQ.mean(1, keepdim=True)), ("two steps, no control", dict(steps=2, control="none"), None),
                          ("key frames", dict(key_every=2), None)):
    a, tms = run(new_engine(**ROI, **extra), SQ, dep)
    check(f"roi with {label}: a stream runs, squares are repainted", bool(torch.isfinite(a).all()) and sum(t.rois for t in tms) >= 2 and a.shape == (6, 3, 128, 128),
          str([t.rois for t in tms]))
a, tms = run(new_engine(width=128, height=128, roi=64, gen_scale=0.75), SQ[:3])
check("roi with a generation size that does not land on whole latents: full passes, no crash", [t.rois for t in tms] == [0, 0, 0] and bool(torch.isfinite(a).all()))

# --- everything together, and the timings
for p in ("fastest",):
    eng = new_engine(preset=p, width=128, height=128, key_every=2, roi=64, roi_pad=8, roi_feather=4, sharpen=0.3, control_soft=0.3, bank_pick=True)
    a, tms = run(eng, SQ, SQ.mean(1, keepdim=True))
    ms = tms[1].as_ms()
    check(f"preset {p} with key frames, roi, sharpening and soft control on top: a stream runs; the timings carry the new counters",
          bool(torch.isfinite(a).all()) and a.shape == (6, 3, 128, 128) and {"warps", "rois", "shallow", "post", "skips", "control", "depth"} <= set(ms), str(ms))
dynamo.reset()
eng = new_engine(compile="backend:aot_eager", deep_every=2, attn_down=2, attn_down_tokens=64, control_soft=0.4, gen_scale=0.5, upscale="guided", width=128, height=128, roi=64,
                 roi_pad=8, roi_feather=4)
try:
    a, tms = run(eng, SQ)
    b = run(new_engine(bank_fill=True, deep_every=2, attn_down=2, attn_down_tokens=64, control_soft=0.4, gen_scale=0.5, upscale="guided", width=128, height=128, roi=64,
                       roi_pad=8, roi_feather=4), SQ)[0]
    check("compile with the second set (shallow passes, soft control, small generation, roi crops): no fallback, same output as uncompiled (1e-4)",
          not eng._compile_failed and maxdiff(a, b) < 1e-4 and sum(t.rois for t in tms) >= 2, f"{eng._compile_failed} {maxdiff(a, b):.3g} {[t.rois for t in tms]}")
    eng2 = new_engine(compile="backend:aot_eager", deep_every=2, key_every=2, roi=64, roi_pad=8, roi_feather=4, width=128, height=128)
    eng2.compile("backend:aot_eager")
    check("compile(): the warm-up runs with key frames, roi and deep_every on and leaves a clean state", not eng2._compile_failed and eng2.n_latents == 0 and eng2._key is None
          and eng2._roi is None and eng2._deep is None)
except Exception as e:      # noqa: BLE001
    check("compile with the second set", False, f"{type(e).__name__}: {e}")
dynamo.reset()

# ---------------------------------------------------------------- 9. the bench's numbers, --sd-opt, and the sweep files
import importlib.util, json                                                        # noqa: E402
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sd_bench", ROOT / "bench" / "sd_bench.py")
sd_bench = importlib.util.module_from_spec(spec); spec.loader.exec_module(sd_bench)
sharp_src = torch.stack([guide, guide.flip(-1)])
m_same = sd_bench.sharpness(sharp_src, sharp_src)
m_blur = sd_bench.sharpness(F.avg_pool2d(sharp_src, 5, 1, 2), sharp_src)
m_shift = sd_bench.sharpness(torch.roll(sharp_src, 9, -1), sharp_src)
check("bench: a blurred output has lower sharp_rms and sharp_at_edges; its mean gradient barely moves (why the RMS is reported)",
      m_blur["sharp_rms"] < 0.7 * m_same["sharp_rms"] and m_blur["sharp_at_edges"] < 0.7 * m_same["sharp_at_edges"] and m_blur["sharp"] > 0.85 * m_same["sharp"]
      and m_same["sharp_ratio"] == 1.0 and m_same["edge_corr"] > 0.99, f"{m_same} {m_blur}")
check("bench: an output whose edges are not where the input's are has a low edge_corr and low sharp_at_edges",
      m_shift["edge_corr"] < 0.3 and m_shift["sharp_at_edges"] < 0.5 * m_same["sharp_at_edges"], str(m_shift))
o = sd_engine.parse_opts(["gen_scale=0.75", "upscale=guided", "bank-kv=1", "roi=256", "control_soft=0.5", "channels_last=off"])
check("--sd-opt: values are typed by the field", o == {"gen_scale": 0.75, "upscale": "guided", "bank_kv": True, "roi": 256, "control_soft": 0.5, "channels_last": False}
      and SDConfig(preset="fast", **o).skip_similar == 0.02, str(o))
bad = 0
for pair in ("nonsense=1", "gen_scale", "roi=big", "bank_kv=maybe"):
    try:
        sd_engine.parse_opts([pair])
    except ValueError:
        bad += 1
check("--sd-opt: an unknown field, a missing value and a value of the wrong type are errors that name the option", bad == 4)
META = ("name", "group", "style", "scene", "prompt", "note", "depth_video")
sweeps = sorted((ROOT / "bench" / "sweeps").glob("sd_speed2*.json"))
ok, n_run, why = len(sweeps) >= 1, 0, ""
seen_fields = set()
for sw in sweeps:
    for entry in json.loads(sw.read_text()):
        cfg = {k: v for k, v in entry.items() if k not in META}
        seen_fields |= set(cfg)
        try:
            SDConfig(**cfg)                                         # as the bench builds it
            if not entry.get("note"):
                raise ValueError("no note")
            if sw.name != "sd_speed2.json":
                continue
            tiny = dict(cfg) | {"width": 128, "height": 128}        # the same options on the tiny models, 128 px
            if tiny.get("roi"):
                tiny |= {"roi": 64, "roi_pad": 8, "roi_feather": 4}
            if tiny.get("compile"):
                tiny["compile"] = "backend:aot_eager"
            eng = new_engine(**tiny)
            a, tms = run(eng, SQ[:4], SQ[:4].mean(1, keepdim=True))
            n_run += 1
            if not (bool(torch.isfinite(a).all()) and a.shape == (4, 3, 128, 128) and not eng._compile_failed):
                raise ValueError("bad output")
        except Exception as e_:      # noqa: BLE001
            ok, why = False, f"{sw.name} {entry.get('name')}: {type(e_).__name__}: {e_}"
dynamo.reset()
check(f"every entry of bench/sweeps/sd_speed2*.json builds an SDConfig and has a note; each of the {n_run} in sd_speed2.json runs a 4-frame stream on the tiny models", ok and n_run > 40, why)
check("the sweep covers every new option", {"bank_pick", "attn_down", "deep_every", "gen_scale", "upscale", "sharpen", "key_every", "flow", "roi", "control_soft", "control_blur",
                                         "control_fine", "control_blocks", "upscale_guide", "control_grow", "start_blur"} <= seen_fields, str(sorted(seen_fields)))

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
        if "mps-guarded" in line:       # a line that says where its operation is kept off MPS
            continue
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
