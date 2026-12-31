"""The Core ML backend of the SD-Turbo engine (cosmos_stream/sd_coreml.py), without a Mac and without coremltools.

    python tests/test_sd_coreml.py

What stands in for the real thing:
  * `coremltools`: a small module put into sys.modules. Its CompiledMLModel.predict() refuses any call whose input
    names, shapes or types differ from the table SPECS below. SPECS is written down from Diffusion Studio's converters
    (tiny-cua, demo/fast-eyes/dev/research/diffusion/live: convert_mix.py, convert_fused.py), not from sd_coreml.py.
  * the packages on disk: empty folders with the real names, and a registry.json in the converter's layout.
  * the networks: simple arithmetic, so the test can redo the whole pass in numpy and compare.
  * the tokenizer and the depth estimator: small stand-ins.
So this checks our side: the pass around the graphs, the feeds, the config limits, the prompt path, the server
plumbing. It cannot check that the real packages on the Mac have these names, or anything about speed or pictures.
"""
import argparse, asyncio, importlib.machinery, io, json, os, struct, sys, tempfile, time, types, zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- the module imports with no coremltools around
real_ct = "coremltools" in sys.modules
from cosmos_stream import sd_coreml                                   # noqa: E402
from cosmos_stream.sd_coreml import SDTurboCoreML, CoreMLGraphs, find_models, available   # noqa: E402
from cosmos_stream.sd_engine import SDConfig, SDTurboStream           # noqa: E402
check("the module imports without importing coremltools", real_ct or "coremltools" not in sys.modules)

# ---------------------------------------------------------------- the stand-in for coremltools
IMG, LAT, TXT = (1, 3, 512, 512), (1, 4, 64, 64), (1, 77, 1024)
STEP_BASE = {"x_t": LAT, "timestep": (1,), "coef": (2,), "encoder_hidden_states": TXT}


def step_spec(fn):
    spec = dict(STEP_BASE)
    for c in ([] if fn == "none" else fn.split("_")):
        spec[f"cond_{c}"] = IMG; spec[f"scale_{c}"] = (1,)
    return spec


SPECS = {       # package name -> function -> (inputs {name: shape}, output name)
    "TAESD_encoder_512": {None: ({"image": IMG}, "latent")},
    "TAESD_decoder_512": {None: ({"latent": LAT}, "image")},
    "TextEncoder_sdturbo": {None: ({"input_ids": (1, 77)}, "last_hidden_state")},
    "SDTurbo_Step_depth_canny_512": {fn: (step_spec(fn), "x0") for fn in ("none", "depth", "canny", "depth_canny")},
    "SDTurboDepthCN_fused_512": {None: ({"image": IMG, "controlnet_cond": IMG, "encoder_hidden_states": TXT, "timestep": (1,),
                                         "noise": LAT, "coef": (2,), "scale": (1,)}, "out_image")},
}
CALLS, COMPILES, LOADS = [], [], []


def net_enc(image):
    z = image.reshape(1, 3, 64, 8, 64, 8).mean((3, 5))
    return np.concatenate([z, z.mean(1, keepdims=True)], 1).astype(np.float32)


def net_dec(latent):
    return np.repeat(np.repeat(latent[:, :3], 8, 2), 8, 3).astype(np.float32)


def net_eps(x_t, t, emb, conds):
    """conds: list of (cond image, scale). A made-up network: every input moves the result."""
    e = 0.5 * x_t + 0.05 * t / 1000 + 0.3 * float(emb.mean()) + 0.2 * float(np.abs(emb[0, :8]).mean())
    for cond, scale in conds:
        e = e + scale * 0.4 * cond.reshape(1, 3, 64, 8, 64, 8).mean((1, 3, 5))[:, None]
    return e.astype(np.float32)


def net_x0(x_t, t, coef, emb, conds):
    return ((x_t - coef[1] * net_eps(x_t, t, emb, conds)) / coef[0]).astype(np.float32)


def net_text(ids):
    k = (np.arange(1024, dtype=np.float32) + 1) * 0.01
    return (0.5 * np.sin((ids.reshape(77, 1) % 1000 + 1) * k) + 0.001 * np.arange(77).reshape(77, 1))[None].astype(np.float32)


class FakeCompiled:
    def __init__(self, path, compute_units, function_name=None):
        self.name = os.path.basename(path)[:-len(".mlmodelc")]
        if not os.path.isdir(path) or self.name not in SPECS:
            raise RuntimeError(f"no compiled model at {path}")
        if function_name not in SPECS[self.name]:
            raise RuntimeError(f"{self.name} has no function {function_name!r}")
        self.fn, self.units = function_name, compute_units
        self.spec, self.out = SPECS[self.name][function_name]
        LOADS.append((self.name, function_name, compute_units, path))

    def predict(self, feed):
        if set(feed) != set(self.spec):
            raise RuntimeError(f"{self.name}[{self.fn}]: inputs {sorted(feed)} != {sorted(self.spec)}")
        for k, shape in self.spec.items():
            a = feed[k]
            want = np.int32 if k == "input_ids" else np.float32
            if not isinstance(a, np.ndarray) or a.shape != shape or a.dtype != want or not a.flags["C_CONTIGUOUS"]:
                raise RuntimeError(f"{self.name}[{self.fn}].{k}: got {type(a).__name__} {getattr(a, 'shape', None)} {getattr(a, 'dtype', None)}")
        CALLS.append((self.name, self.fn, {k: v.copy() for k, v in feed.items()}))
        f = feed
        if self.name == "TAESD_encoder_512":
            y = net_enc(f["image"])
        elif self.name == "TAESD_decoder_512":
            y = net_dec(f["latent"])
        elif self.name == "TextEncoder_sdturbo":
            y = net_text(f["input_ids"])
        elif self.name.startswith("SDTurbo_Step"):
            conds = [(f[f"cond_{c}"], float(f[f"scale_{c}"][0])) for c in ([] if self.fn == "none" else self.fn.split("_"))]
            y = net_x0(f["x_t"], float(f["timestep"][0]), f["coef"], f["encoder_hidden_states"], conds)
        else:
            xt = f["coef"][0] * net_enc(f["image"]) + f["coef"][1] * f["noise"]
            y = net_dec(net_x0(xt, float(f["timestep"][0]), f["coef"], f["encoder_hidden_states"], [(f["controlnet_cond"], float(f["scale"][0]))]))
        return {self.out: y}


def fake_compile(src, dst):
    os.makedirs(dst); COMPILES.append((src, dst))


fake_ct = types.ModuleType("coremltools")
fake_ct.__spec__ = importlib.machinery.ModuleSpec("coremltools", None)
fake_ct.ComputeUnit = types.SimpleNamespace(CPU_AND_GPU="CPU_AND_GPU", ALL="ALL", CPU_AND_NE="CPU_AND_NE", CPU_ONLY="CPU_ONLY")
fake_ct.models = types.SimpleNamespace(CompiledMLModel=FakeCompiled)
fake_ct.utils = types.SimpleNamespace(compile_model=fake_compile)
sys.modules["coremltools"] = fake_ct


# ---------------------------------------------------------------- packages on disk, as on the Mac
def package(path):
    os.makedirs(f"{path}/Data/com.apple.CoreML/weights")
    for f in ("Manifest.json", "Data/com.apple.CoreML/model.mlmodel", "Data/com.apple.CoreML/weights/weight.bin"):
        Path(path, f).write_text("x")


TMP = tempfile.mkdtemp(prefix="sdcoreml_")
MIX, LEGACY, EMPTY = f"{TMP}/mix", f"{TMP}/legacy", f"{TMP}/empty"
os.environ["ES_COREML_CACHE"] = f"{TMP}/cache"
os.makedirs(EMPTY)
for n in ("SDTurbo_Step_depth_canny_512", "TAESD_encoder_512", "TAESD_decoder_512", "TextEncoder_sdturbo"):
    package(f"{MIX}/{n}.mlpackage")
json.dump({"packages": {
    "SDTurbo_Step_depth_canny_512.mlpackage": {"kind": "step", "controls": ["depth", "canny"],
                                               "functions": {fn: {"inputs": list(step_spec(fn)), "outputs": ["x0"]} for fn in ("none", "depth", "canny", "depth_canny")}},
    "TAESD_encoder_512.mlpackage": {"kind": "taesd_encoder"}, "TextEncoder_sdturbo.mlpackage": {"kind": "textenc"}}},
    open(f"{MIX}/registry.json", "w"))
package(f"{LEGACY}/fused_macos15/SDTurboDepthCN_fused_512.mlpackage")

found = find_models(MIX, LEGACY)
check("find_models: the step package, its depth function, TAESD and the text encoder",
      found["kind"] == "step" and found["depth_fn"] == "depth" and found["none_fn"] == "none" and found["text"] and found["encoder"].startswith(MIX), str(found))
check("find_models: only the fused package -> kind fused", find_models(EMPTY, LEGACY)["kind"] == "fused")
check("find_models: nothing there -> kind None", find_models(EMPTY, EMPTY)["kind"] is None)
ok, why = available(EMPTY, EMPTY)
check("available() says what is missing", not ok and "SDTurbo_Step" in why and EMPTY in why, why)
check("available() with models and coremltools", available(MIX, LEGACY)[0])
try:
    SDTurboCoreML(mix_dir=EMPTY, legacy_dir=EMPTY); raised = False
except FileNotFoundError as e:
    raised = "SDTurbo_Step" in str(e)
check("no models: a FileNotFoundError that names them, before anything is loaded", raised)

# a registry with only the all-controls function (convert_mix.py --only=depth_canny)
MIX2 = f"{TMP}/mix2"
for n in ("SDTurbo_Step_depth_canny_512", "TAESD_encoder_512", "TAESD_decoder_512"):
    package(f"{MIX2}/{n}.mlpackage")
f2 = find_models(MIX2, EMPTY)
check("no registry: the package is found by name, with its all-controls function", f2["kind"] == "step" and f2["depth_fn"] == "depth_canny" and f2["none_fn"] is None and f2["text"] is None, str(f2))


# ---------------------------------------------------------------- stand-ins for the tokenizer and the depth estimator
class FakeTok:
    model_max_length, bos_token_id, eos_token_id, pad_token_id = 77, 49406, 49407, 0

    def __call__(self, text, padding=None, max_length=None, truncation=False, return_tensors=None, add_special_tokens=True):
        ids = [1 + zlib.crc32(w.encode()) % 40000 for w in text.replace(",", " , ").split()]
        if not add_special_tokens:
            return types.SimpleNamespace(input_ids=ids)
        ids = [self.bos_token_id] + ids[:75] + [self.eos_token_id]
        return types.SimpleNamespace(input_ids=torch.tensor([ids + [self.pad_token_id] * (77 - len(ids))]))


class FakeDepth:
    def __init__(self):
        self.ema, self.calls, self.resets = 0.6, 0, 0

    def reset(self):
        self.resets += 1

    def __call__(self, frame):
        self.calls += 1
        return frame.float().mean(0, keepdim=True)[None].expand(-1, 3, -1, -1).clamp(0, 1)


def engine(mix=MIX, legacy=LEGACY, **kw):
    kw.setdefault("depth", FakeDepth())
    cfg = kw.pop("config", None) or SDConfig()
    return SDTurboCoreML(cfg, device="cpu", mix_dir=mix, legacy_dir=legacy, tokenizer=FakeTok(), **kw)


def calls(name=None):
    return [c for c in CALLS if name is None or c[0].startswith(name)]


def acp():
    b = np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=np.float64) ** 2
    return np.cumprod(1 - b)


ACP = acp()
gen = torch.Generator().manual_seed(7)
FRAME = torch.rand(1, 3, 512, 512, generator=gen)
FRAME2 = torch.rand(1, 3, 512, 512, generator=gen)

# ---------------------------------------------------------------- loading
COMPILES.clear(); LOADS.clear(); CALLS.clear()
eng = engine()
check("is an SDTurboStream to the rest of the code, with the same public names",
      isinstance(eng, SDTurboStream) and all(hasattr(eng, k) for k in ("cfg", "device", "dtype", "set_prompt", "apply_mod", "step", "reset", "frames_needed", "last_control", "lora_meta")))
check("device and dtype read well in the server's status line", eng.device == "coreml+cpu" and eng.dtype == "float16" and eng.lora_meta == {} and eng.frames_needed() == 1)
check("memory is reported as unavailable and the bank is off", eng.memory_available is False and eng.cfg.bank == "none" and eng.backend == "coreml")
loaded = {(n, fn): u for n, fn, u, _ in LOADS}
check("loads the depth function only (not none, canny, depth_canny), on CPU+GPU",
      loaded.get(("SDTurbo_Step_depth_canny_512", "depth")) == "CPU_AND_GPU" and not any(fn in ("none", "canny", "depth_canny") for _, fn in loaded), str(loaded))
check("the text encoder goes to CPU + Neural Engine", loaded.get(("TextEncoder_sdturbo", None)) == "CPU_AND_NE")
check("packages are compiled once, into our own cache folder", len(COMPILES) == 4 and all(d.startswith(f"{TMP}/cache/") for _, d in COMPILES), str(COMPILES))
check("a warm-up pass ran through encoder, step graph and decoder", [c[0] for c in CALLS] == ["TAESD_encoder_512", "SDTurbo_Step_depth_canny_512", "TAESD_decoder_512"])
COMPILES.clear(); LOADS.clear()
eng_b = engine()
check("a second load compiles nothing", COMPILES == [] and len(LOADS) == 4)
# Diffusion Studio's own cache is used when its stamp matches, and never written
os.makedirs(f"{MIX}/compiled/TAESD_encoder_512.mlmodelc")
json.dump(CoreMLGraphs._stamp(f"{MIX}/TAESD_encoder_512.mlpackage"), open(f"{MIX}/compiled/TAESD_encoder_512.mlmodelc.src.json", "w"))
before = sorted(os.listdir(f"{MIX}/compiled"))
LOADS.clear(); engine()
enc_path = [p for n, _, _, p in LOADS if n == "TAESD_encoder_512"][0]
check("Diffusion Studio's compiled cache is used when current, and not written", enc_path.startswith(f"{MIX}/compiled/") and sorted(os.listdir(f"{MIX}/compiled")) == before, enc_path)
Path(f"{MIX}/TAESD_encoder_512.mlpackage/Data/com.apple.CoreML/model.mlmodel").write_text("changed!")
COMPILES.clear(); LOADS.clear(); engine()
enc_path = [p for n, _, _, p in LOADS if n == "TAESD_encoder_512"][0]
check("a changed package is recompiled into our cache (theirs is left alone)", len(COMPILES) == 1 and enc_path.startswith(f"{TMP}/cache/") and sorted(os.listdir(f"{MIX}/compiled")) == before)

# ---------------------------------------------------------------- one pass, checked against the same maths in numpy
try:
    eng.step(FRAME); raised = False
except AssertionError:
    raised = True
check("step() before set_prompt() is refused", raised)

CALLS.clear()
eng.set_prompt("a watercolor painting of a room")
check("the prompt is encoded by the Core ML text encoder", len(calls("TextEncoder")) == 1 and eng.prompt == "a watercolor painting of a room")
EMB = calls("TextEncoder")[0][2]["input_ids"]
check("the text encoder gets (1,77) int32 ids: start, words, end, padding", EMB[0, 0] == 49406 and EMB[0, 7] == 49407 and EMB[0, 8] == 0)
emb_np = eng._emb.numpy()

CALLS.clear()
out, tm = eng.step(FRAME)
eps = torch.randn((1, 4, 64, 64), generator=torch.Generator().manual_seed(0)).numpy()
image = (FRAME * 2 - 1).numpy()
cond = FRAME[0].mean(0, keepdim=True)[None].expand(-1, 3, -1, -1).numpy()
t = 799
ca, cb = np.float32(ACP[t] ** 0.5), np.float32((1 - ACP[t]) ** 0.5)
ref_x0 = net_x0(ca * net_enc(image) + cb * eps, t, np.array([ca, cb], np.float32), emb_np, [(cond, 1.0)])
ref = np.clip(net_dec(ref_x0) / 2 + 0.5, 0, 1)
check("output: [1,3,512,512] in 0..1 on the CPU", tuple(out.shape) == (1, 3, 512, 512) and out.dtype == torch.float32 and 0 <= float(out.min()) and float(out.max()) <= 1)
check("the pass equals encode -> a z + b eps -> step graph -> decode, redone in numpy", np.abs(out.numpy() - ref).max() < 1e-4, f"max diff {np.abs(out.numpy() - ref).max():.2e}")
seq = [(c[0], c[1]) for c in CALLS]
check("three Core ML calls per frame: encoder, the depth function, decoder",
      seq == [("TAESD_encoder_512", None), ("SDTurbo_Step_depth_canny_512", "depth"), ("TAESD_decoder_512", None)], str(seq))
feed = calls("SDTurbo_Step")[0][2]
check("strength 0.8 -> timestep 799, coef = [sqrt(acp), sqrt(1-acp)]", feed["timestep"][0] == 799 and np.allclose(feed["coef"], [ca, cb], atol=1e-6))
check("the noise is our engine's: CPU generator, seed from the config", np.abs(feed["x_t"] - (ca * net_enc(image) + cb * eps)).max() < 1e-5)
check("the control image is the depth estimate, the scale the config's", np.abs(feed["cond_depth"] - cond).max() < 1e-6 and feed["scale_depth"][0] == 1.0)
check("last_control is the depth map [1,3,512,512]", tuple(eng.last_control.shape) == (1, 3, 512, 512) and torch.allclose(eng.last_control, torch.from_numpy(cond)))
ms = tm.as_ms()
check("timings: one pass, encode + denoise + decode within the total", tm.passes == 1 and ms["total"] >= ms["encode"] + ms["denoise"] + ms["decode"] - 0.01 and ms["denoise"] > 0, str(ms))
check("n_latents counts frames", eng.n_latents == 1)

out_again, _ = eng.step(FRAME)
check("fixed noise: the same frame gives the same picture", torch.equal(out, out_again))
eng.cfg.noise = "fresh"
o1, _ = eng.step(FRAME); o2, _ = eng.step(FRAME)
check("fresh noise: the picture changes from pass to pass", not torch.equal(o1, o2))
eng.cfg.noise = "fixed"; eng.reset()
out_reset, _ = eng.step(FRAME)
check("reset() starts the noise over: the first picture comes back", torch.equal(out, out_reset) and eng.n_latents == 1 and eng.depth.resets >= 2)
eng.cfg.seed = 5; eng.reset()
o5, _ = eng.step(FRAME)
check("another seed, another picture", not torch.equal(out, o5))
eng.cfg.seed = 0; eng.reset()

# ---------------------------------------------------------------- several frames, several steps, feedback
CALLS.clear()
out2, tm2 = eng.step(torch.cat([FRAME, FRAME2]))
check("two frames in, two frames out, two passes", out2.shape[0] == 2 and tm2.passes == 2 and torch.equal(out2[0], out[0]) and not torch.equal(out2[1], out[0]))

eng.cfg.steps = 2; eng.reset(); CALLS.clear()
o_2, tm = eng.step(FRAME)
ts = [float(c[2]["timestep"][0]) for c in calls("SDTurbo_Step")]
check("two steps: two step-graph calls at timesteps 799 and 400, one encode, one decode", ts == [799.0, 400.0] and tm.passes == 2 and len(calls("TAESD")) == 2, str(ts))
a2 = ACP[400]
c2 = np.array([a2 ** 0.5, (1 - a2) ** 0.5], np.float32)
ref2 = net_x0(c2[0] * ref_x0 + c2[1] * eps, 400, c2, emb_np, [(cond, 1.0)])
check("the second step re-noises the first x0 with the same noise", np.abs(o_2.numpy() - np.clip(net_dec(ref2) / 2 + 0.5, 0, 1)).max() < 1e-4)
eng.cfg.steps = 9; eng.step(FRAME)
check("steps are capped at 4", eng.cfg.steps == 4)
eng.cfg.steps = 1; eng.reset()

eng.cfg.feedback = 0.5; eng.reset(); CALLS.clear()
eng.step(FRAME); eng.step(FRAME2)
x_second = calls("SDTurbo_Step")[1][2]["x_t"]
z_mix = 0.5 * net_enc((FRAME2 * 2 - 1).numpy()) + 0.5 * ref_x0
check("latent feedback blends the previous x0 into the next frame's latent", np.abs(x_second - (ca * z_mix + cb * eps)).max() < 1e-4)
eng.cfg.feedback = 0.0; eng.reset()

# ---------------------------------------------------------------- control: off, scaled, supplied depth
eng.cfg.control = "none"; CALLS.clear()
o_nc, _ = eng.step(FRAME)
f = calls("SDTurbo_Step")[0]
check("control none: the depth function runs with scale 0 and a zero map (the none function is not loaded)",
      f[1] == "depth" and f[2]["scale_depth"][0] == 0 and not f[2]["cond_depth"].any() and eng.last_control is None and not torch.equal(o_nc, out))
eng.cfg.control = "depth"

eng_n = engine(load_none=True)
eng_n.set_prompt("a watercolor painting of a room"); eng_n.cfg.control = "none"; CALLS.clear()
o_n, _ = eng_n.step(FRAME)
check("load_none: with the control off the plain-UNet function runs, and gives the same picture",
      calls("SDTurbo_Step")[0][1] == "none" and set(calls("SDTurbo_Step")[0][2]) == set(STEP_BASE) and torch.allclose(o_n, o_nc, atol=1e-6))
eng_n.cfg.control = "depth"; CALLS.clear(); eng_n.step(FRAME)
check("load_none: with the control on the depth function runs", calls("SDTurbo_Step")[0][1] == "depth")

d0 = eng.depth.calls
depth1 = (torch.linspace(0.2, 0.6, 512).view(1, 1, 1, 512).expand(1, 1, 512, 512)).contiguous()
CALLS.clear(); eng.reset(); eng.step(FRAME, depth1)
cd = calls("SDTurbo_Step")[0][2]["cond_depth"]
check("supplied depth [T,1,H,W] is used as it is: no depth estimate runs", eng.depth.calls == d0)
check("supplied depth is stretched to the full 0..1 range and copied to 3 channels", abs(cd.min()) < 1e-6 and abs(cd.max() - 1) < 1e-5 and np.array_equal(cd[0, 0], cd[0, 2]))
depth_b = depth1 * 0.5
CALLS.clear(); eng.step(FRAME, depth_b)
cd2 = calls("SDTurbo_Step")[0][2]["cond_depth"]
lo, hi = 0.6 * 0.2 + 0.4 * 0.1, 0.6 * 0.6 + 0.4 * 0.3
check("the range of supplied depth is smoothed over time (depth_ema), as in the PyTorch engine",
      abs(cd2.max() - (0.3 - lo) / (hi - lo)) < 1e-4 and cd2.min() == 0, f"{cd2.min()} {cd2.max()}")
eng.reset(); CALLS.clear(); eng.step(FRAME, depth1.expand(1, 3, 512, 512))
check("supplied depth with 3 channels works too", np.abs(calls("SDTurbo_Step")[0][2]["cond_depth"] - cd).max() < 1e-6)
eng.reset(); CALLS.clear()
eng.step(torch.rand(1, 3, 384, 640), torch.rand(1, 1, 384, 640))
check("another frame size is cropped to a square and resized to 512 (frame and depth)", len(calls("SDTurbo_Step")) == 1 and tuple(eng.last_control.shape) == (1, 3, 512, 512))

eng_nd = engine(depth=False)
eng_nd.set_prompt("a room"); CALLS.clear(); eng_nd.step(FRAME)
check("no estimator and no supplied depth: runs without control and says so", calls("SDTurbo_Step")[0][2]["scale_depth"][0] == 0 and eng_nd.last_control is None)

# ---------------------------------------------------------------- live modulation (inherited apply_mod)
eng.reset(); CALLS.clear()
eng.apply_mod({"strength": 0.5, "control_scale": 0.3})
o_mod, _ = eng.step(FRAME)
f = calls("SDTurbo_Step")[0][2]
check("mod: strength and control_scale are used for the pass", f["timestep"][0] == 500 and abs(f["scale_depth"][0] - 0.3) < 1e-6)
check("mod: the config itself is untouched", eng.cfg.strength == 0.8 and eng.cfg.control_scale == 1.0)
eng.apply_mod({"control_scale": 0.0}); CALLS.clear(); eng.step(FRAME)
check("mod: control_scale 0 turns the control off", calls("SDTurbo_Step")[0][2]["scale_depth"][0] == 0 and eng.last_control is None)
eng.apply_mod({}); CALLS.clear(); eng.step(FRAME)
check("mod: {} goes back to the config", calls("SDTurbo_Step")[0][2]["timestep"][0] == 799)

n_text = lambda: len(calls("TextEncoder"))
CALLS.clear()
eng.apply_mod({"prompt_b": "a pencil sketch", "mix": 0.25}); eng.step(FRAME)
e_mix = calls("SDTurbo_Step")[-1][2]["encoder_hidden_states"]
e_b = net_text(FakeTok()("a pencil sketch").input_ids.numpy())
check("mod: prompt_b and mix give lerp(E(prompt), E(prompt_b), mix) to the graph", np.abs(e_mix - (emb_np + 0.25 * (e_b - emb_np))).max() < 1e-5 and n_text() == 1)
eng.apply_mod({"prompt_b": "a pencil sketch", "mix": 0.5}); eng.step(FRAME)
check("mod: a moving mix costs no extra text-encoder pass", n_text() == 1)
eng.apply_mod({"suffix": "at night"}); eng.step(FRAME)
e_sfx = calls("SDTurbo_Step")[-1][2]["encoder_hidden_states"]
check("mod: a suffix is added to the prompt text", np.abs(e_sfx - net_text(FakeTok()("a watercolor painting of a room, at night").input_ids.numpy())).max() < 1e-6)
eng.apply_mod({})

# ---------------------------------------------------------------- prompt emphasis (our PromptEncoder, Core ML text encoder)
eng.set_prompt("a red car"); plain = eng._emb.clone()
eng.set_prompt("a red++ car"); marked = eng._emb.clone()
row = (marked - plain).abs().amax(-1)[0]
check("emphasis: red++ moves only the row of 'red'", row[2] > 1e-3 and float(row[:2].max()) == 0 and float(row[3:].max()) == 0, str(row[:6]))
e0 = torch.from_numpy(net_text(FakeTok()("").input_ids.numpy()))
check("emphasis: the row is E0 + w (E - E0) with w = emph_up squared", torch.allclose(marked[0, 2], e0[0, 2] + 1.44 * (plain[0, 2] - e0[0, 2]), atol=1e-5))
CALLS.clear(); eng.step(FRAME)
check("the weighted embedding is what the step graph gets", np.abs(calls("SDTurbo_Step")[0][2]["encoder_hidden_states"] - marked.numpy()).max() < 1e-6 and eng.prompt == "a red++ car")
eng.set_prompt("a watercolor painting of a room")

# ---------------------------------------------------------------- what the compiled graphs cannot do
eng.cfg.bank = "anchor+prev"; eng.cfg.width, eng.cfg.height = 640, 384
eng.reset()
check("reset() puts bank back to none and the size back to 512 x 512", eng.cfg.bank == "none" and (eng.cfg.width, eng.cfg.height) == (512, 512))
eng.cfg.bank = "prev"; eng.cfg.width = 768
o_b, _ = eng.step(FRAME)
check("step() does the same, and the picture is the one without memory", eng.cfg.bank == "none" and eng.cfg.width == 512 and torch.equal(o_b, out))

# ---------------------------------------------------------------- a package without a depth-only function
eng_dc = engine(mix=MIX2, legacy=EMPTY, text_encoder=lambda ids: (torch.from_numpy(net_text(ids.numpy().astype(np.int32))),))
eng_dc.set_prompt("a watercolor painting of a room"); CALLS.clear()
o_dc, _ = eng_dc.step(FRAME)
f = calls("SDTurbo_Step")[0]
check("depth_canny function: canny gets a zero map and scale 0, and the picture is the same",
      f[1] == "depth_canny" and f[2]["scale_canny"][0] == 0 and not f[2]["cond_canny"].any() and f[2]["scale_depth"][0] == 1 and torch.allclose(o_dc, out, atol=1e-6))
check("no Core ML text encoder: a PyTorch-style text encoder is used instead", len(calls("TextEncoder")) == 0)

# ---------------------------------------------------------------- the one-graph package (fallback)
eng_f = engine(mix=EMPTY, legacy=LEGACY, text_encoder=lambda ids: (torch.from_numpy(net_text(ids.numpy().astype(np.int32))),),
               config=SDConfig(steps=3, feedback=0.4))
check("fused package: steps forced to 1, feedback off", eng_f.graphs.kind == "fused" and eng_f.cfg.steps == 1 and eng_f.cfg.feedback == 0.0)
eng_f.set_prompt("a watercolor painting of a room"); CALLS.clear()
o_f, tm_f = eng_f.step(FRAME)
f = CALLS[0]
check("fused package: one Core ML call per frame with image, noise, coef, scale", len(CALLS) == 1 and f[0] == "SDTurboDepthCN_fused_512" and f[2]["timestep"][0] == 799
      and np.abs(f[2]["noise"] - eps).max() == 0 and np.abs(f[2]["image"] - image).max() < 1e-6 and f[2]["scale"][0] == 1.0)
check("fused package: the same picture as the step route", torch.allclose(o_f, out, atol=1e-4) and tm_f.passes == 1)
eng_f.cfg.control = "none"; CALLS.clear(); eng_f.step(FRAME)
check("fused package: control none -> scale 0", CALLS[0][2]["scale"][0] == 0 and not CALLS[0][2]["controlnet_cond"].any())

# ---------------------------------------------------------------- bad input is named before Core ML sees it
try:
    eng.graphs.denoise(np.zeros((1, 4, 32, 32), np.float32), 799, np.array([0.6, 0.8]), emb_np, None, 0.0); msg = ""
except ValueError as e:
    msg = str(e)
check("a wrong shape is refused with the name and both shapes", "x_t" in msg and "(1, 4, 64, 64)" in msg, msg)

# ---------------------------------------------------------------- through the server's Session (no socket)
from cosmos_stream import server                                      # noqa: E402

args = argparse.Namespace(engine="sd", style="anime", scene="a room", negative_text="", heartbeat=None, jpeg_quality=80)
s = server.Session(eng, args)
s._apply_config({"bank": "anchor+prev", "width": 640, "height": 384, "steps": 2, "prompt": "a red++ ball"})
pc = s.public_config()
check("server config: the page is told bank none and 512 x 512 after asking for memory and another size",
      pc["bank"] == "none" and (pc["width"], pc["height"]) == (512, 512) and pc["steps"] == 2 and eng.prompt == "a red++ ball", str(pc))
s._apply_config({"steps": 1})


def parse(b):
    (n,) = struct.unpack("<I", b[:4])
    return json.loads(b[4:4 + n]), Image.open(io.BytesIO(b[4 + n:])).convert("RGB")


def run_worker(s, n_frames=2):
    out = []

    async def go():
        loop, q = asyncio.get_running_loop(), asyncio.Queue(maxsize=256)
        s.start(loop, q)
        s.set_mod({"strength": 0.6})
        for i in range(n_frames):
            buf = io.BytesIO(); Image.new("RGB", (640, 480), (40 * i + 60, 120, 200)).save(buf, "JPEG")
            s.push_frame(struct.pack("<d", float(i)) + buf.getvalue())
            t0 = time.time()
            while time.time() - t0 < 10:
                await asyncio.sleep(0.02)
                if any(isinstance(x, bytes) and parse(x)[0].get("kind") == "frame" and parse(x)[0]["t"] == float(i) for x in list(q._queue)):
                    break
        await asyncio.sleep(0.1)
        await loop.run_in_executor(None, s.stop)
        while not q.empty():
            out.append(q.get_nowait())
    asyncio.run(go())
    return out


s._apply_config({"preview": "control"}); CALLS.clear()
msgs = run_worker(s)
errors = [m for m in msgs if isinstance(m, str) and '"error"' in m]
heads = [parse(m) for m in msgs if isinstance(m, bytes)]
frames_out = [(h, im) for h, im in heads if h.get("kind") == "frame"]
controls = [(h, im) for h, im in heads if h.get("kind") == "control"]
check("server worker: camera frames go through the engine, no error", not errors and len(frames_out) == 2, str(errors)[:300])
check("server worker: output frames are 512 x 512 with timings", bool(frames_out) and frames_out[0][1].size == (512, 512) and frames_out[0][0]["ms"]["passes"] == 1)
check("server worker: the depth preview is sent (256 px wide)", len(controls) == 2 and controls[0][1].width == 256)
check("server worker: the live strength reached the step graph", bool(calls("SDTurbo_Step")) and calls("SDTurbo_Step")[-1][2]["timestep"][0] == 599)

import shutil                                                          # noqa: E402
shutil.rmtree(TMP, ignore_errors=True)
print(f"\n{'FAILED: ' + str(len(FAILS)) if FAILS else 'all passed'}")
sys.exit(1 if FAILS else 0)
