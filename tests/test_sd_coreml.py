"""The Core ML backend of the SD-Turbo engine (cosmos_stream/sd_coreml.py), without a Mac and without coremltools.

    python tests/test_sd_coreml.py
    python tests/test_sd_coreml.py --export     only the export check: needs the real coremltools and torch.jit.trace
                                                (torch 2.5.1 + coremltools 9.0 + diffusers 0.30, as in venv-mlsd)

What stands in for the real thing:
  * `coremltools`: a small module put into sys.modules. Its CompiledMLModel.predict() refuses any call whose input
    names, shapes or types differ from the table SPECS below. SPECS is written down from Diffusion Studio's converters
    (tiny-cua, demo/fast-eyes/dev/research/diffusion/live: convert_mix.py, convert_fused.py), not from sd_coreml.py.
  * the packages on disk: empty folders with the real names, and a registry.json in the converter's layout.
  * the networks: simple arithmetic, so the test can redo the whole pass in numpy and compare.
  * the tokenizer and the depth estimator: small stand-ins.
The speed options are tested the same way: which graphs are called on which frame, with what, and what comes back.
So this checks our side: the pass around the graphs, the feeds, the config limits, the prompt path, the server
plumbing. It cannot check that the real packages on the Mac have these names, or anything about speed or pictures.
"""
import argparse, asyncio, importlib.machinery, io, json, os, shutil, struct, sys, tempfile, time, types, zlib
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


# ---------------------------------------------------------------- --export: the real converter on tiny random networks
if "--export" in sys.argv:
    # Run with the converter's versions (torch 2.5.1, coremltools 9.0, diffusers 0.30). Conversion works on Linux;
    # loading and running a package does not, so this checks what was written, not what it computes.
    import coremltools as ct
    from diffusers import AutoencoderTiny, ControlNetModel, UNet2DConditionModel
    from cosmos_stream import sd_coreml
    torch.manual_seed(0)
    kw = dict(block_out_channels=(32, 64), layers_per_block=1, cross_attention_dim=32, attention_head_dim=4, norm_num_groups=8,
              down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"))
    unet = UNet2DConditionModel(sample_size=16, in_channels=4, out_channels=4, up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), **kw).eval()
    cn = ControlNetModel(in_channels=4, conditioning_embedding_out_channels=(8, 16, 32, 32), **kw).eval()
    tae = AutoencoderTiny(encoder_block_out_channels=(8, 8, 8, 8), decoder_block_out_channels=(8, 8, 8, 8), num_encoder_blocks=(1, 1, 1, 1),
                          num_decoder_blocks=(1, 1, 1, 1)).eval()
    out = tempfile.mkdtemp(prefix="sdexport_")
    made = sd_coreml.export_size(128, mix_dir=out, functions=("depth", "none"), parts={"unet": unet, "cn": cn, "tae": tae})

    def io(path):
        spec = ct.models.MLModel(path, skip_model_load=True).get_spec()
        fns = spec.description.functions
        if fns:
            return {f.name: ({i.name: tuple(i.type.multiArrayType.shape) for i in f.input}, [o.name for o in f.output]) for f in fns}
        d = spec.description
        return {None: ({i.name: tuple(i.type.multiArrayType.shape) for i in d.input}, [o.name for o in d.output])}

    names = sorted(os.listdir(out))
    check("export: three packages with the names the backend looks for, and nothing else left behind",
          names == ["SDTurbo_Step_depth_128.mlpackage", "TAESD_decoder_128.mlpackage", "TAESD_encoder_128.mlpackage"], str(names))
    st = io(made["step"])
    check("export: the step package has functions depth and none", sorted(st) == ["depth", "none"], str(sorted(st)))
    check("export: function depth takes x_t, timestep, coef, text, cond_depth, scale_depth at the new size and gives x0",
          st["depth"] == ({"x_t": (1, 4, 16, 16), "timestep": (1,), "coef": (2,), "encoder_hidden_states": (1, 77, 32),
                           "cond_depth": (1, 3, 128, 128), "scale_depth": (1,)}, ["x0"]), str(st["depth"]))
    check("export: function none has no control inputs", sorted(st["none"][0]) == ["coef", "encoder_hidden_states", "timestep", "x_t"])
    check("export: TAESD encoder image -> latent, decoder latent -> image, at the new size",
          io(made["encoder"])[None] == ({"image": (1, 3, 128, 128)}, ["latent"]) and io(made["decoder"])[None] == ({"latent": (1, 4, 16, 16)}, ["image"]))
    f = sd_coreml.find_models(out, out + "/none")
    check("export: find_models lists the new size (not usable alone: the 512 px packages are still needed)",
          128 in f["sizes"] and f["sizes"][128]["depth_fn"] == "depth" and f["kind"] is None, str(f["sizes"]))
    for bad in (100, 2048):
        try:
            sd_coreml.export_size(bad, mix_dir=out, parts={"unet": unet, "cn": cn, "tae": tae}); r = False
        except SystemExit as e:
            r = "multiple of 64" in str(e)
        check(f"export: size {bad} is refused with the reason", r)
    import shutil
    shutil.rmtree(out, ignore_errors=True)
    print(f"\n{'FAILED: ' + str(len(FAILS)) if FAILS else 'all passed'}")
    sys.exit(1 if FAILS else 0)

# ---------------------------------------------------------------- the module imports with no coremltools around
real_ct = "coremltools" in sys.modules
from cosmos_stream import sd_coreml                                   # noqa: E402
from cosmos_stream.sd_coreml import SDTurboCoreML, CoreMLGraphs, find_models, available   # noqa: E402
from cosmos_stream.sd_engine import SDConfig, SDTurboStream           # noqa: E402
check("the module imports without importing coremltools", real_ct or "coremltools" not in sys.modules)

# ---------------------------------------------------------------- the stand-in for coremltools
IMG, LAT, TXT = (1, 3, 512, 512), (1, 4, 64, 64), (1, 77, 1024)
STEP_BASE = {"x_t": LAT, "timestep": (1,), "coef": (2,), "encoder_hidden_states": TXT}

RES = [(320, 64), (320, 64), (320, 64), (320, 32), (640, 32), (640, 32), (640, 16), (1280, 16), (1280, 16),
       (1280, 8), (1280, 8), (1280, 8), (1280, 8)]              # convert_mix.py: RES_SHAPES
RES_N = [f"additional_residual_{i}" for i in range(13)]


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
for S_ in (384, 320, 256, 192):                                 # graph sets for other sizes (export_size's names)
    img_, lat_ = (1, 3, S_, S_), (1, 4, S_ // 8, S_ // 8)
    SPECS[f"TAESD_encoder_{S_}"] = {None: ({"image": img_}, "latent")}
    SPECS[f"TAESD_decoder_{S_}"] = {None: ({"latent": lat_}, "image")}
    SPECS[f"SDTurbo_Step_depth_{S_}"] = {"depth": ({"x_t": lat_, "timestep": (1,), "coef": (2,), "encoder_hidden_states": TXT,
                                                    "cond_depth": img_, "scale_depth": (1,)}, "x0")}
SPECS["ControlNet_depth_512"] = {None: ({"sample": LAT, "timestep": (1,), "encoder_hidden_states": TXT, "controlnet_cond": IMG,
                                         "conditioning_scale": (1,)}, RES_N)}
SPECS["SDTurbo_ControlUNet_512"] = {None: ({"sample": LAT, "timestep": (1,), "encoder_hidden_states": TXT}
                                           | {n: (1, c, h, h) for n, (c, h) in zip(RES_N, RES)}, "noise_pred")}
CALLS, COMPILES, LOADS = [], [], []


def net_enc(image):
    L = image.shape[-1] // 8
    z = image.reshape(1, 3, L, 8, L, 8).mean((3, 5))
    return np.concatenate([z, z.mean(1, keepdims=True)], 1).astype(np.float32)


def net_dec(latent):
    return np.repeat(np.repeat(latent[:, :3], 8, 2), 8, 3).astype(np.float32)


def net_eps(x_t, t, emb, conds):
    """conds: list of (cond image, scale). A made-up network: every input moves the result."""
    e = 0.5 * x_t + 0.05 * t / 1000 + 0.3 * float(emb.mean()) + 0.2 * float(np.abs(emb[0, :8]).mean())
    L = x_t.shape[-1]
    for cond, scale in conds:
        e = e + scale * 0.4 * cond.reshape(1, 3, L, 8, L, 8).mean((1, 3, 5))[:, None]
    return e.astype(np.float32)


def net_cn(cond, scale):
    """A made-up ControlNet: residual 0 carries what net_eps adds for a control, the others a small multiple of it."""
    base = scale * 0.4 * cond.reshape(1, 3, 64, 8, 64, 8).mean((1, 3, 5))[:, None]
    out = {}
    for i, (c, h) in enumerate(RES):
        k = 64 // h
        b = base.reshape(1, 1, h, k, h, k).mean((3, 5))
        out[RES_N[i]] = np.ascontiguousarray(np.broadcast_to(b * (1.0 if i == 0 else 0.01 * i), (1, c, h, h))).astype(np.float32)
    return out


def net_cunet(x_t, t, emb, res):
    return (net_eps(x_t, t, emb, []) + res[RES_N[0]][:, :1]).astype(np.float32)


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
        if self.name.startswith("TAESD_encoder"):
            y = net_enc(f["image"])
        elif self.name.startswith("TAESD_decoder"):
            y = net_dec(f["latent"])
        elif self.name.startswith("ControlNet"):
            return net_cn(f["controlnet_cond"], float(f["conditioning_scale"][0]))
        elif self.name.startswith("SDTurbo_ControlUNet"):
            y = net_cunet(f["sample"], float(f["timestep"][0]), f["encoder_hidden_states"], f)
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


# ================================================================ speed options (docs/COREML.md has the table)
# MIX has only what Diffusion Studio's step route needs. MIX3 also has the split packages and sets for 384, 320 and 256 px.
MIX3 = f"{TMP}/mix3"
for n in ("SDTurbo_Step_depth_canny_512", "TAESD_encoder_512", "TAESD_decoder_512", "TextEncoder_sdturbo", "ControlNet_depth_512",
          "SDTurbo_ControlUNet_512") + tuple(f"{k}_{S_}" for S_ in (384, 320, 256) for k in ("SDTurbo_Step_depth", "TAESD_encoder", "TAESD_decoder")):
    package(f"{MIX3}/{n}.mlpackage")
package(f"{MIX3}/SDTurbo_Step_depth_448.mlpackage")           # a step package without its TAESD pair: not a usable size
shutil.copy(f"{MIX}/registry.json", f"{MIX3}/registry.json")
f3 = find_models(MIX3, EMPTY)
check("find_models: the split packages and the sets for other sizes are listed; a set without TAESD is not",
      f3["split"] and sorted(f3["sizes"]) == [256, 320, 384] and f3["sizes"][384]["depth_fn"] == "depth" and f3["depth_fn"] == "depth", str(f3["sizes"]))
check("find_models: a folder with the 512 px packages only has no split route and no other size", found["split"] is None and found["sizes"] == {})

PROMPT = "a watercolor painting of a room"
gsm = torch.Generator().manual_seed(11)
SMOOTH = torch.nn.functional.interpolate(torch.rand(1, 3, 16, 17, generator=gsm), size=(512, 544), mode="bicubic").clamp(0, 1)
FA, FB, FC = (SMOOTH[:, :, :, 6 * k:6 * k + 512].contiguous() for k in (0, 1, 2))          # a textured picture sliding 6 px per frame


def eng_for(mix, **cfg):
    kw = {k: cfg.pop(k) for k in ("split", "depth") if k in cfg}
    e = engine(mix=mix, legacy=EMPTY, config=SDConfig(**cfg), **kw)
    e.set_prompt(PROMPT)
    return e


def names():
    return [c[0] + (f"[{c[1]}]" if c[1] else "") for c in CALLS if not c[0].startswith("TextEncoder")]


E3 = ["TAESD_encoder_512", "SDTurbo_Step_depth_canny_512[depth]", "TAESD_decoder_512"]
base = eng_for(MIX)
base_out, _ = base.step(FA)
check("the same picture as before the speed options were added (default config)", torch.equal(eng_for(MIX3).step(FA)[0], base_out))

# ---- skip_similar
e = eng_for(MIX, skip_similar=0.02); CALLS.clear()
o1, t1 = e.step(FA); n1 = len(CALLS)
o2, t2 = e.step(FA)
check("skip_similar: a frame that did not change is answered with the last picture and no Core ML call",
      n1 == 3 and len(CALLS) == 3 and t2.skips == 1 and t2.passes == 0 and torch.equal(o1, o2) and e.n_latents == 2 and torch.equal(o1, base_out))
o3, t3 = e.step(FB)
check("skip_similar: a frame that moved is painted", t3.passes == 1 and t3.skips == 0 and len(CALLS) == 6 and not torch.equal(o3, o1))
e.cfg.skip_max = 2; e.reset(); CALLS.clear()
sk = [e.step(FA)[1].skips for _ in range(5)]
check("skip_similar: never more than skip_max frames in a row", sk == [0, 1, 1, 0, 1], str(sk))
check("skip_similar: the counters reach the frame header", "skips" in t2.as_ms() and t2.as_ms()["skips"] == 1)

# ---- key frames and warping
e = eng_for(MIX, key_every=2)
check("warp_to before the first painted frame gives None", e.warp_to(FA[0]) is None)
CALLS.clear()
k1, t1 = e.step(FA); n1 = len(CALLS)
k2, t2 = e.step(FB)
check("key_every 2: the second frame is the first one warped: no Core ML call, counted as a warp",
      n1 == 3 and len(CALLS) == 3 and t2.warps == 1 and t2.passes == 0 and t2.as_ms()["post"] > 0 and tuple(k2.shape) == (1, 3, 512, 512))
inner = (slice(None), slice(None), slice(32, 480), slice(32, 474))
moved = torch.roll(k1, -6, dims=3)                             # the picture slid 6 px to the left between the frames
d_moved, d_still = (k2 - moved)[inner].abs().mean().item(), (k2 - k1)[inner].abs().mean().item()
check("key_every 2: the warped frame follows the camera's motion (closer to the painted frame moved 6 px than to it unmoved)",
      d_moved < 0.5 * d_still, f"moved {d_moved:.4f} still {d_still:.4f}")
k3, t3 = e.step(FC)
check("key_every 2: the third frame is painted again", t3.passes == 1 and t3.warps == 0 and len(CALLS) == 6)
w = e.warp_to(FB[0])
check("warp_to (for a server thread): a [3,512,512] picture from the stored key frame, without a pass", tuple(w.shape) == (3, 512, 512) and len(CALLS) == 6)
e.set_prompt("another prompt"); CALLS.clear(); _, t4 = e.step(FA)
check("key_every: a new prompt paints at once, it is never warped from the old picture", t4.passes == 1 and t4.warps == 0)
e = eng_for(MIX, key_every=2, flow="none"); e.step(FA); CALLS.clear(); kf, tf = e.step(FB)
check("key_every with flow none: the local colour fit, no flow, no pass", tf.warps == 1 and not CALLS and float(kf.min()) >= 0 and float(kf.max()) <= 1)
e = eng_for(MIX, key_every=3); CALLS.clear()
kinds = [("w" if e.step(f)[1].warps else "p") for f in (FA, FB, FC, FA, FB, FC)]
check("key_every 3: one painted frame, two warped", kinds == ["p", "w", "w", "p", "w", "w"], str(kinds))

# ---- depth_every, and control_every without the split packages
e = eng_for(MIX, depth_every=2); CALLS.clear()
dc = []
for f in (FA, FB, FC, FA):
    e.step(f); dc.append(e.depth.calls)
conds = [c[2]["cond_depth"] for c in calls("SDTurbo_Step")]
check("depth_every 2: the depth estimate runs on every other frame and the map is held in between",
      dc == [1, 1, 2, 2] and np.array_equal(conds[0], conds[1]) and not np.array_equal(conds[1], conds[2]) and len(conds) == 4, str(dc))
e = eng_for(MIX, control_every=2); CALLS.clear()
dc, tms = [], []
for f in (FA, FB, FC):
    tms.append(e.step(f)[1]); dc.append(e.depth.calls)
check("control_every 2 without the split packages: the step graph runs every frame, the depth map is held on every other one",
      names() == E3 * 3 and dc == [1, 1, 2] and [t.control for t in tms] == [1, 1, 1] and [t.depth for t in tms] == [1, 0, 1], f"{names()} {dc}")
ramp = torch.linspace(0, 1, 512).view(1, 1, 1, 512).expand(1, 1, 512, 512).contiguous()
e = eng_for(MIX, control_every=2); CALLS.clear()
e.step(FA, ramp); e.step(FB, ramp.flip(-1))
conds = [c[2]["cond_depth"] for c in calls("SDTurbo_Step")]
check("control_every without the split packages: depth supplied by the page is never held", not np.array_equal(conds[0], conds[1]))

# ---- control_every with the split packages
e = eng_for(MIX3, control_every=2); CALLS.clear()
s1, t1 = e.step(FA); n_first = names()
s2, t2 = e.step(FB); n_second = names()[len(n_first):]
s3, t3 = e.step(FC); n_third = names()[len(n_first) + len(n_second):]
check("control_every 2 with the split packages: ControlNet graph + UNet graph on the first frame, the UNet graph alone on the next",
      n_first == ["TAESD_encoder_512", "ControlNet_depth_512", "SDTurbo_ControlUNet_512", "TAESD_decoder_512"]
      and n_second == ["TAESD_encoder_512", "SDTurbo_ControlUNet_512", "TAESD_decoder_512"] and n_third == n_first, f"{n_first} {n_second}")
check("control_every 2: counters say one ControlNet pass and one depth estimate per two frames",
      [t.control for t in (t1, t2, t3)] == [1, 0, 1] and [t.depth for t in (t1, t2, t3)] == [1, 0, 1] and [t.passes for t in (t1, t2, t3)] == [1, 1, 1])
u = calls("SDTurbo_ControlUNet")
check("control_every 2: the held frame's UNet gets the very residuals of the frame before",
      all(np.array_equal(u[0][2][n], u[1][2][n]) for n in RES_N) and not np.array_equal(u[1][2][RES_N[0]], u[2][2][RES_N[0]]))
check("the split route gives the fused route's picture (first frame)", torch.allclose(s1, base_out, atol=1e-5), f"{(s1 - base_out).abs().max():.2e}")
e.apply_mod({"control_scale": 0.5}); CALLS.clear(); e.step(FA); e.step(FB)
cn_calls = calls("ControlNet")
check("control_every: a changed control scale is not served from held residuals", len(cn_calls) >= 1 and abs(cn_calls[0][2]["conditioning_scale"][0] - 0.5) < 1e-6)
e.apply_mod({})
e = eng_for(MIX3, control_every=2, split="off"); CALLS.clear(); e.step(FA); e.step(FB)
check("split off: the fused step graph on every frame even though the split packages are there", names() == E3 * 2)
loaded = eng_for(MIX3)
check("the split packages and the other sizes are not loaded until an option needs them", sorted(loaded.graphs.models) == ["dec", "enc", "step:depth", "text"]
      and loaded.graphs.loaded_later == [], str(sorted(loaded.graphs.models)))

# ---- control softness
e = eng_for(MIX3, control_soft=0.5); CALLS.clear()
so, _ = e.step(FA)
u, c = calls("SDTurbo_ControlUNet")[0][2], calls("ControlNet")[0][2]
want_w = [0.25 ** ((12 - i) / 12) for i in range(12)] + [1.0]
raw = net_cn(c["controlnet_cond"], 1.0)
check("control_soft 0.5 with the split packages: each residual is weighted, 0.25 at the finest rising to 1 at the mid block",
      all(np.allclose(u[n], raw[n] * w, atol=1e-6) for n, w in zip(RES_N, want_w)))
plain_cond = calls("SDTurbo_Step")[0][2]["cond_depth"] if calls("SDTurbo_Step") else FA[0].mean(0, keepdim=True)[None].expand(-1, 3, -1, -1).numpy()
check("control_soft: the depth map is blurred (8 px) before the ControlNet sees it", np.abs(c["controlnet_cond"] - plain_cond).mean() > 1e-3
      and abs(float(c["controlnet_cond"].mean()) - float(plain_cond.mean())) < 1e-3)
img_fed = calls("TAESD_encoder")[0][2]["image"]
check("control_soft: the start picture is blurred too", np.abs(img_fed - (FA * 2 - 1).numpy()).mean() > 1e-3)
e = eng_for(MIX, control_soft=0.5); CALLS.clear(); e.step(FA)
check("control_soft without the split packages: the fused graph with a blurred map (the residual fade is left out)",
      names() == E3 and np.abs(calls("SDTurbo_Step")[0][2]["cond_depth"] - c["controlnet_cond"]).max() < 1e-6)
e = eng_for(MIX3); e.step(FA); e.apply_mod({"control_soft": 1.0}); CALLS.clear(); e.step(FA)
u = calls("SDTurbo_ControlUNet")[0][2]
check("control_soft 1 as live modulation: only the mid block's residual is left", not any(u[n].any() for n in RES_N[:12]) and u[RES_N[12]].any())
e = eng_for(MIX3, control_blocks="coarse"); CALLS.clear(); e.step(FA)
u = calls("SDTurbo_ControlUNet")[0][2]
check("control_blocks coarse: the residuals at 64 and 32 latents are zero, the others are kept",
      not any(u[RES_N[i]].any() for i in range(6)) and all(u[RES_N[i]].any() for i in range(6, 13)))

# ---- paint small, show large
e = eng_for(MIX, gen_scale=0.75, upscale="guided")
check("gen_scale without graphs for the smaller size: set back to 1, so the page is told", e.cfg.gen_scale == 1.0 and torch.equal(e.step(FA)[0], base_out))
e = eng_for(MIX3, gen_scale=0.75, upscale="bilinear"); CALLS.clear()
g1, tg = e.step(FA)
check("gen_scale 0.75: encoder, step graph and decoder of the 384 px set run, and the picture comes back at 512",
      names() == ["TAESD_encoder_384", "SDTurbo_Step_depth_384[depth]", "TAESD_decoder_384"] and tuple(g1.shape) == (1, 3, 512, 512)
      and e.cfg.gen_scale == 0.75 and e.graphs.loaded_later == ["the 384 px graphs"], str(names()))
fed = calls("SDTurbo_Step")[0][2]
eps48 = torch.randn((1, 4, 48, 48), generator=torch.Generator().manual_seed(0)).numpy()
small = torch.nn.functional.interpolate(FA, size=(384, 384), mode="bilinear", antialias=True)
z48 = net_enc((small * 2 - 1).numpy())
check("gen_scale: the small pass is the same maths on a 48 x 48 latent with its own fixed noise",
      np.abs(fed["x_t"] - (ca * z48 + cb * eps48)).max() < 1e-4 and tuple(fed["cond_depth"].shape) == (1, 3, 384, 384) and tuple(e.last_control.shape) == (1, 3, 384, 384))
dec = np.clip(net_dec(net_x0(fed["x_t"], 799, fed["coef"], fed["encoder_hidden_states"], [(fed["cond_depth"], 1.0)])) / 2 + 0.5, 0, 1)
up = torch.nn.functional.interpolate(torch.from_numpy(dec), size=(512, 512), mode="bilinear")
check("upscale bilinear: the decoded 384 px picture, enlarged", (g1 - up).abs().max() < 1e-4)
e.cfg.upscale = "guided"; g2, _ = e.step(FA)
check("upscale guided: a 512 px picture in 0..1 that differs from the bilinear one (the camera's fine detail is added)",
      tuple(g2.shape) == (1, 3, 512, 512) and float(g2.min()) >= 0 and float(g2.max()) <= 1 and (g2 - g1).abs().max() > 1e-3)
e.cfg.upscale = "latent"; CALLS.clear(); g3, _ = e.step(FA)
check("upscale latent: the 48 x 48 latent is enlarged and decoded by the 512 px decoder",
      names() == ["TAESD_encoder_384", "SDTurbo_Step_depth_384[depth]", "TAESD_decoder_512"] and tuple(calls("TAESD_decoder")[0][2]["latent"].shape) == (1, 4, 64, 64))
e.cfg.upscale = "model"; e.step(FA)
check("upscale model: not used here, bicubic takes its place", e.cfg.upscale == "bicubic")
e = eng_for(MIX3, gen_scale=0.625, upscale="guided"); CALLS.clear(); e.step(FA)
check("gen_scale 0.625 uses the 320 px set", names()[0] == "TAESD_encoder_320" and e.cfg.gen_scale == 0.625)
e = eng_for(MIX3, gen_scale=0.5, upscale="guided")
check("gen_scale 0.5 (256 px) works too when that set is there", e.cfg.gen_scale == 0.5)
e = eng_for(MIX3, gen_scale=0.75, upscale="guided", key_every=2, skip_similar=0.02); CALLS.clear()
kinds = []
for f in (FA, FB, FC, FC):
    t = e.step(f)[1]; kinds.append("s" if t.skips else ("w" if t.warps else "p"))
check("gen_scale + key_every + skip_similar together: painted small, warped, painted, skipped", kinds == ["p", "w", "p", "s"] and len(CALLS) == 6, str(kinds))

# ---- region of interest
e = eng_for(MIX, roi=256)
check("roi without 256 px graphs: switched off, so the page is told", e.cfg.roi == 0)
e = eng_for(MIX3, roi=256); CALLS.clear()
r1, tr1 = e.step(FA)
FP = FA.clone(); FP[:, :, 200:264, 200:264] = 1 - FP[:, :, 200:264, 200:264]
n_full = names(); r2, tr2 = e.step(FP); n_roi = names()[len(n_full):]
check("roi 256: the first frame is a full pass", n_full == E3 and tr1.rois == 0)
check("roi 256: a small change repaints one 256 px square with the 256 px graphs",
      n_roi == ["TAESD_encoder_256", "SDTurbo_Step_depth_256[depth]", "TAESD_decoder_256"] and tr2.rois == 1 and tr2.passes == 1, str(n_roi))
diff = (r2 - r1).abs().amax(1)[0]
ys, xs = torch.nonzero(diff > 1e-6, as_tuple=True)
check("roi 256: the picture changes only inside a square around the change, which it covers",
      len(ys) > 0 and int(ys.max()) - int(ys.min()) < 256 and int(xs.max()) - int(xs.min()) < 256 and int(ys.min()) <= 200 and int(ys.max()) >= 263, f"{ys.min()} {ys.max()} {xs.min()} {xs.max()}")
fed = calls("SDTurbo_Step")[-1][2]
check("roi 256: the square's noise and depth are cut from the whole frame's", any(
    np.array_equal(fed["x_t"] - ca * net_enc(calls("TAESD_encoder_256")[-1][2]["image"]), cb * eps[:, :, y:y + 32, x:x + 32])
    or np.allclose(fed["x_t"] - ca * net_enc(calls("TAESD_encoder_256")[-1][2]["image"]), cb * eps[:, :, y:y + 32, x:x + 32], atol=1e-5)
    for y in range(0, 33, 1) for x in range(0, 33, 1)))
CALLS.clear(); r3, tr3 = e.step(FP)
check("roi: a frame in which nothing changed costs no pass", not CALLS and tr3.skips == 1 and torch.equal(r3, r2))
CALLS.clear(); r4, tr4 = e.step(FB)
check("roi: when the whole picture moved, a full pass", names() == E3 and tr4.rois == 0)

# ---- options a compiled graph cannot follow, and the presets
e = eng_for(MIX, deep_every=2, attn_down=2, control_half=True, compile="default")
check("deep_every, attn_down, control_half, compile: set back to off", (e.cfg.deep_every, e.cfg.attn_down, e.cfg.control_half, e.cfg.compile) == (1, 1, False, ""))
e = eng_for(MIX, preset="fastest")
check("preset fastest with the 512 px packages only: skip_similar, control_every 2 and depth_size 266 stay; paint-small and deep_every go",
      (e.cfg.skip_similar, e.cfg.control_every, e.cfg.depth_size, e.cfg.gen_scale, e.cfg.upscale, e.cfg.deep_every, e.cfg.attn_down) == (0.02, 2, 266, 1.0, "", 1, 1), str(e.cfg))
CALLS.clear(); e.step(FA); e.step(FB)
check("preset fastest there still paints, and the depth estimator gets the smaller input size", names() == E3 * 2 and e.depth.size == 266)
e = eng_for(MIX3, preset="fastest"); CALLS.clear(); e.step(FA)
check("preset fastest with every package: painted at 384 px and enlarged with the camera as guide",
      e.cfg.gen_scale == 0.75 and e.cfg.upscale == "guided" and names()[0] == "TAESD_encoder_384")
e = eng_for(MIX, preset="fast"); pf, _ = e.step(FA)
check("preset fast: the picture is the plain picture", torch.equal(pf, base_out))
e.compile(); e.warmup()
check("compile() and warmup() are harmless here", e.cfg.compile == "")

# ---- what the page is told, and live switching
e = eng_for(MIX)
si = e.speed_info()
check("speed_info: backend, no memory, no compile", si["backend"] == "coreml" and si["memory"] is False and si["compile"] == "")
if si["options"]:
    check("speed_info with the 512 px packages only: gen_scale, deep_every and roi are fixed; key_every and control_every can be switched",
          si["options"]["gen_scale"] == [1.0] and si["options"]["deep_every"] == [1] and si["options"]["roi"] == [0]
          and si["options"]["key_every"] == [1, 2, 3] and si["options"]["control_every"] == [1, 2, 3], str(si["options"]))
    check("speed_info: the presets are shown as this backend runs them", si["presets"]["fastest"]["gen_scale"] == 1.0 and si["presets"]["fastest"]["deep_every"] == 1
          and si["presets"]["fastest"]["control_every"] == 2 and si["preset"] == "base")
    check("speed_info: one line per option on how it runs here", "works" in si["notes"]["key_every"] and "--export 384" in si["notes"]["gen_scale"]
          and "holds the depth map" in si["notes"]["control_every"])
    r = e.set_speed({"preset": "fastest", "key_every": 2})
    check("set_speed: preset fastest + key_every 2 is taken, cut down to what runs, and starts the stream afresh",
          r == {"changed": True, "reset": True, "compile": False} and e.cfg.key_every == 2 and e.cfg.control_every == 2 and e.cfg.gen_scale == 1.0
          and e.cfg.deep_every == 1 and e.n_latents == 0, f"{r} {e.cfg.gen_scale} {e.cfg.deep_every}")
    si = e.speed_info()
    check("speed_info after it: preset fastest, key_every 2 in the state", si["preset"] == "fastest" and si["state"]["key_every"] == 2 and si["state"]["gen_scale"] == 1.0)
    e.step(FA); CALLS.clear(); _, t = e.step(FB)
    check("after the live switch the second frame is warped", t.warps == 1 and not CALLS)
    r = e.set_speed({"control_soft": 0.4})
    check("set_speed: control_soft alone changes without a reset", r["changed"] and not r["reset"] and e.cfg.control_soft == 0.4 and e.n_latents == 2)
    r = e.set_speed({"preset": "base"})
    check("set_speed: back to base switches all of it off", e.cfg.skip_similar == 0 and e.cfg.control_every == 1 and e.speed_info()["preset"] == "base")
    e3 = eng_for(MIX3); si3 = e3.speed_info()
    check("speed_info with every package: gen_scale 0.75 and 0.625 and roi 256 can be chosen",
          si3["options"]["gen_scale"] == [1.0, 0.75, 0.625] and si3["options"]["roi"] == [0, 256] and si3["presets"]["fastest"]["gen_scale"] == 0.75
          and "works at" in si3["notes"]["gen_scale"] and "residuals are held" in si3["notes"]["control_every"], str(si3["options"]))
    e3.set_speed({"preset": "fastest"}); CALLS.clear(); e3.step(FA)
    check("set_speed fastest there paints at 384 px", names()[0] == "TAESD_encoder_384" and e3.speed_info()["preset"] == "fastest" and not e3.speed_info()["modified"])
    if hasattr(s, "speed_info") and hasattr(s, "_apply_speed"):
        s._apply_config({"speed": {"preset": "faster", "key_every": 2}})
        sp = s.public_config().get("speed") or {}
        check("server: a speed message reaches the Core ML engine and the answer names what it runs",
              eng.cfg.key_every == 2 and eng.cfg.control_every == 2 and sp.get("backend") == "coreml" and sp.get("options", {}).get("deep_every") == [1], str(sp)[:300])
        s._apply_config({"speed": {"preset": "base", "key_every": 1}})
else:
    print("note: this sd_engine has no live speed switching; those checks were left out")

# ---- the one-graph package: frame-level options only
ef = engine(mix=EMPTY, legacy=LEGACY, text_encoder=lambda ids: (torch.from_numpy(net_text(ids.numpy().astype(np.int32))),),
            config=SDConfig(key_every=2, skip_similar=0.02, gen_scale=0.75, upscale="guided", roi=256, control_every=2))
ef.set_prompt(PROMPT); CALLS.clear()
kinds, dcs = [], []
for f in (FA, FB, FC, FC):
    t = ef.step(f)[1]; kinds.append("s" if t.skips else ("w" if t.warps else "p")); dcs.append(ef.depth.calls)
check("one-graph package: key frames and still-frame skipping work; paint-small and roi are switched off",
      kinds == ["p", "w", "p", "s"] and len(CALLS) == 2 and ef.cfg.gen_scale == 1.0 and ef.cfg.roi == 0, f"{kinds} {len(CALLS)}")

# ---- frame work on the Mac GPU, and the way back to the CPU
check("frame work defaults to the depth device's kind: the CPU here", eng_for(MIX).ops.device.type == "cpu")
em = engine(mix=MIX, legacy=EMPTY, config=SDConfig(key_every=2), post_device="mps"); em.set_prompt(PROMPT)
om, tmm = em.step(FA)                                           # this machine has no MPS: the first tensor move fails
check("frame work on a GPU backend that fails moves to the CPU by itself, and the frame is still painted",
      em.ops.device.type == "cpu" and tmm.passes == 1 and torch.equal(om, base_out))
check("... and the stream goes on there", em.step(FB)[1].warps == 1)

# ---- the sweep that mac/bench_mac.py and --bench --sweep print
rows = sd_coreml.sweep(eng_for(MIX, depth=False), 4, say=lambda *_: None)
by = {r["label"].split(":")[0].split(" (")[0]: r for r in rows}
check("sweep with the 512 px packages only: the paint-small rows are skipped with the reason, the others have numbers",
      "skipped" in by["paint at 384 px, guided upscale"] and by["base"]["passes"] == 4 and by["key_every 2"]["warps"] == 2 and by["key_every 2"]["passes"] == 2
      and by["fastest"]["fps"] > 0, str([(r["label"], r.get("skipped", r.get("passes"))) for r in rows]))
rows = sd_coreml.sweep(eng_for(MIX3, depth=False), 4, say=lambda *_: None)
check("sweep with every package: every row runs", not any("skipped" in r for r in rows) and len(rows) == len(sd_coreml.SWEEP))
clip = [(f, None) for f in (FA, FB, FC, FA, FB, FC, FA, FB)]
ec = eng_for(MIX)
rows = sd_coreml.sweep(ec, 3, estimate_depth=True, rows=[("base", {}), ("key 2", {"key_every": 2}), ("faster", {"preset": "faster"}), ("deep", {"deep_every": 2})],
                       say=lambda *_: None, frames=clip)
check("sweep on a clip with estimated depth, as mac/bench_mac.py calls it: 3 frames timed after 5, counters per row, deep_every skipped",
      [r.get("frames") for r in rows[:3]] == [3, 3, 3] and rows[0]["depth"] == 3 and rows[1]["warps"] >= 1 and rows[2]["depth"] < 3
      and "deep_every" in rows[3]["skipped"] and ec.cfg.key_every == 1 and ec.cfg.preset == "", str(rows))

shutil.rmtree(TMP, ignore_errors=True)
print(f"\n{'FAILED: ' + str(len(FAILS)) if FAILS else 'all passed'}")
sys.exit(1 if FAILS else 0)
