"""SDTurboCoreML: the SD-Turbo engine with its denoise pass on Core ML (Apple Silicon only).

Same public surface as sd_engine.SDTurboStream, so the server can use either. What changes is where the networks run:

  SDTurboStream (sd_engine.py)   UNet, ControlNet and TAESD in PyTorch on the Mac GPU (MPS)
  SDTurboCoreML (this file)      the compiled Core ML graphs that Diffusion Studio already built on the owner's Mac:
                                 one "step" graph with the depth ControlNet fused into the SD-Turbo UNet
                                 (x_t -> x0), and TAESD encoder / decoder graphs around it

Kept from our engine: the noise (same generator, same seed, so the same values), the noise schedule and step maths,
the depth estimate (Depth Anything V2 Small in PyTorch, or depth supplied by the page), the stretch of supplied depth,
prompt emphasis and the embedding cache (sd_engine.PromptEncoder), live modulation (apply_mod), latent feedback.

Not available here: the memory (feature bank). It replaces the UNet's self-attention processors at run time, and a
compiled graph has no such hook. cfg.bank is forced to "none" and `memory_available` is False. docs/COREML.md says how
to re-export the graph with the banked features as inputs. Also fixed: 512 x 512 (the graphs have fixed shapes).

Models (found, never downloaded; see docs/COREML.md for where each name comes from):
  ~/devlocal/models/coreml/sd-turbo-controlnet-mix/      (env MIX_DIR, as in Diffusion Studio's sdmix.py)
      SDTurbo_Step_depth_canny_512.mlpackage   functions none / depth / canny / depth_canny, listed in registry.json
      TAESD_encoder_512.mlpackage, TAESD_decoder_512.mlpackage, TextEncoder_sdturbo.mlpackage (optional)
  ~/devlocal/models/coreml/sd-turbo-depth-controlnet/    (fallback when there is no step package)
      fused_macos15/SDTurboDepthCN_fused_512.mlpackage   one graph, TAESD inside: one step only, no latent feedback

coremltools is imported only when the graphs are loaded, so this module imports on any machine.

NOT RUN ON A MAC. Everything Core ML is in CoreMLGraphs; tests/test_sd_coreml.py runs the whole step() path against a
stand-in for coremltools that checks the input names, shapes and types written down in Diffusion Studio's converters.

    python -m cosmos_stream.sd_coreml            what was found on this machine
    python -m cosmos_stream.sd_coreml --bench 30 load the graphs and time 30 passes (no camera, depth supplied)
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .engine import Timings
from .sd_engine import PromptEncoder, SDConfig, SDTurboStream

SIZE, LATENT, TEXT_SHAPE = 512, 64, (1, 77, 1024)
MODELS = os.path.expanduser("~/devlocal/models")
STEP_MAX = 4


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def find_models(mix_dir: str | None = None, legacy_dir: str | None = None) -> dict:
    """Look for Diffusion Studio's Core ML packages. Opens no model. -> dict with "kind": "step", "fused" or None."""
    mix = os.path.expanduser(mix_dir or os.environ.get("MIX_DIR") or f"{MODELS}/coreml/sd-turbo-controlnet-mix")
    legacy = os.path.expanduser(legacy_dir or os.environ.get("ES_COREML_LEGACY") or f"{MODELS}/coreml/sd-turbo-depth-controlnet")
    out = {"mix_dir": mix, "legacy_dir": legacy, "kind": None, "step": None, "depth_fn": None, "none_fn": None,
           "encoder": None, "decoder": None, "text": None, "fused": None}
    # The step package: one function per subset of its ControlNets. registry.json lists them (convert_mix.py writes it).
    cands = []
    for name, v in ((_read_json(f"{mix}/registry.json") or {}).get("packages") or {}).items():
        if isinstance(v, dict) and v.get("kind") == "step" and "depth" in (v.get("controls") or []) and os.path.isdir(f"{mix}/{name}"):
            cands.append((len(v["controls"]), name, list(v.get("functions") or [])))
    if not cands:               # no registry: go by the file name, and assume only the all-controls function exists
        for p in sorted(glob.glob(f"{mix}/SDTurbo_Step_*_512.mlpackage")):
            ctrl = os.path.basename(p)[len("SDTurbo_Step_"):-len("_512.mlpackage")].split("_")
            if "depth" in ctrl:
                cands.append((len(ctrl), os.path.basename(p), ["_".join(ctrl)]))
    if cands:
        _, name, fns = min(cands)
        with_depth = [f for f in fns if "depth" in f.split("_")]
        if with_depth:
            out["step"] = f"{mix}/{name}"
            out["depth_fn"] = min(with_depth, key=lambda f: len(f.split("_")))      # "depth" when it was built
            out["none_fn"] = "none" if "none" in fns else None
    for d in (mix, legacy):
        enc, dec = f"{d}/TAESD_encoder_512.mlpackage", f"{d}/TAESD_decoder_512.mlpackage"
        if os.path.isdir(enc) and os.path.isdir(dec):
            out["encoder"], out["decoder"] = enc, dec
            break
    if os.path.isdir(f"{mix}/TextEncoder_sdturbo.mlpackage"):
        out["text"] = f"{mix}/TextEncoder_sdturbo.mlpackage"
    for v in ("fused_macos15", "fused_macos14"):
        if os.path.isdir(f"{legacy}/{v}/SDTurboDepthCN_fused_512.mlpackage"):
            out["fused"] = f"{legacy}/{v}/SDTurboDepthCN_fused_512.mlpackage"
            break
    if out["step"] and out["encoder"]:
        out["kind"] = "step"
    elif out["fused"]:
        out["kind"] = "fused"
    return out


def available(mix_dir: str | None = None, legacy_dir: str | None = None) -> tuple[bool, str]:
    """(usable, one line saying why or why not). Imports nothing heavy."""
    found = find_models(mix_dir, legacy_dir)
    if found["kind"] is None:
        return False, (f"no Core ML step package (SDTurbo_Step_*depth*_512.mlpackage with TAESD_encoder_512 and "
                       f"TAESD_decoder_512) in {found['mix_dir']} and no fused package in {found['legacy_dir']}")
    if importlib.util.find_spec("coremltools") is None:
        return False, "the models are there but coremltools is not installed (pip install 'coremltools>=8.0')"
    what = os.path.basename(found["step"]) + f" [{found['depth_fn']}]" if found["kind"] == "step" else os.path.basename(found["fused"])
    return True, f"{found['kind']} graph: {what}"


def _f32(a, shape, name):
    a = np.ascontiguousarray(a, dtype=np.float32)          # fp32 at the package boundary (fp16 maths inside the graph)
    if a.shape != tuple(shape):
        raise ValueError(f"{name}: shape {a.shape}, the Core ML graph takes {tuple(shape)}")
    return a


class CoreMLGraphs:
    """Every Core ML call of this backend, and nothing else. Arrays in and out are numpy float32.

    Names and shapes are those of Diffusion Studio's converters (tiny-cua, demo/fast-eyes/dev/research/diffusion/live):
      step function      x_t (1,4,64,64), timestep (1,), coef (2,) = [sqrt(acp_t), sqrt(1 - acp_t)],
                         encoder_hidden_states (1,77,1024), per ControlNet in the function name: cond_<name>
                         (1,3,512,512) in 0..1 and scale_<name> (1,)  ->  x0 (1,4,64,64)        convert_mix.py:130-149, 173-203
      TAESD encoder      image (1,3,512,512) in -1..1 -> latent (1,4,64,64)                      convert_mix.py:206-213
      TAESD decoder      latent -> image
      text encoder       input_ids (1,77) int32 -> last_hidden_state (1,77,1024)                 convert_mix.py:216-236
      fused package      image, controlnet_cond, encoder_hidden_states, timestep, noise (1,4,64,64), coef (2,),
                         scale (1,) -> out_image (1,3,512,512) in -1..1                          convert_fused.py:70-85
    Packages are compiled once to .mlmodelc and loaded from there, as sdmix.py does (an .mlpackage is recompiled on
    every load). Diffusion Studio's own cache (<package folder>/compiled) is used when it is current; it is never
    written. Our copies go to ~/devlocal/models/coreml/electricsheep-compiled (env ES_COREML_CACHE).
    """

    def __init__(self, found: dict, compute: str = "cpu_gpu", cache_dir: str | None = None, load_none: bool = False):
        import coremltools as ct                      # only here: the module must import without it
        if found.get("kind") not in ("step", "fused"):
            raise FileNotFoundError(available(found.get("mix_dir"), found.get("legacy_dir"))[1])
        self.ct, self.found, self.kind = ct, found, found["kind"]
        units = {"cpu_gpu": ct.ComputeUnit.CPU_AND_GPU, "all": ct.ComputeUnit.ALL, "cpu_ne": ct.ComputeUnit.CPU_AND_NE,
                 "cpu": ct.ComputeUnit.CPU_ONLY}
        self.compute, self.cu = compute, units[compute]
        self.cache_dir = os.path.expanduser(cache_dir or os.environ.get("ES_COREML_CACHE") or f"{MODELS}/coreml/electricsheep-compiled")
        self.models, self.last_fn = {}, None
        self.depth_fn, self.none_fn = found.get("depth_fn"), None
        self._zero_cond = np.zeros((1, 3, SIZE, SIZE), np.float32)
        t0 = time.time()
        if self.kind == "step":
            self._load("enc", found["encoder"])
            self._load("dec", found["decoder"])
            self._load("step:" + self.depth_fn, found["step"], self.depth_fn)
            if load_none and found.get("none_fn"):   # 10 ms faster with the control off, about 2 GB more memory
                self.none_fn = found["none_fn"]
                self._load("step:" + self.none_fn, found["step"], self.none_fn)
        else:
            self._load("fused", found["fused"])
        if found.get("text"):                         # CPU + Neural Engine, so a new prompt never waits for the GPU
            self._load("text", found["text"], units=ct.ComputeUnit.CPU_AND_NE)
        self.load_s = time.time() - t0

    # ---- loading
    @staticmethod
    def _stamp(path):
        """Size and mtime of every file of a package but Manifest.json (coremltools rewrites that one on every open).
        Same stamp as sdmix.Engine._source_stamp, so its cache can be recognised."""
        st = {}
        for root, _, files in os.walk(path):
            for fn in files:
                if fn != "Manifest.json":
                    p = os.path.join(root, fn); s = os.stat(p)
                    st[os.path.relpath(p, path)] = [s.st_size, s.st_mtime_ns]
        return st

    def _compiled(self, path):
        name = os.path.basename(path)[:-len(".mlpackage")] + ".mlmodelc"
        stamp = self._stamp(path)
        for d in (os.path.join(os.path.dirname(path), "compiled"), self.cache_dir):
            dst = os.path.join(d, name)
            if os.path.isdir(dst) and _read_json(dst + ".src.json") == stamp:
                return dst
        import shutil
        os.makedirs(self.cache_dir, exist_ok=True)
        dst = os.path.join(self.cache_dir, name)
        tmp = dst[:-len(".mlmodelc")] + f".tmp{os.getpid()}.mlmodelc"
        self.ct.utils.compile_model(path, tmp)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        os.rename(tmp, dst)
        with open(dst + ".src.json", "w") as f:
            json.dump(stamp, f)
        return dst

    def _load(self, key, path, function_name=None, units=None):
        self.models[key] = self.ct.models.CompiledMLModel(self._compiled(path), units or self.cu, function_name=function_name)

    @property
    def has_text(self) -> bool:
        return "text" in self.models

    # ---- calls
    def encode(self, image):
        return np.asarray(self.models["enc"].predict({"image": _f32(image, (1, 3, SIZE, SIZE), "image")})["latent"], np.float32)

    def decode(self, latent):
        return np.asarray(self.models["dec"].predict({"latent": _f32(latent, (1, 4, LATENT, LATENT), "latent")})["image"], np.float32)

    def denoise(self, x_t, t: int, coef, emb, cond=None, scale: float = 0.0):
        """One pass x_t -> x0. cond None or scale 0: no control (the plain-UNet function if it is loaded, else the
        depth function with scale 0, which is what sdmix does too)."""
        on = cond is not None and scale != 0
        fn = self.depth_fn if on or self.none_fn is None else self.none_fn
        feed = {"x_t": _f32(x_t, (1, 4, LATENT, LATENT), "x_t"), "timestep": np.array([t], np.float32),
                "coef": _f32(coef, (2,), "coef"), "encoder_hidden_states": _f32(emb, TEXT_SHAPE, "encoder_hidden_states")}
        for c in ([] if fn == "none" else fn.split("_")):       # a function built with more ControlNets: the others get 0
            use = on and c == "depth"
            feed[f"cond_{c}"] = _f32(cond, (1, 3, SIZE, SIZE), "cond_depth") if use else self._zero_cond
            feed[f"scale_{c}"] = np.array([scale if use else 0.0], np.float32)
        self.last_fn = fn
        return np.asarray(self.models["step:" + fn].predict(feed)["x0"], np.float32)

    def fused(self, image, cond, emb, t: int, noise, coef, scale: float):
        """The one-graph package: TAESD encode, noise, ControlNet, UNet, x0, TAESD decode in a single call."""
        on = cond is not None and scale != 0
        feed = {"image": _f32(image, (1, 3, SIZE, SIZE), "image"),
                "controlnet_cond": _f32(cond, (1, 3, SIZE, SIZE), "controlnet_cond") if on else self._zero_cond,
                "encoder_hidden_states": _f32(emb, TEXT_SHAPE, "encoder_hidden_states"),
                "timestep": np.array([t], np.float32), "noise": _f32(noise, (1, 4, LATENT, LATENT), "noise"),
                "coef": _f32(coef, (2,), "coef"), "scale": np.array([scale if on else 0.0], np.float32)}
        self.last_fn = "fused"
        return np.asarray(self.models["fused"].predict(feed)["out_image"], np.float32)

    def text(self, input_ids):
        ids = np.ascontiguousarray(input_ids, dtype=np.int32).reshape(1, 77)
        return np.asarray(self.models["text"].predict({"input_ids": ids})["last_hidden_state"], np.float32)

    def warm(self):
        """One throw-away pass: the first call of a graph is slow (about 3 s measured in Diffusion Studio)."""
        emb, img = np.zeros(TEXT_SHAPE, np.float32), np.zeros((1, 3, SIZE, SIZE), np.float32)
        lat, coef = np.zeros((1, 4, LATENT, LATENT), np.float32), np.array([0.6, 0.8], np.float32)
        if self.kind == "step":
            self.decode(self.denoise(self.encode(img), 799, coef, emb, self._zero_cond + 0.5, 1.0))
            if self.none_fn:
                self.denoise(lat, 799, coef, emb, None, 0.0)
        else:
            self.fused(img, self._zero_cond + 0.5, emb, 799, lat, coef, 1.0)


class _CoreMLText:
    """Makes the Core ML text encoder look like transformers' CLIPTextModel to PromptEncoder: text(ids)[0] -> [1,77,1024]."""

    def __init__(self, graphs):
        self.graphs = graphs

    def __call__(self, ids: torch.Tensor):
        return (torch.from_numpy(self.graphs.text(ids.detach().cpu().numpy())),)


def _square(x: torch.Tensor, antialias: bool = True) -> torch.Tensor:
    """[C,H,W] -> [C,512,512]: centre crop to a square, then resize (on the CPU)."""
    H, W = x.shape[-2:]
    if (H, W) == (SIZE, SIZE):
        return x
    s = min(H, W)
    top, left = (H - s) // 2, (W - s) // 2
    return F.interpolate(x[None, :, top:top + s, left:left + s].float(), size=(SIZE, SIZE), mode="bilinear", antialias=antialias)[0]


class SDTurboCoreML(SDTurboStream):
    """SDTurboStream with the denoise pass on Core ML. set_prompt, apply_mod and the modulated embedding are inherited
    unchanged; loading, reset and step are replaced. `device` is the PyTorch device for the depth estimate (and for the
    text encoder when there is no Core ML one): "mps" on a Mac by default."""

    backend = "coreml"
    memory_available = False          # the feature bank needs a re-exported graph (docs/COREML.md)

    def __init__(self, config: SDConfig | None = None, device: str | None = None, model: str = "stabilityai/sd-turbo",
                 depth_model: str | None = "depth-anything/Depth-Anything-V2-Small-hf", compute: str = "cpu_gpu",
                 mix_dir: str | None = None, legacy_dir: str | None = None, load_none: bool = False, warm: bool = True,
                 graphs=None, tokenizer=None, text_encoder=None, depth=None):
        """graphs, tokenizer, text_encoder, depth: stand-ins for tests. depth=False: no depth estimator at all
        (control then needs depth from the page)."""
        self.cfg = config or SDConfig()
        if graphs is None:
            found = find_models(mix_dir, legacy_dir)
            if found["kind"] is None:
                raise FileNotFoundError(available(mix_dir, legacy_dir)[1])
            graphs = CoreMLGraphs(found, compute, load_none=load_none)
        self.graphs = graphs
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.torch_device = torch.device(device)
        half = self.torch_device.type in ("mps", "cuda")
        self.device = f"coreml+{self.torch_device.type}"       # a string: the server prints it and looks for "mps" in it
        self.dtype = "float16"                                 # the graphs compute in fp16; arrays cross as fp32

        local = f"{MODELS}/{model}"                            # Diffusion Studio's copy, else the Hugging Face cache
        src = local if os.path.isdir(f"{local}/tokenizer") else model
        if tokenizer is None:
            from transformers import CLIPTokenizer
            tokenizer = CLIPTokenizer.from_pretrained(src, subfolder="tokenizer")
        self.tok = tokenizer
        text_dev, text_dtype = torch.device("cpu"), torch.float32
        if text_encoder is None and getattr(graphs, "has_text", False):
            text_encoder = _CoreMLText(graphs)
        elif text_encoder is None:
            from transformers import CLIPTextModel
            text_dev, text_dtype = self.torch_device, (torch.float16 if half else torch.float32)
            try:
                text_encoder = CLIPTextModel.from_pretrained(src, subfolder="text_encoder", variant="fp16", torch_dtype=text_dtype)
            except Exception:
                text_encoder = CLIPTextModel.from_pretrained(src, subfolder="text_encoder", torch_dtype=text_dtype)
            text_encoder = text_encoder.to(text_dev).eval()
        self.text = text_encoder
        self.encode = PromptEncoder(self.tok, self.text, text_dev, text_dtype)

        # SD-Turbo's schedule (scheduler_config.json: scaled_linear, 0.00085 to 0.012, 1000 steps, epsilon prediction).
        # Written out here so no file is fetched; the graphs have the epsilon formula for x0 built in.
        betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2
        self._acp = torch.cumprod(1 - betas, 0).double().numpy()
        self.pred = "epsilon"

        if depth is None and depth_model:
            from .depth import DepthEstimator
            depth = DepthEstimator(self.torch_device, torch.float16 if half else torch.float32, depth_model, self.cfg.depth_ema)
        self.depth = depth or None
        self.bank = None
        self.lora_meta, self.prompt, self._emb = {}, "", None
        self._mod: dict = {}
        self._mix_key, self._mix_emb = None, None
        self._emb_src, self._emb_np = None, None
        self.last_control = None
        self._told = set()
        self.reset()
        if warm and hasattr(graphs, "warm"):
            graphs.warm()

    # ------------------------------------------------------------------ state
    def _say_once(self, text):
        if text not in self._told:
            self._told.add(text); print(f"[sd-coreml] {text}", flush=True)

    def _clamp_cfg(self):
        """Bring the config back to what the compiled graphs can do, so the page is told the truth."""
        cfg = self.cfg
        if (cfg.width, cfg.height) != (SIZE, SIZE):
            self._say_once(f"the Core ML graphs are {SIZE} x {SIZE} only; size set back")
            cfg.width = cfg.height = SIZE
        if cfg.bank != "none":
            self._say_once("no memory (feature bank) in the Core ML backend; bank set to none")
            cfg.bank = "none"
        cfg.steps = min(max(int(cfg.steps), 1), STEP_MAX)
        if self.graphs.kind == "fused" and (cfg.steps != 1 or cfg.feedback > 0):
            self._say_once("the one-graph package does one step and has no latent feedback; steps set to 1")
            cfg.steps, cfg.feedback = 1, 0.0

    def reset(self):
        self._clamp_cfg()
        self.n_latents = 0
        self.gen = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        self._noise_fixed = None
        self._prev_out = None
        self._drange = None
        if self.depth is not None and hasattr(self.depth, "reset"):
            self.depth.reset()

    def _sync(self):
        if self.torch_device.type == "mps":
            torch.mps.synchronize()

    def _noise(self, shape):
        """Same draws as SDTurboStream._noise (CPU generator, cfg.seed), as numpy."""
        if self.cfg.noise == "fixed":
            if self._noise_fixed is None or self._noise_fixed.shape != tuple(shape):
                self._noise_fixed = torch.randn(shape, generator=self.gen).numpy()
            return self._noise_fixed
        return torch.randn(shape, generator=self.gen).numpy()

    def _emb_numpy(self, emb: torch.Tensor):
        if emb is not self._emb_src:                  # embeddings are cached tensors: convert each one once
            self._emb_np = np.ascontiguousarray(emb.detach().float().cpu().numpy())
            self._emb_src = emb
        return self._emb_np

    # ------------------------------------------------------------------ one frame
    @torch.no_grad()
    def step(self, frames: torch.Tensor, depth: torch.Tensor | None = None):
        """frames [T,3,H,W] in [0,1] (and optional depth [T,1 or 3,H,W] in [0,1], near = bright) -> (frames, Timings).
        Output is [T,3,512,512] on the CPU."""
        assert self._emb is not None, "call set_prompt() first"
        cfg, tm, g = self.cfg, Timings(), self.graphs
        self._clamp_cfg()
        t_all = time.perf_counter()
        strength, control_scale = self._mod.get("strength", cfg.strength), self._mod.get("control_scale", cfg.control_scale)
        emb = self._emb_numpy(self._cond_emb())
        outs = []
        for i in range(frames.shape[0]):
            f = _square(frames[i].detach().float().cpu())
            t0 = time.perf_counter()
            image = (f[None] * 2 - 1).numpy()
            cond_t = None
            if cfg.control != "none" and control_scale > 0:
                if depth is not None:
                    d = depth[i].detach().float().cpu()
                    d = d.expand(3, -1, -1) if d.shape[0] == 1 else d
                    lo, hi = d.amin().item(), d.amax().item()      # stretch supplied depth to the full range, smoothly
                    if self._drange is not None and cfg.depth_ema > 0:
                        lo, hi = cfg.depth_ema * self._drange[0] + (1 - cfg.depth_ema) * lo, cfg.depth_ema * self._drange[1] + (1 - cfg.depth_ema) * hi
                    self._drange = (lo, hi)
                    cond_t = _square(((d - lo) / max(hi - lo, 1e-6)).clamp(0, 1), antialias=False)[None]
                elif self.depth is not None:
                    self.depth.ema = cfg.depth_ema
                    cond_t = self.depth(f.to(self.torch_device))
                else:
                    self._say_once("control is on but there is no depth: no estimator was loaded and the page sent none")
            self.last_control = cond_t
            cond = None if cond_t is None else cond_t.detach().float().cpu().numpy()
            eps = self._noise((1, 4, LATENT, LATENT))
            ts = [int(round(999 * strength * (1 - k / cfg.steps))) for k in range(cfg.steps)]
            if g.kind == "fused":
                self._sync(); t1 = time.perf_counter(); tm.encode += t1 - t0
                a = self._acp[ts[0]]
                img = g.fused(image, cond, emb, ts[0], eps, np.array([a ** 0.5, (1 - a) ** 0.5], np.float32), float(control_scale))
                tm.passes += 1
                tm.denoise += time.perf_counter() - t1
            else:
                z = g.encode(image)
                self._sync(); t1 = time.perf_counter(); tm.encode += t1 - t0
                if cfg.feedback > 0 and self._prev_out is not None:
                    z = (1 - cfg.feedback) * z + cfg.feedback * self._prev_out
                x0 = z
                for t in ts:
                    a = self._acp[t]
                    ca, cb = float(a ** 0.5), float((1 - a) ** 0.5)
                    x0 = g.denoise(ca * x0 + cb * eps, t, np.array([ca, cb], np.float32), emb, cond, float(control_scale))
                    tm.passes += 1
                self._prev_out = x0
                t2 = time.perf_counter(); tm.denoise += t2 - t1
                img = g.decode(x0)
                tm.decode += time.perf_counter() - t2
            outs.append((torch.from_numpy(np.array(img[0], np.float32)) / 2 + 0.5).clamp(0, 1))
            self.n_latents += 1
        tm.total = time.perf_counter() - t_all
        return torch.stack(outs), tm


def _main():
    import argparse
    ap = argparse.ArgumentParser(description="Check (and time) the Core ML backend of the SD-Turbo engine.")
    ap.add_argument("--bench", type=int, default=0, help="load the graphs and time this many passes (depth supplied, no camera)")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--compute", default="cpu_gpu", choices=("cpu_gpu", "all", "cpu_ne", "cpu"))
    ap.add_argument("--load-none", action="store_true", help="also load the plain-UNet function (used when control is off)")
    ap.add_argument("--estimate-depth", action="store_true", help="run our depth estimator on every frame instead of supplying depth")
    args = ap.parse_args()
    found = find_models()
    for k, v in found.items():
        print(f"{k:11s} {v}")
    ok, why = available()
    print(("usable: " if ok else "NOT usable: ") + why)
    if not (ok and args.bench):
        return
    t0 = time.time()
    eng = SDTurboCoreML(SDConfig(steps=args.steps), compute=args.compute, load_none=args.load_none,
                        depth=None if args.estimate_depth else False)
    print(f"loaded in {time.time() - t0:.1f} s on {eng.device}; graph {eng.graphs.kind}, text encoder "
          f"{'Core ML' if eng.graphs.has_text else 'PyTorch'}")
    eng.set_prompt("anime film still, studio ghibli style, a person sitting at a desk in a room")
    gen = torch.Generator().manual_seed(1)
    frame = torch.rand(1, 3, SIZE, SIZE, generator=gen)
    ramp = None if args.estimate_depth else torch.linspace(0, 1, SIZE).view(1, 1, 1, SIZE).expand(1, 1, SIZE, SIZE)
    rows = []
    for n in range(args.bench + 5):
        _, tm = eng.step(frame, ramp)
        if n >= 5:
            rows.append(tm.as_ms())
    med = {k: float(np.median([r[k] for r in rows])) for k in ("encode", "denoise", "decode", "total")}
    print(f"median of {len(rows)} passes after 5 warm-ups, {args.steps} step(s), function {eng.graphs.last_fn}: "
          f"total {med['total']:.1f} ms = {1000 / med['total']:.1f} fps  (encode {med['encode']:.1f}, denoise {med['denoise']:.1f}, "
          f"decode {med['decode']:.1f})")


if __name__ == "__main__":
    _main()
