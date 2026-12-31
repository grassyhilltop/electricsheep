"""SDTurboCoreML: the SD-Turbo engine with its denoise pass on Core ML (Apple Silicon only).

Same public surface as sd_engine.SDTurboStream, so the server can use either. What changes is where the networks run:

  SDTurboStream (sd_engine.py)   UNet, ControlNet and TAESD in PyTorch on the Mac GPU (MPS)
  SDTurboCoreML (this file)      the compiled Core ML graphs that Diffusion Studio already built on the owner's Mac:
                                 one "step" graph with the depth ControlNet fused into the SD-Turbo UNet
                                 (x_t -> x0), and TAESD encoder / decoder graphs around it

Kept from our engine: the noise (same generator, same seed, so the same values), the noise schedule and step maths,
the depth estimate (Depth Anything V2 Small in PyTorch, or depth supplied by the page), the stretch of supplied depth,
prompt emphasis and the embedding cache (sd_engine.PromptEncoder), live modulation (apply_mod), latent feedback.

Speed options (docs/COREML.md has the table). A compiled graph has fixed shapes and fixed layers, so:
  work as they are        skip_similar, key_every (flow warp; warp_to), depth_every, depth_size, sharpen, and the blurs of
                          control softness (control_soft, control_blur, control_grow, start_blur). They act on frames,
                          not inside the graph. The code is the PyTorch engine's own (class _FrameOps), run through
                          PyTorch on the Mac GPU (or the CPU), between the graph calls.
  work with packages      control_every and the per-residual weights of control softness (control_soft's fade,
  already on the Mac      control_fine, control_blocks): they need the ControlNet's residuals in Python, which the
                          "split" packages give (ControlNet_depth_512 + SDTurbo_ControlUNet_512). Without those,
                          control_every only holds the depth map, and the fade is left out.
  need new graphs         gen_scale (a second set of graphs at the smaller size: `--export 384` below) and roi (a set at
                          the square's size: `--export 256`). Without them the option is set back and the page is told.
  not possible here       deep_every, attn_down, control_half (layers inside the graph), compile and channels_last
                          (PyTorch only), every bank_* option (no memory).

Not available here: the memory (feature bank). It replaces the UNet's self-attention processors at run time, and a
compiled graph has no such hook. cfg.bank is forced to "none" and `memory_available` is False. docs/COREML.md says how
to re-export the graph with the banked features as inputs. The stream is always 512 x 512.

Models (found, never downloaded; see docs/COREML.md for where each name comes from):
  ~/devlocal/models/coreml/sd-turbo-controlnet-mix/      (env MIX_DIR, as in Diffusion Studio's sdmix.py)
      SDTurbo_Step_depth_canny_512.mlpackage   functions none / depth / canny / depth_canny, listed in registry.json
      TAESD_encoder_512.mlpackage, TAESD_decoder_512.mlpackage, TextEncoder_sdturbo.mlpackage (optional)
      ControlNet_depth_512.mlpackage, SDTurbo_ControlUNet_512.mlpackage   (optional: the split route)
      SDTurbo_Step_depth_<S>.mlpackage, TAESD_encoder_<S>, TAESD_decoder_<S>   (optional, S = 384, 320, 256: made by
                                               `python -m cosmos_stream.sd_coreml --export S`, never by Diffusion Studio)
  ~/devlocal/models/coreml/sd-turbo-depth-controlnet/    (fallback when there is no step package)
      fused_macos15/SDTurboDepthCN_fused_512.mlpackage   one graph, TAESD inside: one step only, no latent feedback

coremltools is imported only when the graphs are loaded, so this module imports on any machine.

NOT RUN ON A MAC. Everything Core ML is in CoreMLGraphs; tests/test_sd_coreml.py runs the whole step() path against a
stand-in for coremltools that checks the input names, shapes and types written down in Diffusion Studio's converters.

    python -m cosmos_stream.sd_coreml              what was found on this machine, and which speed options it allows
    python -m cosmos_stream.sd_coreml --bench 30   load the graphs and time 30 passes (no camera, depth supplied)
    python -m cosmos_stream.sd_coreml --bench 30 --sweep     the same for each speed mode that can run, as a table
    python -m cosmos_stream.sd_coreml --export 384 build the graphs for another size (needs coremltools and torch 2.5)
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import time
from dataclasses import astuple
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .depth import blur_map
from .sd_engine import PRESETS, SPEED_FIELDS, PromptEncoder, SDConfig, SDTimings, SDTurboStream, _DEFAULTS

SIZE, LATENT, TEXT_SHAPE = 512, 64, (1, 77, 1024)
MODELS = os.path.expanduser("~/devlocal/models")
STEP_MAX = 4
# The 13 ControlNet residuals of the split route at 512 px, (channels, side), finest first, the mid block last
# (convert_mix.py: RES_SHAPES, RES_NAMES).
RES_SHAPES = [(320, 64), (320, 64), (320, 64), (320, 32), (640, 32), (640, 32), (640, 16), (1280, 16), (1280, 16),
              (1280, 8), (1280, 8), (1280, 8), (1280, 8)]
RES_NAMES = [f"additional_residual_{i}" for i in range(13)]
# What the compiled graphs cannot do: the option is set back to its default, with one printed line.
NOT_HERE = {"deep_every": "the inner UNet blocks cannot be skipped inside a compiled graph (it needs split UNet graphs)",
            "attn_down": "the attention layers are fixed inside the compiled graph (it needs a re-export)",
            "control_half": "the ControlNet is fused into the step graph at full size"}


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
           "encoder": None, "decoder": None, "text": None, "fused": None, "split": None, "sizes": {}}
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
    # The split route (convert_mix.py controlnet / unet): the ControlNet's 13 residuals pass through Python, so they can
    # be held between frames (control_every) and weighted one by one (control softness).
    cn, cu = f"{mix}/ControlNet_depth_512.mlpackage", f"{mix}/SDTurbo_ControlUNet_512.mlpackage"
    if os.path.isdir(cn) and os.path.isdir(cu):
        out["split"] = {"controlnet": cn, "unet": cu}
    # Graph sets for other sizes (export_size below writes them): a step package and its own TAESD pair.
    for p in sorted(glob.glob(f"{mix}/SDTurbo_Step_*.mlpackage")):
        *ctrl, size = os.path.basename(p)[len("SDTurbo_Step_"):-len(".mlpackage")].split("_")
        enc, dec = f"{mix}/TAESD_encoder_{size}.mlpackage", f"{mix}/TAESD_decoder_{size}.mlpackage"
        if size.isdigit() and int(size) != SIZE and int(size) % 64 == 0 and "depth" in ctrl and os.path.isdir(enc) and os.path.isdir(dec):
            out["sizes"].setdefault(int(size), {"step": p, "depth_fn": "_".join(ctrl), "encoder": enc, "decoder": dec})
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
      split route        ControlNet_depth_512: sample (1,4,64,64), timestep (1,), encoder_hidden_states, controlnet_cond
                         (1,3,512,512) in 0..1, conditioning_scale (1,) -> additional_residual_0..12, already times
                         the scale. SDTurbo_ControlUNet_512: sample, timestep, encoder_hidden_states,
                         additional_residual_0..12 -> noise_pred (1,4,64,64)                    convert_mix.py:16-23, 151-171
      another size S     SDTurbo_Step_depth_S [depth], TAESD_encoder_S, TAESD_decoder_S: the same names with
                         (1,3,S,S) pictures and (1,4,S/8,S/8) latents                           export_size in this file
    The split packages and the sets for other sizes are loaded the first time an option needs them (a pause of a few
    seconds, and about 2 to 4 GB each by Diffusion Studio's footprint measurements).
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
        self._zeros = {SIZE: self._zero_cond}
        self.loaded_later: list = []                  # what was loaded after the start, for the status line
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

    # ---- other sizes and the split route: found at the start, loaded on first use
    @property
    def sizes(self) -> list:
        """The picture sizes this object can paint at: 512, and each other size whose three packages are there."""
        return [SIZE] + (sorted(self.found.get("sizes") or {}) if self.kind == "step" else [])

    def has_size(self, size: int) -> bool:
        return int(size) in self.sizes

    @property
    def split_available(self) -> bool:
        return self.kind == "step" and bool(self.found.get("split"))

    def _later(self, what, load):
        t0 = time.time()
        print(f"[sd-coreml] loading {what} (a pause of a few seconds; the first pass after it is slow too)", flush=True)
        load()
        self.loaded_later.append(what)
        print(f"[sd-coreml] {what} loaded in {time.time() - t0:.1f} s", flush=True)

    def _need(self, size: int):
        if size == SIZE or f"enc@{size}" in self.models:
            return
        if not self.has_size(size):
            raise ValueError(f"no Core ML graphs for {size} x {size} (have {self.sizes}); docs/COREML.md says how to export them")
        st = self.found["sizes"][size]

        def load():
            self._load(f"dec@{size}", st["decoder"])
            self._load(f"step@{size}", st["step"], st["depth_fn"])
            self._load(f"enc@{size}", st["encoder"])
        self._later(f"the {size} px graphs", load)
        self._zeros[size] = np.zeros((1, 3, size, size), np.float32)

    def _need_split(self):
        if "cunet" in self.models:
            return
        if not self.split_available:
            raise ValueError("the split packages (ControlNet_depth_512, SDTurbo_ControlUNet_512) are not on this machine")

        def load():
            self._load("cn", self.found["split"]["controlnet"])
            self._load("cunet", self.found["split"]["unet"])
        self._later("the split ControlNet and UNet graphs", load)

    # ---- calls
    def encode(self, image, size: int = SIZE):
        self._need(size)
        m = self.models["enc" if size == SIZE else f"enc@{size}"]
        return np.asarray(m.predict({"image": _f32(image, (1, 3, size, size), "image")})["latent"], np.float32)

    def decode(self, latent, size: int = SIZE):
        self._need(size)
        m = self.models["dec" if size == SIZE else f"dec@{size}"]
        return np.asarray(m.predict({"latent": _f32(latent, (1, 4, size // 8, size // 8), "latent")})["image"], np.float32)

    def denoise(self, x_t, t: int, coef, emb, cond=None, scale: float = 0.0, size: int = SIZE):
        """One pass x_t -> x0. cond None or scale 0: no control (the plain-UNet function if it is loaded, else the
        depth function with scale 0, which is what sdmix does too). size: the picture size of the graph set."""
        self._need(size)
        on = cond is not None and scale != 0
        if size == SIZE:
            fn = self.depth_fn if on or self.none_fn is None else self.none_fn
            model = self.models["step:" + fn]
        else:
            fn, model = self.found["sizes"][size]["depth_fn"], self.models[f"step@{size}"]
        lat = (1, 4, size // 8, size // 8)
        feed = {"x_t": _f32(x_t, lat, "x_t"), "timestep": np.array([t], np.float32),
                "coef": _f32(coef, (2,), "coef"), "encoder_hidden_states": _f32(emb, TEXT_SHAPE, "encoder_hidden_states")}
        for c in ([] if fn == "none" else fn.split("_")):       # a function built with more ControlNets: the others get 0
            use = on and c == "depth"
            feed[f"cond_{c}"] = _f32(cond, (1, 3, size, size), "cond_depth") if use else self._zeros[size]
            feed[f"scale_{c}"] = np.array([scale if use else 0.0], np.float32)
        self.last_fn = fn if size == SIZE else f"{fn}@{size}"
        return np.asarray(model.predict(feed)["x0"], np.float32)

    def control(self, x_t, t: int, emb, cond, scale: float) -> list:
        """The split route's ControlNet: -> its 13 residuals (already times `scale`), finest first, the mid block last."""
        self._need_split()
        out = self.models["cn"].predict({
            "sample": _f32(x_t, (1, 4, LATENT, LATENT), "sample"), "timestep": np.array([t], np.float32),
            "encoder_hidden_states": _f32(emb, TEXT_SHAPE, "encoder_hidden_states"),
            "controlnet_cond": _f32(cond, (1, 3, SIZE, SIZE), "controlnet_cond"), "conditioning_scale": np.array([scale], np.float32)})
        return [np.asarray(out[n], np.float32) for n in RES_NAMES]

    def unet_res(self, x_t, t: int, emb, res) -> np.ndarray:
        """The split route's UNet: the noisy latent and 13 residuals -> the noise prediction."""
        self._need_split()
        feed = {"sample": _f32(x_t, (1, 4, LATENT, LATENT), "sample"), "timestep": np.array([t], np.float32),
                "encoder_hidden_states": _f32(emb, TEXT_SHAPE, "encoder_hidden_states")}
        for n, r, (c, h) in zip(RES_NAMES, res, RES_SHAPES):
            feed[n] = _f32(r, (1, c, h, h), n)
        self.last_fn = "split"
        return np.asarray(self.models["cunet"].predict(feed)["noise_pred"], np.float32)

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


def _crop_square(x: torch.Tensor) -> torch.Tensor:
    """[C,H,W] -> the centre square [C,s,s], not resized."""
    H, W = x.shape[-2:]
    s = min(H, W)
    return x if H == W else x[:, (H - s) // 2:(H - s) // 2 + s, (W - s) // 2:(W - s) // 2 + s]


class _DepthProxy:
    """What _FrameOps calls as its depth estimator: the engine's own, which lives on another device."""

    def __init__(self, eng):
        self.eng, self.ema, self.size = eng, 0.6, 0

    def __call__(self, f):
        dep = self.eng.depth
        dep.ema, dep.size = self.ema, self.size
        return dep(f.to(self.eng.torch_device)).float().to(f.device)


class _FrameOps:
    """The PyTorch engine's frame-level speed code, for a backend whose networks are not PyTorch modules.

    These are SDTurboStream's own functions, not copies, so a fix there arrives here: the still-frame test
    (skip_similar), the key-frame store and the flow warp (key_every), the control map with its holding, growing and
    blurring (depth_every, control_every, control softness), the enlargers (gen_scale's upscale) and the region of
    interest (roi). They need an object with a torch device, a config, a few state slots and, for roi, a _paint().
    This is that object; painting and noise come from the engine that owns it.

    Where it works: on the Mac GPU through PyTorch (MPS) when there is one, else on the CPU. The flow itself (OpenCV
    DIS at 256 px) is always on the CPU and is cheap: 2 ms on a slow shared Linux core. The warp, the colour fit and
    the guided enlarger are tensor code, and on that same core they took 67 ms, 13 ms and 76 ms, more than the passes
    they save. On the GPU they should be a millisecond or two (not measured), and they do not overlap a graph call:
    the worker runs one thing at a time. ES_COREML_POST=cpu forces the CPU; if an MPS operation is missing, the engine
    moves this work to the CPU by itself and says so.
    """
    _similar = SDTurboStream._similar
    _key_store = SDTurboStream._key_store
    warp_to = SDTurboStream.warp_to
    _flow = SDTurboStream._flow
    _upscale = SDTurboStream._upscale
    _gen_hw = SDTurboStream._gen_hw
    _cond_for = SDTurboStream._cond_for
    _roi_frame = SDTurboStream._roi_frame
    cn = True                         # _roi_frame asks whether there is a ControlNet at all

    def __init__(self, eng, device="cpu"):
        self.eng, self.device, self.dtype = eng, torch.device(device), torch.float32
        self.depth = _DepthProxy(eng)
        self._dis, self._blur_px = None, 0.0
        self.reset()

    def reset(self):
        self._res, self._res_n = None, -1           # held ControlNet residuals (split route), or "map": only the map is held
        self._cond, self._cond_n = None, -1         # the held depth map and its frame
        self._skip_ref, self._skip_img, self._skip_emb, self._skip_key, self._skip_run = None, None, None, None, 0
        self._key, self._roi, self._guide_d, self._drange = None, None, None, None

    cfg = property(lambda self: self.eng.cfg)
    n_latents = property(lambda self: self.eng.n_latents)
    _prev_out = property(lambda self: self.eng._prev_out)
    last_control = property(lambda self: self.eng.last_control, lambda self, v: setattr(self.eng, "last_control", v))

    def _sync(self):
        if self.device.type == "mps":
            torch.mps.synchronize()

    def _upscaler(self):              # the learned upscaler is a PyTorch network: not used with this backend
        return None

    def _noise(self, shape):
        return torch.from_numpy(self.eng._noise(tuple(shape))).to(self.device)

    def _paint(self, f, d, P, tm, crop=None):
        return self.eng._paint(f, d, P, tm, crop)


class SDTurboCoreML(SDTurboStream):
    """SDTurboStream with the denoise pass on Core ML. set_prompt, apply_mod and the modulated embedding are inherited
    unchanged; loading, reset and step are replaced. `device` is the PyTorch device for the depth estimate (and for the
    text encoder when there is no Core ML one): "mps" on a Mac by default.

    post_device: where warping, enlarging and compositing run: "mps" when the depth device is, else "cpu" (env
    ES_COREML_POST; see _FrameOps).
    split: "auto" uses the split packages when control_every or a residual weight needs them; "off" never does
    (env ES_COREML_SPLIT=off)."""

    backend = "coreml"
    memory_available = False          # the feature bank needs a re-exported graph (docs/COREML.md)

    def __init__(self, config: SDConfig | None = None, device: str | None = None, model: str = "stabilityai/sd-turbo",
                 depth_model: str | None = "depth-anything/Depth-Anything-V2-Small-hf", compute: str = "cpu_gpu",
                 mix_dir: str | None = None, legacy_dir: str | None = None, load_none: bool = False, warm: bool = True,
                 graphs=None, tokenizer=None, text_encoder=None, depth=None, post_device: str | None = None,
                 split: str | None = None):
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
        self.split = (split or os.environ.get("ES_COREML_SPLIT") or "auto").lower()
        self.split = "off" if self.split in ("off", "0", "no", "false") else "auto"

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
        self._start_px = 0.0
        self._speed_preset = self.cfg.preset if self.cfg.preset in ("fast", "faster", "fastest") else ""
        self._speed_set = None                                 # the option values right after the last preset was chosen
        self.n_latents, self._prev_out = 0, None
        self.ops = _FrameOps(self, post_device or os.environ.get("ES_COREML_POST") or ("mps" if self.torch_device.type == "mps" else "cpu"))
        self.reset()
        if self._speed_preset:
            self._speed_set = self._struct()
        if warm and hasattr(graphs, "warm"):
            graphs.warm()

    # ------------------------------------------------------------------ state
    def _say_once(self, text):
        if text not in self._told:
            self._told.add(text); print(f"[sd-coreml] {text}", flush=True)

    def _has_size(self, size) -> bool:
        g = self.graphs
        return size == SIZE or bool(getattr(g, "has_size", lambda s: False)(size))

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
        # speed options a compiled graph cannot follow
        for k, why in NOT_HERE.items():
            if getattr(cfg, k) != _DEFAULTS[k]:
                self._say_once(f"{k} is not available with Core ML: {why}; switched off")
                setattr(cfg, k, _DEFAULTS[k])
        if cfg.compile:
            cfg.compile = ""                                   # torch.compile has nothing to compile here
        gs = self.ops._gen_hw(SIZE, SIZE)[0]
        if gs != SIZE and not self._has_size(gs):
            self._say_once(f"gen_scale {cfg.gen_scale:g} paints at {gs} px, and there are no {gs} px Core ML graphs here "
                           f"(python -m cosmos_stream.sd_coreml --export {gs}; docs/COREML.md); painting at {SIZE} px")
            cfg.gen_scale, gs = 1.0, SIZE
        if cfg.gen_scale >= 1 and cfg.upscale and "upscale" in PRESETS.get(cfg.preset, {}):
            cfg.upscale = ""                                   # nothing to enlarge: do not show the preset's enlarger as on
        if cfg.upscale == "model":
            self._say_once("the learned upscaler is a PyTorch network and is not used with Core ML; using bicubic")
            cfg.upscale = "bicubic"
        if cfg.roi:
            need = cfg.roi * gs / SIZE
            if not (need == int(need) and int(need) != gs and cfg.roi < SIZE and self._has_size(int(need)) and self.graphs.kind == "step"):
                self._say_once(f"roi {cfg.roi} needs Core ML graphs for a {need:g} px square "
                               f"(python -m cosmos_stream.sd_coreml --export {int(round(need))}; docs/COREML.md); roi switched off")
                cfg.roi = 0

    def reset(self):
        self._clamp_cfg()
        self.n_latents = 0
        self.gen = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        self._noise_fixed = None
        self._prev_out = None
        self._drange = None
        self.ops.reset()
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

    # ------------------------------------------------------------------ speed options: what can run here
    def compile(self, mode: str = "default", warmup: bool = True):
        self._say_once("torch.compile does nothing for the Core ML backend: the graphs are compiled already")

    def warmup(self, frames: int = 3):
        return None

    def speed_options(self) -> dict:
        """option -> the values it can take with the packages found on this machine. An option that is missing
        works as in the PyTorch engine; a list with one value means it is fixed."""
        g = self.graphs
        scales = [1.0] + [s for s in (0.75, 0.625) if self._has_size(int(round(SIZE * s / 16)) * 16)]
        return {"gen_scale": scales, "deep_every": [1], "attn_down": [1], "control_half": [False],
                "roi": [0] + ([256] if self._has_size(256) and g.kind == "step" else []),
                "upscale": ["guided", "bilinear", "bicubic", "latent"]}

    def speed_notes(self) -> dict:
        """option -> one line for the page or the terminal on how it runs here."""
        g = self.graphs
        split = self.split != "off" and bool(getattr(g, "split_available", False))
        sizes = [s for s in getattr(g, "sizes", [SIZE]) if s != SIZE]
        return {
            "skip_similar": "works: a still frame is answered with the last picture",
            "key_every": "works: flow and warp on the CPU between painted frames",
            "depth_every": "works: the depth estimate is held between frames",
            "control_every": ("works: the ControlNet's residuals are held (split packages)" if split else
                              "holds the depth map only: the ControlNet is inside the step graph and runs every frame"),
            "control_soft": ("works" if split else "blurs only: the fade of the fine residuals needs the split packages"),
            "gen_scale": (f"works at {', '.join(str(s) for s in sizes)} px" if sizes else
                          "needs graphs for the smaller size: python -m cosmos_stream.sd_coreml --export 384"),
            "roi": ("works with a 256 px square" if 256 in sizes else "needs 256 px graphs: python -m cosmos_stream.sd_coreml --export 256"),
            "deep_every": "not possible: " + NOT_HERE["deep_every"],
            "attn_down": "not possible: " + NOT_HERE["attn_down"],
            "compile": "not relevant: the graphs are compiled already",
            "bank": "no memory in this backend",
        }

    def _struct(self):
        from .sd_engine import _STRUCT
        return tuple(getattr(self.cfg, k) for k in _STRUCT)

    def speed_info(self) -> dict:
        """What the page's Speed group shows for this backend: the PyTorch engine's presets and options, cut down to
        the values the packages on this machine can run (speed_options), plus one line per option (notes)."""
        d = {"backend": self.backend, "memory": False, "compile": ""}
        try:
            from .sd_engine import speed_view
            v = speed_view(self.cfg, self._speed_preset)
        except Exception:               # an older sd_engine without live switching
            return d | {"presets": {}, "options": {}, "preset": "", "modified": False, "state": {}}
        can = self.speed_options()
        ok = lambda k, x: k not in can or x in can[k]
        v["options"] = {k: (list(vals) if k == "control_soft" else [x for x in vals if ok(k, x)]) for k, vals in v["options"].items()}
        presets = {}
        for p, opts in v["presets"].items():
            o = {k: (x if ok(k, x) else _DEFAULTS[k]) for k, x in opts.items()}
            if "upscale" in o and o.get("gen_scale", 1.0) >= 1:
                o["upscale"] = ""
            presets[p] = o
        v["presets"] = presets
        if self._speed_preset and self._speed_set is not None:      # a preset as this backend runs it is not "modified"
            v["preset"], v["modified"] = self._speed_preset, self._struct() != self._speed_set
        return d | v | {"notes": self.speed_notes()}

    def set_speed(self, want: dict) -> dict:
        """As SDTurboStream.set_speed, then the options are brought back to what the graphs can do. A change of
        anything but control_soft starts the stream afresh (reset()); nothing is compiled."""
        from .sd_engine import apply_speed
        cfg = self.cfg
        before, soft = self._struct(), cfg.control_soft
        want = apply_speed(cfg, want)
        self._clamp_cfg()
        if want.get("preset"):
            self._speed_preset, self._speed_set = want["preset"], self._struct()
        reset = self._struct() != before
        if reset:
            self.reset()
        return {"changed": reset or cfg.control_soft != soft, "reset": reset, "compile": False}

    def _control_weights(self, soft: float):
        """Per-residual weights for control softness, as SDTurboStream._control_weights: None when every weight is 1."""
        cfg = self.cfg
        fine = min(max(min(cfg.control_fine, (1.0 - soft) ** 2), 0.0), 1.0)
        blocks = cfg.control_blocks or "all"
        if fine >= 1.0 and blocks == "all":
            return None
        n = len(RES_SHAPES) - 1
        w = [fine ** ((n - i) / n) for i in range(n)] + [1.0]
        if blocks == "down":
            w[-1] = 0.0
        elif blocks == "mid":
            w[:n] = [0.0] * n
        elif blocks == "coarse":
            w = [0.0 if RES_SHAPES[i][1] > 16 and i < n else w[i] for i in range(n + 1)]
        elif blocks != "all":
            raise ValueError(f"control_blocks {blocks!r}: use '', 'down', 'mid' or 'coarse'")
        return w

    # ------------------------------------------------------------------ one painted picture
    def _denoise(self, z, eps, ts, P, emb, cond, size, tm, keep, fresh_map):
        """The denoising passes, x0 from the latent z. Route: the fused step graph, or, when the ControlNet's residuals
        are wanted in Python (control_every, residual weights) and the split packages are there, ControlNet graph ->
        residuals -> UNet graph. keep: a pass on a crop (roi), which leaves the held residuals alone."""
        cfg, g, ops, n = self.cfg, self.graphs, self.ops, self.n_latents
        scale = float(P.control_scale)
        want = cond is not None and size == SIZE and (cfg.control_every > 1 or P.cw is not None)
        split = want and self.split != "off" and bool(getattr(g, "split_available", False))
        if P.cw is not None and cond is not None and not split:
            self._say_once("control softness: the map and start blurs are applied; the fade of the fine ControlNet residuals "
                           "needs the split packages at 512 px and is left out")
        sig = (scale, None if P.cw is None else tuple(P.cw))
        held = ops._res if isinstance(ops._res, dict) else None
        reuse = (split and not keep and cfg.control_every > 1 and held is not None and len(held["res"]) == len(ts)
                 and n - ops._res_n < cfg.control_every and held["sig"] == sig)
        fresh, x0 = [], z
        for k, t in enumerate(ts):
            a = self._acp[t]
            ca, cb = float(a ** 0.5), float((1 - a) ** 0.5)
            x = ca * x0 + cb * eps
            if split:
                if reuse:
                    res = held["res"][k]
                else:
                    res = g.control(x, t, emb, cond, scale)
                    if P.cw is not None:
                        res = [r * np.float32(w) for r, w in zip(res, P.cw)]
                    fresh.append(res); tm.control += 1
                x0 = ((x - cb * g.unet_res(x, t, emb, res)) / ca).astype(np.float32)
            else:
                x0 = g.denoise(x, t, np.array([ca, cb], np.float32), emb, cond, scale, size)
                tm.control += int(cond is not None)
            tm.passes += 1
        if not keep:
            if fresh:
                ops._res, ops._res_n = {"res": fresh, "sig": sig}, n
            elif not split and fresh_map and cfg.control_every > 1:
                ops._res, ops._res_n = "map", n         # the ControlNet runs inside the graph: only the depth map is held
        return x0

    def _paint(self, f, d, P, tm, crop=None):
        """One picture through the graphs: f [3,H,W] on the frame-ops device (the 512 px frame, or a square cut from
        it) -> [3,H,W]. crop: (control map, noise) for a cut, both already cut to it; such a pass leaves the stream's
        state alone. The layout is SDTurboStream._paint's."""
        cfg, g, ops = self.cfg, self.graphs, self.ops
        H, W = f.shape[-2:]
        gh, gw = ops._gen_hw(H, W)
        small, full = (gh, gw) != (H, W), f
        t0 = time.perf_counter()
        if small:           # paint small: everything up to the decoder works on fewer pixels, in the smaller graphs
            f = F.interpolate(f[None].float(), size=(gh, gw), mode="bilinear", antialias=ops.device.type != "mps")[0]
        fe = f if self._start_px <= 0 else blur_map(f[None].float(), self._start_px * gw / 512.0)[0]
        image = np.ascontiguousarray((fe[None].float() * 2 - 1).cpu().numpy())
        cond_t, fresh_map = None, False
        if cfg.control != "none" and P.control_scale > 0:
            if crop is not None:
                cond_t = crop[0]
            elif d is not None or self.depth is not None:
                n_depth = tm.depth
                cond_t = ops._cond_for(f, d, (gh, gw), tm)
                fresh_map = d is None and tm.depth > n_depth
            else:
                self._say_once("control is on but there is no depth: no estimator was loaded and the page sent none")
        if crop is None:
            self.last_control = cond_t
        cond = None if cond_t is None else np.ascontiguousarray(cond_t.detach().float().cpu().numpy())
        eps = np.ascontiguousarray(crop[1].float().cpu().numpy()) if crop is not None else self._noise((1, 4, gh // 8, gw // 8))
        ts = [int(round(999 * P.strength * (1 - k / cfg.steps))) for k in range(cfg.steps)]
        emb = self._emb_numpy(P.emb)
        if g.kind == "fused":
            self._sync(); t1 = time.perf_counter(); tm.encode += t1 - t0
            a = self._acp[ts[0]]
            img = g.fused(image, cond, emb, ts[0], eps, np.array([a ** 0.5, (1 - a) ** 0.5], np.float32), float(P.control_scale))
            tm.passes += 1; tm.control += int(cond is not None)
            if fresh_map and cfg.control_every > 1:
                ops._res, ops._res_n = "map", self.n_latents
            t2 = time.perf_counter(); tm.denoise += t2 - t1
        else:
            z = g.encode(image, gh)
            self._sync(); t1 = time.perf_counter(); tm.encode += t1 - t0
            if cfg.feedback > 0 and self._prev_out is not None and crop is None and self._prev_out.shape == z.shape:
                z = (1 - cfg.feedback) * z + cfg.feedback * self._prev_out
            x0 = self._denoise(z, eps, ts, P, emb, cond, gh, tm, crop is not None, fresh_map)
            if crop is None:
                self._prev_out = x0
            t2 = time.perf_counter(); tm.denoise += t2 - t1
            if small and cfg.upscale == "latent" and self._has_size(H):     # enlarge the latent, decode with the full-size graph
                zz = F.interpolate(torch.from_numpy(x0), size=(H // 8, W // 8), mode="bilinear").numpy()
                img = g.decode(zz, H)
            else:
                img = g.decode(x0, gh)
        img = (torch.from_numpy(np.array(img[0], np.float32)) / 2 + 0.5).clamp(0, 1).to(ops.device)
        if img.shape[-2:] != (H, W):
            img = ops._upscale(img, full.float())
        if cfg.sharpen > 0:
            img = (img + cfg.sharpen * (img - F.avg_pool2d(img[None], 3, 1, 1, count_include_pad=False)[0])).clamp(0, 1)
        ops._sync(); tm.decode += time.perf_counter() - t2
        return img

    @torch.no_grad()
    def warp_to(self, frame: torch.Tensor):
        """The last painted frame moved to where the camera frame [3,H,W] is now, without a model pass (None before the
        first painted frame). Reads only the stored key frame, so a second thread may call it while step() runs."""
        return self.ops.warp_to(_square(frame.detach().float().cpu()).to(self.ops.device))

    # ------------------------------------------------------------------ one frame
    @torch.no_grad()
    def step(self, frames: torch.Tensor, depth: torch.Tensor | None = None):
        """frames [T,3,H,W] in [0,1] (and optional depth [T,1 or 3,H,W] in [0,1], near = bright) -> (frames, Timings).
        Output is [T,3,512,512] on the CPU. The frame loop is SDTurboStream.step's: still frames are skipped
        (skip_similar), in-between frames are warped (key_every), the rest are painted, whole or as a square (roi)."""
        assert self._emb is not None, "call set_prompt() first"
        cfg, tm, ops = self.cfg, SDTimings(), self.ops
        self._clamp_cfg()
        t_all = time.perf_counter()
        strength, control_scale = self._mod.get("strength", cfg.strength), self._mod.get("control_scale", cfg.control_scale)
        soft = min(max(float(self._mod.get("control_soft", cfg.control_soft)), 0.0), 1.0)
        ops._blur_px, self._start_px = max(float(cfg.control_blur), 16.0 * soft), max(float(cfg.start_blur), 16.0 * soft)
        emb = self._cond_emb()
        tm.report = any(getattr(cfg, k) != _DEFAULTS[k] for k in SPEED_FIELDS)
        skip = cfg.skip_similar > 0 and cfg.noise == "fixed" and cfg.feedback <= 0
        key = (strength, control_scale, soft, astuple(cfg)) if (skip or cfg.key_every > 1 or cfg.roi > 0) else None
        P = SimpleNamespace(emb=emb, strength=strength, control_scale=control_scale, fast=False, mode="", sig=key,
                            cw=self._control_weights(soft))
        outs = []
        for i in range(frames.shape[0]):
            d = None if depth is None else _crop_square(depth[i].detach().float().cpu())
            try:
                img = self._frame(frames[i], d, P, tm, skip)
            except (NotImplementedError, RuntimeError, AssertionError) as e:
                if ops.device.type == "cpu":
                    raise
                # An operation PyTorch does not have on this GPU backend: do the frame work on the CPU from here on.
                self._say_once(f"frame work on {ops.device.type} failed ({type(e).__name__}: {str(e)[:120]}); it now runs on the CPU")
                ops.device = torch.device("cpu"); ops.reset()
                img = self._frame(frames[i], d, P, tm, skip)
            outs.append(img.detach().float().cpu()); self.n_latents += 1
        tm.total = time.perf_counter() - t_all
        return torch.stack(outs), tm

    def _frame(self, frame, d, P, tm, skip):
        """One camera frame -> one picture [3,512,512] on the frame-ops device: skipped, warped or painted."""
        cfg, ops, emb, key = self.cfg, self.ops, P.emb, P.sig
        f = _square(frame.detach().float().cpu()).to(ops.device)
        if skip and ops._similar(f, emb, key):               # nothing moved: the previous output again, state untouched
            tm.skips += 1
            return ops._skip_img
        k = ops._key
        if (cfg.key_every > 1 and k is not None and k["emb"] is emb and k["sig"] == key and k["f"].shape == f.shape
                and self.n_latents - k["n"] < cfg.key_every):
            t0 = time.perf_counter()                         # an in-between frame: the last painted one, moved
            img = ops.warp_to(f)
            ops._sync(); tm.warps += 1; tm.post += time.perf_counter() - t0
        else:
            # a square needs a control map for the whole frame: supplied depth, an estimator, or no control at all
            roi = cfg.roi > 0 and (d is not None or self.depth is not None or cfg.control == "none" or P.control_scale <= 0)
            img = ops._roi_frame(f, d, P, tm) if roi else self._paint(f, d, P, tm)
            if cfg.key_every > 1:
                ops._key_store(f, img, P)
        if skip:
            ops._skip_img = img
        return img


# ---------------------------------------------------------------------- graphs for another size
def export_size(size: int = 384, mix_dir: str | None = None, functions=("depth",), parts: dict | None = None,
                sd_turbo: str | None = None, controlnet: str | None = None, taesd: str | None = None) -> dict:
    """Build the three packages "paint small, then enlarge" (gen_scale) or a region of interest (roi) need at one
    more size: SDTurbo_Step_depth_<size>.mlpackage (UNet + depth ControlNet, x_t -> x0), TAESD_encoder_<size> and
    TAESD_decoder_<size>, into the mix folder. The modules, the wrapper, the names and the conversion settings are
    those of Diffusion Studio's convert_mix.py (Step, convert, cmd_taesd): fp32 at the boundary, fp16 inside, batch 1,
    macOS 15, CPU + GPU. Only the example shapes differ. registry.json is not touched, so Diffusion Studio does not
    see the new packages; this backend finds them by name.

    Run it where coremltools and a PyTorch with torch.jit.trace are installed: Diffusion Studio's venv-mlsd (torch
    2.5.1, coremltools 9.0, diffusers 0.30). Expect about a minute and 10 GB of memory per function, as for 512.
    functions: "depth" (needed) and optionally "none" (the plain UNet, used when control is off).
    parts: {"unet", "cn", "tae"} modules in place of the real weights, for the test. -> {name: path}."""
    import gc
    import shutil
    import coremltools as ct
    if not hasattr(torch.jit, "trace"):
        raise SystemExit(f"this PyTorch ({torch.__version__}) has no torch.jit.trace, which the converter uses. Run the export with "
                         "Diffusion Studio's environment: ~/devlocal/models/coreml/venv-mlsd/bin/python -m cosmos_stream.sd_coreml --export ...")
    size = int(size)
    if size % 64 or not 128 <= size <= 1024:
        raise SystemExit(f"--export {size}: the size must be a multiple of 64 between 128 and 1024 (384 for gen_scale 0.75, "
                         "320 for 0.625, 256 for roi)")
    functions = [f for f in functions if f in ("depth", "none")]
    if "depth" not in functions:
        raise SystemExit("the functions must include depth")
    mix = os.path.expanduser(mix_dir or os.environ.get("MIX_DIR") or f"{MODELS}/coreml/sd-turbo-controlnet-mix")
    os.makedirs(mix, exist_ok=True)
    local = lambda given, sub, hub: os.path.expanduser(given) if given else (f"{MODELS}/{sub}" if os.path.isdir(f"{MODELS}/{sub}") else hub)
    torch.set_grad_enabled(False)
    if parts is None:
        from diffusers import AutoencoderTiny, ControlNetModel, UNet2DConditionModel
        src = local(sd_turbo, "stabilityai/sd-turbo", "stabilityai/sd-turbo")
        unet = UNet2DConditionModel.from_pretrained(src, subfolder="unet", variant="fp16", torch_dtype=torch.float16).float().eval()
        cn = ControlNetModel.from_pretrained(local(controlnet, "thibaud/controlnet-sd21-depth-diffusers",
                                                   "thibaud/controlnet-sd21-depth-diffusers")).float().eval()
        tae = AutoencoderTiny.from_pretrained(local(taesd, "madebyollin/taesd", "madebyollin/taesd")).float().eval()
    else:
        unet, cn, tae = parts["unet"], parts["cn"], parts["tae"]
    lat = size // 8
    text = (1, 77, int(unet.config.cross_attention_dim))
    x_t, tstep, coef = torch.randn(1, 4, lat, lat), torch.tensor([799.0]), torch.tensor([0.2, 0.98])
    ehs, cond, one = torch.randn(*text), torch.rand(1, 3, size, size), torch.tensor([1.0])

    class Step(torch.nn.Module):          # convert_mix.py's Step for none or one ControlNet
        def __init__(s, unet, cn):
            super().__init__(); s.unet, s.cn = unet, cn

        def forward(s, x_t, timestep, coef, ehs, *cs):
            a, b = coef[0], coef[1]
            if s.cn is None:
                eps = s.unet(x_t, timestep, encoder_hidden_states=ehs, return_dict=False)[0]
            else:
                d, m = s.cn(x_t, timestep, encoder_hidden_states=ehs, controlnet_cond=cs[0], return_dict=False)
                eps = s.unet(x_t, timestep, encoder_hidden_states=ehs, down_block_additional_residuals=[r * cs[1] for r in d],
                             mid_block_additional_residual=m * cs[1], return_dict=False)[0]
            return (x_t - b * eps) / a

    def convert(mod, ins, out_name, path, desc):
        t0 = time.time()
        tr = torch.jit.trace(mod, tuple(v for _, v in ins))
        ml = ct.convert(tr, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                        inputs=[ct.TensorType(name=k, shape=v.shape, dtype=np.float32) for k, v in ins],
                        outputs=[ct.TensorType(name=out_name, dtype=np.float32)],
                        compute_units=ct.ComputeUnit.CPU_AND_GPU, skip_model_load=True)
        ml.short_description = desc
        if os.path.exists(path):
            shutil.rmtree(path)
        ml.save(path)
        print(f"[export] saved {path} in {time.time() - t0:.0f} s", flush=True)
        del tr, ml; gc.collect()

    made = {}
    img = torch.rand(1, 3, size, size) * 2 - 1
    for name, mod, inp, iname, oname in (("encoder", tae.encoder, img, "image", "latent"), ("decoder", tae.decoder, x_t, "latent", "image")):
        made[name] = f"{mix}/TAESD_{name}_{size}.mlpackage"
        convert(mod, [(iname, inp)], oname, made[name], f"madebyollin/taesd {name}, {size}, image in [-1,1], fp32 I/O (Electric Sheep export)")
    tmp = f"{mix}/_tmp_step_{size}"
    os.makedirs(tmp, exist_ok=True)
    desc = ct.utils.MultiFunctionDescriptor()
    for fn in functions:
        ins = [("x_t", x_t), ("timestep", tstep), ("coef", coef), ("encoder_hidden_states", ehs)]
        if fn == "depth":
            ins += [("cond_depth", cond), ("scale_depth", one)]
        convert(Step(unet, cn if fn == "depth" else None).eval(), ins, "x0", f"{tmp}/{fn}.mlpackage",
                f"SD-Turbo step: x_t -> x0, ControlNet {fn}, batch 1, {size}, fp32 I/O (Electric Sheep export)")
        desc.add_function(f"{tmp}/{fn}.mlpackage", src_function_name="main", target_function_name=fn)
    desc.default_function_name = "depth"
    made["step"] = f"{mix}/SDTurbo_Step_depth_{size}.mlpackage"
    if os.path.exists(made["step"]):
        shutil.rmtree(made["step"])
    ct.utils.save_multifunction(desc, made["step"])
    shutil.rmtree(tmp)
    print(f"[export] saved {made['step']} with function(s) {', '.join(functions)}", flush=True)
    return made


# ---------------------------------------------------------------------- command line
SWEEP = [   # (label, SDConfig fields); a row is left out when the packages for it are not on this machine
    ("base", {}),
    ("fast: still frames skipped", {"preset": "fast"}),
    ("faster: ControlNet / depth every 2nd frame", {"preset": "faster"}),
    ("key_every 2: paint every 2nd frame, warp between", {"key_every": 2}),
    ("key_every 3", {"key_every": 3}),
    ("paint at 384 px, guided upscale", {"gen_scale": 0.75, "upscale": "guided"}),
    ("paint at 384 px, bilinear upscale", {"gen_scale": 0.75, "upscale": "bilinear"}),
    ("paint at 320 px, guided upscale", {"gen_scale": 0.625, "upscale": "guided"}),
    ("fastest (what of it runs here)", {"preset": "fastest"}),
    ("fastest + key_every 2", {"preset": "fastest", "key_every": 2}),
]


def bench_frames(n: int, size: int = SIZE, seed: int = 1):
    """A made-up moving picture: a textured frame that slides 3 px per frame, and a depth ramp that slides with it.
    Moving, so that skip_similar does not answer every frame and the flow has something to find."""
    gen = torch.Generator().manual_seed(seed)
    big = F.interpolate(torch.rand(1, 3, 40, 40 + n // 8 + 1, generator=gen), size=(size, size + 3 * n + 8), mode="bicubic").clamp(0, 1)[0]
    ramp = torch.linspace(0, 1, size + 3 * n + 8).view(1, 1, -1).expand(1, size, -1)
    return [(big[None, :, :, 3 * i:3 * i + size].contiguous(), ramp[None, :, :, 3 * i:3 * i + size].contiguous()) for i in range(n)]


def bench_engine(eng, n: int, estimate_depth: bool = False, warm: int = 5, frames=None) -> dict:
    """Time n frames after `warm` frames with the engine's current config. -> means in ms, fps, and counters.
    frames: [(frame [1,3,H,W], depth [1,1,H,W] or None)] to use in place of the made-up sliding picture.
    Works for either backend (it only calls reset() and step())."""
    eng.reset()
    frames = frames if frames is not None else bench_frames(n + warm)
    warm = min(warm, max(0, len(frames) - 1))
    rows = []
    for i, (frame, ramp) in enumerate(frames):
        _, tm = eng.step(frame, None if estimate_depth else ramp)
        if i >= warm:
            rows.append(tm)
    ms = lambda k: [getattr(t, k, 0.0) * 1000 for t in rows]
    count = lambda k: sum(getattr(t, k, 0) for t in rows)
    mean = float(np.mean(ms("total")))
    return {"mean_ms": mean, "median_ms": float(np.median(ms("total"))), "fps": 1000 / mean if mean > 0 else 0.0,
            "encode": float(np.mean(ms("encode"))), "denoise": float(np.mean(ms("denoise"))), "decode": float(np.mean(ms("decode"))),
            "post": float(np.mean(ms("post"))), "passes": count("passes"), "warps": count("warps"), "skips": count("skips"),
            "control": count("control"), "depth": count("depth"), "frames": len(rows)}


def sweep(eng, n: int, estimate_depth: bool = False, rows=None, say=print, frames=None) -> list:
    """Run bench_engine for each speed mode in rows (default SWEEP) on either backend.
    -> [{"label", "config", "dropped", numbers ... or "skipped": why}]. A row that names an option the engine sets
    back (no graphs for it) is skipped; a preset runs with what is left of it, and "dropped" lists what is not."""
    out, base_cfg = [], eng.cfg
    keep = {k: getattr(base_cfg, k) for k in ("width", "height", "steps", "strength", "seed")}
    for label, edits in (rows or SWEEP):
        cfg = SDConfig(**(keep | edits))
        asked = {k: getattr(cfg, k) for k in ("gen_scale", "key_every", "roi", "deep_every", "attn_down", "control_every")}
        eng.cfg = cfg
        eng.reset()                                           # Core ML: brings the options back to what the graphs can do
        dropped = [k for k, v in asked.items() if getattr(cfg, k) != v]
        lost = [k for k in dropped if k in edits]
        if lost:
            out.append({"label": label, "config": edits, "skipped": f"not available on this backend here ({', '.join(lost)})"})
            say(f"  {label:50s} skipped: {out[-1]['skipped']}")
            continue
        r = bench_engine(eng, n, estimate_depth, frames=frames)
        out.append({"label": label, "config": edits, "dropped": dropped} | r)
        say(f"  {label:50s} {r['fps']:6.1f} fps  {r['mean_ms']:6.1f} ms mean ({r['median_ms']:.1f} median; encode {r['encode']:.1f}, "
            f"denoise {r['denoise']:.1f}, decode {r['decode']:.1f}, post {r['post']:.1f}; of {r['frames']} frames: "
            f"{r['passes']} passes, {r['warps']} warped, {r['skips']} skipped, ControlNet {r['control']}x, depth {r['depth']}x)"
            + (f"   without {', '.join(dropped)}" if dropped else ""))
    eng.cfg = base_cfg
    eng.reset()
    return out


def _main():
    import argparse
    ap = argparse.ArgumentParser(description="Check (and time) the Core ML backend of the SD-Turbo engine.")
    ap.add_argument("--bench", type=int, default=0, help="load the graphs and time this many frames (depth supplied, no camera)")
    ap.add_argument("--sweep", action="store_true", help="with --bench: time each speed mode that can run here, as a table")
    ap.add_argument("--preset", default="", choices=("", "fast", "faster", "fastest"), help="with --bench: the speed preset")
    ap.add_argument("--opt", action="append", default=[], metavar="FIELD=VALUE", help="with --bench: an SDConfig field, e.g. key_every=2")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--compute", default="cpu_gpu", choices=("cpu_gpu", "all", "cpu_ne", "cpu"))
    ap.add_argument("--load-none", action="store_true", help="also load the plain-UNet function (used when control is off)")
    ap.add_argument("--estimate-depth", action="store_true", help="run our depth estimator on every frame instead of supplying depth")
    ap.add_argument("--post", default=None, choices=("mps", "cpu"), help="where warping and enlarging run (default: mps on a Mac)")
    ap.add_argument("--export", type=int, default=0, metavar="SIZE",
                    help="build the step graph and the TAESD pair for another size (384, 320 or 256) into the mix folder, and stop")
    ap.add_argument("--export-functions", default="depth", help="with --export: depth, or depth,none")
    args = ap.parse_args()
    if args.export:
        made = export_size(args.export, functions=tuple(args.export_functions.split(",")))
        print("Done. The backend finds these by name the next time it starts:")
        for v in made.values():
            print("  " + v)
        return
    found = find_models()
    for k, v in found.items():
        print(f"{k:11s} {v}")
    ok, why = available()
    print(("usable: " if ok else "NOT usable: ") + why)
    if not (ok and args.bench):
        return
    from .sd_engine import parse_opts
    t0 = time.time()
    eng = SDTurboCoreML(SDConfig(**({"steps": args.steps, "preset": args.preset} | parse_opts(args.opt))), compute=args.compute,
                        load_none=args.load_none, depth=None if args.estimate_depth else False, post_device=args.post)
    print(f"loaded in {time.time() - t0:.1f} s on {eng.device}; graph {eng.graphs.kind}, text encoder "
          f"{'Core ML' if eng.graphs.has_text else 'PyTorch'}; sizes {eng.graphs.sizes}; split packages "
          f"{'found' if eng.graphs.split_available else 'not found'}; frame work on {eng.ops.device}")
    for k, v in eng.speed_notes().items():
        print(f"  {k:14s} {v}")
    eng.set_prompt("anime film still, studio ghibli style, a person sitting at a desk in a room")
    print(f"{args.bench} frames after 5 warm-ups, {args.steps} step(s), a sliding test picture, depth "
          f"{'estimated' if args.estimate_depth else 'supplied'}:")
    if args.sweep:
        sweep(eng, args.bench, args.estimate_depth)
    else:
        r = bench_engine(eng, args.bench, args.estimate_depth)
        print(f"  mean {r['mean_ms']:.1f} ms = {r['fps']:.1f} fps, median {r['median_ms']:.1f} ms (encode {r['encode']:.1f}, denoise "
              f"{r['denoise']:.1f}, decode {r['decode']:.1f}, post {r['post']:.1f}); function {eng.graphs.last_fn}; "
              f"{r['passes']} passes, {r['warps']} warped, {r['skips']} skipped in {r['frames']} frames")


if __name__ == "__main__":
    _main()
