"""Electric Sheep stream server: camera frames in, restyled frames out, over one WebSocket.

    python -m cosmos_stream.server --model ~/devlocal/models/nvidia/Cosmos3-Edge --taehv ~/devlocal/models/madebyollin/taehv

Serves the studio page at http://127.0.0.1:8790 and the stream at /ws. The same server runs on a Mac (MPS or MLX)
and on a Colab GPU behind a tunnel; the studio page on GitHub Pages can connect to either.

Protocol (/ws):
  client -> server  text  {"type":"hello","token":"..."}            first message; token only if the server has one
                    text  {"type":"config", ...StreamConfig fields, "style":..., "scene":..., "prompt":...}
                          "speed": {"preset":"base"|"fast"|"faster"|"fastest", "gen_scale":.., "upscale":..,
                          "key_every":.., "deep_every":.., "control_every":.., "roi":.., "control_soft":.., "backend":..}
                          inside a config message switches the SD engine's speed options while it streams (any subset;
                          sd_engine.clean_speed says which values are taken). Unless only control_soft changed, the
                          stream starts afresh (a new first frame); with --compile an option set that was not used yet
                          is compiled first, and the stream pauses for that. The answer is the usual config message.
                    text  {"type":"reset"}                           new keyframe, empty history
                    text  {"type":"mod","strength":..,"control_scale":..,"prompt_b":..,"mix":0..1,"suffix":..}
                          live modulation for the next model pass: nothing is reset and nothing is echoed. Keys left
                          out keep their last value; {"type":"mod","clear":true} removes all of it. The SD engine uses
                          every key (the prompt becomes a blend of prompt + suffix and prompt_b + suffix); the Cosmos
                          engines use the strength only, and the nano engine ignores the message.
                    bytes float64 capture-time (ms, little endian) + JPEG   one camera frame
                    text  {"type":"ping","t":..}                     answered with {"type":"pong","t":..,"st":server ms}
                    text  {"type":"rtc","offer":{..}} | {"type":"rtc","candidate":{..}} | {"type":"rtc","close":true}
                          the direct path (WebRTC, see cosmos_stream/rtc.py); answered with {"type":"rtc","answer":{..}}
                          or {"type":"rtc","error":".."}. Only after the hello was accepted.
                    text  {"type":"path","use":"direct"|"tunnel"}    which way the server sends from now on
  server -> client  text  {"type":"hello","info":{...}} | {"type":"error","message":...} | {"type":"config","config":{...}}
                          info.speed and config.speed (null for an engine without live speed options) say what can be
                          switched: {"presets":{name:{option:value}}, "options":{option:[allowed values]}, "preset",
                          "modified", "state":{option:value}, "compile": torch.compile mode or "", "memory": bool,
                          "backend", "backends":[..], "device", "last":{"s": seconds the last switch took, "reset",
                          "compile_s", "backend", "error"}}. The page shows only what is listed.
                    text  {"type":"speed","busy":"compile"|"backend"}   a switch has started that takes long
                    bytes uint32 header length + JSON header + JPEG  one output frame; the header carries the capture
                          time of the newest camera frame it was made from, and timings ("kind":"frame").
                          "fps": output frames per second over the last 3 s, counted by the server (left out until
                          there is a second of frames since the start or the last speed switch).
                          "srv" in it is the server's own account of that frame, in ms on the server's clock:
                          rx (when the camera frame arrived), q (how long it waited for the model), work (decode,
                          resize and the model pass), enc (JPEG), tx (when the output frame was handed to the socket)
                    bytes same framing, header {"kind":"control","t":..}   with config "preview":"control", once per
                          model pass and before its output frames: the control image the engine used (the depth map),
                          at most 256 px wide. Only engines that keep it send it (sd, mock).

Language model (/llm/v1/models, /llm/v1/chat/completions): with --llm-url or --llm-model the server also answers
OpenAI chat-completions requests, which the studio uses to rewrite the 3D scene from spoken words. Same origin rule,
token as "Authorization: Bearer". The hello info and /health carry "llm": {"model","kind","state","max_tokens"} or null.
See cosmos_stream/llm.py.

The token is never put in an address. One client at a time. The server paces itself: the engine takes the 4*chunk
newest camera frames when it is ready for the next latent, so a slow machine drops camera frames instead of lagging.
An engine that takes one frame per pass (sd) always gets the newest one.

Three ways in, all ending in the same serve_socket(): the page connects to /ws (this computer, or through a tunnel);
with --relay the server dials out to a relay and pages join its room there (cosmos_stream/relay_client.py, relay/);
and on top of either, the page may open a WebRTC data channel straight to this machine for the frames.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hmac
import io
import json
import math
import os
import struct
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

from . import rtc
from .llm import add_arguments as llm_arguments, llm_info, setup as llm_setup

ROOT = Path(__file__).resolve().parents[1]


def now_ms() -> float:
    """The server's clock for timings: steady, in ms. Only differences on it mean anything."""
    return time.perf_counter() * 1000.0

EDITABLE = {"steps": int, "strength": float, "shift": float, "window": int, "sink": int, "cache": str, "guidance": float,
            "noise": str, "feedback": float, "feedback_mode": str, "seed": int, "chunk": int, "key_steps": int, "key_strength": float,
            "key_guidance": float, "sampler": str, "width": int, "height": int, "fps": float, "skip_static": float,
            "motion_noise": float, "control_scale": float, "bank": str, "bank_bias": float, "emph_up": float, "emph_down": float}
LIMITS = {"steps": (1, 30), "strength": (0.05, 1.0), "shift": (0.5, 20.0), "window": (0, 16), "sink": (0, 4),
          "guidance": (1.0, 10.0), "feedback": (0.0, 0.9), "chunk": (1, 4), "key_steps": (0, 40), "key_strength": (0.05, 1.0),
          "key_guidance": (1.0, 10.0), "width": (192, 1280), "height": (192, 1280), "fps": (4.0, 60.0),
          "skip_static": (0.0, 1.0), "motion_noise": (0.0, 0.5), "control_scale": (0.0, 2.0), "bank_bias": (-6.0, 0.0),
          "emph_up": (1.0, 2.0), "emph_down": (0.1, 1.0)}
CHOICES = {"bank": ("none", "prev", "anchor", "anchor+prev"), "feedback_mode": ("delta", "blend"), "cache": ("replay", "last_step", "exact"), "noise": ("fresh", "fixed"), "sampler": ("euler", "renoise")}
PREVIEWS = ("none", "control")
MOD_NUM = {"strength": LIMITS["strength"], "control_scale": LIMITS["control_scale"], "mix": (0.0, 1.0),
           "control_soft": (0.0, 1.0)}      # sd engine: how loosely the depth map is followed (SDConfig.control_soft)
MOD_TEXT = {"prompt_b": 6000, "suffix": 600}


def clean_mod(msg: dict) -> dict:
    """The usable keys of a "mod" message, clamped to the same limits as the config."""
    out = {}
    for k, (lo, hi) in MOD_NUM.items():
        v = msg.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out[k] = min(max(float(v), lo), hi)
    for k, n in MOD_TEXT.items():
        if isinstance(msg.get(k), str):
            out[k] = msg[k].strip()[:n]
    return out


class MockEngine:
    """Stands in for the model when testing the plumbing on a machine without one: tints and delays the frames.
    Blue follows strength, red follows the modulation's mix, and the control image is a grey ramp, so a test can see
    that a setting arrived."""

    def __init__(self, cfg, backend: str = "torch"):
        import torch
        from .sd_engine import SDConfig
        self.cfg, self.torch, self.n_latents, self.prompt = cfg, torch, 0, ""
        self.device, self.dtype = "mock", "none"
        self.mod, self.last_control = {}, None
        self.per, self.pass_ms = 0, 0.0     # --mock-per / --mock-ms: frames per pass and ms per pass (0 = as before)
        # Live speed switching, as the SD engine has it: the mock takes and echoes the same requests. Its "passes"
        # get shorter by made-up factors, so a test (and a person) can see that a switch arrived. backend "coreml"
        # stands in for a backend without any speed option. compile_s > 0 (--mock-compile): pretend torch.compile is
        # on, and "compile" every option set that was not used yet for that many seconds.
        self.backend, self.speed_cfg, self.speed_preset, self.compile_s = backend, SDConfig(), "base", 0.0
        self.warm, self.calls, self.speed_log = {self._sig()}, 0, []
        torch.set_num_threads(1)            # its few tensor operations are tiny; a thread pool only adds waiting on a busy machine

    def _sig(self):
        c = self.speed_cfg
        return (c.gen_scale, c.bank_kv, c.bank_pool, c.attn_down, c.deep_every > 1, c.roi)

    def speed_info(self):
        from .sd_engine import speed_view
        d = {"backend": self.backend, "memory": self.backend != "coreml", "mock": True}
        if self.backend == "coreml":
            return d | {"presets": {}, "options": {}, "preset": "", "modified": False, "state": {}, "compile": ""}
        return d | speed_view(self.speed_cfg, self.speed_preset) | {"compile": "default" if self.compile_s else ""}

    def set_speed(self, want):
        from .sd_engine import _STRUCT, apply_speed
        if self.backend == "coreml":
            return {"changed": False, "reset": False, "compile": False}
        c = self.speed_cfg
        before, soft = tuple(getattr(c, k) for k in _STRUCT), c.control_soft
        want = apply_speed(c, want); self.speed_log.append(want)
        if want.get("preset"):
            self.speed_preset = want["preset"]
        reset = tuple(getattr(c, k) for k in _STRUCT) != before
        if reset:
            self.reset()
        return {"changed": reset or c.control_soft != soft, "reset": reset, "compile": bool(self.compile_s) and self._sig() not in self.warm}

    def warmup(self):
        time.sleep(self.compile_s); self.warm.add(self._sig())

    def _pass_factor(self) -> float:
        """Made-up: how much shorter a mock pass gets with the speed options (base 1; "fastest" about 0.4)."""
        c, f = self.speed_cfg, 1.0
        if self.backend == "coreml":
            return 0.5
        f *= 0.8 if c.bank_kv else 1.0
        f *= 0.9 if c.control_every > 1 else 1.0
        f *= 0.75 if c.gen_scale < 1 else 1.0
        f *= 0.75 if c.deep_every > 1 else 1.0
        if c.key_every > 1 and self.calls % c.key_every:       # an in-between frame: no "model pass"
            f = 0.05
        return f

    def frames_needed(self):
        return self.per if self.per else (1 if self.n_latents == 0 else 4 * self.cfg.chunk)

    def apply_mod(self, mod):
        self.mod = dict(mod)

    def reset(self):
        self.n_latents = self.calls = 0

    def set_prompt(self, prompt, negative=""):
        self.prompt = prompt

    def step(self, frames):
        from .engine import Timings
        t0 = time.perf_counter(); time.sleep((self.pass_ms / 1000 if self.pass_ms else 0.03 * self.cfg.steps) * self._pass_factor())
        self.calls += 1
        mix = self.mod.get("mix", 0.0)
        out = frames.clone(); out[:, 2] = (out[:, 2] * 0.5 + 0.5 * self.mod.get("strength", self.cfg.strength)).clamp(0, 1)
        out[:, 0] = out[:, 0] * (1 - 0.8 * mix) + 0.8 * mix
        h, w = frames.shape[-2:]
        if self.last_control is None or self.last_control.shape[-2:] != (h, w):
            self.last_control = self.torch.linspace(0, 1, w).view(1, 1, 1, w).expand(1, 3, h, w)
        if self.n_latents == 0 or self.per == 1:
            out = out[-1:]
        self.n_latents += max(1, frames.shape[0] // 4)
        tm = Timings(total=time.perf_counter() - t0, denoise=time.perf_counter() - t0, passes=self.cfg.steps)
        return out, tm


def merge_config(pending: dict | None, m: dict) -> dict:
    """A config message on top of one the worker has not picked up yet (it picks nothing up during a compile or a
    backend load). Keys of the newer one win; two "speed" blocks are merged key by key, because the page sends
    partial ones (one option at a time while other changes wait for Apply)."""
    p = pending or {}
    if isinstance(m.get("speed"), dict) and isinstance(p.get("speed"), dict):
        m = {**m, "speed": {**p["speed"], **m["speed"]}}
    return {**p, **m}


class Session:
    """Owns the engine and one worker thread. Camera frames arrive from the event loop; output frames go back to it."""

    def __init__(self, engine, args):
        self.engine, self.args = engine, args
        self.lock = threading.Lock()
        self.inbox: deque = deque(maxlen=64)          # (capture_ms, JPEG bytes, arrival on the server's clock)
        self.pending_cfg: dict | None = None
        self.want_reset = False
        self.out_q: asyncio.Queue | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.running = False
        self.thread: threading.Thread | None = None
        self.style, self.scene, self.prompt_text = args.style, args.scene, ""
        self.sbs = False        # frames arrive as colour | depth side by side (the 3D-scene source sends its exact depth)
        self.preview = "none"   # "control": also send the engine's control image (its depth map) with every pass
        self.mod: dict = {}     # live modulation ("mod" messages), merged; mod_seq tells the worker it changed
        self.mod_seq = 0
        self.stats = {"latents": 0, "frames_in": 0, "frames_out": 0, "dropped": 0}
        # Live speed switching. The engines by backend name; the page may switch between the names in `backends`
        # (main() fills that in: on a Mac with the Core ML graphs, "torch" and "coreml"). A second backend is built
        # the first time it is asked for and then kept, so going back is quick; both then hold their memory.
        self.engines = {getattr(engine, "backend", "torch"): engine}
        self.backends = list(self.engines)
        self.make_backend = None            # name -> a new engine
        self.speed_last: dict = {}          # what the last speed switch did and how long it took
        self.compiling = False              # True while a speed switch compiles its mode (the worker cannot be stopped then)
        self.out_t: deque = deque()         # (time, frames) of the last 3 s of output, for the fps in the frame header
        self.apply_prompt()

    # ---- prompt / config
    def apply_prompt(self, prompt: str | None = None):
        from .prompts import structured_prompt
        cfg = self.engine.cfg
        self.prompt_text = prompt or ""
        if self.args.engine == "sd":
            from .sd_engine import style_prompt
            self.engine.set_prompt(prompt or style_prompt(self.scene, self.style)); return
        # Only the SD engine weighs words. The others get the text without the marks, or "red++" would be encoded
        # as written. The page still shows what was typed (self.scene and self.prompt_text keep it).
        from .emphasis import strip_marks
        scene = strip_marks(self.scene)
        text = strip_marks(prompt) if prompt else structured_prompt(scene, self.style, cfg.width, cfg.height, cfg.fps)
        if self.args.engine.startswith("nano"):      # a plain caption: what the scene is, then how it should look
            from .sd_engine import STYLE_PROMPTS
            self.engine.set_prompt(text if prompt else f"{scene} {STYLE_PROMPTS.get(self.style, self.style)}."); return
        negative = self.args.negative_text if (cfg.guidance != 1.0 or (cfg.key_steps > 0 and cfg.key_guidance != 1.0)) else ""
        self.engine.set_prompt(text, negative)

    def public_config(self) -> dict:
        c = dataclasses.asdict(self.engine.cfg)
        return {k: c[k] for k in EDITABLE if k in c} | {"style": self.style, "scene": self.scene, "prompt": self.prompt_text,
                                                                 "preview": self.preview, "speed": self.speed_info()}

    # ---- live speed switching
    def speed_info(self) -> dict | None:
        """What the page's Speed group shows; None for an engine that cannot switch anything while it streams."""
        eng = self.engine
        if not hasattr(eng, "speed_info"):
            return None
        return eng.speed_info() | {"backends": list(self.backends), "device": str(eng.device), "last": dict(self.speed_last)}

    def _switch_backend(self, name: str):
        """Make the engine of another backend the one that paints. The look settings go with it; each backend keeps
        its own size and memory setting (the Core ML graphs are 512 x 512 and have no memory)."""
        old, new = self.engine, self.engines.get(name)
        if new is None:
            new = self.make_backend(name)
            self.engines[name] = new
        for k in EDITABLE:
            if k not in ("bank", "width", "height") and hasattr(old.cfg, k) and hasattr(new.cfg, k):
                setattr(new.cfg, k, getattr(old.cfg, k))
        self.engine = new
        new.reset()
        self.apply_prompt(self.prompt_text or None)
        if hasattr(new, "apply_mod"):
            new.apply_mod(dict(self.mod))

    def _apply_speed(self, sp):
        """The "speed" block of a config message, on the worker thread between two passes."""
        if not isinstance(sp, dict):
            return
        t0, last = time.perf_counter(), {}
        try:
            b = sp.get("backend")
            if isinstance(b, str) and b in self.backends and self.make_backend and b != getattr(self.engine, "backend", "torch"):
                self._emit_text({"type": "speed", "busy": "backend", "backend": b})
                self._switch_backend(b); last["backend"] = b
            eng = self.engine
            if hasattr(eng, "set_speed"):
                r = eng.set_speed(sp)
                last["reset"] = bool(r.get("reset"))
                if r.get("compile") and hasattr(eng, "warmup"):
                    # A new option set under torch.compile: compile it now and say how long it took, so that it does
                    # not look like a stalled stream. warmup() ends with a reset and keeps the prompt.
                    self._emit_text({"type": "speed", "busy": "compile"})
                    self.compiling = True       # read by a connection that tries to take over meanwhile
                    try:
                        tc = time.perf_counter(); eng.warmup(); last["compile_s"] = round(time.perf_counter() - tc, 1)
                    finally:
                        self.compiling = False
                    if getattr(eng, "_compile_failed", False):
                        last["error"] = "torch.compile failed for this mode; the server now runs uncompiled"
                    with self.lock:
                        self.inbox.clear()          # camera frames that queued up meanwhile are old
        except Exception as e:      # noqa: BLE001 - a failed switch must leave a stream that runs and a page that knows
            import traceback; traceback.print_exc()
            last["error"] = f"{type(e).__name__}: {e}"[:300]
        last["s"] = round(time.perf_counter() - t0, 2)
        self.speed_last = last
        self.out_t.clear()                          # the fps in the frame header starts again for the new mode

    def set_mod(self, msg: dict):
        """Called from the socket for every "mod" message; the worker picks the result up before its next pass."""
        with self.lock:
            self.mod = {} if msg.get("clear") else {**self.mod, **clean_mod(msg)}
            self.mod_seq += 1

    def _apply_config(self, msg: dict):
        cfg = self.engine.cfg
        reprompt, reset = False, False
        is_sd = self.args.engine == "sd"
        if "sbs" in msg:
            self.sbs = bool(msg["sbs"]); self.inbox.clear()
        if msg.get("preview") in PREVIEWS:
            self.preview = msg["preview"]
        if "speed" in msg:
            self._apply_speed(msg["speed"])
            cfg = self.engine.cfg           # the backend may have changed
        for k, cast in EDITABLE.items():
            if k not in msg or not hasattr(cfg, k):
                continue
            try:
                v = cast(msg[k])
            except (TypeError, ValueError):
                continue
            if k in LIMITS:
                v = min(max(v, LIMITS[k][0]), LIMITS[k][1])
            if k in CHOICES and v not in CHOICES[k]:
                continue
            if k in ("width", "height"):
                q = 64 if is_sd else 32
                v = max(q * 4, int(v) // q * q)
            if is_sd and k == "steps":
                v = min(v, 4)
            if getattr(cfg, k) != v:
                setattr(cfg, k, v)
                reset |= k in ("width", "height", "cache", "sink", "key_steps", "key_strength", "key_guidance", "fps", "seed", "bank", "control_scale")
                reprompt |= k in ("width", "height", "fps", "guidance", "key_guidance", "key_steps", "emph_up", "emph_down")
        for k in ("style", "scene"):
            if isinstance(msg.get(k), str) and msg[k].strip() and getattr(self, k) != msg[k].strip()[:600]:
                setattr(self, k, msg[k].strip()[:600]); reprompt = True
        prompt = msg.get("prompt") if isinstance(msg.get("prompt"), str) else None
        if prompt is not None and prompt.strip()[:6000] != self.prompt_text:
            self.prompt_text = prompt.strip()[:6000]; reprompt = True
        student_sigmas(cfg, getattr(self.engine, "lora_meta", {}))
        if reprompt:
            self.apply_prompt(self.prompt_text or None)
        if reset or msg.get("reset"):
            self.engine.reset()

    # ---- worker
    def start(self, loop, out_q):
        self.loop, self.out_q, self.running = loop, out_q, True
        self.inbox.clear(); self.engine.reset()
        self.out_t.clear(); self.speed_last = {}
        with self.lock:                             # a new page starts clean: no modulation left over from the last one
            self.mod = {}; self.mod_seq += 1
        self.halt = threading.Event()               # this worker's own stop flag: a late thread can never be revived
        self.thread = threading.Thread(target=self._work, args=(self.halt,), daemon=True); self.thread.start()

    def stop(self) -> bool:
        """Ask the worker to stop and wait up to 20 s. True when it has stopped."""
        self.running = False
        if getattr(self, "halt", None):
            self.halt.set()
        if self.thread:
            self.thread.join(timeout=20)
            return not self.thread.is_alive()
        return True

    def need(self) -> int:
        """Camera frames the next model pass takes (the page sizes its send window from this)."""
        eng = self.engine
        return eng.frames_needed() if hasattr(eng, "frames_needed") else (1 if eng.n_latents == 0 else 4 * eng.cfg.chunk)

    def _take(self, n: int):
        """n camera frames from everything that arrived since the last take, as (capture_ms, tensor, arrival_ms).
        One frame per pass: the newest. More: evenly spread, ending with the newest. The rest are dropped unread:
        only the frames a pass uses are decoded, so a fast camera costs the server nothing."""
        import torch
        from PIL import Image
        with self.lock:
            if len(self.inbox) < n:
                return None
            items = list(self.inbox); self.inbox.clear()
        idx = [len(items) - 1] if n == 1 else np.linspace(0, len(items) - 1, n).round().astype(int)
        self.stats["dropped"] += len(items) - n
        out = []
        for i in idx:
            t_ms, data, rx = items[i]
            try:
                img = Image.open(io.BytesIO(data)).convert("RGB")
            except Exception:           # not a picture: this take is void, the next frames replace it
                return None
            if img.width * img.height > 1280 * 1280 or (out and out[0][1].shape[-2:] != (img.height, img.width)):
                return None
            out.append((t_ms, torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0, rx))
        return out

    def _work(self, halt):
        import torch
        mod_seen, mod_strength = -1, None
        while not halt.is_set():
            eng = self.engine            # read every turn: a speed switch may have changed the backend
            with self.lock:
                cfg_msg, self.pending_cfg = self.pending_cfg, None
                reset, self.want_reset = self.want_reset, False
                mod, seq = (dict(self.mod) if self.mod_seq != mod_seen else None), self.mod_seq
            got = None
            try:
                if cfg_msg:
                    self._apply_config(cfg_msg)
                    eng = self.engine
                if reset:
                    eng.reset()
                if cfg_msg:      # after the reset, so "need" is what the next pass really takes
                    self._emit_text({"type": "config", "config": self.public_config(), "need": max(self.need(), 4 * getattr(eng.cfg, "chunk", 1))})
                if mod is not None:
                    if hasattr(eng, "apply_mod"):
                        eng.apply_mod(mod)
                    else:            # the Cosmos engines: strength is the one key they can follow (see the pass below)
                        mod_strength = mod.get("strength")
                mod_seen = seq       # only now: if the config above raised, this modulation is tried again next turn
                t_take = now_ms()
                got = self._take(self.need())
                if got is None:
                    time.sleep(0.002); continue
                frames = torch.stack([f for _, f, _ in got])
                h, w = eng.cfg.height, eng.cfg.width
                from .video_io import fit
                depth = None
                if self.sbs:                                  # left half colour, right half depth (near = bright)
                    half = frames.shape[-1] // 2
                    frames, depth = frames[..., :half], frames[..., half:]
                    depth = fit(depth, w, h) if depth.shape[-2:] != (h, w) else depth
                if frames.shape[-2:] != (h, w):
                    frames = fit(frames, w, h)
                takes_depth = self.args.engine == "sd" or self.args.engine.startswith("nano")
                # An engine without apply_mod reads its strength from the config. It gets the live value for this
                # pass only, so the config echo and the next Apply still see what the page set.
                live = mod_strength is not None and hasattr(eng.cfg, "strength") and not self.args.engine.startswith("nano")
                old = eng.cfg.strength if live else None
                if live:
                    eng.cfg.strength = mod_strength
                try:
                    out, tm = eng.step(frames, depth) if (depth is not None and takes_depth) else eng.step(frames)
                finally:
                    if live:
                        eng.cfg.strength = old
                if out is None:      # frames were used but no picture came out (encoder filling up, or a still frame skipped)
                    self._emit_text({"type": "ack", "t": got[-1][0], "need": self.need()}); continue
                self.stats["latents"] += 1
                if self.args.heartbeat:
                    try:
                        os.utime(self.args.heartbeat)
                    except OSError:
                        pass
                arr = (out.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                if self.preview == "control" and getattr(eng, "last_control", None) is not None:
                    self._emit_control(got[-1][0], eng.last_control)
                t_done = now_ms()
                head = {"kind": "frame", "t": got[-1][0], "ms": tm.as_ms(), "n": len(arr), "latent": eng.n_latents, "dropped": self.stats["dropped"],
                        "per": len(got), "need": self.need()}
                fps = self._count_out(len(arr))
                if fps:
                    head["fps"] = fps
                srv = {"rx": round(got[-1][2], 2), "q": round(t_take - got[-1][2], 2), "work": round(t_done - t_take, 2)}
                for i, a in enumerate(arr):
                    self._emit_frame(dict(head, i=i), a, srv)
            except Exception as e:                      # keep the stream alive; tell the page
                import traceback; traceback.print_exc()
                self._emit_text({"type": "error", "message": f"{type(e).__name__}: {e}"[:400]})
                eng.reset(); time.sleep(0.5)
                if got:          # those frames are gone: say so, or the page waits for an answer that never comes
                    self._emit_text({"type": "ack", "t": got[-1][0], "need": self.need()})

    def _count_out(self, n: int) -> float:
        """Output frames per second over the last 3 s, as the server counts them (0 until there is a second of them).
        With key frames the in-between frames count too: they are frames on the screen."""
        now, q = time.perf_counter(), self.out_t
        q.append((now, n))
        while q and now - q[0][0] > 3.0:
            q.popleft()
        span = now - q[0][0]
        return round(sum(k for _, k in list(q)[1:]) / span, 1) if span >= 1.0 else 0.0

    def _emit_frame(self, head: dict, arr: np.ndarray, srv: dict | None = None):
        from PIL import Image
        t0 = now_ms()
        buf = io.BytesIO(); Image.fromarray(arr).save(buf, format="JPEG", quality=self.args.jpeg_quality)
        if srv is not None:
            t1 = now_ms(); head["srv"] = dict(srv, enc=round(t1 - t0, 2), tx=round(t1, 2))
        hb = json.dumps(head).encode()
        self.stats["frames_out"] += 1
        self._put(struct.pack("<I", len(hb)) + hb + buf.getvalue())

    def _emit_control(self, t_ms: float, control):
        """The control image of this pass, small: it is a preview, and it must not cost the stream anything."""
        from PIL import Image
        c = control[0].detach()
        k = max(1, c.shape[-1] // 256)              # thin it out on the device, so little has to be copied off it
        arr = (c[:, ::k, ::k].float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        img = Image.fromarray(arr)
        if img.width > 256:
            img = img.resize((256, max(1, round(img.height * 256 / img.width))), Image.BILINEAR)
        buf = io.BytesIO(); img.save(buf, format="JPEG", quality=70)
        hb = json.dumps({"kind": "control", "t": t_ms}).encode()
        self._put(struct.pack("<I", len(hb)) + hb + buf.getvalue())

    def _emit_text(self, obj: dict):
        self._put(json.dumps(obj))

    def _put(self, item):
        if self.loop and self.out_q:
            self.loop.call_soon_threadsafe(self._put_now, item)

    def _put_now(self, item):
        if self.out_q.full():
            try:
                self.out_q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self.out_q.put_nowait(item)

    def push_frame(self, data: bytes):
        """One camera frame from the page. Kept as it came: the worker decodes only the frames it uses (_take)."""
        if len(data) < 16 or len(data) > 4_000_000:
            return
        (t_ms,) = struct.unpack("<d", data[:8])
        if data[8:10] != b"\xff\xd8" and data[8:16] != b"\x89PNG\r\n\x1a\n":       # a JPEG (or PNG) starts like this
            return
        with self.lock:
            self.inbox.append((t_ms, bytes(data[8:]), now_ms()))
        self.stats["frames_in"] += 1


def gpu_name(eng) -> str:
    try:
        import torch
        dev = str(eng.device)
        if "cuda" in dev and torch.cuda.is_available():
            return f"{torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB)"
        if "mps" in dev or "mlx" in dev:
            import platform, subprocess
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
            return chip or platform.machine()
    except Exception:
        pass
    return ""


def info(app) -> dict:
    s: Session = app["session"]
    eng = s.engine
    model = "SD-Turbo" if app["args"].engine == "sd" else app["args"].model_name
    return {"name": "electric-sheep", "model": model, "engine": app["args"].engine, "device": str(eng.device),
            "gpu": app.get("gpu", ""), "need": max(s.need(), 4 * getattr(eng.cfg, "chunk", 1)), "max_minutes": app["args"].max_minutes,
            "idle_minutes": app["args"].idle_minutes,
            "dtype": str(eng.dtype).replace("torch.", ""), "busy": app["busy"], "config": s.public_config(),
            "student": bool(getattr(eng, "lora_meta", {})), "layers": len(getattr(eng, "layer_ids", [])) or None,
            "sizes": ["512x512", "640x384", "768x448"] if app["args"].engine == "sd" else
                     (["832x480", "640x352"] if app["args"].engine.startswith("nano") else ["448x256", "640x352", "832x480"]),
            "styles": app["styles"], "token_required": bool(app["token"]), "llm": llm_info(app), "speed": s.speed_info(),
            # The direct path. The ICE servers may hold TURN credentials: they are in the hello (after the token), never in /health.
            "rtc": {"available": app["rtc"]["available"], "why": app["rtc"]["why"], "ice_servers": app["rtc"]["ice_servers"],
                    "chunk": rtc.CHUNK}}


def origin_allowed(request) -> bool:
    """May the page that sent this request use the server? Scripts send no Origin and pass. A page passes when the
    server itself served it (same host), or when its origin is in --origins (the public studio page by default). This
    keeps other web sites open in the same browser from driving a server on this computer, which runs without a token."""
    origin = request.headers.get("Origin")
    if not origin:
        return True
    try:
        from urllib.parse import urlsplit
        o = urlsplit(origin)
    except ValueError:
        return False
    if o.netloc and o.netloc == request.host:
        # "Same host" is only trustworthy when the name really is this computer: with DNS rebinding a foreign page can
        # make both headers carry its own name. A server with a token is protected by the token instead.
        host = request.host.rsplit(":", 1)[0] if not request.host.endswith("]") else request.host
        if request.app["token"] or host in ("127.0.0.1", "localhost", "[::1]"):
            return True
    return origin.rstrip("/") in request.app["origins"]


@web.middleware
async def cors(request, handler):
    ok = origin_allowed(request)
    if request.method == "OPTIONS":
        resp = web.Response()
    else:
        resp = await handler(request)
    origin = request.headers.get("Origin")
    if origin and ok:
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        if request.method == "OPTIONS":
            resp.headers["Access-Control-Max-Age"] = "600"
            # A public https page asking a server on this computer or network: Chrome wants this said out loud.
            if request.headers.get("Access-Control-Request-Private-Network"):
                resp.headers["Access-Control-Allow-Private-Network"] = "true"
        resp.headers["Vary"] = "Origin"
    return resp


async def health(request):
    app = request.app
    return web.json_response({"ok": True, "name": "electric-sheep", "busy": app["busy"],
                              "token_required": bool(app["token"]), "llm": llm_info(app), "rtc": app["rtc"]["available"],
                              "relay": app["relay"].state if app.get("relay") else None,
                              # messages per path since the start: how a test sees which way the frames went
                              "counts": dict(app["counts"])})


async def ws_handler(request):
    if not origin_allowed(request):
        return web.Response(status=403, text="This page may not use this server. Start the server with --origins <the page's origin>.")
    ws = web.WebSocketResponse(max_msg_size=4_500_000, heartbeat=20)
    await ws.prepare(request)
    return await serve_socket(request.app, ws)


async def _quiet(aw):
    try:
        await aw
    except Exception:
        pass


async def serve_socket(app, ws, origin: str | None = None, via: str = "ws"):
    """One page, from hello to goodbye. `ws` is a WebSocket this server accepted, or a page that joined through the
    relay (relay_client.PageSocket): both are read and written the same way. For a relay page the relay passes on the
    page's origin, and it is checked here against --origins."""
    if via == "relay" and origin is not None and origin.rstrip("/") not in app["origins"]:
        try:
            await ws.send_json({"type": "error", "code": "origin", "message": f"This page may not use this server. Start the server with --origins {origin}"})
            await ws.close()
        except Exception:
            pass
        return ws
    try:
        first = await ws.receive(timeout=15)
        hello = json.loads(first.data) if first.type == WSMsgType.TEXT else {}
    except Exception:
        hello = {}
    tok = app["token"]
    if not isinstance(hello, dict) or hello.get("type") != "hello" or \
            (tok and not hmac.compare_digest(str(hello.get("token", "")).encode(), tok.encode())):
        try:        # the socket may already be gone (a probe, a closed tab)
            await ws.send_json({"type": "error", "code": "token", "message": "The server did not accept the token."})
            await ws.close()
        except Exception:
            pass
        return ws
    # One stream at a time, and the newest connection wins: a reload, a reconnect after a network drop or a second
    # tab of the same person (it holds the token) takes over; the earlier socket is told and closed.
    async with app["takeover"]:
        old = app["current"]
        if old is not None:
            try:
                await old["ws"].send_json({"type": "error", "code": "replaced", "message": "Another tab took over this server."})
                await old["ws"].close()
            except Exception:
                pass
            try:
                await asyncio.wait_for(old["done"].wait(), timeout=30)
            except asyncio.TimeoutError:
                try:
                    why = ("The server is compiling a speed mode and cannot be interrupted (about 3 minutes on a T4, as measured at start-up). Try again then."
                           if getattr(app["session"], "compiling", False) else "The server is still finishing the previous stream. Try again in a moment.")
                    await ws.send_json({"type": "error", "code": "busy", "message": why})
                    await ws.close()
                except Exception:
                    pass
                return ws
        me = {"ws": ws, "done": asyncio.Event()}
        app["current"] = me; app["busy"] = True
    s: Session = app["session"]
    out_q: asyncio.Queue = asyncio.Queue(maxsize=48)
    task = None
    counts = app["counts"]
    link = {"direct": None, "use": "tunnel", "making": None}      # the WebRTC path of this page, if it opened one

    async def pump():
        while True:
            item = await out_q.get()
            d = link["direct"]
            if d is not None and link["use"] == "direct" and d.open:
                if (d.send_text(item) if isinstance(item, str) else d.send_binary(item)):
                    counts["direct_out"] += 1
                    continue
            counts["ws_out"] += 1
            if isinstance(item, str):
                await ws.send_str(item)
            else:
                await ws.send_bytes(item)

    def on_text(text: str, path: str = "ws"):
        """A text message from the page, whichever way it came. False ends the connection."""
        try:
            m = json.loads(text)
        except ValueError:
            return
        if not isinstance(m, dict):
            return
        kind = m.get("type")
        if kind == "config":
            with s.lock:
                s.pending_cfg = merge_config(s.pending_cfg, m)
        elif kind == "mod":
            s.set_mod(m)
        elif kind == "reset":
            with s.lock:
                s.want_reset = True
                s.inbox.clear()
        elif kind == "ping":          # the page measures a path with this; it never touches the GPU. The answer goes
            pong = json.dumps({"type": "pong", "t": m.get("t"), "st": round(now_ms(), 2), "path": path})   # back the way it came
            d = link["direct"]
            if path == "direct":
                if d is not None:
                    d.send_text(pong)
            else:
                asyncio.ensure_future(_quiet(ws.send_str(pong)))
        elif kind == "path" and path == "ws":
            link["use"] = "direct" if m.get("use") == "direct" and link["direct"] is not None else "tunnel"
        elif kind == "rtc" and path == "ws":
            asyncio.ensure_future(on_rtc(m))

    def on_binary(data: bytes, path: str = "ws"):
        counts[path + "_in"] += 1
        s.push_frame(data)

    async def on_rtc(m: dict):
        """Signalling for the direct path. Reached only after the hello above was accepted, so the token gates it."""
        try:
            if m.get("close"):
                d, link["direct"], link["use"] = link["direct"], None, "tunnel"
                if d:
                    await d.close()
            elif isinstance(m.get("offer"), dict):
                if not app["rtc"]["available"]:
                    await ws.send_json({"type": "rtc", "error": app["rtc"]["why"]}); return
                old_d, link["use"] = link["direct"], "tunnel"
                if old_d:
                    await old_d.close()
                d = rtc.Direct(app["rtc"]["ice_servers"], lambda b: on_binary(b, "direct"), lambda t: on_text(t, "direct"),
                               block=app["args"].rtc_test_block)
                link["direct"] = d
                answer = await d.answer(m["offer"])
                if link["direct"] is d:
                    await ws.send_json({"type": "rtc", "answer": answer})
            elif isinstance(m.get("candidate"), dict) and link["direct"] is not None:
                await link["direct"].add_candidate(m["candidate"])
        except Exception as e:
            try:
                await ws.send_json({"type": "rtc", "error": f"{type(e).__name__}: {e}"[:300]})
            except Exception:
                pass

    try:        # from here on the slot is always given back, whatever fails (a socket that died while it waited, too)
        s.start(asyncio.get_running_loop(), out_q)
        await ws.send_json({"type": "hello", "info": info(app) | {"via": via}})
        started = time.time()
        task = asyncio.create_task(pump())
        async for msg in ws:
            if time.time() - started > app["args"].max_minutes * 60:
                await ws.send_json({"type": "error", "code": "time", "message": "Session time limit reached."}); break
            if msg.type == WSMsgType.BINARY:
                on_binary(msg.data)
            elif msg.type == WSMsgType.TEXT:
                on_text(msg.data)
            elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                break
    except ConnectionError:         # the socket died under us (e.g. while this connection waited its turn)
        pass
    finally:
        if task:
            task.cancel()
        if link["direct"] is not None:
            await link["direct"].close(); link["direct"] = None
        # The engine is free only when the worker has really stopped: a long pass (a 40-step keyframe on a slow GPU)
        # can outlast one join, and the next stream must not start beside it.
        while not await asyncio.get_running_loop().run_in_executor(None, s.stop):
            pass
        if app["current"] is me:
            app["current"] = None; app["busy"] = False
        me["done"].set()
        try:
            await ws.close()            # a relay page is told to go; an accepted socket is closed already or closes here
        except Exception:
            pass
    return ws


async def index(request):
    return web.FileResponse(ROOT / "docs" / "studio.html")


def student_sigmas(cfg, meta: dict):
    """With a distilled adapter loaded, 1 or 2 steps use the noise levels it was trained at (the Strength slider moves
    the first one); 3 or more fall back to the plain schedule."""
    if not meta:
        return
    if cfg.steps <= 2:
        cfg.sigmas = [cfg.strength] + ([meta["sigmas_2step"][1]] if cfg.steps == 2 else [])
        cfg.sampler = meta.get("sampler", "renoise")
    else:
        cfg.sigmas, cfg.sampler = None, "euler"


def build_engine(args):
    from .engine import StreamConfig
    cfg = StreamConfig(width=args.width, height=args.height, steps=args.steps or 4, strength=args.strength, chunk=args.chunk,
                       feedback=args.feedback, key_steps=args.key_steps, key_strength=args.key_strength,
                       key_guidance=args.key_guidance, fps=args.fps, skip_static=args.skip_static, motion_noise=args.motion_noise)
    if args.engine == "mock":
        eng = MockEngine(cfg); eng.lora_meta = {}
        return eng
    if args.engine in ("nano", "nano-mlx"):
        from .transfer_engine import TransferConfig
        tcfg = TransferConfig(width=args.width, height=args.height, steps=min(args.steps or 4, 4), control=args.control, fps=args.fps,
                              merge_control=True, merge_replay=True,          # same picture, two forwards fewer per latent
                              **({"window": args.nano_window} if args.nano_window else {}))
        if getattr(args, "nano_opts", ""):      # any TransferConfig field, e.g. '{"hist_pool": 2, "reuse_static": true}'
            import json as _json
            for k, v in _json.loads(args.nano_opts).items():
                if not hasattr(tcfg, k):
                    raise SystemExit(f"--nano-opts: TransferConfig has no field {k!r}")
                setattr(tcfg, k, v)
        if args.engine == "nano-mlx":
            from .mlx_transfer import TransferStreamMLX
            return TransferStreamMLX(args.model, args.taehv, tcfg, dtype=args.dtype, quant=args.quant)
        import torch
        from .transfer_engine import TransferStream
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, None: None}[args.dtype]
        eng = TransferStream(args.model, args.taehv, tcfg, device=args.device, dtype=dtype, low_vram=True)
        if args.compile:        # padded context and text: one shape per kind of forward, so a handful of graphs. Not yet run on a GPU
            tcfg.pad_context, tcfg.pad_text = True, 256
            eng.compile()
        return eng
    if args.engine == "sd":
        from .sd_engine import SDConfig, SDTurboStream, parse_opts
        w, h = max(256, args.width // 64 * 64), max(256, args.height // 64 * 64)
        scfg = SDConfig(**({"width": w, "height": h, "steps": min(args.steps or 1, 4), "strength": args.sd_strength, "feedback": 0.0,
                            "preset": args.sd_preset} | parse_opts(args.sd_opt)))
        if args.sd_backend != "torch":          # the owner's compiled Core ML graphs, when they are on this Mac
            from . import sd_coreml
            ok, why = sd_coreml.available()
            if ok:
                return sd_coreml.SDTurboCoreML(scfg)
            if args.sd_backend == "coreml":
                raise SystemExit(f"--sd-backend coreml: {why}")
            print(f"Core ML graphs not usable ({why}); using PyTorch.", flush=True)
        eng = SDTurboStream(scfg, device=args.device)
        if args.compile:        # only switched on here; main() runs the warm-up, which is where the compiling happens
            eng.compile(warmup=False)
        return eng
    lora = args.lora if (args.lora and Path(args.lora).exists()) else None
    if args.engine == "mlx":
        from .mlx_engine import CosmosStreamMLX
        eng = CosmosStreamMLX(args.model, args.taehv, cfg, dtype=args.dtype, lora=lora, quant=args.quant)
    else:
        import torch
        from .engine import CosmosStream
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, None: None}[args.dtype]
        eng = CosmosStream(args.model, args.taehv, cfg, device=args.device, dtype=dtype, lora=lora, low_vram=args.low_vram)
    if eng.lora_meta:        # a distilled student: its noise levels, short window, pruned layers, one pass per frame group
        from .lora import apply_meta
        apply_meta(cfg, eng.lora_meta, steps=min(args.steps or 1, 2), cache=args.cache)
        cfg.strength = cfg.sigmas[0]; cfg.steps = len(cfg.sigmas)
    else:
        cfg.cache = "replay" if args.cache == "last_step" and not args.fast else args.cache
    if args.compile and hasattr(eng, "compile"):
        eng.compile()
    return eng


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.expanduser("~/devlocal/models/nvidia/Cosmos3-Edge"))
    ap.add_argument("--taehv", default=os.path.expanduser("~/devlocal/models/madebyollin/taehv"))
    ap.add_argument("--engine", default="torch", choices=("torch", "mlx", "sd", "nano", "nano-mlx", "mock"),
                    help="torch/mlx: Cosmos3-Edge. sd: SD-Turbo with depth ControlNet and a feature bank. "
                         "nano/nano-mlx: Cosmos3-Nano-Sim-Transfer (depth or edges in, generated video out)")
    ap.add_argument("--control", default="depth", choices=("depth", "edge"), help="nano engines: the control signal made from the camera")
    ap.add_argument("--low-vram", action="store_true", help="keep only the tower in use on the GPU")
    ap.add_argument("--origins", default="https://grassyhilltop.github.io",
                    help="comma list of web origins whose pages may use this server, besides pages it serves itself")
    ap.add_argument("--idle-minutes", type=float, default=0, help="shown to the page: the VM lets go after this long without frames")
    ap.add_argument("--quant", default=None, help="mlx engines: store the generation tower in fewer bits: 8, 6, 4, mxfp8, mxfp4, nvfp4")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    ap.add_argument("--dtype", default=None, choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--token-file", default=None, help="file holding the access token (required when not on localhost)")
    ap.add_argument("--heartbeat", default=None, help="file to touch while frames flow (keeps a cloud VM's idle timer back)")
    ap.add_argument("--max-minutes", type=float, default=240)
    ap.add_argument("--jpeg-quality", type=int, default=80)
    ap.add_argument("--width", type=int, default=448); ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--lora", default=str(ROOT / "weights" / "edge_student.safetensors"),
                    help="distilled adapter; used if the file exists (pass '' to run the plain model)")
    ap.add_argument("--cache", default="last_step", choices=("last_step", "replay", "exact"),
                    help="with the student: last_step = one pass per frame group, replay = two (steadier)")
    ap.add_argument("--sd-strength", type=float, default=0.8, help="noise level for the SD-Turbo engine")
    ap.add_argument("--sd-backend", default="torch", choices=("torch", "coreml", "auto"),
                    help="sd engine: PyTorch (with memory), or Diffusion Studio's Core ML graphs on a Mac (no memory, 512x512; docs/COREML.md)")
    ap.add_argument("--nano-window", type=int, default=0, help="nano engines: latent frames of history (default 6; 3 is faster)")
    ap.add_argument("--nano-opts", default="", help="nano engines: a JSON object of TransferConfig fields to set, for the speed options "
                    "in docs/NANO_SPEED.md, e.g. '{\"steps\": 2, \"hist_pool\": 2}'. The second-round options are untested on real weights")
    ap.add_argument("--sd-preset", default="", choices=("", "fast", "faster", "fastest", "fast-r6", "faster-r6"),
                    help="SD-Turbo engine: a set of speed options (see PRESETS in sd_engine.py and docs/SD_SPEED.md)")
    ap.add_argument("--sd-opt", action="append", default=[], metavar="FIELD=VALUE",
                    help="SD-Turbo engine: set any SDConfig field, e.g. --sd-opt gen_scale=0.75 --sd-opt upscale=guided "
                         "--sd-opt control_soft=0.5 (repeatable; a value other than the field's default wins over --sd-preset)")
    ap.add_argument("--fast", action="store_true", help="without a student: 1 step, no extra cache pass, short window")
    ap.add_argument("--compile", action="store_true", help="torch.compile the pass (torch, sd and nano engines; ignored on a Mac GPU for sd)")
    ap.add_argument("--skip-static", type=float, default=0.0); ap.add_argument("--motion-noise", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=None, help="passes per frame group; default 1 for the student and for sd, 4 otherwise")
    ap.add_argument("--strength", type=float, default=0.55)
    ap.add_argument("--feedback", type=float, default=0.3)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--key-steps", type=int, default=20); ap.add_argument("--key-strength", type=float, default=0.7)
    ap.add_argument("--key-guidance", type=float, default=4.0)
    ap.add_argument("--style", default="watercolor"); ap.add_argument("--scene", default="A person in a room, seen by a webcam.")
    ap.add_argument("--ice-servers", default=None, metavar="JSON",
                    help='direct path (WebRTC): the STUN and TURN servers, as a JSON list like the browser\'s iceServers, e.g. '
                         '\'[{"urls":"turn:turn.example.com:3478","username":"u","credential":"p"}]\'. Default: two public '
                         'STUN servers. The page gets the same list after its hello.')
    ap.add_argument("--no-rtc", action="store_true", help="never offer the direct path")
    ap.add_argument("--rtc-test-block", action="store_true", help="testing: answer offers but exchange no addresses, like a network that blocks UDP")
    ap.add_argument("--relay", default=None, metavar="wss://HOST", help="dial out to this relay (see relay/README.md) instead of waiting behind a tunnel")
    ap.add_argument("--relay-room", default=None, help="the room to open on the relay (default: a new random one, printed)")
    ap.add_argument("--relay-secret-file", default=None, help="file holding the relay's shared secret, if the relay asks for one")
    ap.add_argument("--relay-hint", default="", help="where the relay should keep the room: wnam, enam, sam, weur, eeur, apac, oc, afr, me "
                                                      "(default: near the machine that opens the room, which is this one)")
    ap.add_argument("--site", default="https://grassyhilltop.github.io/electricsheep/docs/studio.html", help="the studio page, for the link printed with --relay")
    ap.add_argument("--mock-per", type=int, default=0, help="mock engine: camera frames per pass (1 behaves like sd)")
    ap.add_argument("--mock-ms", type=float, default=0, help="mock engine: ms per pass")
    ap.add_argument("--mock-compile", type=float, default=0, metavar="SECONDS",
                    help="mock engine: behave as with --compile, and take this long to 'compile' each speed mode not used before")
    ap.add_argument("--mock-backends", action="store_true", help="mock engine: offer a second backend ('coreml', without speed options) to switch to")
    llm_arguments(ap)
    args = ap.parse_args()

    token = ""
    if args.token_file:
        token = Path(args.token_file).read_text().strip()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not token:
        raise SystemExit("Refusing to listen beyond localhost without --token-file.")
    if args.relay and not token:
        raise SystemExit("Refusing to join a relay without --token-file: the relay makes this server reachable from the internet.")
    if args.relay:      # ws:// (not encrypted) only to this machine: the relay secret and the room key go over this connection
        from urllib.parse import urlsplit
        u = urlsplit(args.relay)
        if not (u.scheme == "wss" or (u.scheme == "ws" and u.hostname in ("127.0.0.1", "localhost", "::1"))):
            raise SystemExit("--relay has to start with wss:// (ws:// is accepted only for 127.0.0.1 or localhost)")
    args.model_name = Path(args.model).name
    neg = Path(args.model) / "assets" / "negative_prompt.json"
    args.negative_text = json.dumps(json.loads(neg.read_text())) if neg.exists() else ""

    from .prompts import STYLES
    if args.engine == "sd" or args.engine.startswith("nano"):
        from .sd_engine import STYLE_PROMPTS as STYLES
        if args.style == "watercolor":
            args.style = "anime" if args.engine == "sd" else "photo"
    t0 = time.time(); engine = build_engine(args)
    if args.style == "watercolor" and getattr(engine, "lora_meta", None):
        args.style = "pixar"           # the student was trained on pixar, anime and comic prompts; start on one of them
    if args.fast and not engine.lora_meta and args.engine in ("torch", "mlx"):
        c = engine.cfg; c.steps, c.strength, c.cache, c.window, c.key_steps, c.feedback = 1, 0.5, "last_step", 2, 0, 0.0
    print(f"engine {args.engine} ready on {engine.device} in {time.time() - t0:.1f}s", flush=True)
    app = web.Application(middlewares=[cors], client_max_size=8 * 2**20)
    app["args"], app["token"], app["busy"], app["styles"] = args, token, False, list(STYLES)
    app["current"], app["takeover"] = None, asyncio.Lock()
    app["origins"] = {o.strip().rstrip("/") for o in args.origins.split(",") if o.strip()}
    app["session"] = Session(engine, args)
    sess: Session = app["session"]
    if args.engine == "mock":
        engine.per, engine.pass_ms, engine.compile_s = args.mock_per, args.mock_ms, args.mock_compile
        if args.mock_backends:
            def mock_backend(name):
                e = MockEngine(dataclasses.replace(engine.cfg), backend=name); e.lora_meta = {}
                e.per, e.pass_ms = args.mock_per, args.mock_ms
                return e
            sess.backends, sess.make_backend = ["torch", "coreml"], mock_backend
    if args.engine == "sd":
        # On a Mac that has the Core ML graphs the page may switch between them and PyTorch while it streams. The
        # other backend is loaded when it is first asked for. Never run on a Mac.
        from . import sd_coreml
        cur = getattr(engine, "backend", "torch")
        if cur == "coreml" or sd_coreml.available()[0]:
            sess.backends = ["torch", "coreml"]
            sess.make_backend = lambda name: build_engine(argparse.Namespace(**{**vars(args), "sd_backend": name}))
    app["counts"] = {"ws_in": 0, "ws_out": 0, "direct_in": 0, "direct_out": 0}
    ok = rtc.AVAILABLE and not args.no_rtc
    app["rtc"] = {"available": ok, "why": "" if ok else ("switched off with --no-rtc" if args.no_rtc else rtc.WHY_NOT),
                  "ice_servers": rtc.parse_ice_servers(args.ice_servers) if ok else []}
    if not rtc.AVAILABLE and not args.no_rtc:
        print(f"No direct path: {rtc.WHY_NOT}", flush=True)
    app["relay"] = None
    if args.relay:
        import secrets as _secrets
        from .relay_client import RelayLink
        room = args.relay_room or _secrets.token_urlsafe(18)
        secret = Path(args.relay_secret_file).read_text().strip() if args.relay_secret_file else ""
        app["relay"] = RelayLink(app, args.relay, room, secret, args.relay_hint)

        async def relay_up(app):
            app["relay_task"] = asyncio.create_task(app["relay"].run(serve_socket))

        async def relay_down(app):
            app["relay_task"].cancel()

        app.on_startup.append(relay_up); app.on_cleanup.append(relay_down)
        # The token is not printed: the link is completed where the token file can be read (cloud/serve_up.sh).
        print(f"Relay room: {args.site}#relay={args.relay}&room={room}&token=<the token>", flush=True)
    app["gpu"] = gpu_name(engine)
    if hasattr(engine, "warmup") and (args.compile or args.engine == "mlx"):
        t0 = time.time(); engine.warmup(); print(f"warmed up in {time.time() - t0:.1f}s", flush=True)
    app.router.add_get("/", index); app.router.add_get("/health", health); app.router.add_get("/ws", ws_handler)
    llm_setup(app, args, origin_allowed, str(engine.device))     # /llm/v1: the language model that edits the 3D scene
    app.router.add_route("OPTIONS", "/{tail:.*}", health)
    app.router.add_static("/", ROOT / "docs", show_index=False)
    print(f"Electric Sheep studio: http://{args.host}:{args.port}", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
