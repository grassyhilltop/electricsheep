"""Electric Sheep stream server: camera frames in, restyled frames out, over one WebSocket.

    python -m cosmos_stream.server --model ~/devlocal/models/nvidia/Cosmos3-Edge --taehv ~/devlocal/models/madebyollin/taehv

Serves the studio page at http://127.0.0.1:8790 and the stream at /ws. The same server runs on a Mac (MPS or MLX)
and on a Colab GPU behind a tunnel; the studio page on GitHub Pages can connect to either.

Protocol (/ws):
  client -> server  text  {"type":"hello","token":"..."}            first message; token only if the server has one
                    text  {"type":"config", ...StreamConfig fields, "style":..., "scene":..., "prompt":...}
                    text  {"type":"reset"}                           new keyframe, empty history
                    bytes float64 capture-time (ms, little endian) + JPEG   one camera frame
  server -> client  text  {"type":"hello","info":{...}} | {"type":"error","message":...} | {"type":"config","config":{...}}
                    bytes uint32 header length + JSON header + JPEG  one output frame; the header carries the capture
                          time of the newest camera frame it was made from, and timings

The token is never put in an address. One client at a time. The server paces itself: the engine takes the 4*chunk
newest camera frames when it is ready for the next latent, so a slow machine drops camera frames instead of lagging.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hmac
import io
import json
import os
import struct
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

ROOT = Path(__file__).resolve().parents[1]
EDITABLE = {"steps": int, "strength": float, "shift": float, "window": int, "sink": int, "cache": str, "guidance": float,
            "noise": str, "feedback": float, "feedback_mode": str, "seed": int, "chunk": int, "key_steps": int, "key_strength": float,
            "key_guidance": float, "sampler": str, "width": int, "height": int, "fps": float, "skip_static": float,
            "motion_noise": float, "control_scale": float, "bank": str, "bank_bias": float}
LIMITS = {"steps": (1, 30), "strength": (0.05, 1.0), "shift": (0.5, 20.0), "window": (0, 16), "sink": (0, 4),
          "guidance": (1.0, 10.0), "feedback": (0.0, 0.9), "chunk": (1, 4), "key_steps": (0, 40), "key_strength": (0.05, 1.0),
          "key_guidance": (1.0, 10.0), "width": (192, 1280), "height": (192, 1280), "fps": (4.0, 60.0),
          "skip_static": (0.0, 1.0), "motion_noise": (0.0, 0.5), "control_scale": (0.0, 2.0), "bank_bias": (-6.0, 0.0)}
CHOICES = {"bank": ("none", "prev", "anchor", "anchor+prev"), "feedback_mode": ("delta", "blend"), "cache": ("replay", "last_step", "exact"), "noise": ("fresh", "fixed"), "sampler": ("euler", "renoise")}


class MockEngine:
    """Stands in for the model when testing the plumbing on a machine without one: tints and delays the frames."""

    def __init__(self, cfg):
        import torch
        self.cfg, self.torch, self.n_latents, self.prompt = cfg, torch, 0, ""
        self.device, self.dtype = "mock", "none"

    def reset(self):
        self.n_latents = 0

    def set_prompt(self, prompt, negative=""):
        self.prompt = prompt

    def step(self, frames):
        from .engine import Timings
        t0 = time.perf_counter(); time.sleep(0.03 * self.cfg.steps)
        out = frames.clone(); out[:, 2] = (out[:, 2] * 0.5 + 0.5 * self.cfg.strength).clamp(0, 1)
        if self.n_latents == 0:
            out = out[-1:]
        self.n_latents += max(1, frames.shape[0] // 4)
        tm = Timings(total=time.perf_counter() - t0, denoise=time.perf_counter() - t0, passes=self.cfg.steps)
        return out, tm


class Session:
    """Owns the engine and one worker thread. Camera frames arrive from the event loop; output frames go back to it."""

    def __init__(self, engine, args):
        self.engine, self.args = engine, args
        self.lock = threading.Lock()
        self.inbox: deque = deque(maxlen=64)          # (capture_ms, frame tensor [3,H,W])
        self.pending_cfg: dict | None = None
        self.want_reset = False
        self.out_q: asyncio.Queue | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.running = False
        self.thread: threading.Thread | None = None
        self.style, self.scene, self.prompt_text = args.style, args.scene, ""
        self.sbs = False        # frames arrive as colour | depth side by side (the 3D-scene source sends its exact depth)
        self.stats = {"latents": 0, "frames_in": 0, "frames_out": 0, "dropped": 0}
        self.apply_prompt()

    # ---- prompt / config
    def apply_prompt(self, prompt: str | None = None):
        from .prompts import structured_prompt
        cfg = self.engine.cfg
        if prompt:
            self.prompt_text = prompt
            text = prompt
        else:
            self.prompt_text = ""
            text = structured_prompt(self.scene, self.style, cfg.width, cfg.height, cfg.fps)
        if self.args.engine == "sd":
            from .sd_engine import style_prompt
            self.engine.set_prompt(prompt or style_prompt(self.scene, self.style)); return
        if self.args.engine.startswith("nano"):      # a plain caption: what the scene is, then how it should look
            from .sd_engine import STYLE_PROMPTS
            self.engine.set_prompt(prompt or f"{self.scene} {STYLE_PROMPTS.get(self.style, self.style)}."); return
        negative = self.args.negative_text if (cfg.guidance != 1.0 or (cfg.key_steps > 0 and cfg.key_guidance != 1.0)) else ""
        self.engine.set_prompt(text, negative)

    def public_config(self) -> dict:
        c = dataclasses.asdict(self.engine.cfg)
        return {k: c[k] for k in EDITABLE if k in c} | {"style": self.style, "scene": self.scene, "prompt": self.prompt_text}

    def _apply_config(self, msg: dict):
        cfg = self.engine.cfg
        reprompt, reset = False, False
        is_sd = self.args.engine == "sd"
        if "sbs" in msg:
            self.sbs = bool(msg["sbs"]); self.inbox.clear()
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
                reprompt |= k in ("width", "height", "fps", "guidance", "key_guidance", "key_steps")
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
        self.thread = threading.Thread(target=self._work, daemon=True); self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=20)

    def _take(self, n: int):
        """The n newest camera frames, evenly spread over everything that arrived since the last take."""
        with self.lock:
            if len(self.inbox) < n:
                return None
            items = list(self.inbox); self.inbox.clear()
        idx = np.linspace(0, len(items) - 1, n).round().astype(int)
        self.stats["dropped"] += len(items) - n
        return [items[i] for i in idx]

    def _work(self):
        import torch
        eng = self.engine
        while self.running:
            with self.lock:
                cfg_msg, self.pending_cfg = self.pending_cfg, None
                reset, self.want_reset = self.want_reset, False
            try:
                if cfg_msg:
                    self._apply_config(cfg_msg)
                    self._emit_text({"type": "config", "config": self.public_config()})
                if reset:
                    eng.reset()
                need = eng.frames_needed() if hasattr(eng, "frames_needed") else (1 if eng.n_latents == 0 else 4 * eng.cfg.chunk)
                got = self._take(need)
                if got is None:
                    time.sleep(0.004); continue
                frames = torch.stack([f for _, f in got])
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
                out, tm = eng.step(frames, depth) if (depth is not None and takes_depth) else eng.step(frames)
                if out is None:
                    continue
                self.stats["latents"] += 1
                if self.args.heartbeat:
                    try:
                        os.utime(self.args.heartbeat)
                    except OSError:
                        pass
                arr = (out.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                head = {"t": got[-1][0], "ms": tm.as_ms(), "n": len(arr), "latent": eng.n_latents, "dropped": self.stats["dropped"],
                        "per": len(got)}
                for i, a in enumerate(arr):
                    self._emit_frame(dict(head, i=i), a)
            except Exception as e:                      # keep the stream alive; tell the page
                import traceback; traceback.print_exc()
                self._emit_text({"type": "error", "message": f"{type(e).__name__}: {e}"[:400]})
                eng.reset(); time.sleep(0.5)

    def _emit_frame(self, head: dict, arr: np.ndarray):
        from PIL import Image
        buf = io.BytesIO(); Image.fromarray(arr).save(buf, format="JPEG", quality=self.args.jpeg_quality)
        hb = json.dumps(head).encode()
        self.stats["frames_out"] += 1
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
        import torch
        from PIL import Image
        if len(data) < 16 or len(data) > 4_000_000:
            return
        (t_ms,) = struct.unpack("<d", data[:8])
        img = Image.open(io.BytesIO(data[8:])).convert("RGB")
        if img.width * img.height > 1280 * 1280:
            return
        f = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0
        with self.lock:
            self.inbox.append((t_ms, f))
        self.stats["frames_in"] += 1


def info(app) -> dict:
    s: Session = app["session"]
    eng = s.engine
    return {"name": "electric-sheep", "model": app["args"].model_name, "engine": app["args"].engine, "device": str(eng.device),
            "dtype": str(eng.dtype).replace("torch.", ""), "busy": app["busy"], "config": s.public_config(),
            "student": bool(getattr(eng, "lora_meta", {})), "layers": len(getattr(eng, "layer_ids", [])) or None,
            "sizes": ["512x512", "640x384", "768x448"] if app["args"].engine == "sd" else
                     (["832x480"] if app["args"].engine.startswith("nano") else ["448x256", "640x352", "832x480"]),
            "styles": app["styles"], "token_required": bool(app["token"])}


@web.middleware
async def cors(request, handler):
    if request.method == "OPTIONS":
        resp = web.Response()
    else:
        resp = await handler(request)
    origin = request.headers.get("Origin")
    if origin:
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
        resp.headers["Vary"] = "Origin"
    return resp


async def health(request):
    return web.json_response({"ok": True, "name": "electric-sheep", "busy": request.app["busy"],
                              "token_required": bool(request.app["token"])})


async def ws_handler(request):
    app = request.app
    ws = web.WebSocketResponse(max_msg_size=4_500_000, heartbeat=20)
    await ws.prepare(request)
    try:
        first = await ws.receive(timeout=15)
        hello = json.loads(first.data) if first.type == WSMsgType.TEXT else {}
    except Exception:
        hello = {}
    tok = app["token"]
    if hello.get("type") != "hello" or (tok and not hmac.compare_digest(str(hello.get("token", "")), tok)):
        await ws.send_json({"type": "error", "code": "token", "message": "The server did not accept the token."})
        await ws.close(); return ws
    if app["busy"]:
        await ws.send_json({"type": "error", "code": "busy", "message": "Another tab is using this server."})
        await ws.close(); return ws
    app["busy"] = True
    s: Session = app["session"]
    out_q: asyncio.Queue = asyncio.Queue(maxsize=48)
    s.start(asyncio.get_running_loop(), out_q)
    await ws.send_json({"type": "hello", "info": info(app)})
    started = time.time()

    async def pump():
        while True:
            item = await out_q.get()
            if isinstance(item, str):
                await ws.send_str(item)
            else:
                await ws.send_bytes(item)

    task = asyncio.create_task(pump())
    try:
        async for msg in ws:
            if time.time() - started > app["args"].max_minutes * 60:
                await ws.send_json({"type": "error", "code": "time", "message": "Session time limit reached."}); break
            if msg.type == WSMsgType.BINARY:
                s.push_frame(msg.data)
            elif msg.type == WSMsgType.TEXT:
                try:
                    m = json.loads(msg.data)
                except ValueError:
                    continue
                if m.get("type") == "config":
                    with s.lock:
                        s.pending_cfg = {**(s.pending_cfg or {}), **m}
                elif m.get("type") == "reset":
                    with s.lock:
                        s.want_reset = True
            elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                break
    finally:
        task.cancel()
        await asyncio.get_running_loop().run_in_executor(None, s.stop)
        app["busy"] = False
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
        tcfg = TransferConfig(width=args.width, height=args.height, steps=min(args.steps or 4, 4), control=args.control, fps=args.fps)
        if args.engine == "nano-mlx":
            from .mlx_transfer import TransferStreamMLX
            return TransferStreamMLX(args.model, args.taehv, tcfg, dtype=args.dtype)
        import torch
        from .transfer_engine import TransferStream
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, None: None}[args.dtype]
        return TransferStream(args.model, args.taehv, tcfg, device=args.device, dtype=dtype, low_vram=True)
    if args.engine == "sd":
        from .sd_engine import SDConfig, SDTurboStream
        w, h = max(256, args.width // 64 * 64), max(256, args.height // 64 * 64)
        return SDTurboStream(SDConfig(width=w, height=h, steps=min(args.steps or 1, 4), strength=args.sd_strength, feedback=0.0), device=args.device)
    lora = args.lora if (args.lora and Path(args.lora).exists()) else None
    if args.engine == "mlx":
        from .mlx_engine import CosmosStreamMLX
        eng = CosmosStreamMLX(args.model, args.taehv, cfg, dtype=args.dtype, lora=lora)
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
    ap.add_argument("--fast", action="store_true", help="without a student: 1 step, no extra cache pass, short window")
    ap.add_argument("--compile", action="store_true", help="torch.compile the pass (CUDA: records CUDA graphs)")
    ap.add_argument("--skip-static", type=float, default=0.0); ap.add_argument("--motion-noise", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=None, help="passes per frame group; default 1 for the student and for sd, 4 otherwise")
    ap.add_argument("--strength", type=float, default=0.55)
    ap.add_argument("--feedback", type=float, default=0.3)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--key-steps", type=int, default=20); ap.add_argument("--key-strength", type=float, default=0.7)
    ap.add_argument("--key-guidance", type=float, default=4.0)
    ap.add_argument("--style", default="watercolor"); ap.add_argument("--scene", default="A person in a room, seen by a webcam.")
    args = ap.parse_args()

    token = ""
    if args.token_file:
        token = Path(args.token_file).read_text().strip()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not token:
        raise SystemExit("Refusing to listen beyond localhost without --token-file.")
    args.model_name = Path(args.model).name
    neg = Path(args.model) / "assets" / "negative_prompt.json"
    args.negative_text = json.dumps(json.loads(neg.read_text())) if neg.exists() else ""

    from .prompts import STYLES
    if args.engine == "sd" or args.engine.startswith("nano"):
        from .sd_engine import STYLE_PROMPTS as STYLES
        if args.style == "watercolor":
            args.style = "anime" if args.engine == "sd" else "photo"
    t0 = time.time(); engine = build_engine(args)
    if args.fast and not engine.lora_meta and args.engine in ("torch", "mlx"):
        c = engine.cfg; c.steps, c.strength, c.cache, c.window, c.key_steps, c.feedback = 1, 0.5, "last_step", 2, 0, 0.0
    print(f"engine {args.engine} ready on {engine.device} in {time.time() - t0:.1f}s", flush=True)
    app = web.Application(middlewares=[cors], client_max_size=8 * 2**20)
    app["args"], app["token"], app["busy"], app["styles"] = args, token, False, list(STYLES)
    app["session"] = Session(engine, args)
    if hasattr(engine, "warmup") and (args.compile or args.engine == "mlx"):
        t0 = time.time(); engine.warmup(); print(f"warmed up in {time.time() - t0:.1f}s", flush=True)
    app.router.add_get("/", index); app.router.add_get("/health", health); app.router.add_get("/ws", ws_handler)
    app.router.add_route("OPTIONS", "/{tail:.*}", health)
    app.router.add_static("/", ROOT / "docs", show_index=False)
    print(f"Electric Sheep studio: http://{args.host}:{args.port}", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
