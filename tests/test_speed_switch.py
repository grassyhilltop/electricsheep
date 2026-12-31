"""Switching the SD engine's speed options while it streams (docs/SD_SPEED.md, "What each mode does").

    python tests/test_speed_switch.py

On the CPU with tiny random models (the parts of tests/test_sd_speed.py, rebuilt here), and with the server's
Session driven directly, without a socket. Checks:

  * what the page may ask for is cleaned, and a preset sets and unsets every field a preset touches
  * a switch in the middle of a stream gives, from that frame on, exactly the frames of a new stream that was started
    with those options; after switching back to base, exactly the frames of a stream that never switched
  * control_soft alone changes nothing but the softness: no reset
  * with torch.compile on (aot_eager backend, no C compiler needed) the engine says when an option set has not been
    compiled yet, warmup() makes it known, and going back to a known set asks for nothing
  * a backend with its own step() (the Core ML one) reports no presets and ignores requests
  * the server: "speed" in a config message reaches the engine, the answer carries the state, the frame header
    carries the server's frames per second, the mock engine takes and echoes the same requests, a second backend is
    built once and switched to and from, a failing backend leaves the stream running

Not covered, and not claimed: any speed, CUDA, fp16, real weights, CUDA graphs, TensorRT, MPS, Core ML on a Mac, and
how long a real compile takes after a switch.
"""
import argparse, asyncio, copy, io, json, re, struct, sys, time, zlib
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream import sd_engine, server                                                   # noqa: E402
from cosmos_stream.engine import StreamConfig                                                 # noqa: E402
from cosmos_stream.sd_engine import (LIVE_OPTS, LIVE_PRESETS, PRESET_FIELDS, PRESETS, SDConfig, SDTurboStream,   # noqa: E402
                                     apply_speed, clean_speed, speed_view)
from diffusers import ControlNetModel, UNet2DConditionModel                                   # noqa: E402
from transformers import CLIPTextConfig, CLIPTextModel                                        # noqa: E402

torch.set_num_threads(1)
FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"   {detail}" if detail and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- tiny parts (as in tests/test_sd_speed.py)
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
    def __init__(self):
        super().__init__()
        self.enc = torch.nn.Conv2d(3, 4, 8, stride=8)
        self.dec = torch.nn.ConvTranspose2d(4, 3, 8, stride=8)

    def encode(self, x):
        return SimpleNamespace(latents=self.enc(x))

    def decode(self, z):
        return SimpleNamespace(sample=self.dec(z))


class StubDepth:
    def __init__(self):
        self.ema, self.size = 0.6, 0

    def reset(self):
        pass

    def __call__(self, frame):
        return F.avg_pool2d(frame.mean(0, keepdim=True)[None], 5, stride=1, padding=2).expand(-1, 3, -1, -1)


def build_parts(seed=0):
    torch.manual_seed(seed)
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, block_out_channels=(32, 64), layers_per_block=1,
                                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                                cross_attention_dim=D, attention_head_dim=8, norm_num_groups=8, use_linear_projection=True).eval()
    cn = ControlNetModel(in_channels=4, block_out_channels=(32, 64), layers_per_block=1, down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                         cross_attention_dim=D, attention_head_dim=8, norm_num_groups=8, use_linear_projection=True,
                         conditioning_embedding_out_channels=(8, 16, 16, 32)).eval()
    for m in list(cn.controlnet_down_blocks) + [cn.controlnet_mid_block, cn.controlnet_cond_embedding.conv_out]:
        torch.nn.init.normal_(m.weight, std=0.2)
    text = CLIPTextModel(CLIPTextConfig(vocab_size=1000, hidden_size=D, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                        max_position_embeddings=77, bos_token_id=1, eos_token_id=2, pad_token_id=0)).eval()
    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2
    return unet, cn, StubVAE().eval(), text, torch.cumprod(1 - betas, 0)


PARTS, TOK, PROMPT, SIZE = build_parts(), StubTok(), "a clay figure on a desk", 128


def new_engine(cls=SDTurboStream, **cfg):
    unet, cn, vae, text, acp = (copy.deepcopy(p) for p in PARTS)
    eng = cls.from_parts(SDConfig(**({"width": SIZE, "height": SIZE} | cfg)), "cpu", torch.float32, unet, cn, vae, TOK, text, StubDepth(), acp)
    eng.set_prompt(PROMPT)
    return eng


def clip(n=12, size=SIZE, seed=1):
    """A blob moving over a fixed random background."""
    g = torch.Generator().manual_seed(seed)
    bg = F.interpolate(torch.rand(1, 3, 8, 8, generator=g), size=(size, size), mode="bilinear")[0]
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    out = []
    for i in range(n):
        blob = (((xx - 20 - 6 * i) ** 2 + (yy - 30 - 3 * i) ** 2) < 120).float()
        out.append((bg * (1 - blob) + blob * torch.tensor([0.9, 0.2, 0.1]).view(3, 1, 1)).clamp(0, 1))
    return torch.stack(out)


def run(eng, frames):
    return torch.cat([eng.step(frames[i:i + 1])[0].clone() for i in range(frames.shape[0])])


def maxdiff(a, b):
    return (a - b).abs().max().item()


CLIP = clip()

# ---------------------------------------------------------------- 1. the request and the presets
c = clean_speed({"preset": "fastest", "gen_scale": 0.75, "upscale": "guided", "key_every": 2, "deep_every": 9, "control_every": "2",
                 "roi": 256, "control_soft": 3, "compile": "max-autotune", "width": 64, "bank_pool": 2})
check("clean_speed keeps the listed values and nothing else",
      c == {"preset": "fastest", "gen_scale": 0.75, "upscale": "guided", "key_every": 2, "roi": 256, "control_soft": 1.0}, str(c))
check("clean_speed drops unknown presets and bad values",
      clean_speed({"preset": "fast-r6", "gen_scale": 0.5, "upscale": "model", "key_every": True, "control_soft": float("nan")}) == {}
      and clean_speed("fastest") == {} and clean_speed(None) == {})
check("every live preset but base is one of the engine's presets", all(p in PRESETS for p in LIVE_PRESETS if p != "base"))
cfg = SDConfig(width=512, height=512)
apply_speed(cfg, {"preset": "fastest"})
check("preset fastest sets its fields", all(getattr(cfg, k) == v for k, v in PRESETS["fastest"].items()) and cfg.preset == "fastest")
apply_speed(cfg, {"preset": "fast"})
check("fastest then fast: what only fastest has is switched off again",
      all(getattr(cfg, k) == v for k, v in PRESETS["fast"].items()) and (cfg.gen_scale, cfg.upscale, cfg.deep_every, cfg.attn_down, cfg.bank_pool) == (1.0, "", 1, 1, 1))
apply_speed(cfg, {"preset": "base"})
check("back to base: the config equals a new one", cfg == SDConfig(width=512, height=512))
apply_speed(cfg, {"gen_scale": 0.75})
check("a smaller paint size gets an enlarger; full size drops it", cfg.upscale == "guided" and apply_speed(cfg, {"gen_scale": 1.0}) and cfg.upscale == "")
apply_speed(cfg, {"preset": "fast", "key_every": 2, "roi": 256, "control_soft": 0.4})
apply_speed(cfg, {"preset": "base"})
check("a preset leaves key frames, the square and softness as they are", (cfg.key_every, cfg.roi, cfg.control_soft) == (2, 256, 0.4))
small = SDConfig(width=256, height=256); apply_speed(small, {"roi": 256})
check("roi is refused when the picture is no larger than the square", small.roi == 0 and speed_view(small)["options"]["roi"] == [0])
v = speed_view(SDConfig(width=512, height=512, preset="faster"))
check("speed_view names the preset the options match", v["preset"] == "faster" and not v["modified"] and v["state"]["control_every"] == 2)
check("speed_view lists each preset as the options the page shows",
      set(v["presets"]) == set(LIVE_PRESETS) and v["presets"]["fastest"] == {"gen_scale": 0.75, "upscale": "guided", "deep_every": 2, "control_every": 2}
      and v["presets"]["base"] == {"gen_scale": 1.0, "upscale": "", "deep_every": 1, "control_every": 1}, str(v["presets"]))
v = speed_view(SDConfig(width=512, height=512, preset="fast", bank_pool=2))
check("options started by hand match no preset: custom, or the last one chosen, marked modified",
      v["preset"] == "custom" and v["modified"] and speed_view(SDConfig(width=512, height=512, bank_pool=2), "fast")["preset"] == "fast")
check("every value offered is one clean_speed takes",
      all(clean_speed({k: x}) == {k: x} for k, vals in v["options"].items() if k != "control_soft" for x in vals))

# ---------------------------------------------------------------- 2. switching in the middle of a stream
N, CUT = CLIP.shape[0], 4
BASE = run(new_engine(), CLIP)
check("the tiny models paint something that changes from frame to frame", maxdiff(BASE[0], BASE[5]) > 0.02)
for want in ({"preset": "fast"}, {"preset": "faster"}, {"preset": "fastest"}, {"preset": "fastest", "key_every": 2}, {"key_every": 2},
             {"gen_scale": 0.75, "upscale": "bilinear"}, {"deep_every": 2, "control_every": 2}, {"roi": 64}):
    name = json.dumps(want)
    eng = new_engine()
    head = run(eng, CLIP[:CUT])
    if "roi" in want:                       # 64 is not on the page's list (256 is, for 512 px); set it as --sd-opt would
        eng.cfg.roi = 64; eng.reset(); r = {"reset": True}
    else:
        r = eng.set_speed(want)
    mid = run(eng, CLIP[CUT:2 * CUT])
    ref_cfg = SDConfig(width=SIZE, height=SIZE)
    apply_speed(ref_cfg, want) if "roi" not in want else setattr(ref_cfg, "roi", 64)
    fresh = new_engine(); fresh.cfg = ref_cfg
    ref = run(fresh, CLIP[CUT:2 * CUT])
    check(f"{name}: before the switch the frames are the base stream's", torch.equal(head, BASE[:CUT]))
    check(f"{name}: the switch starts the stream afresh", r["reset"] and eng.n_latents == CUT)
    check(f"{name}: after it, the frames are those of a new stream with these options", torch.equal(mid, ref), f"{maxdiff(mid, ref):.3g}")
    check(f"{name}: and they differ from base", maxdiff(mid, run(new_engine(), CLIP[CUT:2 * CUT])) > 1e-4 or want in ({"preset": "fast"}, {"roi": 64}))      # fast is base's picture; the square does not apply when this much moves
    r = eng.set_speed({"preset": "base", "key_every": 1, "roi": 0})
    tail = run(eng, CLIP[2 * CUT:])
    never = run(new_engine(), CLIP[2 * CUT:])
    check(f"{name}: back to base, the frames equal a stream that never switched", r["reset"] and torch.equal(tail, never), f"{maxdiff(tail, never):.3g}")
    check(f"{name}: back to base, the config equals a new one", eng.cfg == SDConfig(width=SIZE, height=SIZE))

eng = new_engine()
run(eng, CLIP[:CUT])
r = eng.set_speed({"preset": "base"})
check("asking for what is already there changes nothing and resets nothing", r == {"changed": False, "reset": False, "compile": False}
      and torch.equal(run(eng, CLIP[CUT:]), BASE[CUT:]))

eng = new_engine()
run(eng, CLIP[:CUT])
bank_before = {k: t for k, t in eng.bank.anchor.items()}
r = eng.set_speed({"control_soft": 0.5})
soft = run(eng, CLIP[CUT:])
ref_eng = new_engine(); run(ref_eng, CLIP[:CUT]); ref_eng.apply_mod({"control_soft": 0.5})
check("control_soft alone: no reset, the anchor frame stays", r == {"changed": True, "reset": False, "compile": False}
      and all(eng.bank.anchor[k] is t for k, t in bank_before.items()))
check("control_soft alone: the same frames as the live slider (mod) gives, and not base's", torch.equal(soft, run(ref_eng, CLIP[CUT:])) and maxdiff(soft, BASE[CUT:]) > 1e-4)

eng = new_engine(preset="fastest")
check("an engine started with --sd-preset says so", eng.speed_info()["preset"] == "fastest" and eng.speed_info()["backend"] == "torch"
      and eng.speed_info()["memory"] and eng.speed_info()["compile"] == "")
eng.set_speed({"deep_every": 1})
i = eng.speed_info()
check("a single option changed after a preset: the preset's name stays, marked modified", i["preset"] == "fastest" and i["modified"] and i["state"]["deep_every"] == 1)
eng = new_engine(bank_pool=2, bank_kv=True)
check("an engine started with single options reports custom", eng.speed_info()["preset"] == "custom")
eng.set_speed({"key_every": 2})
check("... and a single option leaves the started options alone", eng.cfg.bank_pool == 2 and eng.cfg.key_every == 2)

# ---------------------------------------------------------------- 3. with torch.compile
eng = new_engine(compile="backend:aot_eager")
eng.warmup()
ok0 = not eng._compile_failed
r1 = eng.set_speed({"key_every": 2}); r2 = eng.set_speed({"control_every": 2, "control_soft": 0.3})
check("compile: key frames, control_every and softness need no new graph", ok0 and not r1["compile"] and not r2["compile"])
eng.set_speed({"key_every": 1, "control_every": 1, "control_soft": 0.0})
r = eng.set_speed({"preset": "fastest"})
check("compile: a preset that changes shapes and layers says it has to be compiled", r["compile"] and r["reset"])
t0 = time.time(); eng.warmup()
check(f"compile: warmup() compiles it ({time.time() - t0:.0f} s for the tiny models) and the engine then knows it",
      not eng._compile_failed and not eng.set_speed({"preset": "fastest"})["compile"])
a = run(eng, CLIP[:6])
plain = new_engine(preset="fastest", bank_fill=True)
check("compile: fastest after the switch gives the uncompiled engine's frames (1e-4)", maxdiff(a, run(plain, CLIP[:6])) < 1e-4, f"{maxdiff(a, run(new_engine(preset='fastest', bank_fill=True), CLIP[:6])):.3g}")
r = eng.set_speed({"preset": "base"})
check("compile: going back to the mode the server started in asks for no compile", r["reset"] and not r["compile"])
b = run(eng, CLIP[:6])
check("compile: and gives that mode's frames again (1e-4)", not eng._compile_failed and maxdiff(b, run(new_engine(bank_fill=True), CLIP[:6])) < 1e-4)
import torch._dynamo as dynamo                                                                # noqa: E402
dynamo.config.error_on_recompile = True         # from here on, building a graph is a failure (the engine would fall back)
try:
    r = eng.set_speed({"preset": "fastest"})
    fwd = run(eng, CLIP[:6])
    r2 = eng.set_speed({"preset": "base"})
    back = run(eng, CLIP[:6])
finally:
    dynamo.config.error_on_recompile = False
check("compile: forth and back again, PyTorch builds no new graph for either (aot_eager, CPU)",
      not r["compile"] and not r2["compile"] and not eng._compile_failed and maxdiff(fwd, a) < 1e-4 and maxdiff(back, b) < 1e-4)


# ---------------------------------------------------------------- 4. a backend with its own step (Core ML)
class OwnStep(SDTurboStream):
    backend, memory_available = "coreml", False

    def step(self, frames, depth=None):
        return frames, sd_engine.SDTimings()


eng = new_engine(OwnStep)
i = eng.speed_info()
check("a backend with its own step reports no presets, no options, no memory",
      i["presets"] == {} and i["options"] == {} and i["backend"] == "coreml" and i["memory"] is False and i["compile"] == "")
before = copy.deepcopy(eng.cfg)
check("... and ignores a speed request", eng.set_speed({"preset": "fastest", "key_every": 2}) == {"changed": False, "reset": False, "compile": False} and eng.cfg == before)

# ---------------------------------------------------------------- 5. the server
def make_args(engine):
    return argparse.Namespace(engine=engine, style="anime", scene="a room", negative_text="", heartbeat=None, jpeg_quality=80)


def parse(b):
    (n,) = struct.unpack("<I", b[:4])
    return json.loads(b[4:4 + n])


def drive(s, steps, frames_each=6, gap=0.02):
    """Run the session's worker: before each group of camera frames, send that step's config message (or None)."""
    out = []

    async def go():
        loop, q = asyncio.get_running_loop(), asyncio.Queue(maxsize=4096)
        s.start(loop, q)
        t = 0.0
        for msg in steps:
            if msg:
                with s.lock:
                    s.pending_cfg = {**(s.pending_cfg or {}), **msg}
            for _ in range(frames_each):
                im = Image.new("RGB", (64, 64), (60, 100, 140))        # a square that moves, so no frame counts as still
                im.paste((230, 200, 40), (int(3 * t) % 40, 10 + int(2 * t) % 30, int(3 * t) % 40 + 20, 30 + int(2 * t) % 30))
                buf = io.BytesIO(); im.save(buf, "JPEG")
                t += 1; s.push_frame(struct.pack("<d", t) + buf.getvalue())
                await asyncio.sleep(gap)
            await asyncio.sleep(0.15)
        await loop.run_in_executor(None, s.stop)
        while not q.empty():
            out.append(q.get_nowait())
    asyncio.run(go())
    texts = [json.loads(x) for x in out if isinstance(x, str)]
    heads = [parse(x) for x in out if isinstance(x, bytes)]
    return texts, [h for h in heads if h.get("kind") == "frame"]


# the real (tiny) engine behind the session
eng = new_engine()
s = server.Session(eng, make_args("sd"))
pc = s.public_config()
check("server: the config answer carries the speed state", pc["speed"]["preset"] == "base" and pc["speed"]["backends"] == ["torch"]
      and pc["speed"]["device"] == "cpu" and set(pc["speed"]["options"]) == set(LIVE_OPTS))
check("server: it is plain JSON", json.loads(json.dumps(pc))["speed"]["state"]["gen_scale"] == 1.0)
texts, frames = drive(s, [None, {"type": "config", "speed": {"preset": "fastest", "key_every": 2}}, {"type": "config", "speed": {"preset": "base", "key_every": 1}}])
cfgs = [t["config"]["speed"] for t in texts if t.get("type") == "config"]
check("server: a speed request reaches the engine and is answered with the new state",
      len(cfgs) == 2 and cfgs[0]["preset"] == "fastest" and cfgs[0]["state"]["key_every"] == 2 and cfgs[0]["last"]["reset"] is True
      and isinstance(cfgs[0]["last"]["s"], float) and cfgs[1]["preset"] == "base" and cfgs[1]["state"]["key_every"] == 1, str(cfgs))
check("server: the stream goes on through both switches, with no error", len(frames) >= 6 and not [t for t in texts if t.get("type") == "error"],
      f"{len(frames)} frames, {[t for t in texts if t.get('type') == 'error']}")
check("server: frames made between the two switches report warped frames (key frames were on)", any(f["ms"].get("warps") for f in frames))
check("server: after the last switch the engine is the base engine again", eng.cfg == SDConfig(width=SIZE, height=SIZE))

# the mock engine: takes and echoes the same requests; its frames per second move
mock = server.MockEngine(StreamConfig()); mock.lora_meta = {}; mock.per, mock.pass_ms = 1, 40.0
s = server.Session(mock, make_args("mock"))
texts, frames = drive(s, [None, {"type": "config", "speed": {"preset": "fastest", "gen_scale": 0.75, "width": 9}}, {"type": "config", "speed": {"control_soft": 0.5}}],
                      frames_each=60, gap=0.025)
cfgs = [t["config"]["speed"] for t in texts if t.get("type") == "config"]
check("mock: accepts and echoes the switches", mock.speed_log == [{"preset": "fastest", "gen_scale": 0.75}, {"control_soft": 0.5}]
      and cfgs[0]["preset"] == "fastest" and cfgs[0]["mock"] is True and cfgs[1]["state"]["control_soft"] == 0.5 and cfgs[1]["last"]["reset"] is False, str(cfgs))
fps = [f["fps"] for f in frames if "fps" in f]
check("server: the frame header carries the server's frames per second, after a second of frames", len(fps) > 5 and "fps" not in frames[0], str(fps[:5]))
first = [f.get("fps") for f in frames[:60] if f.get("fps")]
check("mock: fastest is reported faster than base", first and max(fps) > 1.4 * max(first), f"base {max(first) if first else None}, later {max(fps) if fps else None}")

# compile on (mock): a new mode is compiled first, timed, and announced; a known one is not
mock = server.MockEngine(StreamConfig()); mock.lora_meta = {}; mock.per, mock.pass_ms, mock.compile_s = 1, 20.0, 0.4
s = server.Session(mock, make_args("mock"))
check("mock --mock-compile: says compile is on", s.speed_info()["compile"] == "default")
texts, frames = drive(s, [None, {"type": "config", "speed": {"preset": "fastest"}}, {"type": "config", "speed": {"preset": "base"}},
                          {"type": "config", "speed": {"preset": "fastest"}}, {"type": "config", "speed": {"key_every": 2}}], frames_each=8)
busy = [t for t in texts if t.get("type") == "speed"]
lasts = [t["config"]["speed"]["last"] for t in texts if t.get("type") == "config"]
check("server: a mode not compiled yet is announced, compiled and timed", busy == [{"type": "speed", "busy": "compile"}] and lasts[0].get("compile_s", 0) >= 0.4
      and lasts[0]["s"] >= 0.4, f"{busy} {lasts}")
check("server: modes already compiled, and key frames, switch at once", all("compile_s" not in x and x["s"] < 0.2 for x in lasts[1:]) and len(lasts) == 4, str(lasts))

# two backends
made = []


def make(name):
    if name == "boom":
        raise RuntimeError("no such graphs")
    e = server.MockEngine(StreamConfig(), backend=name); e.lora_meta = {}; e.per, e.pass_ms = 1, 20.0
    made.append(name)
    return e


mock = server.MockEngine(StreamConfig()); mock.lora_meta = {}; mock.per, mock.pass_ms = 1, 20.0
s = server.Session(mock, make_args("mock"))
s.backends, s.make_backend = ["torch", "coreml", "boom"], make
s._apply_config({"scene": "a harbour at dusk", "strength": 0.4})
texts, frames = drive(s, [None, {"type": "config", "speed": {"backend": "coreml", "preset": "fastest"}}, {"type": "config", "speed": {"backend": "torch"}},
                          {"type": "config", "speed": {"backend": "coreml"}}, {"type": "config", "speed": {"backend": "boom"}},
                          {"type": "config", "speed": {"backend": "elsewhere"}}], frames_each=8)
sp = [t["config"]["speed"] for t in texts if t.get("type") == "config"]
check("server: the page can switch to the other backend and back", [x["backend"] for x in sp] == ["coreml", "torch", "coreml", "coreml", "coreml"], str([x["backend"] for x in sp]))
check("server: the other backend is built once and kept", made == ["coreml"] and set(s.engines) == {"torch", "coreml"})
check("server: a backend without speed options reports none, and no memory", sp[0]["presets"] == {} and sp[0]["memory"] is False and sp[1]["presets"] != {})
check("server: the look goes with the switch", s.engines["coreml"].cfg.strength == 0.4 and "harbour" in s.engines["coreml"].prompt)
check("server: a backend that fails to load is reported and the stream goes on", "no such graphs" in sp[3]["last"].get("error", "") and s.engine is s.engines["coreml"]
      and len(frames) > 20 and not [t for t in texts if t.get("type") == "error"])
check("server: an unknown backend is ignored", "error" not in sp[4]["last"] and "backend" not in sp[4]["last"])
check("server: a long switch is announced", [t.get("backend") for t in texts if t.get("type") == "speed"] == ["coreml", "torch", "coreml", "boom"])

# an engine without live speed options
class Plain:
    device, dtype = "cpu", "none"

    def __init__(self):
        self.cfg, self.n_latents = StreamConfig(), 0

    def reset(self):
        pass

    def set_prompt(self, *a):
        pass


s = server.Session(Plain(), make_args("torch"))
s._apply_config({"speed": {"preset": "fastest"}})
check("server: an engine without speed options reports null and ignores the request", s.public_config()["speed"] is None and s.speed_last.get("s") is not None)

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
