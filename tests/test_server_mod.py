"""Server plumbing for live modulation, the depth preview and the SD config keys, without a model or a socket.

    python tests/test_server_mod.py

Drives cosmos_stream.server.Session directly: once with the mock engine, once with a stand-in that has the SD
engine's config. The socket path itself is covered by bench/ws_client.py --mod ... --preview against a running server.
"""
import argparse, asyncio, io, json, struct, sys, time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream import server
from cosmos_stream.engine import StreamConfig, Timings
from cosmos_stream.sd_engine import SDConfig

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def make_args(engine):
    return argparse.Namespace(engine=engine, style="anime", scene="a room", negative_text="", heartbeat=None, jpeg_quality=80)


class FakeSD:
    """The SD engine's config and hooks, with a trivial step."""
    device, dtype = "cpu", "none"

    def __init__(self):
        self.cfg, self.n_latents, self.prompt, self.mods, self.resets, self.last_control = SDConfig(), 0, "", [], 0, None

    def reset(self):
        self.n_latents = 0; self.resets += 1

    def frames_needed(self):
        return 1

    def set_prompt(self, prompt, negative=""):
        self.prompt = prompt

    def apply_mod(self, mod):
        self.mods.append(dict(mod))

    def step(self, frames, depth=None):
        self.last_control = torch.rand(1, 3, *frames.shape[-2:])
        self.n_latents += 1
        return frames, Timings(passes=1)


# ---- clean_mod
m = server.clean_mod({"strength": 5, "control_scale": -3, "mix": 2, "prompt_b": "  a forest ", "suffix": "x" * 900, "other": 1,
                      "type": "mod"})
check("clean_mod clamps to the config limits", m == {"strength": 1.0, "control_scale": 0.0, "mix": 1.0, "prompt_b": "a forest", "suffix": "x" * 600})
check("clean_mod drops bad values", server.clean_mod({"strength": "0.5", "mix": float("nan"), "control_scale": True, "prompt_b": 3}) == {})

# ---- SD config keys
s = server.Session(FakeSD(), make_args("sd"))
pc = s.public_config()
check("config echo reports bank, noise, preview", pc.get("bank") == "anchor+prev" and pc.get("noise") == "fixed" and pc.get("preview") == "none", str(pc))
check("config echo keeps the other SD keys", all(k in pc for k in ("control_scale", "strength", "steps", "style", "scene", "prompt", "width", "height")))
r0 = s.engine.resets
s._apply_config({"bank": "none", "noise": "fresh", "preview": "control", "prompt": "a red++ ball"})
pc = s.public_config()
check("bank, noise, preview are editable", (pc["bank"], pc["noise"], pc["preview"]) == ("none", "fresh", "control"))
check("the prompt goes to the engine and back to the page as typed", s.engine.prompt == "a red++ ball" and pc["prompt"] == "a red++ ball")
s._apply_config({"bank": "sideways", "noise": "pink", "preview": "depth"})
pc = s.public_config()
check("unknown choices are ignored", (pc["bank"], pc["noise"], pc["preview"]) == ("none", "fresh", "control"))
s._apply_config({"emph_up": 1.4, "emph_down": 0.05})
check("emphasis strength per sign is editable and clamped", (s.engine.cfg.emph_up, s.engine.cfg.emph_down) == (1.4, 0.1))

# ---- set_mod merging
s.set_mod({"type": "mod", "strength": 0.4, "prompt_b": "a forest"})
s.set_mod({"type": "mod", "mix": 0.5})
check("mod: missing keys keep their last value", s.mod == {"strength": 0.4, "prompt_b": "a forest", "mix": 0.5})
s.set_mod({"type": "mod", "clear": True})
check("mod: clear removes everything", s.mod == {})


# ---- the worker: mod reaches the engine before the pass, control image comes before the frames
def run_worker(engine_name, engine, steps):
    """steps: list of callables run between frames. Returns the messages the worker put out."""
    s = server.Session(engine, make_args(engine_name))
    out = []

    async def go():
        loop, q = asyncio.get_running_loop(), asyncio.Queue(maxsize=256)
        s.start(loop, q)
        for i, step in enumerate(steps):
            step(s)
            for _ in range(4):
                buf = io.BytesIO(); Image.new("RGB", (64, 64), (100, 100, 100)).save(buf, "JPEG")
                s.push_frame(struct.pack("<d", float(i)) + buf.getvalue())
            t0 = time.time()
            while time.time() - t0 < 5:
                await asyncio.sleep(0.02)
                if any(isinstance(x, bytes) and parse(x)[0].get("kind") == "frame" and parse(x)[0]["t"] == float(i) for x in list(q._queue)):
                    break
        await asyncio.sleep(0.1)
        await loop.run_in_executor(None, s.stop)
        while not q.empty():
            out.append(q.get_nowait())
    asyncio.run(go())
    return s, out


def parse(b):
    (n,) = struct.unpack("<I", b[:4])
    return json.loads(b[4:4 + n]), Image.open(io.BytesIO(b[4 + n:])).convert("RGB")


fake = FakeSD(); fake.cfg.width = fake.cfg.height = 512
s, out = run_worker("sd", fake, [
    lambda s: s._apply_config({"preview": "control"}),
    lambda s: s.set_mod({"strength": 0.3, "mix": 0.5, "prompt_b": "b"}),
    lambda s: s.set_mod({"mix": 0.6}),
    lambda s: s.set_mod({"clear": True}),
])
binm = [parse(x) for x in out if isinstance(x, bytes)]
kinds = [h.get("kind") for h, _ in binm]
check("preview: one control image per pass, before its frames", kinds[:2] == ["control", "frame"] and kinds.count("control") == kinds.count("frame") and
      all(kinds[i] == "control" for i in range(0, len(kinds), 2)), str(kinds))
check("preview: header carries the capture time of the pass", all(binm[i][0]["t"] == binm[i + 1][0]["t"] and set(binm[i][0]) == {"kind", "t"} for i in range(0, len(binm) - 1, 2)))
check("preview: at most 256 px wide, same shape", all(im.size == (256, 256) for h, im in binm if h["kind"] == "control"), str([im.size for h, im in binm if h["kind"] == "control"][:1]))
check("mod: a new session starts clean, then each change reaches the engine once",
      fake.mods == [{}, {"strength": 0.3, "mix": 0.5, "prompt_b": "b"}, {"strength": 0.3, "mix": 0.6, "prompt_b": "b"}, {}], str(fake.mods))
check("mod: nothing is echoed and nothing is reset", not any(isinstance(x, str) and json.loads(x).get("type") in ("mod", "config") for x in out) and fake.resets == 1,
      str([x for x in out if isinstance(x, str)]) + f" resets={fake.resets}")

# ---- mock engine: visible reaction and a grey ramp
mock = server.MockEngine(StreamConfig(width=64, height=64, steps=1, strength=0.5)); mock.lora_meta = {}
s, out = run_worker("mock", mock, [
    lambda s: s._apply_config({"preview": "control"}),
    lambda s: None,
    lambda s: s.set_mod({"strength": 1.0, "mix": 1.0}),
])
binm = [parse(x) for x in out if isinstance(x, bytes)]
frames = [(h, im) for h, im in binm if h.get("kind") == "frame"]
ctrl = [im for h, im in binm if h.get("kind") == "control"]
plain, moded = frames[1][1].getpixel((32, 32)), frames[-1][1].getpixel((32, 32))
check("mock: strength and mix change the picture", moded[0] > plain[0] + 60 and moded[2] > plain[2] + 40, f"{plain} -> {moded}")
check("mock: control image is a grey ramp", bool(ctrl) and ctrl[0].getpixel((2, 32))[0] < 40 and ctrl[0].getpixel((61, 32))[0] > 215 and
      max(abs(ctrl[0].getpixel((30, 10))[0] - ctrl[0].getpixel((30, 10))[c]) for c in (1, 2)) < 6)
s2, out2 = run_worker("mock", server.MockEngine(StreamConfig(width=64, height=64, steps=1)), [lambda s: None])
check("preview off: no control images", all(parse(x)[0].get("kind") == "frame" for x in out2 if isinstance(x, bytes)))

# ---- an engine without apply_mod (the Cosmos engines): the live strength is used for the pass and the config keeps its own
class FakeCosmos:
    device, dtype, lora_meta = "cpu", "none", {}

    def __init__(self):
        self.cfg, self.n_latents, self.prompts, self.seen = StreamConfig(width=64, height=64, strength=0.7), 0, [], []

    def reset(self):
        self.n_latents = 0

    def frames_needed(self):
        return 1

    def set_prompt(self, prompt, negative=""):
        self.prompts.append(prompt)

    def step(self, frames):
        self.seen.append(self.cfg.strength); self.n_latents += 1
        return frames, Timings(passes=1)


cos = FakeCosmos()
s, out = run_worker("torch", cos, [lambda s: None, lambda s: s.set_mod({"strength": 0.3, "mix": 0.5}), lambda s: s.set_mod({"clear": True})])
check("no apply_mod: mod strength is used for the pass, then cleared", cos.seen[0] == 0.7 and 0.3 in cos.seen and cos.seen[-1] == 0.7, str(cos.seen))
check("no apply_mod: the config value itself is untouched", cos.cfg.strength == 0.7 and s.public_config()["strength"] == 0.7)
s._apply_config({"scene": "a red++ sky, (heavy rain)++"})
check("emphasis marks do not reach an engine that cannot weigh words", "red sky, heavy rain" in cos.prompts[-1] and "++" not in cos.prompts[-1], cos.prompts[-1][:200])
check("the scene is echoed as typed", s.public_config()["scene"] == "a red++ sky, (heavy rain)++")
s._apply_config({"prompt": "plain  text (as typed), sci-fi"})
check("a prompt without marks is passed on unchanged", cos.prompts[-1] == "plain  text (as typed), sci-fi", cos.prompts[-1])

# ---- a config that raises in the same turn as a mod: the mod must still arrive afterwards
class Raises(FakeSD):
    def set_prompt(self, prompt, negative=""):
        if prompt == "boom":
            raise RuntimeError("no memory")
        self.prompt = prompt


bad = Raises()
def both(s):
    with s.lock:
        s.pending_cfg = {"prompt": "boom"}
    s.set_mod({"strength": 0.4})
s, out = run_worker("sd", bad, [lambda s: None, both, lambda s: None])
check("mod survives a config error in the same turn", bad.mods[-1] == {"strength": 0.4}, str(bad.mods))

print(f"\n{'FAILED: ' + str(len(FAILS)) if FAILS else 'all passed'}")
sys.exit(1 if FAILS else 0)
