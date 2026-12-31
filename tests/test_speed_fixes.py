"""Checks for faults found in review of the live speed switch (cosmos_stream/sd_engine.py, server.py).

    python tests/test_speed_fixes.py

On the CPU with the tiny random models of tests/test_speed_switch.py and torch.compile's aot_eager backend. Checks:

  * warmup() with key frames on still compiles the shallow UNet pass and the crop pass, so switching key frames
    off later builds no new graph
  * a softness change after a size or memory change (made through the ordinary config message) asks for no compile
  * more than 8 fixed-shape graphs of one function stay compiled (torch's default limit is 8)
  * two partial "speed" blocks that arrive before the worker looks are both kept

Not covered: any GPU, any real compile time.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "test_speed_switch.py").read_text()
exec(compile(src[:src.index("# ---------------------------------------------------------------- 1.")], "test_speed_switch.py (helpers)", "exec"))
import torch._dynamo as dynamo                                                                # noqa: E402

# 1. warm-up with key frames on
eng = new_engine(compile="backend:aot_eager", preset="fastest", key_every=2, bank_fill=True)
eng.warmup()
names = sorted(k[0] for k in eng._compiled)
check("warmup with key frames on compiles the shallow pass too", "unet_shallow" in names and eng.cfg.key_every == 2, str(names))
r = eng.set_speed({"key_every": 1})
dynamo.config.error_on_recompile = True
try:
    run(eng, CLIP[:6])
finally:
    dynamo.config.error_on_recompile = False
check("key frames off afterwards: no compile asked, none happens", not r["compile"] and not eng._compile_failed)

eng = new_engine(compile="backend:aot_eager", roi=64, key_every=2, noise="fixed")
rois = []
step0 = eng.step
eng.step = lambda *a, **k: (lambda o: (rois.append(o[1].rois), o)[1])(step0(*a, **k))
eng.warmup(); eng.step = step0
check("warmup with key frames and roi on runs a crop pass", sum(rois) >= 1 and eng.cfg.key_every == 2, str(rois))

# 2. softness after a change made elsewhere
eng = new_engine(compile="backend:aot_eager")
eng.warmup()
eng.cfg.bank = "none"; eng.reset(); run(eng, CLIP[:2])
r = eng.set_speed({"control_soft": 0.3})
check("softness after memory was switched off: no compile, no reset", r == {"changed": True, "reset": False, "compile": False}, str(r))
check("... a new mode after that still asks for one", eng.set_speed({"preset": "fastest"})["compile"])

# 3. more than 8 graphs of one function
eng = new_engine(compile="backend:aot_eager")
eng.warmup()
n = 0
dynamo.config.error_on_recompile = False
for preset in ("base", "fast", "faster"):
    for gs in (1.0, 0.75, 0.625):
        for up in ("guided", "latent"):
            eng.set_speed({"preset": preset, "gen_scale": gs, "upscale": up}); eng.warmup(); n += 1
lim = getattr(dynamo.config, "recompile_limit", None) or getattr(dynamo.config, "cache_size_limit", 0)
eng.set_speed({"preset": "faster", "gen_scale": 0.625, "upscale": "latent"})
dynamo.config.error_on_recompile = True         # a mode that fell out of the cache (or never got in) would recompile here
try:
    run(eng, CLIP[:3])
finally:
    dynamo.config.error_on_recompile = False
check(f"{n} modes warmed: torch's limit was raised ({lim}) and the last mode runs from its compiled graph", lim >= 64 and not eng._compile_failed)

# 4. two speed blocks before the worker looks
m = server.merge_config({"type": "config", "speed": {"key_every": 2}, "scene": "a"}, {"type": "config", "speed": {"control_soft": 0.3}})
check("two partial speed blocks are merged", m == {"type": "config", "speed": {"key_every": 2, "control_soft": 0.3}, "scene": "a"}, str(m))
m = server.merge_config({"speed": {"key_every": 2}}, {"speed": "x", "sbs": True})
check("... a speed block that is not a dict replaces, as before", m == {"speed": "x", "sbs": True})
check("... and nothing pending is fine", server.merge_config(None, {"speed": {"roi": 256}}) == {"speed": {"roi": 256}})

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
