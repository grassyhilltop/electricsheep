"""Where does one generation-tower pass spend its time? Times the pass at several token counts and context sizes,
then prints the profiler's top operations for the smallest one."""
import json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.engine import CosmosStream, StreamConfig
from cosmos_stream.prompts import structured_prompt

eng = CosmosStream("/content/models/Cosmos3-Edge", "/content/models/taehv", StreamConfig(width=448, height=256))
res = []
for label, prompt in (("short prompt", "A cat on a lawn, watercolor"), ("structured prompt", structured_prompt("A cat walks across a lawn.", "watercolor"))):
    eng.set_prompt(prompt)
    L = eng._text[2]
    for (w, h, frames) in ((448, 256, 1), (448, 256, 3), (448, 256, 8), (832, 480, 1), (832, 480, 3)):
        eng.cfg.width, eng.cfg.height = w, h
        n = eng.tokens_per_frame * frames
        x = torch.randn(n, 192, device=eng.device)
        pos = eng._positions(list(range(frames)), L)
        for _ in range(3):
            eng._gen_forward(x, 0, 0.5, pos, eng._text[0], eng._text[1])
        eng._sync(); t = time.perf_counter()
        for _ in range(10):
            eng._gen_forward(x, 0, 0.5, pos, eng._text[0], eng._text[1])
        eng._sync(); ms = (time.perf_counter() - t) / 10 * 1000
        res.append({"prompt": label, "text_tokens": L, "size": f"{w}x{h}", "latents": frames, "gen_tokens": n, "ms_per_pass": round(ms, 2)})
        print(res[-1], flush=True)
eng.cfg.width, eng.cfg.height = 448, 256
x = torch.randn(112, 192, device=eng.device); pos = eng._positions([0], L)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
    for _ in range(5):
        eng._gen_forward(x, 0, 0.5, pos, eng._text[0], eng._text[1])
    eng._sync()
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=14, max_name_column_width=40))
Path("/content/out/profile.json").write_text(json.dumps(res, indent=1))
