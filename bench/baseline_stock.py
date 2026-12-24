"""Baseline: NVIDIA's stock diffusers Cosmos3OmniPipeline on Cosmos3-Edge, image-to-video.

This is the reference path every streaming number is compared against. Run on the GPU box:
    python bench/baseline_stock.py --out /content/out/baseline
"""
import argparse, json, time
from pathlib import Path

import torch
from diffusers import Cosmos3OmniPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils import export_to_video, load_image

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/content/models/Cosmos3-Edge")
ap.add_argument("--out", default="/content/out/baseline")
ap.add_argument("--configs", default="448x256x49x20x6.0,448x256x49x4x1.0,832x480x49x20x6.0")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

t0 = time.time()
pipe = Cosmos3OmniPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16, enable_safety_checker=False)
pipe.to("cuda")
load_s = time.time() - t0
model = Path(args.model)
prompt = json.dumps(json.loads((model / "assets/example_i2v_prompt.json").read_text()))
negative = json.dumps(json.loads((model / "assets/negative_prompt.json").read_text()))
image = load_image(str(model / "assets/example_i2v_input.jpg"))
n_params = sum(p.numel() for p in pipe.transformer.parameters())
results = {"gpu": torch.cuda.get_device_name(0), "load_s": round(load_s, 1), "transformer_params_B": round(n_params / 1e9, 3),
           "prompt_tokens": len(pipe.text_tokenizer(prompt).input_ids), "runs": []}
print(results, flush=True)

for cfg in args.configs.split(","):
    w, h, nf, steps, gs = cfg.split("x")
    w, h, nf, steps, gs = int(w), int(h), int(nf), int(steps), float(gs)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=12.0, use_karras_sigmas=False)
    for rep in range(2):  # second run is the warm number
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
        r = pipe(prompt=prompt, negative_prompt=negative, image=image, num_frames=nf, height=h, width=w, fps=24.0,
                 num_inference_steps=steps, guidance_scale=gs, generator=torch.Generator(device="cuda").manual_seed(0),
                 add_resolution_template=False, add_duration_template=False)
        torch.cuda.synchronize(); dt = time.time() - t
    name = f"stock_{w}x{h}_{nf}f_{steps}s_cfg{gs}"
    export_to_video(r.video, str(out / f"{name}.mp4"), fps=24, macro_block_size=1)
    run = {"name": name, "width": w, "height": h, "frames": nf, "steps": steps, "guidance": gs, "seconds": round(dt, 2),
           "fps": round(nf / dt, 2), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    results["runs"].append(run); print(run, flush=True)
    (out / "baseline.json").write_text(json.dumps(results, indent=2))
print("BASELINE_DONE", flush=True)
