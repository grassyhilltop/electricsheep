"""Make webcam-like test clips with Cosmos3-Edge itself (text-to-video, stock pipeline), so the repository's demo
inputs are our own generations rather than third-party footage.
    python bench/make_clip.py /content/clips"""
import json, sys, time
from pathlib import Path
import torch
from diffusers import Cosmos3OmniPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils import export_to_video
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.prompts import structured_prompt

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
model = Path("/content/models/Cosmos3-Edge")
pipe = Cosmos3OmniPipeline.from_pretrained(model, torch_dtype=torch.bfloat16, enable_safety_checker=False).to("cuda")
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=12.0, use_karras_sigmas=False)
negative = json.dumps(json.loads((model / "assets/negative_prompt.json").read_text()))
clips = {
    "webcam_person": ("A young woman with shoulder-length dark hair and a grey sweater sits at a desk facing the camera, as seen by a laptop "
                      "webcam. Behind her are a bookshelf, a potted plant and a window with daylight.",
                      "She smiles, waves her right hand at the camera, then turns her head to look to the side and back again"),
    "webcam_desk": ("A man with short hair and glasses in a blue shirt sits in a home office facing the camera, as seen by a webcam. "
                    "A desk lamp, a mug and a monitor are visible.",
                    "He picks up a white mug, lifts it towards the camera, takes a sip and puts it down, moving naturally"),
}
for name, (scene, motion) in clips.items():
    prompt = structured_prompt(scene, "photo", 832, 480, 24, 5.0, motion=motion)
    t = time.time()
    r = pipe(prompt=prompt, negative_prompt=negative, num_frames=121, height=480, width=832, fps=24.0, num_inference_steps=24,
             guidance_scale=6.0, generator=torch.Generator(device="cuda").manual_seed(7), add_resolution_template=False,
             add_duration_template=False)
    export_to_video(r.video, str(out / f"{name}.mp4"), fps=24, macro_block_size=1)
    print(name, round(time.time() - t, 1), "s", flush=True)
print("CLIPS_DONE", flush=True)
