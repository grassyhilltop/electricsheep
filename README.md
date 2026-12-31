# Electric Sheep

Live restyling of a webcam or a 3D scene with diffusion models, fast enough to play with: a studio page in the
browser, a model server on your Mac or a Colab GPU, and music or your voice as controls.

**[Site and write-up](https://grassyhilltop.github.io/electricsheep/)** · **[Studio](https://grassyhilltop.github.io/electricsheep/docs/studio.html)** · [Colab notebook](https://colab.research.google.com/github/grassyhilltop/electricsheep/blob/main/colab/electricsheep_colab.ipynb) · [hand-off notes](docs/HANDOFF.md) · [research notes](docs/RESEARCH.md)

| SD-Turbo with a memory | Sound-driven 3D scenes |
|---|---|
| ![Camera, SD-Turbo frame by frame, with fixed noise and memory, with an anime prompt](docs/media/sd_memory.gif) | ![Depth maps of three abstract scenes moving to a 120 bpm signal, and SD-Turbo's pictures from them](docs/media/audio_scenes.gif) |
| Camera · frame by frame (a new person every frame) · fixed noise + memory · anime prompt | Top: the depth of three scenes moving to a beat. Bottom: SD-Turbo's picture; the pitch names the colour |

| Cosmos 3 student, one pass per 4 frames | A 3D scene as the source |
|---|---|
| ![Camera and the distilled Cosmos student at one pass and two steps](docs/media/student.gif) | ![A primitive 3D room, its depth, and what the engines make of it](docs/media/world.gif) |
| 45 to 49 fps at 640 × 352 on a Colab T4 | The scene keeps geometry stable; the model repaints |

**Depth in, video out (Cosmos3-Nano-Sim-Transfer).** The model sees only the 3D scene's depth map and a caption:

![The depth of a primitive 3D room, and the videos Nano-Sim-Transfer generates from it with a realistic and an anime caption](docs/media/nano_world.gif)

10 fps on an A100 at 832 × 480 with 4 steps, 15 fps with 2. It keeps every object through the camera's orbit.

The people in these clips were generated with Cosmos; nobody real appears. Everything was measured on Colab GPUs.
**Nothing has been run on a Mac yet**, and the sound and voice features have only been tested with generated sound and a stubbed recogniser.

**Talk to change the world.** A small language model (Nemotron 3.5 Bolt E2B through Ollama) rewrites a JSON description
of the 3D scene, the page rebuilds it, and the diffusion model paints it. 4 to 6 seconds per request on a Colab L4.

![Three requests to the scene agent and SD-Turbo's picture of each scene](docs/media/scene_agent_live.jpg)

"Make this a beach at sunset with palm trees", "add a lighthouse and make it night", "turn it into a city with tall
towers and a river". The scenes a 2 B model builds are crude; no model-written code is ever run.

**Or let it write code.** For movement, rules and small games the model writes short JavaScript against a kit of
ready-made parts. The code runs in an isolated frame (no access to the page, the camera, the token or the network) and
only hands pictures back. Four built-in examples: a catch game, a village with a day-night cycle, an aquarium whose
fish avoid the pointer, a city that pulses with sound. Not yet tried with a real language model.

![Four code scenes, colour beside depth](docs/media/code_scenes.png)

## What you can do in the studio

* **Sources:** camera, six 3D scenes (a room and five abstract ones), a demo clip, a video file; the camera and a scene can be blended.
* **Memory on/off** (SD-Turbo): a checkbox, and another for "same noise every frame", so you can feel what each does.
* **Sound:** tab audio, a microphone (or a loopback device such as BlackHole for system audio) or an audio file. Loudness, bass, mids, highs,
  beats and pitch are measured in the page and can drive the 3D scene, the strength, the depth control, a blend toward a second prompt,
  and a colour word chosen by the pitch. Presets: Calm, Pulse, Wild. No audio leaves the page.
* **Voice:** press Speak or hold `V` and say the scene ("raining bananas in a purple haze"); "style anime" switches the style.
* **Prompt emphasis** (SD-Turbo): `red++`, `+++red`, `(purple haze)++`, `fog-`. Each plus is ×1.2, capped at 1.7: on one-step SD-Turbo
  nothing shows below about 1.5 and the picture breaks above about 2.
* **Scene agent:** bookmarked scenes (city, beach, forest, canyon, space station, reef, room), keys 1 to 9, and a text box,
  Talk button or hold `B` to ask a language model for changes. Address `demo` tries it without a model.
* **Views:** side by side, output large with insets (what is sent, the depth map, the 3D scene), picture only, fullscreen. Keys `L` `I` `H` `F`.

### How the SD-Turbo "memory" works

No weight is changed and there is no LoRA: it is run-time code around stock SD-Turbo.

1. **The same noise every frame.** This alone takes warp error from 22.8 to 3.8.
2. **A depth ControlNet** holds the layout.
3. **Extended self-attention** (the first of StreamV2V's three ideas): in the coarser layers each frame's self-attention also reads the
   features of the first frame, which stays pinned, and of the previous frame. Warp error 2.9, about 5% slower (6.3 → 6.0 fps on a T4);
   in every layer 2.5 and 16% slower.

Not used: StreamV2V's feature fusion and token-merged bank (its paper reports +25% time for the full method), and everything in
StreamDiffusionV2, which is a video model (Wan/CausVid) with a rolling KV cache; those ideas live in the Cosmos engine here.

## Where it stands (25 Dec 2026)

| Engine | What it is | Measured | Styling | On an M5 Max (estimate, not measured) |
|---|---|---|---|---|
| `torch` / `mlx` | **Cosmos3-Edge with a distilled student adapter**: one transformer pass per 4 frames | 61 to 64 fps at 448 × 256 (83 compiled), 45 to 49 at 640 × 352, 27.5 at 832 × 480 on a Colab T4; warp error 2.4 to 2.7 | one clean "animated" look; the prompt only nudges it | camera rate at 448 × 256 and 640 × 352; 35 to 80 fps at 832 × 480 |
| `sd` | **SD-Turbo + depth ControlNet + fixed noise + feature bank**: one UNet pass per frame, no training | warp error 22.8 → 2.9 at 6.0 fps on a T4 (2.5 at 5.3 fps with the memory in every layer; the camera clip itself: 1.3) | strong, set by the prompt | 10 to 15 fps in PyTorch on the Mac GPU |
| `nano` / `nano-mlx` | **Cosmos3-Nano-Sim-Transfer**: depth or edges in, video generated from noise in 4 distilled steps | works with the real weights (A100, 25 Dec): 10.2 fps at 4 steps, 14.8 at 2 steps, 832 × 480, 15 to 18 GB of GPU memory; from depth alone it gives a steady, photoreal video | from the caption (realistic and anime both hold) | 2.5 to 5 fps |

Warp error: each output frame is moved along the input clip's optical flow and compared with the next output frame
(0 to 255); it measures change the camera did not cause (`bench/consistency.py`). Every number traces to `results/`.

Nothing here has been run on a Mac yet. The Mac column is arithmetic from parameter counts and a published M5 Max
MLX throughput; `mac/Benchmark.command` replaces it with measurements.

## Run it

**Mac (Apple Silicon).** Clone, open `mac/`, double-click:

| Launcher | Runs | First-run download |
|---|---|---|
| `Electric-Sheep.command` | Cosmos student on MLX | 6.8 GB, after asking |
| `Electric-Sheep-SD.command` | SD-Turbo + depth + memory (PyTorch, Mac GPU) | about 4.5 GB; Diffusion Studio's Hugging Face cache is reused if present |
| `Electric-Sheep-Nano.command` | Nano-Sim-Transfer on MLX | 30 GB, after asking |
| `Benchmark.command` | times the Cosmos engines on the demo clip, writes `results/mac_bench.json` | |

Each opens the studio at http://127.0.0.1:8790 with four sources: camera, a three.js 3D scene, a demo clip, a video
file. Options are listed at the top of each launcher (`SIZE=`, `STEPS=`, `ENGINE=torch`, …).

**Colab.** In the studio, "Use a Colab GPU" opens `colab/electricsheep_colab.ipynb`. Pick a GPU runtime, run all,
click the printed link: the studio shows which server the link points to, asks, waits until the new tunnel address
answers and connects. The token rides after the `#` of the link and is only ever sent inside the WebSocket. The page
reconnects by itself after a drop or a reload; a hidden tab sends nothing; the notebook lets go of the GPU after
20 idle minutes. `ENGINE = "sd"` in the first cell serves SD-Turbo instead of the Cosmos student.

**Anywhere with the weights.**

```bash
python -m cosmos_stream.server --engine torch --model <Cosmos3-Edge dir> --taehv <taehv dir> --lora weights/edge_student.safetensors
```

```bash
python -m cosmos_stream.server --engine sd
```

```bash
python bench/ws_client.py --video clip.mp4        # a headless stand-in for the studio page
```

## The three routes

**Cosmos student.** Cosmos3-Edge needs about 20 guided steps. `train/` distils it: a slow teacher (3 frame groups
denoised jointly, 20 guided steps) makes targets from generated webcam-like clips, and a rank-32 adapter on the
generation tower learns to land there in one pass while rolling through its own short KV cache. 16 minutes on a T4;
the adapter is 46 MB (`weights/edge_student.safetensors`). The student keeps the teacher's look, so the teacher's
settings decide the styling.

**SD-Turbo with a memory.** `cosmos_stream/sd_engine.py` keeps StreamDiffusion's frame-by-frame core and adds what
makes it hold still: a depth ControlNet for structure, the same noise every frame, and self-attention that also reads
the features of the first and the previous frame (StreamV2V's extended self-attention, with a pinned first frame; none of its feature fusion or token merging, and no change to any weight). Fixed noise does most of the work, the
bank the rest.

**Nano-Sim-Transfer.** NVIDIA's own distilled, causal Cosmos 3. It takes no picture, only a control video (depth,
edges, blur, segmentation) and a caption, which is exactly "a 3D scene drives the model". `transfer_engine.py` and
`mlx_transfer.py` follow NVIDIA's reference code (`docs/NANO_SIM_TRANSFER_SPEC.md`).

**A 3D scene as the source.** `docs/world.js` is a small three.js world with a moving camera. The studio sends its
exact depth beside the colour image, so `sd` and `nano` do not have to estimate it.

## Why two engines

For a webcam today the image route gives the better picture, so why keep Cosmos? Speed (4 frames per pass: 45 to 49 fps
against 6.5 on the same T4), licence (OpenMDW 1.1 against Stability's revenue-capped community licence and an unclear
ControlNet licence), and modes an image model does not have: structure-in, video-out with memory (Nano-Sim-Transfer)
and camera-pose conditioning for predicting frames ahead. What does not hold here: "steadier video" (the two routes
measure the same on a seated webcam clip; fast motion was not tested) and robotics-grade physics. The full table is on
the site; sources are in `docs/RESEARCH.md`.

## Quantization

Measured on the real weights (`bench/quant_drift.py`, `results/round3/`): 8-bit weights for the generation tower are
indistinguishable from 16-bit (57 dB), 6-bit is still clean (45 dB), 4-bit shows a small loss (34 dB), 3-bit breaks
faces; errors do not build up through the KV cache. For speed it helps only where the chip multiplies in integers or
FP8: not on the Mac's GPU in MLX by default (expect about 0%), 1.1 to 1.9× in published TensorRT INT8/FP8 results on
NVIDIA. Its real use here is memory: Nano's tower goes from 14 GB to about 7 (8-bit) or 4 (4-bit).
`QUANT=8 mac/Electric-Sheep.command` turns it on; `mac/Benchmark.command` times 16-, 8- and 4-bit on the Mac itself.
A quantization-aware version of the distillation would only be worth it at 4 bits or for an INT8 engine on a T4.

## How the Cosmos engine works

Cosmos 3 is a mixture of two transformers: a causal text tower and a generation tower for video latents (one latent
frame = 4 video frames; 112 tokens at 256p, 390 at 480p). `cosmos_stream/engine.py` keeps the weights and reorders the work:

1. **Text-tower cache.** The text tower never attends to video tokens, so its per-layer keys and values are computed
   once per prompt. Exact: relative error 7e-7 against `Cosmos3OmniTransformer.forward` (`bench/equiv_test.py`).
2. **Rolling KV cache** of finished latent frames with the first frame pinned, filled by one clean pass per frame group
   (the scheme of StreamDiffusionV2 and of NVIDIA's causal Cosmos 3). 3.3 times faster at 480p.
3. **Start from the camera latent plus noise** (SDEdit), not from pure noise, so 1 to 4 steps stay coherent.
4. **No guidance on stream frames**; a **style keyframe** made once with 20 guided steps.
5. **TAEHV** (`taew2_2`) instead of the Wan 2.2 VAE: 18 ms instead of 3.8 s for 33 frames.
6. **Structured JSON prompts**, the form the model was trained on (`cosmos_stream/prompts.py`).

`cosmos_stream/mlx_engine.py` is the same engine with the transformer in MLX, loading the safetensors directly.
`tests/test_mlx_parity.py` compares it with PyTorch: 4e-7 on a small random model, 0.14% per pass on the real weights
in half precision.

## What did not work

Round two:

* A teacher that denoises one frame group at a time: frames smear even at 20 guided steps. It has to look ahead.
* A 16-layer student: 1.5 times faster, faces smear.
* An extra cache pass or a second step for the student: slower, no better.
* SD-Turbo with fresh noise per frame: a different person in every frame, with or without depth control.
* TensorRT's fused attention on a T4 (needs Ampere or newer); written out by hand it is 6% faster than `torch.compile`.
* A 3D scene's depth over the camera's whole near-to-far range: nearly black, and the ControlNet invents a room.

Round one (plain model):

* StreamDiffusion's "self-negative" residual guidance: unstable here, the error feeds back through the history.
* Reusing the last denoising step's keys as the cache: 17% faster, speckled textures.
* Carrying 90 to 100% of the previous output forward to hold the style: faces ghost.
* Noise levels of 0.8 and above: the camera's structure is gone and few steps cannot rebuild it.
* Guidance on every frame at 4 to 8 steps: half the speed, little gain, smearing on faces.

## Next

1. Run the launchers and `mac/Benchmark.command` on the M5 Max: no Mac number has been measured.
2. Run `mac/Electric-Sheep-Nano.command` on the Mac: the PyTorch engine works on an A100; the MLX twin has only been checked on a small model.
3. Put the feature bank into Diffusion Studio's Core ML graphs (self-attention features as graph inputs and outputs).
4. A student trained with a distribution-matching or adversarial loss, for sharper 2 to 4 step results.

## Layout

| Path | What |
|---|---|
| `cosmos_stream/engine.py`, `mlx_engine.py`, `lora.py` | the Cosmos stream engine in PyTorch and MLX, and the student adapter |
| `cosmos_stream/sd_engine.py`, `depth.py` | SD-Turbo + depth ControlNet + feature bank; depth and edge maps |
| `cosmos_stream/transfer_engine.py`, `mlx_transfer.py` | Nano-Sim-Transfer in PyTorch and MLX |
| `cosmos_stream/server.py`, `docs/studio.html`, `docs/world.js` | WebSocket server, the studio page, the 3D scene |
| `train/` | clips, teacher, distillation, validation (`pipeline.sh` runs the stages) |
| `mac/` | launchers, benchmark, requirements |
| `colab/`, `cloud/` | the notebook; scripts to run a guarded Colab VM from an agent (`cloud/cx.sh`) |
| `bench/`, `tests/`, `results/` | benchmarks and sweeps, parity tests, every measured number |
| `weights/` | the student adapter (46 MB) and a 16-layer variant (faster, worse on faces) |

## Notes

* **Diffusion Studio** (SD-Turbo with depth and canny ControlNets on Core ML) lives in the private repository
  `grassyhilltop/tiny-cua`, branch `rlvr-transfer-eval`, under `demo/fast-eyes/dev/research/diffusion/live/`.
* Colab runs follow `tiny-cua/docs/COLAB.md`: every VM has a hard cap and an idle release, tokens are never printed.
  Round one used 4.0 compute units; round two 5.3 (a T4 for 4 h), round three 0.7 (one T4, 37 min), round four 0.14 (T4) and 3.6 (one A100, 25 min). About US$0.10 a unit.
* Weights: Cosmos3-Edge and Nano-Sim-Transfer are under OpenMDW 1.1; TAEHV and TAESD are MIT; SD-Turbo is under
  Stability AI's community licence. Only the student adapter is stored here. The people in the clips under
  `docs/media/` were generated with Cosmos3-Edge; nobody real appears.
