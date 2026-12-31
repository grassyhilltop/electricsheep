# SD-Turbo on the Mac: PyTorch, Core ML and MLX

Written 31 Dec 2026 on a Linux machine. Nothing on this page was run on a Mac. Numbers marked "measured" were
measured earlier, on the M5 Max, by the Diffusion Studio work, and are quoted from its notes with file and line.
Everything else is arithmetic or untested code, and says so.

Second part, same day: "Do the T4 speed-ups carry over to the Mac?" is answered in the section of that name, with a
table per option, the export recipe for the smaller graphs, and what is published for Apple silicon in 2026.

`D/` below means the Diffusion Studio folder in the tiny-cua repository:
`~/devlocal/cau/tiny-cua/demo/fast-eyes/dev/research/diffusion/` on the Mac.

## The short answer

* **Today the `sd` engine does not use the fastest local path.** `cosmos_stream/sd_engine.py` runs the UNet, the
  ControlNet and TAESD in PyTorch on the Mac GPU (MPS). It uses neither MLX nor Core ML.
* **The compiled Core ML graphs from Diffusion Studio are faster, measured: 44 to 47 ms against 59 ms** per frame for
  the same networks at 512 × 512, one step (`D/live/README.md:99-104`, `D/live/models_progress.md:108-109`). That is
  about a quarter less time, not a multiple.
* **This branch now has a Core ML backend for our engine**, `cosmos_stream/sd_coreml.py`. It loads those graphs and
  keeps our noise, depth, prompt handling and modulation around them. It is written against the names in Diffusion
  Studio's converter scripts and tested with a stand-in for Core ML. It has never loaded a real model.
* **The memory (feature bank) does not carry over.** A compiled graph cannot have its attention swapped at run time.
  It needs a re-export, described below. Until then the choice on the Mac is: PyTorch with memory, or Core ML
  without.
* **MLX: the earlier notes hold no MLX run of SD-Turbo.** The StreamDiffusion folder on the Mac is Core ML, not MLX
  (details below). So there is no measured MLX number to compare with.
* **The T4 speed-ups carry over in part.** The Core ML backend now runs the options that work on frames (key frames
  with flow warp, still-frame skipping, held depth, held ControlNet residuals, the control-softness blurs). Painting at
  384 px needs one more set of graphs, which one command builds. The options inside the UNet (`deep_every`,
  `attn_down`) and `compile` do not carry over. Estimate, not measured: about 1.6 to 1.75 times the frame rate from
  key frames alone, about 2 times with the 384 px graphs as well. The table is below.

## What is on the Mac from Diffusion Studio

I could read the scripts and notes, not the Mac's disk. This is what they say was built. Check with
`python -m cosmos_stream.sd_coreml`, which lists what it finds and opens nothing.

### Packages for mixing, `~/devlocal/models/coreml/sd-turbo-controlnet-mix/`

Built by `D/live/convert_mix.py`. Listed with sha256 in `registry.json` in that folder
(`D/live/README.md:167-170`). The folder can be moved with the environment variable `MIX_DIR`
(`D/live/sdmix.py:64`). All inputs and outputs are fp32, the maths inside is fp16, batch 1, 512 × 512
(`D/live/convert_mix.py:7-10, 87-92`).

| Package | Inputs | Output | Source |
|---|---|---|---|
| `SDTurbo_Step_depth_canny_512.mlpackage`, 3.0 GB. One package, four functions: `none`, `depth`, `canny`, `depth_canny`. Each is UNet + the named ControlNets in one graph | `x_t` (1,4,64,64); `timestep` (1,); `coef` (2,) = [sqrt(acp_t), sqrt(1 - acp_t)]; `encoder_hidden_states` (1,77,1024); per ControlNet in the function name `cond_<name>` (1,3,512,512) in 0..1 and `scale_<name>` (1,) | `x0` (1,4,64,64) = (x_t - b·eps) / a | `convert_mix.py:130-149, 173-203`; `CONVERTING.md:138-141` |
| `TAESD_encoder_512.mlpackage`, 2.4 MB | `image` (1,3,512,512) in -1..1 | `latent` (1,4,64,64) | `convert_mix.py:206-213` |
| `TAESD_decoder_512.mlpackage`, 2.4 MB | `latent` | `image` in -1..1 | same |
| `TextEncoder_sdturbo.mlpackage`, 0.65 GB | `input_ids` (1,77) int32 | `last_hidden_state` (1,77,1024) | `convert_mix.py:216-236` |
| `ControlNet_depth_512`, `ControlNet_canny_512` (0.7 GB each), `SDTurbo_ControlUNet_512` (1.6 GB): the unfused route, 13 residual tensors passed through Python | see `convert_mix.py:16-23` | | not used by our backend |
| `compiled/*.mlmodelc` | a cache that sdmix writes; can be deleted | | `sdmix.py:294-311` |

### The first packages, `~/devlocal/models/coreml/sd-turbo-depth-controlnet/`

Built by `D/live/convert_fused.py` and `convert_coreml.py` (`D/live/README.md:61-78`).

| Package | What | Inputs and output |
|---|---|---|
| `fused_macos15/SDTurboDepthCN_fused_512.mlpackage`, 2.3 GB | one graph: TAESD encode → add noise → depth ControlNet × scale → UNet → x0 → TAESD decode. This is the "ControlNet baked in" graph of the fast launcher | `image` (1,3,512,512) in -1..1, `controlnet_cond` (1,3,512,512) in 0..1, `encoder_hidden_states` (1,77,1024), `timestep` (1,), `noise` (1,4,64,64), `coef` (2,), `scale` (1,) → `out_image` in -1..1. Declared fp16 (`convert_fused.py:70-85`, `README.md:74-76`) |
| `dif_macos15/…`, `original/…`, `split_einsum_v2/…`, `fused_macos14/…` | slower or duplicate variants kept for comparison | `README.md:65-69` |
| `TAESD_encoder_512`, `TAESD_decoder_512` | older copies (fp16 in, fp32 out) | `convert_coreml.py:69-79` |
| `prompt_cache/*.npy` | text embeddings of the presets | |

Also there: Depth Pro 2 S as Core ML, `~/devlocal/models/apple/DepthPro2-coreml/depthpro2-s_w4.mlpackage`, function
`res_640x360`, with streaming state (`D/live/sdcn_coreml.py:22, 77-88`). The source weights are in
`~/devlocal/models/stabilityai/sd-turbo`, `thibaud/controlnet-sd21-depth-diffusers` and `madebyollin/taesd`
(`convert_fused.py:17-20`).

### How Diffusion Studio loads and runs them

* Compute units: CPU + GPU for everything but the text encoder, which runs on CPU + Neural Engine so a new prompt
  never waits for the GPU (`sdmix.py:137-146, 212-233`). "All" and the Neural Engine gave nothing for the big graph:
  49.7 ms against 46.9 (`README.md:104-106, 379`).
* Each package is compiled once to `.mlmodelc` and loaded with `ct.models.CompiledMLModel(path, units,
  function_name=…)`. Loading the `.mlpackage` directly recompiles it every time (`sdmix.py:294-316`,
  `README.md:370-371`).
* Each loaded function of the step package holds its own copy of the weights on the GPU, about 2 to 2.5 GB
  (`CONVERTING.md:129-131`). Footprint: one function 3.8 GB, all four 10.0 GB (`models_progress.md:141-143`).
* Loading a model stops every Python thread for 1 to 2 s (`README.md:225-229`).
* Python environment: `~/devlocal/models/coreml/venv-mlsd`, Python 3.10, torch 2.5.1, coremltools 9.0, numpy 1.23.5
  (`README.md:91-92`).

### What was measured (M5 Max, 512 × 512, one step, strength 0.8, median of 30)

| Path | Per frame | Source |
|---|---|---|
| PyTorch on MPS, fp16: TAESD 4.4 + ControlNet 14.7 + UNet 36.7 + TAESD 4.6 | **59.1 ms** (16.9 fps) | `D/live/README.md:99`, `D/README.md:45` |
| Core ML, Apple's reference modules, unfused | 81.3 ms; 102.3 ms with SPLIT_EINSUM_V2 | `D/live/README.md:100-102` |
| Core ML, plain diffusers modules, unfused, fp16 at the boundary | 68.3 ms | `README.md:103` |
| **Core ML, one fused graph** | **46.9 ms** (21.3 fps); 44.6 ms in the later quiet run | `README.md:104`, `models_progress.md:108` |
| **Core ML, TAESD + fused step graph `depth` + TAESD** | **44.4 ms** (22.5 fps). The step graph alone: 36.2 ms. Without a ControlNet: 26.0 ms | `models_progress.md:109, 118-123` |
| Each extra step | +36 ms with one ControlNet | `README.md:161` |
| Whole live loop with Depth Pro 2 S every frame | 14.2 fps on MPS, 15.7 to 16.7 fps on Core ML, 18.6 with depth on every second frame | `README.md:115-119` |
| Text encoder on Core ML | 5.2 ms per new prompt | `models_progress.md:81-90` |

Picture quality matched: Core ML against MPS 44 to 52 dB PSNR, and 45 to 60 dB against a PyTorch fp32 reference
(`README.md:127-128`, `models_progress.md:55-69`).

Two things worth knowing from those notes:

* The "about 47 ms" figure is the whole fused graph, with TAESD inside. UNet + ControlNet alone is about 36 ms.
* Most of the gain came from fusing, not from Core ML as such. Unfused Core ML was slower than PyTorch at first,
  because 13 residual tensors crossed Python as fp16 (`README.md:328-346`).

## What our engine does today

`cosmos_stream/sd_engine.py`, class `SDTurboStream`:

* UNet, depth ControlNet and TAESD from diffusers, fp16, on MPS. Depth Anything V2 Small in PyTorch for the depth
  map (`cosmos_stream/depth.py`). The CLIP text encoder in PyTorch.
* Around the networks: fixed noise from a seeded CPU generator, the timestep from `strength`, 1 to 4 steps, latent
  feedback, depth supplied by the page stretched to the full range, prompt emphasis (`PromptEncoder`), live
  modulation (`apply_mod`).
* The memory: `BankAttnProcessor` replaces the processor of every self-attention layer. In layers with at most
  1,024 tokens it adds the stored features of the first frame and of the previous frame to the keys and values.

No Mac number exists for this engine. `docs/MAC_TESTING.md` guesses 10 to 15 fps. The nearest measurement is
Diffusion Studio's 59.1 ms for the same three networks in PyTorch, without the memory and without the depth model.

## The fastest sensible path: `cosmos_stream/sd_coreml.py`

Class `SDTurboCoreML`. Same public surface as `SDTurboStream` (`cfg`, `device`, `dtype`, `set_prompt`, `apply_mod`,
`step(frames, depth)`, `reset`, `frames_needed`, `last_control`, `lora_meta`), so the server can hold either. It
is a subclass: `set_prompt`, `apply_mod` and the modulated embedding are the PyTorch engine's own code.

Per frame, with the step package:

```
frame -> centre crop, 512 x 512           (PyTorch, CPU)
      -> TAESD_encoder_512                (Core ML)       image -> latent z
      -> depth map                        (ours: Depth Anything V2 Small on MPS, or depth from the page)
      -> x_t = a z + b eps                (numpy; eps is our fixed noise, same generator and seed)
      -> step function "depth"            (Core ML)       x_t, timestep, coef, text, cond_depth, scale_depth -> x0
         repeated for 2 to 4 steps, re-noising x0 with the same eps, as our engine does
      -> TAESD_decoder_512                (Core ML)       x0 -> image
```

What it reuses from the Mac, and what stays ours:

| Part | Where it runs in this backend |
|---|---|
| UNet + depth ControlNet | their fused step graph, function `depth` (or the smallest function that has depth; the other ControlNets then get scale 0) |
| TAESD | their Core ML encoder and decoder. Same network as ours; this keeps the latent off the MPS ↔ numpy path |
| Text encoder | their Core ML one if present, else PyTorch. Either way our `PromptEncoder` drives it, so emphasis marks (`red++`), the cache, `prompt_b`, `mix` and `suffix` work as before |
| Noise, schedule, steps, feedback, supplied-depth stretch, modulation | ours, unchanged in meaning |
| Depth estimate | ours (Depth Anything V2 Small, PyTorch on MPS). Their Depth Pro 2 S package is not used |
| Memory (feature bank) | **not available** (next section) |

Fallback: with no step package but the one-graph `SDTurboDepthCN_fused_512` present, the backend uses that. Then
TAESD is inside the graph, so it is one step only and has no latent feedback.

Limits of this backend, all forced in the config so the page is told the truth:

* 512 × 512 only. The graphs have fixed shapes (`CONVERTING.md:176-177`). Other sizes are cropped to a square.
* `bank` is always `none`. The engine has `memory_available = False`.
* The speed options: some run, some need more graphs, some cannot run. An option that cannot run is set back to
  its default with one printed line, and the page's Speed group shows only the values that can be chosen. The
  next section has the table.
* By default only the `depth` function is loaded (about 3.8 GB by their measurement of one function). With the
  control switched off it runs the same function with scale 0. `load_none=True` also loads the plain-UNet function:
  about 10 ms faster with control off, about 2 GB more memory.

Expected speed, by arithmetic from their measurements, not measured: about 44 ms per frame (22 fps) for the engine
when the page supplies depth (the 3D scene). With the camera, add our depth model, whose time on the M5 is unknown;
their Depth Pro 2 S took 14 ms and gave 15.7 to 16.7 fps for the whole loop. Then add the server's JPEG work.

## Do the T4 speed-ups carry over to the Mac?

Short answer: **the ones that work on whole frames do; the ones that change what happens inside the UNet do not,
unless the graphs are exported again; and `compile` has nothing left to give, because a Core ML graph is compiled
already.** All Mac numbers in this section are estimates. Nothing here ran on a Mac.

### Where the Mac starts from (measured by Diffusion Studio on the M5 Max)

| | per frame | frames a second |
|---|---|---|
| Core ML graphs alone, depth supplied (the 3D scene): step graph 36.2 + about 8.2 for prep and the two TAESD passes (about 3.5 each) | 44.4 ms | 22.5 |
| The same with a depth model on every camera frame (theirs took 14 ms) | 60 to 64 ms | 15.7 to 16.7 |
| The same, depth on every second frame | 53.6 ms | 18.6 |
| PyTorch on MPS, same networks, no depth model, no memory | 59.1 ms | 16.9 |

So "15 to 20 fps on Core ML" is the camera case, and 22.5 is the ceiling of today's graphs with nothing switched on.
Our backend uses Depth Anything V2 Small in PyTorch where they used Depth Pro 2 S in Core ML. Its time on the M5 is
not known; the arithmetic below uses their 14 ms.

For comparison, the T4 (measured, results/round7): base 6.4 fps = 152 ms: encode + depth 23, UNet + ControlNet 109,
decode 18. `fastest` + compile 21.5 fps, with key frames 26.2 fps.

### Each option, on each backend

"Core ML" is `cosmos_stream/sd_coreml.py` with the packages Diffusion Studio already built. "MLX" is a port that
does not exist: the column says what would apply if the UNet and ControlNet were written in MLX the way
`cosmos_stream/mlx_engine.py` does it for Cosmos. Gains are for the M5 Max, as a change to the 44.4 ms frame (3D
scene) and the 60 ms frame (camera). "Scene" and "camera" below mean those two.

| Option | PyTorch on MPS | Core ML backend | New graph needed? | Expected on the M5 Max (estimate, with the arithmetic) |
|---|---|---|---|---|
| `skip_similar` (in `fast`) | as is | **runs** | no | 0 while anything moves. A still frame costs about 1 ms, not 44 |
| `channels_last`, `bank_kv` (the rest of `fast`) | does nothing on MPS / as is | not applicable (PyTorch memory layout; no memory) | n/a | 0. On Core ML `fast` is `skip_similar` alone |
| `compile` | ignored on MPS (the engine switches it off there) | not relevant: the graph is compiled ahead of time | n/a | 0 more. This gain is already in the baseline: MPS 59.1 ms against Core ML 44.4 ms is 1.33 times, the same size as `compile` on the T4 (1.2 to 1.3 times) |
| `key_every` 2 (paint every second frame, move the picture along the camera's motion in between) | as is | **runs** | no | Painted frame 44.4 + about 2 (storing the key frame). Warped frame about 7: flow 2 to 3 on the CPU, warp and blend a few ms. Mean (46.4 + 7) / 2 = 26.7 ms = **37 fps scene (1.66 times)**. Camera: (62 + 7) / 2 = 34.5 ms = **29 fps (1.74 times)**. T4 measured 1.9 times against the base of the same group (5.90 to 11.23 fps; 1.75 against the first base run, 6.4). `key_every` 3: (46.4 + 14) / 3 = 20 ms scene |
| `depth_every` 2 | as is | **runs** | no | Camera only: half of 14 ms = 7 ms, 60 to 53 ms. Diffusion Studio measured this: 16.7 to 18.6 fps |
| `depth_size` 266 (in `faster`) | as is | **runs** (the depth model is PyTorch either way) | no | Camera only. Our depth model then sees 53% of the patches it sees at 364. Perhaps 3 to 5 ms of the depth time; not measured anywhere |
| `control_every` 2 (in `faster`) | as is | **runs, with the split packages** `ControlNet_depth_512` + `SDTurbo_ControlUNet_512`. Without them it only holds the depth map (the row above) | no (they are on the Mac) | Measured per package: ControlNet 12.6 ms, UNet with residual inputs 27.1 ms, fused step 36.2 ms. Frame with ControlNet 39.7, frame without 27.1, mean 33.4: **2.8 ms less than fused**. Scene 44.4 to 41.6 ms = 24 fps (1.07 times). Camera, with the held depth map as well: 60 to about 50 ms = 20 fps (1.2 times). Every third frame: mean 31.3. T4 measured 1.10 times. Costs about 3 GB more memory (a guess from their 3.9 GB for the UNet with two ControlNets) and uneven frame times. `ES_COREML_SPLIT=off` keeps the fused graph |
| `gen_scale` 0.75 + `upscale` (paint at 384 px, enlarge to 512) | as is, but expect little: a published M3 Ultra run of SD-Turbo on MPS went from 95.8 ms at 512 px to 87.8 ms at 384 px, 8% [1] | **runs once the 384 px graphs exist**; without them it is set back to 1.0 | **yes: `--export 384`**, recipe below | Step graph 36.2 to about 24 ms. Basis: the one published Core ML pair I found, a smaller SD UNet on an M3 Ultra, 31.3 ms at 512 px and 16.4 ms at 320 px [1], which is a fixed 6.9 ms plus 24.4 ms times the pixel ratio; at 384 px that gives 0.66 of the 512 px time. TAESD 7 to about 4.5. Enlarging about 2 (guided, on the GPU; a guess). 44.4 - 12 - 2.5 + 2 = about 32 ms = **31 fps scene (1.4 times)**. Camera 60 to 48 ms = 21 fps (1.26 times). On the T4 the same option saved only 23% of the UNet time, because uncompiled PyTorch there is bound by per-layer overhead; a compiled graph should be closer to the pixel count |
| `gen_scale` 0.625 (320 px) | as is | runs with 320 px graphs | yes: `--export 320` | Step graph to about 19 ms by the same formula; about 26 ms a frame, 38 fps scene. SD 2.1 paints worse this small |
| `upscale=latent` | as is | runs (the 512 px decoder is loaded anyway) | with the small graphs | Saves nothing over `guided`: the decoder runs at full size |
| `upscale=model` (learned upscaler) | as is | not used (falls back to bicubic) | would need its own graph | none planned; it lost on the T4 arithmetic too |
| `deep_every` 2 (inner UNet blocks every second frame) | as is | **does not run** | yes, two graphs: a full UNet that also returns the inner features, and a shallow one that takes them. Not written | T4 estimate was 20 to 30 of 109 ms on average. Scaled to 36.2 ms: 6 to 10 ms, less about 2 to 4 ms for passing a 10 MB feature tensor through Python each frame (measured cost of 13.4 MB: 2.4 ms out, 1.9 ms in). Net perhaps 4 to 6 ms |
| `attn_down` 2 (fewer keys in the 64 x 64 attention) | as is | **does not run** | yes: the step graph traced with that attention processor in place. Not written | T4 estimate 8 to 15 of 109 ms. Scaled: 3 to 5 ms |
| `control_half` | as is | does not run | yes | not worth it: it cost sharpness and saved 4 ms on the T4 |
| `roi` 256 (repaint only the square that changed) | as is | **runs once 256 px graphs exist** | yes: `--export 256` | Only with a still camera and a small subject. A square: step about 15 ms (0.22 + 0.78 x 0.25 of 36.2), TAESD about 2.5, blend about 2: about 20 ms against 44 |
| `bank_pool`, `bank_pick`, `bank_fill`, `bank_max_tokens` | as is | not applicable: no memory | the memory itself needs a new graph (section above) | n/a |
| `control_soft`, `control_blur`, `control_grow`, `start_blur` | as is | **runs** (blurs of the map and the start picture) | no | about 1 ms; not a speed option |
| the fade of fine residuals in `control_soft`, `control_fine`, `control_blocks` | as is | **runs with the split packages**; without them only the blurs are applied, and a line says so | no | costs 3.5 ms a frame (39.7 against 36.2), because the residuals pass through Python |
| `sharpen` | as is | runs | no | under 1 ms |
| control off | as is | `load_none=True` loads the plain-UNet function | no | 26.0 ms against 36.2 for the step |

MLX column, in one line each, because nothing exists to measure: an MLX graph is built at run time like
PyTorch's, so every option above, the memory included, would apply once ported, at any size, with no export step.
MLX has its own `mx.compile`, so the compile row would apply too. Whether an MLX UNet beats the 36 ms Core ML step
on this Mac is not known. I found no published SD-Turbo timing in MLX, and none in the Diffusion Studio notes.

"As is" for PyTorch on MPS means the code path exists and avoids operations known to be missing on MPS. None of
the speed options has run on MPS.

### What that adds up to

All estimates, for the Core ML backend. "x" is against the same column's first row.

| Mode on the Mac | 3D scene (depth supplied) | Camera (depth estimated) | Needs |
|---|---|---|---|
| base | 44.4 ms, 22.5 fps (measured by Diffusion Studio) | about 60 ms, 16.7 fps (measured, their depth model) | nothing |
| `fast` | the same while anything moves | the same | nothing |
| `faster` | about 41.6 ms, 24 fps (1.07x) | about 48 to 50 ms, 20 to 21 fps (1.2x) | the split packages (on the Mac already) |
| `key_every` 2 | about 26.7 ms, 37 fps (1.66x) | about 34.5 ms, 29 fps (1.74x) | nothing |
| paint at 384 px + guided upscale | about 32 ms, 31 fps (1.4x) | about 48 ms, 21 fps (1.26x) | `--export 384`, about 2 minutes once |
| `fastest` as the Mac runs it (384 px + held depth; no `deep_every`, no `attn_down`) | about 32 ms, 31 fps (1.4x) | about 39 ms, 26 fps (1.5x) | `--export 384` |
| `fastest` + `key_every` 2 | (32 + 2 + 7) / 2 = about 20.5 ms, 49 fps (2.2x) | (32 + 14 + 2 + 7) / 2 = about 27.5 ms, 36 fps (2.2x) | `--export 384` |

Read against "15 to 20 fps today": expect about **16 to 24 with `faster`**, about **25 to 35 with key frames**,
about **19 to 28 with the 384 px graphs**, and about **30 to 44 with both**. A camera delivers 30 frames a second,
so above that only the 3D scene benefits. Not in these numbers: the server's JPEG work and the browser, a few
milliseconds a frame that matter more as the frame gets shorter.

Why the T4's 4 times (6.4 to 26.2 fps) becomes about 2 times here:

* About 1.3 times of the T4's gain was `compile`. Core ML has that already, in its baseline.
* `deep_every` and `attn_down` are inside the graph. With the options of `faster` they gave the T4 the step from
  "384 px + compile" (13.6 fps) to `fastest` + compile (21.5 fps).
* The Mac's frame is already short, so fixed costs (depth, TAESD, flow, copies through Python) are a larger share.

The picture costs are the same as on the T4, because the arithmetic is the same: key frames can ghost and
texture can swim; 384 px is softer; `fast` and held depth cost nothing visible. One outside report on an M3 Ultra
tried frame skipping with optical flow on SD-Turbo and called the result "jelly-like"; it reached 17.4 fps from 12.9
[1]. Ours adds a check that falls back to a colour fit where the warp does not match the camera, which theirs did
not describe. Whether that is enough is for the eye to judge on the Mac.

### Where a Mac differs from a T4

* **GPU and Neural Engine.** The big graphs belong on the GPU. Measured here: compute units "all" 49.7 ms against
  46.9 ms on CPU + GPU. Published for an M3 Ultra: GPU 53.2 ms, GPU + Neural Engine 63.6 ms, Neural Engine alone
  329 ms for the SD-Turbo UNet [1]. Only the text encoder runs on the Neural Engine, so a new prompt does not wait
  for the GPU. Split-einsum attention is the Neural Engine form and is slower on the GPU: 102.3 ms against 81.3
  here; Apple's own guidance is ORIGINAL attention with CPU + GPU on a Mac [2].
* **6-bit palettisation and 8-bit weights do not make the GPU faster.** Published: fp16 53.2 ms, 8-bit linear and
  6-, 4- and 2-bit palettised all about 53 ms [1]. They make the files smaller, which matters on a phone [3].
* **One GPU for everything.** Depth and diffusion share it, and running them in two threads gained 6% (measured).
  What helps is removing GPU work: holding the depth map, warping instead of painting. The CPU has cores to
  spare, so the optical flow (OpenCV DIS at 256 px, 2 ms on a slow Linux core) is close to free.
* **Where the warp runs matters.** The warp, the colour fit and the guided enlarger are tensor code. On a slow
  shared Linux core they took 67 ms, 13 ms and 76 ms, more than the passes they save. So the backend runs them
  through PyTorch on the Mac GPU, where they should take a millisecond or two each (not measured). They never
  overlap a graph call. `ES_COREML_POST=cpu` forces the CPU, and the benchmark shows the time as "post".
* **Copies through Python cost real time.** Memory is shared, but coremltools copies at the boundary: 13.4 MB of
  ControlNet residuals cost 2.4 ms out and 1.9 ms in (measured). That is why holding residuals gains 2.8 ms and
  not the 10 ms the ControlNet costs inside the fused graph.
* **`compile` is not a lever, fixed shapes are a limit.** Each size is its own set of packages. Each loaded
  function holds its own copy of the weights (2 to 4 GB), so extra sizes are loaded only when first used: a pause
  of a few seconds the first time a mode is chosen.
* **Fewer pixels should pay more than on the T4.** The T4 in uncompiled PyTorch lost only 23% of the UNet time for
  44% fewer latents. PyTorch on MPS behaves the same way (8% in [1]). A compiled Core ML graph has little
  per-layer overhead, so the estimate above is 34%. This is the least certain number on the page.

### The export recipe for the smaller graphs

"Paint small, then enlarge" needs the three graphs at the smaller size: the fused step graph (UNet + depth
ControlNet), the TAESD encoder and the TAESD decoder. `cosmos_stream/sd_coreml.py` has the converter. It is
Diffusion Studio's `convert_mix.py` with other example shapes: the same wrapper module, the same input and output
names, fp32 at the boundary and fp16 inside, batch 1, macOS 15, CPU + GPU.

Run it with Diffusion Studio's Python, which has the versions the converter was written for (torch 2.5.1,
coremltools 9.0, diffusers 0.30.2). The conversion uses `torch.jit.trace`. The PyTorch 2.16 in this repository's
Linux test environment no longer has it, so a current `.venv` may not either; the command stops with a line
saying so.

```
cd ~/devlocal/electricsheep
HF_HUB_OFFLINE=1 ~/devlocal/models/coreml/venv-mlsd/bin/python -m cosmos_stream.sd_coreml --export 384
#   optional: --export 320 (gen_scale 0.625), --export 256 (roi 256)
#   optional: --export-functions depth,none   also the plain UNet, used when control is off
.venv/bin/python -m cosmos_stream.sd_coreml          # "sizes" now lists 384
```

It reads the weights Diffusion Studio already has (`~/devlocal/models/stabilityai/sd-turbo`,
`thibaud/controlnet-sd21-depth-diffusers`, `madebyollin/taesd`) and writes into
`~/devlocal/models/coreml/sd-turbo-controlnet-mix/` (or `MIX_DIR`):

```
SDTurbo_Step_depth_384.mlpackage     function "depth": x_t (1,4,48,48), timestep (1,), coef (2,), encoder_hidden_states (1,77,1024),
                                     cond_depth (1,3,384,384), scale_depth (1,) -> x0 (1,4,48,48)
TAESD_encoder_384.mlpackage          image (1,3,384,384) -> latent (1,4,48,48)
TAESD_decoder_384.mlpackage          latent -> image
```

It does not touch `registry.json`, so Diffusion Studio does not see the new packages. Our backend finds them by
name. Expect about a minute and 10 GB of memory for the step graph, as for 512 px (`convert_mix.py:33-34`), and
about 2 GB of disk. The first use compiles them (a few seconds) and holds about 2 to 4 GB more.

The same thing by hand, for one graph, if the command is not wanted:

```python
import numpy as np, torch, coremltools as ct
from diffusers import UNet2DConditionModel, ControlNetModel
M = "/Users/YOU/devlocal/models"                      # your models folder
unet = UNet2DConditionModel.from_pretrained(f"{M}/stabilityai/sd-turbo", subfolder="unet", variant="fp16", torch_dtype=torch.float16).float().eval()
cn = ControlNetModel.from_pretrained(f"{M}/thibaud/controlnet-sd21-depth-diffusers").float().eval()

class Step(torch.nn.Module):                          # convert_mix.py:130-149, one ControlNet
    def forward(self, x_t, timestep, coef, ehs, cond, scale):
        d, m = cn(x_t, timestep, encoder_hidden_states=ehs, controlnet_cond=cond, return_dict=False)
        eps = unet(x_t, timestep, encoder_hidden_states=ehs, down_block_additional_residuals=[r * scale for r in d],
                   mid_block_additional_residual=m * scale, return_dict=False)[0]
        return (x_t - coef[1] * eps) / coef[0]

S = 384
ex = [("x_t", torch.randn(1, 4, S // 8, S // 8)), ("timestep", torch.tensor([799.0])), ("coef", torch.tensor([0.2, 0.98])),
      ("encoder_hidden_states", torch.randn(1, 77, 1024)), ("cond_depth", torch.rand(1, 3, S, S)), ("scale_depth", torch.tensor([1.0]))]
with torch.no_grad():
    traced = torch.jit.trace(Step().eval(), tuple(v for _, v in ex))
ml = ct.convert(traced, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                inputs=[ct.TensorType(name=k, shape=v.shape, dtype=np.float32) for k, v in ex],
                outputs=[ct.TensorType(name="x0", dtype=np.float32)], compute_units=ct.ComputeUnit.CPU_AND_GPU, skip_model_load=True)
ml.save("/tmp/depth.mlpackage")
d = ct.utils.MultiFunctionDescriptor()                # the backend asks for the function by name
d.add_function("/tmp/depth.mlpackage", src_function_name="main", target_function_name="depth"); d.default_function_name = "depth"
ct.utils.save_multifunction(d, f"{M}/coreml/sd-turbo-controlnet-mix/SDTurbo_Step_depth_{S}.mlpackage")
```

What was checked: the command was run on Linux with the converter's versions (Python 3.10 and 3.11, torch 2.5.1,
coremltools 9.0, diffusers 0.30.2) on small random networks of the same kinds (a diffusers UNet, ControlNet and
TAESD) at a size other than 512. The packages were written, and their function names, input names and shapes were
read back and are the ones the backend feeds. **Not checked:** the real weights, whether Core ML on the Mac loads
and runs the result, its speed, and its picture. The hand-written snippet above was not run as printed.

For `deep_every` and `attn_down` there is no recipe yet. Both need the graph traced with different contents, not
only other shapes: two UNet graphs that hand the inner features across, and an attention processor that takes its
keys from every other token. Estimated gain 4 to 6 ms and 3 to 5 ms a frame. I would time the 384 px graphs and
key frames on the Mac first; they are worth more and are ready.

### What is published for SD-Turbo-class speed on Apple silicon (looked up 31 Dec 2026)

Pages were read through a summarising fetch; re-read a number before quoting it.

1. **"Systematic Optimization of Real-Time Diffusion Model Inference on Apple M3 Ultra"**, arXiv 2605.16259,
   https://www.alphaxiv.org/abs/2605.16259 . The closest published work, on an M3 Ultra with a 60-core GPU, 512 px.
   SD-Turbo UNet: PyTorch MPS 87.6 ms, Core ML on the GPU 53.4 ms. Whole camera loop with SD-Turbo on Core ML:
   12.9 fps, 13.8 with three threads. SDXS-512 UNet on Core ML 24.4 ms; its camera loop 22.7 fps. TAESD on Core ML
   about 6.5 ms each way. No gain from: quantised or palettised weights, the Neural Engine, split-einsum, token
   merging (10% slower on MPS), several Core ML instances in parallel, torch.compile (it crashed on MPS). Flow-based
   frame skipping gave 17.4 fps with a picture they call jelly-like; flow at 256 px plus warp took 6.6 ms. No
   ControlNet and no MLX in the paper. Its tables disagree with each other in places (53.2, 53.4, 53.6 ms for one
   figure). For scale: the owner's M5 Max ran the fused UNet + ControlNet step in 36.2 ms and the UNet alone in
   26.0 ms, twice as fast as their M3 Ultra figure for the UNet alone.
2. **Apple's ml-stable-diffusion**, https://github.com/apple/ml-stable-diffusion . Recommends ORIGINAL attention with
   CPU + GPU on a Mac and split-einsum with the Neural Engine on phones and tablets. Its tables stop at M2-era
   chips and have no one-step model. 6-bit palettisation is recommended as the smallest safe size and is described
   as a memory saving. One model is one resolution; other sizes are set at conversion (`--latent-h`, `--latent-w`).
3. **A 384 px, 6-bit, split-einsum SD-Turbo for the Neural Engine**, https://huggingface.co/jivenchy/sd-turbo-coreml-384-6bit .
   For an iPhone: about 2.2 s an image at 4 steps on an iPhone 13 mini, 1.07 GB. It shows that a 384 px SD-Turbo
   conversion works, and that this recipe is the phone recipe, not the Mac GPU one. Its page notes that
   split-einsum v2 cannot do 384 px.
4. **Plain Core ML SD-Turbo at 512 px**, https://huggingface.co/keijiro-tk/coreml-sd-turbo . Converted models, no
   timings.
5. **Draw Things on the M5**, https://releases.drawthings.ai/p/metal-flashattention-v25-w-neural (10 Nov 2025) and
   https://releases.drawthings.ai/p/introducing-lightning-draft-interactive (24 Mar 2026). Its own Metal shaders use
   the M5 GPU's neural accelerators: up to 4.6 times an M4 for large models, and about one second an image on an
   M5 Max for FLUX.2 klein and Z-Image Turbo. No SD-Turbo or SD 2.1 timings. It says nothing about what Core ML or
   PyTorch get from the same hardware.
6. **StreamDiffusion on a Mac**, https://github.com/patrickhartono/StreamDiffusion-Mac . PyTorch on MPS with
   SD-Turbo, no frame rates published. StreamDiffusion's own 90 to 100 fps figures are for an RTX 4090 with
   TensorRT.
7. **MLX.** Apple's MLX examples include Stable Diffusion 2.1 base and SDXL-Turbo
   (https://github.com/ml-explore/mlx-examples/tree/main/stable_diffusion ; I saw it in search results and did not
   open the page). I found no published one-step SD-Turbo or SDXS timing in MLX, and no MLX camera demo with a
   frame rate.

Taken together: nobody has published an M5 number for this pipeline, and the owner's own measurement (44.4 ms)
is already ahead of the published M3 Ultra work. The published results agree with the choices here (GPU, plain
attention, fp16, fused graph) and say that the remaining levers are fewer passes, fewer pixels, or a smaller UNet
such as SDXS (24 ms against 53 ms for the UNet in [1]; it has no depth ControlNet).

## What cannot be carried over: the memory

The memory works by replacing attention processors on a live PyTorch UNet and handing them tensors from earlier
frames. A compiled Core ML graph is fixed: no hooks, no changing context length. So the bank needs a new export of
the step graph with the banked features as inputs and outputs. That is the follow-up. Concretely:

1. **Which tensors.** SD-Turbo's UNet has 16 self-attention layers at 512 × 512. Our default banks the 11 with at
   most 1,024 tokens: five at 32 × 32 (1,024 tokens × 640 channels), five at 16 × 16 (256 × 1,280) and one at 8 × 8
   (64 × 1,280). (Counted from the SD 2.1 UNet layout, not from a loaded model.) One frame's set is about 5.0 million
   numbers, 20 MB as fp32.
2. **The graph.** A new function in `convert_mix.py`, next to `Step` (`convert_mix.py:130-149`), say `StepBank`:
   * inputs: everything `depth` has, plus `anchor_<i>` and `prev_<i>` for i = 0..10, each (1, N_i, C_i), plus
     `bias_anchor` (1,) and `bias_prev` (1,);
   * inside: an attention processor like our `BankAttnProcessor`, but with no Python branches. It always
     concatenates `[hidden, anchor_i, prev_i]` for keys and values and adds the two biases to the attention logits
     of the banked tokens;
   * outputs: `x0`, plus `feat_<i>` for i = 0..10: the hidden states each of those layers saw.
   The engine keeps `feat_*` of the first frame as the anchor and of the last frame as prev, and feeds them back.
3. **The cases a fixed graph must cover.** On the first frame, feed the frame's own features as anchor and prev:
   attending to an exact copy of yourself gives the same result as no bank. That needs one extra pass on the first
   frame to get the features (the PyTorch engine's new `bank_fill` option does the same). Bank modes `prev` or
   `anchor` alone: give the unused source a bias of about -10,000, which removes it from the softmax. `bank_bias`
   maps onto the same two inputs.
4. **Cost, estimated.** The notes measured 13.4 MB of fp32 tensors at 2.4 ms out and 1.5 to 1.9 ms in
   (`models_progress.md:9-16`). Scaled by size, 20 MB out and 40 MB in is about 8 to 9 ms per frame of copying, on
   top of the larger attention. That would eat most of the Core ML gain. So step two of the follow-up is to keep
   the features inside Core ML as model state (`ct.StateType`, macOS 15 and later; their Depth Pro package already
   runs with state, `sdcn_coreml.py:77-88`), with a `first` flag input and an anchor-refresh flag. Not designed in
   detail and not tried.
5. **Check it** the way `D/live/bench/verify_mix.py` checks the step graphs: same frames, same noise, PyTorch fp32
   as the reference, expect 45 dB or better. Then time it with `bench/mix_bench.py`.
6. **Budget.** A step function took 45 to 60 s and about 10 GB of memory to convert (`convert_mix.py:33-34`). The
   converter runs in `venv-mlsd`. Whether coremltools converts attention with an additive mask into its fused
   attention op, or falls back to a slower form, is not known.

This is item 3 under "Next" in `docs/HANDOFF.md` ("the feature bank inside Diffusion Studio's Core ML graphs").

Other things that do not carry over: sizes other than 512 × 512 (each size is a new set of packages), and the
PyTorch engine's `torch.compile` and ControlNet-reuse options.

## MLX, honestly

* The Diffusion Studio notes contain **no MLX run of SD-Turbo, SDXS or a ControlNet**. I searched the folder for
  "mlx": nothing in its notes or code.
* What the notes call the StreamDiffusion folder, `~/devlocal/streamdiffusion-mac`, is ochyai's package, and it
  ships **Core ML** SDXS and SD-Turbo UNets plus TAESD, converted without ControlNet inputs
  (`tiny-cua/demo/fast-eyes/dev/notes/diffusion-handoff-2026-12-07.md:26-28`, `D/README.md:143-152`). Measured there:
  SDXS 21.4 ms, its SD-Turbo UNet 26.6 ms against 36.6 ms on MPS (`D/README.md:41-45`).
* The other StreamDiffusion port they read, patrickhartono/StreamDiffusion-Mac, is PyTorch on MPS, with no Core ML
  and no ControlNet (`D/README.md:154-161`).
* So if there are MLX builds of these models on the Mac, the notes I could read do not mention them, and I cannot
  see the disk. If you have them, their folder name is the thing to send.
* What MLX would mean here: writing the UNet and the ControlNet in MLX and loading the safetensors, as
  `cosmos_stream/mlx_engine.py` does for Cosmos. No conversion step, any size, and the memory would be easy, because
  MLX graphs are built at run time like PyTorch's. Whether it would beat 36 ms for UNet + ControlNet is unknown.
  For this repository's Cosmos engines MLX was chosen because no Core ML build existed, not because it was shown to
  be faster than Core ML.
* One outside data point, already in `docs/RESEARCH.md` (the SD-Turbo UNet line): on an M3 Ultra, Core ML on the
  GPU took 53 ms against 88 ms for PyTorch MPS. No MLX figure there either.

* Speed options in an MLX port: all of them would apply, the memory included, because nothing is fixed at
  conversion. Each would have to be written again in MLX; the frame-level ones (key frames, skipping, enlarging)
  could be reused as they are, the way the Core ML backend reuses them. See the table in "Do the T4 speed-ups carry
  over to the Mac?".

In short: for SD-Turbo with the ControlNet, Core ML with the fused graph is the only path with a measured number
that beats PyTorch on this Mac. MLX is the more flexible path and is unmeasured. A frame rate near 20 on this Mac
is what the notes record for PyTorch on MPS (16.9 fps) and for Core ML (22.5 fps), not for MLX.

## Try it on the Mac

```
cd ~/devlocal/electricsheep
.venv/bin/python -m cosmos_stream.sd_coreml                      # what it finds, loads nothing: kind, sizes, split
.venv/bin/python -m cosmos_stream.sd_coreml --bench 40           # loads the graphs, times 40 frames with supplied depth
.venv/bin/python -m cosmos_stream.sd_coreml --bench 40 --sweep   # the same for each speed mode that can run: the table to send back
.venv/bin/python -m cosmos_stream.sd_coreml --bench 40 --sweep --estimate-depth   # with our depth model, as with a camera
.venv/bin/python -m cosmos_stream.sd_coreml --bench 40 --sweep --post cpu         # warp and enlarge on the CPU, to compare "post"
./mac/Benchmark.command --sweep-only                             # PyTorch and Core ML side by side on the demo clip, one table
PRESET=faster BACKEND=coreml ./mac/Electric-Sheep-SD.command     # live; the mode can be switched in the page under Speed
```

`.venv` has coremltools from `mac/requirements.txt`. If it is missing: `.venv/bin/pip install 'coremltools>=8.0'`.

The sweep prints, per mode: frames a second, mean and median milliseconds, the split into encode, denoise, decode
and "post" (flow, warp, enlarge), and how many frames were painted, warped and skipped. A mode whose graphs are
not there is listed as skipped with the reason. `--bench` uses a made-up sliding picture, so the flow has motion
to find; `Benchmark.command` uses the repository's demo clip.

Worth sending back: the output of the first three commands and the table from `Benchmark.command --sweep-only`.
Then, after `--export 384` (section above), the sweep again.

In the page, the Speed group lists only what this backend can run on this Mac, with one line per option. With the
graphs present the page can also switch between PyTorch and Core ML while it streams (the other backend loads on
first use, and both then stay in memory).

The first load compiles each package into `~/devlocal/models/coreml/electricsheep-compiled/` (set
`ES_COREML_CACHE` to move it). If Diffusion Studio's own `compiled/` folder is current, it is read and not written.
The notes say coremltools rewrites a package's `Manifest.json` (same content, new time) when `MLModel` opens it
(`sdmix.py:283-285`). Whether `compile_model`, which is what this backend calls, does the same is not known. Run one
GPU app at a time.

Settings: `MIX_DIR` (where the packages are), `ES_COREML_CACHE`, `ES_COREML_POST=cpu|mps` (where warp and enlarge
run), `ES_COREML_SPLIT=off` (never use the split packages).

## What is untested

* **Everything that touches Core ML.** No real package was opened. The names and shapes come from reading
  `convert_mix.py`, `convert_fused.py`, `sdmix.py` and the notes. If the packages on disk differ, the first
  `predict` fails with Core ML's message.
* **coremltools in our `.venv`.** Diffusion Studio used coremltools 9.0 with Python 3.10 and numpy 1.23. Our
  launchers build Python 3.11 to 3.13 with a current numpy. On Linux, coremltools 9.0 installs and imports with
  numpy 2.6, and `CompiledMLModel(path, compute_units, function_name=…)`, `utils.compile_model(path, dst)` and
  `ComputeUnit.*` have the signatures the code uses. Loading and predicting only work on macOS.
* **Speed.** No timing of this backend exists. In particular: our PyTorch depth model on MPS next to Core ML on the
  same GPU, and the cost of moving frames between PyTorch and numpy.
* **Pictures.** Whether the output matches the PyTorch engine with memory off. The maths is the same on paper
  (same noise values, same timestep, same x0 formula), and Diffusion Studio measured 45 dB or better for these
  graphs against PyTorch. The depth map is cropped to a square here, where the PyTorch engine keeps the frame's
  shape.
* **Loading pauses and memory** inside our server: expected 1 to 2 s per model and about 4 to 5 GB, from their notes.
* **The fallback text encoder in PyTorch** (used only when `TextEncoder_sdturbo.mlpackage` is missing) and the real
  tokenizer path: the tests use stand-ins.
* **The server wiring on a Mac.** `--sd-backend coreml|auto` and the live switch between backends exist in
  `server.py` now; the test drives `server.Session` with this engine and a stand-in for Core ML.
* **Every speed option of this backend, on real graphs.** Which graph is called on which frame, with which inputs,
  is tested against the stand-in (`tests/test_sd_coreml.py`, 145 checks, and 8 more for the export). Not tested: any timing, any picture, and whether the estimates in
  the table hold.
* **The split packages.** Their input and output names are from `convert_mix.py` (lines 16-23 and 151-171). They
  were never opened by this code.
* **Frame work on MPS.** Warp, colour fit, guided enlarging and the region blend run through PyTorch on the Mac
  GPU by default. That code has run on the CPU only. If an operation is missing on MPS, the launcher's
  `PYTORCH_ENABLE_MPS_FALLBACK=1` sends that one operation to the CPU, and if a frame still fails the backend moves
  all of this work to the CPU and prints one line.
* **The export on the Mac.** See "What was checked" under the export recipe.
* **`mac/bench_mac.py`'s sweep.** Its PyTorch half ran on Linux with small random networks in place of SD-Turbo
  and printed its table. Its Core ML half calls the same `sweep()` that the stand-in test covers, but was not run
  through the benchmark script.
* **The launcher's `PRESET` and `BACKEND`.** Checked with zsh on Linux against a stand-in for the server command:
  the right arguments are passed, and a wrong value is refused with a line. Not run on a Mac.

What was run: `python tests/test_sd_coreml.py` (Linux, CPU), all checks pass. It runs the real adapter and the real
`step()` against a stand-in for coremltools that rejects any call whose input names, shapes or types differ from a
table copied from the converter scripts, and it redoes the pass in numpy to compare.

## Wiring: what is done and what is left

Done since the first version of this page (in `server.py`, by the server work): `--sd-backend torch|coreml|auto`,
building this engine in `build_engine`, the live switch between backends, the Speed group's messages
(`speed_info`, `set_speed`), `coremltools` in `mac/requirements.txt`. Done here: `BACKEND=` and `PRESET=` in
`mac/Electric-Sheep-SD.command`.

Left:

1. `cosmos_stream/server.py`, `info()`: it still offers three sizes for the `sd` engine. With the Core ML backend
   only 512 x 512 exists; another choice is set back, and the page is told, but it should not be offered.
2. Even pacing of warped frames. `SDTurboCoreML.warp_to(frame)` is there and only reads the stored key frame, so a
   second thread may call it while a pass runs (docs/SD_SPEED.md, section 5). Whether the server uses it is the
   server's side.
3. The page's speed texts quote T4 numbers. On the Mac the numbers in this page's table apply, once measured.

The page needs no other change: it reads `bank` from the config echo, so the Memory box unticks itself.
