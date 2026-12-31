# SD-Turbo on the Mac: PyTorch, Core ML and MLX

Written 31 Dec 2026 on a Linux machine. Nothing on this page was run on a Mac. Numbers marked "measured" were
measured earlier, on the M5 Max, by the Diffusion Studio work, and are quoted from its notes with file and line.
Everything else is arithmetic or untested code, and says so.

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
* The new speed options of `SDConfig` (`control_every`, `control_half`, `depth_every`, `depth_size`,
  `skip_similar`, `compile`, the presets) are ignored here.
* By default only the `depth` function is loaded (about 3.8 GB by their measurement of one function). With the
  control switched off it runs the same function with scale 0. `load_none=True` also loads the plain-UNet function:
  about 10 ms faster with control off, about 2 GB more memory.

Expected speed, by arithmetic from their measurements, not measured: about 44 ms per frame (22 fps) for the engine
when the page supplies depth (the 3D scene). With the camera, add our depth model, whose time on the M5 is unknown;
their Depth Pro 2 S took 14 ms and gave 15.7 to 16.7 fps for the whole loop. Then add the server's JPEG work.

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

In short: for SD-Turbo with the ControlNet, Core ML with the fused graph is the only path with a measured number
that beats PyTorch on this Mac. MLX is the more flexible path and is unmeasured.

## Try it on the Mac

The last command needs the wiring at the end of this page, which this change does not make:

```
cd ~/devlocal/electricsheep
.venv/bin/pip install 'coremltools>=8.0'
.venv/bin/python -m cosmos_stream.sd_coreml              # what it finds; loads nothing
.venv/bin/python -m cosmos_stream.sd_coreml --bench 30   # loads the graphs, times 30 passes with supplied depth
.venv/bin/python -m cosmos_stream.sd_coreml --bench 30 --estimate-depth    # the same with our depth model
./mac/Electric-Sheep-SD.command --sd-backend coreml
```

The `sd_coreml` commands need no wiring. Worth sending back: the full output of the first three, and the status line
under the pictures with and without `--sd-backend coreml`.

The first load compiles each package into `~/devlocal/models/coreml/electricsheep-compiled/` (set
`ES_COREML_CACHE` to move it). If Diffusion Studio's own `compiled/` folder is current, it is read and not written.
The notes say coremltools rewrites a package's `Manifest.json` (same content, new time) when `MLModel` opens it
(`sdmix.py:283-285`). Whether `compile_model`, which is what this backend calls, does the same is not known. Run one
GPU app at a time.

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
* **The server wiring**, since it is not written yet. The test drives `server.Session` with the engine directly.

What was run: `python tests/test_sd_coreml.py` (Linux, CPU), all checks pass. It runs the real adapter and the real
`step()` against a stand-in for coremltools that rejects any call whose input names, shapes or types differ from a
table copied from the converter scripts, and it redoes the pass in numpy to compare.

## Wiring still needed (other files)

1. `cosmos_stream/server.py`, arguments: `ap.add_argument("--sd-backend", default="torch", choices=("torch",
   "coreml", "auto"))`.
2. `cosmos_stream/server.py`, `build_engine`, in the `sd` branch before `return SDTurboStream(...)`: if the backend
   is not `torch`, call `sd_coreml.available()`; when it is usable return `sd_coreml.SDTurboCoreML(the same SDConfig,
   device=args.device)`; when it is not, stop for `coreml` and print the reason and go on for `auto`.
   `--engine` stays `sd`, so every `args.engine == "sd"` test in the server keeps working.
3. `cosmos_stream/server.py`, `info()`: offer only `["512x512"]` under `"sizes"` when
   `getattr(eng, "backend", "") == "coreml"`.
4. `mac/requirements.txt`: `coremltools>=8.0; sys_platform == "darwin"`.
5. `mac/Electric-Sheep-SD.command` already passes extra arguments on, so `--sd-backend coreml` works once 1 and 2
   are in. A `BACKEND=coreml` variable in the launcher would be one more line.

The page needs no change: it reads `bank` from the config echo, so the Memory box unticks itself.
