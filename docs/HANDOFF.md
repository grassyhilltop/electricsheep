# Hand-off: where Electric Sheep stands

Updated 25 Dec 2026, about 2:40 am US Eastern, after round three. Read this first; `docs/index.html` is the public
write-up, `docs/RESEARCH.md` the sourced notes, `results/` every measured number (`results/round2/README.md` maps the files).

## Round eight in short (31 Dec, morning ET)

* **Speed switches in the studio**: a Speed group (mode, key frames, advanced, control softness) switches the running
  server; the Mac launcher takes `PRESET=` and `BACKEND=`. Tested against the mock and tiny models only, not on a GPU or Mac.
* **Is the SD-Turbo base sane? Yes** (results/round8/sd_sanity_t4.txt, docs/SD_BASELINE.md): UNet 80 ms, ControlNet 32,
  depth 12, TAESD 16 + 18 on a T4. TensorRT measured no faster than PyTorch for this UNet (83 ms). channels_last is 1.23x
  for the same picture (preset `fast`).
* **DLSS**: cannot run on plain frames. NVIDIA's video super resolution package installed but would not load on the T4.
  Learned upscalers cost 17 to 32 ms on a T4; bicubic + sharpen 1.4 ms (docs/DLSS.md).
* **Nano on a T4** (first Nano timings since the A100): `--low-ram 1` loader; 640x352: 3.9 fps at 2 steps, 5.0 at 1 step;
  changed-token reuse 6.4 to 10.3 fps but with a corrupted patch near moving objects (docs/media/nano_options_t4.jpg).
  Sweeps: bench/sweeps/transfer_speed_t4.json, transfer_speed2_t4.json.
* **Core ML** inherits key frames, held depth/ControlNet and still-frame skipping; 384 px needs one export (docs/COREML.md).
* **Language models**: docs/SLM_FRONTIER.md (slmarena.org leaders and their speed methods).

## Round seven in short (31 Dec, early morning ET)

* **SD-Turbo speed, measured on a T4** (results/round7/): base 6.4 fps; preset `fast` 7.9 with the identical picture;
  key frames with flow warp 11.2; paint at 384 px + guided upscale + compile 13.6; `fastest` + compile 21.5; with key
  frames 26.2. The fast modes cost sharpness and some colour steadiness (docs/media/sd_speed2_combo.jpg). The round-six
  softness was `control_half`; it is out of the presets. Options: `--sd-preset`, `--sd-opt FIELD=VALUE`; docs/SD_SPEED.md.
* **Softer control**: `control_soft`, `control_blur`, `control_blocks`, `start_blur` (docs/CONTROL.md has the research).
  Measured to loosen edge following; not yet judged by eye; no slider in the page yet (send {"type":"mod","control_soft":x}).
* **Scene agent**: edits as short lines applied as they stream: 0.39 s per request and first change after 135 ms with
  the real Nemotron E2B alone on a T4 (whole scene: 1.9 s there, 4 to 6 s earlier next to SD on an L4). Ollama,
  llama-server and n-gram drafting all gave 86 tokens/s: the engine is not the lever. `cloud/llm_up.sh`, docs/LLM_FAST.md.
* **Nano**: new opt-in options (regenerate only changed tokens, small canvas + upscale, fewer history keys, FP8 via
  torchao); docs/NANO_SPEED.md. **Still nothing timed**: no A100 or L4 could be allocated all night. Sweeps:
  bench/sweeps/transfer_speed_short.json and transfer_speed2_short.json.
* **Research notes**: docs/IPAD.md (the studio is now installable as a home-screen app; a real on-device server needs a
  native app), docs/DISTRIBUTED.md (exo/Petals buy memory, not speed, for models that fit), docs/CONTROL.md.

* 31 Dec, 08:15 UTC: another try for an A100 and an L4 for the Nano sweeps was refused by Colab. The hourly continuation keeps trying until about 11:40 UTC.

* 31 Dec, 11:35 UTC: Colab refused an A100 and an L4 on every hourly try (08:15 to 11:35 UTC). The hourly continuation is now off. The Nano sweeps are still to run.

## Round six in short (31 Dec)

* **Mac setup** rewritten (`mac/env.zsh`): Python 3.11 to 3.13 only, half-made `.venv` rebuilt. New launchers
  `Electric-Sheep-Agent.command`, `LLM-Server.command`. Core ML backend `cosmos_stream/sd_coreml.py` (`BACKEND=coreml`),
  never run on a Mac. `docs/MAC_TESTING.md` is current.
* **Latency**: newest-frame-first and no playout timer for one-frame engines (0.54 s to 0.37 s in a delay-proxy test);
  WebRTC data channel (`cosmos_stream/rtc.py`, Connection choice in the studio); `relay/` Cloudflare Worker;
  `cloud/nat_probe.py`. None of it has met a real Colab network yet.
* **Measured on a T4 (31 Dec, results/round6/)**: SD-Turbo 512 px base 6.6 fps, preset fast 9.0, faster 9.9,
  faster + compile 11.7; steadiness unchanged, but the presets are softer and follow the camera less closely.
  Live through the tunnel with the latency fixes: 0.26 s camera to screen (0.70 s before). Colab's NAT is
  endpoint-independent, so the direct path should work from a normal network; it did not from the test sandbox (no UDP).
  The Nano speed sweep is still not run (no A100 or L4 to be had).
* **Speed options**: SD-Turbo presets (`--sd-preset fast|faster`, `--compile`), Nano merged passes and step/size
  options; sweeps in `bench/sweeps/sd_speed*.json` and `transfer_speed*.json`. **Not timed on any GPU**: Colab refused
  every allocation on 31 Dec around 03:40 UTC. A follow-up is scheduled; results go to `results/round6/`.
* **Scene agent code mode**: `docs/scene_kit.js`, `scene_host.js`, `scene_sandbox.*`, `scene_code_examples.js`; model
  code runs in a sandboxed frame inside a worker. Tested with a stand-in model only.
* **Research**: `docs/LLM_SPEED.md`, `docs/LLM_COMMUNITY.md`, `docs/LLM_MODELS.md` (sources re-checked by a second
  reader; pages were read through a summarising fetch, so re-read numbers before quoting).
* The owner has shelved Cosmos3-Edge; work targets SD-Turbo and Nano.

## Round five in short (30 Dec)

* **Colab link.** Cloudflare quick tunnels register in 4 s but their DNS name can take up to 20 minutes (cloudflared
  issue 1835; reproduced: no record after 150 s). `cloud/serve_up.sh` now tries, in order: a named tunnel on the owner's
  domain (Colab secrets TUNNEL_TOKEN, TUNNEL_HOSTNAME), a Gradio share tunnel (ready in 4 s, and 30 fps / 0.1 s round
  trip where the Cloudflare path gave 5 fps / 1.3 s), one quick tunnel. Gradio's tunnel cuts HTTP requests at about 60 s.
* **Scene agent.** `docs/scene_agent.js`, `world.setSpec`, seven bookmarks, `cosmos_stream/llm.py` (proxy to Ollama or an
  in-process model). Live on an L4 with Nemotron 3.5 Bolt E2B: 4 to 6 s per request once the prompt asked for brief
  scenes. Scene quality from the 2 B model is crude. Not tested: speech, the Mac, the in-process model, edits as patches.
* **Nano through the live server** with the 3D scene: works on an L4 at 3.2 fps (results/round4/live_30dec.json).
* The notebook's ENGINE = "sd" now fetches SD-Turbo, not Cosmos. `docs/MAC_TESTING.md` is the Mac guide.

## Round four in short (25 Dec, about 4 am ET)

Asked: explain the SD-Turbo memory against StreamV2V and StreamDiffusionV2, a memory toggle, an audio-reactive mode,
speech to prompt, `+++` emphasis, layouts, a better README with GIFs. Done by a workflow (readers, two implementers,
reviewers, a fixer) and checked on a T4:

* `cosmos_stream/emphasis.py` + `PromptEncoder` in `sd_engine.py`; weight per plus 1.2, capped at 1.7 (measured).
* `{"type":"mod"}` live modulation and the `preview` depth image in `server.py`; the page's Sound section, `docs/audio.js`,
  five new scenes in `docs/world.js`, views and insets, Speak / hold V.
* Real SD-Turbo on a T4: modulation, emphasis and preview work through the server (45 control images for 45 frames);
  three sound-driven scenes rendered (`bench/audio_demo.py`, `docs/media/audio_scenes.gif`). The pictures follow depth and
  the pitch colour well; the prompt's content comes through weakly from flat-shaded scenes at one pass.
* Not tested: real music, a real microphone, real speech recognition, Safari, anything on the Mac.

## Round three in short (the owner's three questions)

1. **Why keep Cosmos if the image route looks as good?** Frames per pass (45 to 49 fps against 6.5 on a T4), licence
   (OpenMDW 1.1 against Stability's revenue-capped licence), and modes an image model lacks (structure-in video-out with
   memory in Nano-Sim-Transfer; camera-pose conditioning). "Steadier" is not shown here. Table on the site.
2. **Quantization / a QAT equivalent?** Measured on the real weights: 8-bit and 6-bit weights are free in quality
   (57 and 45 dB against 16-bit), 4-bit costs a little (34 dB), 3-bit breaks faces; no build-up through the KV cache.
   Speed only moves where integer or FP8 kernels run (not MLX's default GPU path). Not worth training for now; the MLX
   engine has `quant=` and `mac/Benchmark.command` times 16/8/4-bit on the Mac. Its real use is memory for Nano.
3. **Stream frames from the web page to Colab like Mantis Eyes.** The transport was already there; what was missing is
   now in: a notebook button in the studio, a prompt when the link arrives, a wait loop for a new tunnel address,
   auto-reconnect and takeover, flow control from the server's "need" with acks and a stall watchdog, a hidden-tab
   pause, an Origin allow-list, READY in the notebook. Tested in a browser against a mock engine and live through a
   tunnel to a T4 with both engines (`results/round3/`). Five reviewers' findings were fixed.

Learned the hard way: a send window that grows with the measured round trip runs away on a bandwidth-limited link
(8 to 17 s behind). The window is a fixed 2 × frames-per-pass + 2.

## What was asked

Round one: can a Cosmos 3 model restyle a webcam in real time on a Mac, using StreamDiffusion's tricks. Round two
(the owner's words): distil Edge, "FPS is king", tailor to the chip, then "best balance of FPS, image quality of
styling (its very poor in those screenshots), temporal consistency (so a webcam test or 3d scene streaming test will
work consistently)". The owner will test on an M5 Max (48 GB, macOS 26.4) and asked for simple `.command` launchers,
and asked that Nano be benchmarked on Colab rather than dismissed.

## What exists

Three engines behind one server (`python -m cosmos_stream.server --engine …`) and one page (`docs/studio.html`):

| Engine | Files | State |
|---|---|---|
| `torch`, `mlx`: Cosmos3-Edge stream with a distilled student adapter | `cosmos_stream/engine.py`, `mlx_engine.py`, `lora.py`, `weights/edge_student.safetensors` | measured on L4 and T4, also through the real server; MLX matches PyTorch; never run on a Mac |
| `sd`: SD-Turbo + depth ControlNet + fixed noise + feature bank | `cosmos_stream/sd_engine.py`, `depth.py` | measured on a T4, also through the real server; never run on a Mac (PyTorch MPS path) |
| `nano`, `nano-mlx`: Cosmos3-Nano-Sim-Transfer | `cosmos_stream/transfer_engine.py`, `mlx_transfer.py` | written from NVIDIA's code (`docs/NANO_SIM_TRANSFER_SPEC.md`), PyTorch engine works with the real weights on an A100; the MLX twin is only tested on a small model |

Sources in the studio: camera, a three.js world (`docs/world.js`, sends exact depth to `sd` and `nano`), a demo clip,
a file. Launchers in `mac/`: `Electric-Sheep.command` (Cosmos student, MLX, 640 × 352), `Electric-Sheep-SD.command`,
`Electric-Sheep-Nano.command`, `Benchmark.command`. All four pass `zsh -n`; none has been executed on a Mac.

## What was measured (Colab T4, half precision)

* Student, one pass per 4 frames: 61 to 64 fps at 448 × 256, 45 to 49 at 640 × 352, 27.5 at 832 × 480 (eager);
  83 fps at 448 × 256 compiled. Two steps at 640 × 352: 28.5 fps. Its teacher: 0.8 fps. Warp error 2.4 to 2.7.
  Held-out latent error against the teacher: 0.067 (plain model 0.122).
* SD-Turbo 512²: warp error 22.8 frame by frame, 3.8 with fixed noise, 2.5 with the bank in every attention layer
  (the camera clip itself: 1.3); 5 to 6 fps on the T4. On the 3D scene with supplied depth: 2.4 at one pass,
  3.7 at two, 4.3 at four.
* One generation-tower pass at 448 × 256: eager 50 to 54 ms, `torch.compile` 27.0, TensorRT 25.5 (manual attention;
  the fused attention layer refuses pre-Ampere GPUs).
* `low_vram` (one tower on the GPU): 2.85 GB instead of 5.99 GB for Edge, identical output, 3.9 s per prompt change.
* Warp error rewards blur: the plain model's smeared one-pass output scores 2.7. Read it next to the pictures.

## What is not known

* **Any speed on a Mac.** All Mac figures are arithmetic.
* Whether the MLX Nano engine matches the PyTorch one on real weights (the PyTorch one works). Formerly open: whether TAEHV
  latents are close enough to Wan VAE latents for the control stream (`--wan-vae` in the benchmark isolates this),
  which prompt duration to state.
* Student speed on an L4 or A100 with `--compile`.

## The Nano benchmark (done 25 Dec, 4:05 to 4:26 am ET, one A100)

The scheduled retry got an A100. `TransferStream` worked first time with the real weights (`results/round3/nano_*.json`):
832 × 480, 10.2 fps at 4 steps, 14.8 at 2 steps, 11.4 with window 3, 11.1 compiled; 15 to 18 GB of GPU memory with
`low_vram`; a prompt change takes 14 s (the text tower is moved in and out). From depth alone it generates a steady,
photoreal video; the 3D room's depth gives a consistent room through the orbit; captions switch realistic and anime.
TAEHV and the real VAE give the same picture, so TAEHV is fine for the control stream. Two steps look as good as four
on these clips. Not done: the MLX twin with real weights (needs the Mac), 8-bit weights, the live server path.
The Edge student on the same A100: 65 to 68 fps eager at every size, 108 to 156 fps compiled.

## Findings worth keeping

1. A one-frame-group-at-a-time teacher is poor even at 20 guided steps. The teacher must look ahead (3 groups,
   exact context). The student stays causal.
2. The student's look is capped by the teacher's. A long description of the scene pulls the teacher to a photographic
   look; a short generic sentence lets the style words act. Even then the teacher's style is strongest in the first
   second and fades, so the student has one "animated" look and the prompt only nudges it.
3. Train at 640 × 352, not 448 × 256: faces have enough tokens, and the adapter carries over to other sizes.
4. For SD-Turbo, fixed noise does most of the work (22.8 → 3.8); the memory does the rest (→ 2.9 by default, 2.5 in every layer at 5.3 fps instead of 6.0). Fresh noise
   changes the person's identity every frame. More passes per frame add style and cost steadiness.
5. A depth render over a camera's full near-to-far range is almost black; the ControlNet then invents a layout.
   `world.js` uses a tight range for the depth pass and the engines stretch supplied depth to the full range.
6. Pruning to 16 layers is 1.5× faster and visibly worse on faces. 320 × 192 is too small for faces.

## Next, in order

1. On the Mac: run the launchers and `mac/Benchmark.command`; record what breaks.
2. The Nano benchmark above.
3. The feature bank inside Diffusion Studio's Core ML graphs.
4. A student with a distribution-matching or adversarial loss for 2 to 4 steps.

## Rules that applied

* Colab: every VM has a hard cap and an idle release (`cloud/vm_guard.sh`); jobs run detached; stop only your own VM
  by name; never print a token; report compute units each turn (about US$0.10 a unit); no large files to Drive.
  Balance after round two: 276.47 units (round two used 5.26, round one 4.01); round three used 0.73 (balance 275.74).
* Downloads on the Mac go to `~/devlocal/models/<org>/<repo>`; ask before anything over 30 GB or gated.
* Develop on `claude/zen-clarke-ft82zf`; `main` serves GitHub Pages and may be fast-forwarded.
