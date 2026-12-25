# Hand-off: where Electric Sheep stands

Updated 25 Dec 2026, about 2:40 am US Eastern, after round three. Read this first; `docs/index.html` is the public
write-up, `docs/RESEARCH.md` the sourced notes, `results/` every measured number (`results/round2/README.md` maps the files).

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
| `nano`, `nano-mlx`: Cosmos3-Nano-Sim-Transfer | `cosmos_stream/transfer_engine.py`, `mlx_transfer.py` | written from NVIDIA's code (`docs/NANO_SIM_TRANSFER_SPEC.md`), mechanics tested on a small random model; **never run with the real weights** |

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
* Whether the Nano engine produces a picture with real weights. Open points: depth normalisation, whether TAEHV
  latents are close enough to Wan VAE latents for the control stream (`--wan-vae` in the benchmark isolates this),
  which prompt duration to state.
* Student speed on an L4 or A100 with `--compile`.

## Blocked: the Nano benchmark

Colab returned HTTP 503 for A100 and L4 on every attempt on 25 Dec (last tried 06:30 to 06:42 UTC), and the account
runs one GPU session at a time. Nano does not fit a T4 (14 GB generation tower, 15 GB text tower). When a GPU with
24 GB or more is available:

```bash
export ESHEEP_VM=esnano CAP_MIN=100 IDLE_MIN=25 SETUP_MODEL=nano
cloud/cx.sh new A100            # or L4; then wait for /content/SETUP_DONE (30 GB download)
cloud/cx.sh sync                # ships the code and bench/clips to /content/es
cloud/cx.sh bg nano 'cd /content/es; M=/content/models; python3 bench/transfer_bench.py --model $M/Cosmos3-Nano-Sim-Transfer --taehv $M/taehv --video bench/clips/webcam_person.mp4 --out /content/out/nano_webcam --sweep bench/sweeps/transfer_webcam.json --wan-vae; python3 bench/transfer_bench.py --model $M/Cosmos3-Nano-Sim-Transfer --taehv $M/taehv --video bench/clips/world_rgb.mp4 --depth-video bench/clips/world_depth.mp4 --frames 97 --out /content/out/nano_world --sweep bench/sweeps/transfer_world.json'
```

The clips are in `bench/clips/`. If the picture is wrong with TAEHV and right with `--wan-vae`,
the control stream needs the real VAE encoder; if both are wrong, compare one latent against NVIDIA's
`cosmos-framework` before changing anything else. Stop the VM by name when done and report the units.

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
