# Hand-off: where Electric Sheep stands

Written 25 Dec 2026, about 1 am US Eastern, during round two. Read this first; `docs/index.html` is the public
write-up, `docs/RESEARCH.md` the sourced notes, `results/` every measured number.

## What was asked

Round one: can a Cosmos 3 model restyle a webcam in real time on a Mac, using StreamDiffusion's tricks. Round two
(the owner's words): distil Edge, "FPS is king", tailor to the chip, then "best balance of FPS, image quality of
styling (its very poor in those screenshots), temporal consistency (so a webcam test or 3d scene streaming test will
work consistently)". The owner will test on an M5 Max (48 GB, macOS 26.4) and asked for simple `.command` launchers.

## What exists

Three engines behind one server (`python -m cosmos_stream.server --engine …`) and one page (`docs/studio.html`):

| Engine | File | State |
|---|---|---|
| `torch`, `mlx`: Cosmos3-Edge stream, with a distilled student adapter | `cosmos_stream/engine.py`, `mlx_engine.py`, `lora.py` | measured on L4 and T4; MLX matches PyTorch; never run on a Mac |
| `sd`: SD-Turbo + depth ControlNet + fixed noise + feature bank | `cosmos_stream/sd_engine.py` | measured on a T4; never run on a Mac (PyTorch MPS path) |
| `nano`, `nano-mlx`: Cosmos3-Nano-Sim-Transfer | `cosmos_stream/transfer_engine.py`, `mlx_transfer.py` | written from NVIDIA's code (`docs/NANO_SIM_TRANSFER_SPEC.md`), mechanics tested on a small random model; **never run with the real weights** |

Sources in the studio: camera, a three.js world (`docs/world.js`, sends exact depth to `sd` and `nano`), a demo clip,
a file. Launchers in `mac/`: `Electric-Sheep.command` (Cosmos student, MLX), `Electric-Sheep-SD.command`,
`Electric-Sheep-Nano.command`, `Benchmark.command`.

## What was measured (T4, half precision, unless said)

* Student (one pass per 4 frames): 67 fps eager and 83 compiled at 448 × 256; 50 at 640 × 352; 28 to 31 at 832 × 480.
  Its 20-step teacher: 1.28 fps. Held-out latent error against the teacher: 0.114 (plain model 0.182).
* SD-Turbo 512²: warp error 22.8 frame by frame, 3.8 with fixed noise, 2.5 with the bank in every attention layer
  (the camera clip itself: 1.3); 5 to 6 fps on the T4.
* Cosmos student warp error: 2.5 at 832 × 480, 3.0 at 640 × 352.
* One generation-tower pass at 448 × 256: eager 50 to 54 ms, `torch.compile` 27.0, TensorRT 25.5 (manual attention;
  the fused attention layer refuses pre-Ampere GPUs).
* Warp error rewards blur: the plain model's smeared one-pass output scores 2.7. Read it next to the pictures.

## What is not known

* **Any speed on a Mac.** All Mac figures are arithmetic.
* Whether the Nano engine produces a picture with real weights. Open points: depth normalisation, whether TAEHV
  latents are close enough to Wan VAE latents for the control stream, which prompt duration to state.
* Student speed on an L4 or A100 with `--compile`: Colab gave only a T4 on 25 Dec (A100, L4 and G4 returned 503, and
  the account allows one GPU session at a time).

## Findings worth keeping

1. A one-frame-group-at-a-time teacher is poor even at 20 guided steps. The teacher must look ahead (3 groups,
   exact context). The student stays causal.
2. The student's look is capped by the teacher's. At 448 × 256 the teacher's styles were mild, so the first student
   has one mild look and ignores the style prompt. At 640 × 352 the same teacher settings give strong, distinct
   Pixar and anime looks (`bench/sweeps/teacher_ab3.json`); a second student was being trained from that when this
   was written (see "In flight").
3. For SD-Turbo, fixed noise does most of the work (22.8 → 3.8); the feature bank does the rest (→ 2.5). Fresh noise
   changes the person's identity every frame.
4. A depth render over a camera's full near-to-far range is almost black; the ControlNet then invents a layout.
   `world.js` uses a tight range for the depth pass and the engines stretch supplied depth to the full range.
5. Pruning to 16 layers is 1.5× faster and visibly worse on faces. 320 × 192 is too small for faces.

## In flight when this was written

A second student ("v2") on the T4: teacher records at 640 × 352 in three styles (pixar, anime, comic), 3,000
updates, then evaluation into `/content/out/eval_v2` and `/content/out/world_v2`. If `weights/edge_student.safetensors`
is dated after 05:30 UTC on 25 Dec, or the section "Round two, second student" exists in the site, it landed.
Otherwise the first student is what ships.

## Next, in order

1. On the Mac: run the three launchers and `mac/Benchmark.command`; record what breaks.
2. Nano-Sim-Transfer on a 24 GB+ GPU: `python bench/transfer_bench.py` (first real test of that engine).
3. The feature bank inside Diffusion Studio's Core ML graphs.
4. A student with a distribution-matching or adversarial loss for 2 to 4 steps.

## Rules that applied

* Colab: every VM has a hard cap and an idle release (`cloud/vm_guard.sh`); jobs run detached; stop only your own VM
  by name; never print a token; report compute units each turn (about US$0.10 a unit); no large files to Drive.
* Downloads on the Mac go to `~/devlocal/models/<org>/<repo>`; ask before anything over 30 GB or gated.
* Develop on `claude/zen-clarke-ft82zf`; `main` serves GitHub Pages and may be fast-forwarded.
