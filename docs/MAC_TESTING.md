# Testing on the Mac

Nothing in this repository has been run on a Mac yet. This page says what to run, what to expect, and what to send
back. Every speed below is an estimate from arithmetic, not a measurement.

## 1. Get the code

```bash
git clone https://github.com/grassyhilltop/electricsheep ~/devlocal/electricsheep
```

If you already have it:

```bash
git -C ~/devlocal/electricsheep pull
```

If a `.venv` folder from an earlier try is in the repository, delete it once so the launchers rebuild it with the
current packages.

## 2. SD-Turbo first (models you already have)

Double-click `mac/Electric-Sheep-SD.command`. It builds `.venv` on the first run, uses Diffusion Studio's Hugging Face
cache at `~/devlocal/models/coreml/hf_home` if it is there (otherwise it downloads about 4.5 GB), and opens
`http://127.0.0.1:8790`. The page connects by itself. Under **2. Source** press **Start**.

Read the line under the pictures:

`12.3 fps on screen · model 13.1 fps (76 ms per pass: encode 14, denoise 52, cache 0, decode 10) · camera to screen 0.2 s`

* **model fps** is the number that matters. "encode" includes the depth estimate, "denoise" is UNet + ControlNet.
* Expected at 512 × 512, one pass per frame: **10 to 15 fps** (PyTorch on the Mac GPU). Diffusion Studio's Core ML
  build of the same networks does about 18; this path has no Core ML.
* Try under **3. Look**: untick **Memory**, untick **Same noise every frame**, change the style, type `red++ hair`
  in the Scene box. Memory off should be about 5% faster and less steady.

If it stops with an error, the terminal window shows it. The most likely kinds: a missing Python (needs 3.10 to
3.12), an operation the Mac GPU does not support (the launcher already sets `PYTORCH_ENABLE_MPS_FALLBACK=1`), or a
model download.

## 3. Cosmos student

Double-click `mac/Electric-Sheep.command`. First run: asks, then downloads 6.8 GB to
`~/devlocal/models/nvidia/Cosmos3-Edge`. It runs on MLX at 640 × 352, one transformer pass per 4 frames.

* Expected: the model should be faster than the camera, so the page should show about **30 fps** with the note
  "the camera rate is the limit". My estimate for the model alone is 40 to 75 fps at 640 × 352 and 35 to 80 at
  832 × 480; that range is wide because nobody has measured MLX on this model on an M5.
* Change **Size** in the page to compare. `QUANT=8` in front of the launcher uses 8-bit weights.

## 4. The benchmark (the numbers to send back)

Double-click `mac/Benchmark.command` after step 3 (it needs the Cosmos weights), and answer `y` when it asks about
SD-Turbo. It needs no camera. It prints a table and writes `results/mac_bench.json` and small clips
`results/mac_bench_*.mp4`. That JSON file is the one thing to send back: it has the chip, the versions and every
timing (16-, 8- and 4-bit weights, three sizes, SD-Turbo with and without memory).

## 5. The 3D scene

In the studio, under **2. Source**, choose **Input: 3D scene** and pick a scene, then **Start**.

* With SD-Turbo the page sends the scene's exact depth beside the colour picture, and the model paints from the
  depth and the prompt. Set **View** to "Output large with insets" (key `L`) and tick **depth map** and **3D scene**
  to see what the model is given.
* With the camera as input, the slider **Blend 3D scene into the camera** mixes the two.
* **4. Sound**: choose Microphone (or BlackHole for system audio) and press **Listen**; the abstract scenes (Orbs,
  Tunnel, Bars, Ribbons, Kaleido) then move with the music. Presets: Calm, Pulse, Wild.
* The scenes alone, without a model: open `docs/world.html?scene=orbs` from the local server, for example
  `http://127.0.0.1:8790/world.html?scene=orbs`.

## 6. The scene agent (talk to change the 3D world)

With Input: 3D scene, a **Scene agent** section appears. Pick a bookmark (keys 1 to 9) or ask for a change.

* No model needed to try it: open "Language model", type `demo` as the address, then type "make this a beach at night".
* With your local Nemotron through Ollama, start the server with the model behind it:

```bash
ollama pull nemotron-3.5-bolt:e2b
```

```bash
cd ~/devlocal/electricsheep && .venv/bin/python -m cosmos_stream.server --engine sd --llm-url http://127.0.0.1:11434 --llm-model nemotron-3.5-bolt:e2b
```

  Then leave the address box empty: the page uses the server's model. Type a request, press **Talk**, or hold `B`.
  On a Colab L4 this model took 4 to 6 seconds per change. The scenes it builds are crude (a few boxes, cones and
  cylinders); the diffusion model paints over them.

## 7. Nano (optional, 30 GB)

`mac/Electric-Sheep-Nano.command` asks before downloading 30 GB. The PyTorch version of this engine works on an A100
(10 fps at 4 steps). The MLX version on the Mac has never run with the real weights; expect 2.5 to 5 fps if it
works. `QUANT=8` halves its memory (about 7 GB instead of 14).

## What to send back

1. `results/mac_bench.json`.
2. The stats line from the studio for SD-Turbo and for the Cosmos student (a screenshot is fine).
3. Any error text from the terminal window, in full.
