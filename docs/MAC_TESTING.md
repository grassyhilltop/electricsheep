# Testing on the Mac

No engine in this repository has run on a Mac yet. The first try on the Mac stopped in the setup step, before any
model loaded (the cause and the fix are in section 2). This page says what to run, what to expect, and what to send
back. Every speed below is an estimate from arithmetic, not a measurement.

The launchers are the `.command` files in `mac/`. Double-click one in Finder, or run it in a terminal.

| Launcher | What it starts |
|---|---|
| `Electric-Sheep-SD.command` | SD-Turbo. Start here. |
| `Electric-Sheep-Agent.command` | SD-Turbo plus the language model, for talking to the 3D scene. |
| `LLM-Server.command` | Only the language model (Ollama, warmed up). |
| `Electric-Sheep-Nano.command` | Cosmos3-Nano-Sim-Transfer on MLX. 30 GB download. |
| `Benchmark.command` | Times SD-Turbo with a recorded clip. No camera, no questions. |
| `Electric-Sheep.command` | Optional. Cosmos3-Edge, which is set aside for now. |

## 1. Get the code

The repository can sit in any folder. A nested name such as `~/devlocal/electricsheep/electricsheep` is fine, and so
is a path with spaces: the launchers find the repository from their own location.

```bash
git clone https://github.com/grassyhilltop/electricsheep
```

If you already have it, in the repository folder:

```bash
git pull
```

You do not need to delete an old `.venv`. The launchers notice it and rebuild it (section 2).

## 2. The Python environment (every launcher does this first)

Every launcher sources `mac/env.zsh`. It makes sure `.venv` in the repository is usable, and prints which Python and
which folder it uses:

`Python 3.12.8 in /Users/you/…/electricsheep/.venv`

What it does:

* **Finds Python 3.11, 3.12 or 3.13.** It looks for `python3.12`, `python3.11`, `python3.13` on the PATH, then in
  Homebrew's folders, the python.org installer's folder, pyenv, and conda's base installation. It runs each one to
  read its version. An active conda environment with an older Python (such as `py310`) is skipped.
* **If there is none:** it uses `uv` if that is installed (`uv venv --python 3.12`), else conda
  (`conda create -p .venv python=3.12`), else it stops and says: `brew install python@3.12`.
* **Decides whether `.venv` is ready.** It is ready only if its Python runs and is 3.11 to 3.13, the file
  `.venv/.electric-sheep-ready` holds the hash of `mac/requirements.txt` as it is now, and the key packages are found.
  That file is written only after a complete install. Anything else is rebuilt from scratch, with one line saying why,
  for example `Rebuilding .venv from scratch: its Python is 3.10, and 3.11 to 3.13 is needed.`
* **Installs with pip's own output visible.** A few hundred MB of downloads and a few minutes, once (an estimate).
  One quiet stretch is normal: "Installing collected packages" at the end.
* **If the install fails or you press Ctrl-C:** it prints pip's last error lines, says where the whole log is
  (`$TMPDIR/electric-sheep-setup.log`), and removes `.venv`. The next start begins clean.

Settings: `ES_PYTHON=/path/to/python3.12` picks the interpreter. `ES_REBUILD=1` forces a rebuild.

Why the first try failed: the launcher took `python3.10` from the active conda environment, and the current
`diffusers` needs Python 3.11. The half-made `.venv` then counted as "done" for the next launcher. Both are fixed by
the rules above.

**PyTorch on the Mac.** It is needed, and the launchers install it. SD-Turbo and the depth model run in PyTorch on the
Mac GPU. The MLX engines (Nano, Edge) use PyTorch only for the small autoencoder. There is nothing to choose or answer.

`diffusers` now comes from the normal release (0.44.0 or later, which has the Cosmos 3 classes), not from GitHub. So
git is not needed for the install.

## 3. SD-Turbo first

Double-click `mac/Electric-Sheep-SD.command`. It builds `.venv` on the first run, prints the Hugging Face cache it
uses, downloads any of its four models that is not in that cache (about 4.5 GB in all), and opens
`http://127.0.0.1:8790`. The page connects by itself. Under **2. Source** press **Start**.

Read the line under the pictures:

`12.3 fps on screen · model 13.1 fps (76 ms per pass: encode 14, denoise 52, cache 0, decode 10) · camera to screen 0.2 s`

* **model fps** is the number that matters. "encode" includes the depth estimate, "denoise" is UNet + ControlNet.
* Expected at 512 × 512, one pass per frame: **10 to 15 fps** (PyTorch on the Mac GPU). Diffusion Studio's Core ML
  build of the same networks does about 18.
* Try under **3. Look**: untick **Memory**, untick **Same noise every frame**, change the style, type `red++ hair`
  in the Scene box. Memory off should be about 5% faster and less steady.

Settings go in front of the launcher in a terminal: `SIZE=640x384`, `STEPS=2`, `PORT=8791`. `BACKEND=coreml` passes
`--sd-backend=coreml` for the Core ML graphs; it only works once the server has that option (see `docs/COREML.md`).

If it stops with an error, the terminal window shows it. The likely kinds: an operation the Mac GPU does not support
(the launchers already set `PYTORCH_ENABLE_MPS_FALLBACK=1`), a model download, or the port being taken by another
Electric Sheep window (the launcher says so and names the fix).

### Switching speed in the page (the Speed group)

One command starts SD-Turbo; the speed modes are then switched in the page, without a restart:

```bash
mac/Electric-Sheep-SD.command                 # PyTorch on the Mac GPU: memory, every speed option
BACKEND=auto mac/Electric-Sheep-SD.command    # Core ML graphs if they are on this Mac, otherwise PyTorch
mac/Electric-Sheep-SD.command --sd-preset fast   # start in a mode; the page can still change it
```

In the studio, the **Speed** group (below **3. Look**) has:

* **Mode**: Base, Fast, Faster, Fastest. Under it one sentence on what the mode does and what it costs.
* **Key frames**: the model paints every 2nd or 3rd camera frame; the frames between are the last painting moved
  to follow the camera. No frame is skipped.
* **Advanced**: the single options (paint size, inner layers, depth control, repaint only the part that moved,
  memory, control softness), each with its sentence.
* A line with the **frames per second the server counts** for the mode in use, and the figures of the modes you
  tried before in this session. Read the gain from that line.
* **Runs on**: only if this Mac has the Core ML graphs. It switches between PyTorch and Core ML while the stream
  runs. The first switch loads the other backend (expect some seconds; with PyTorch, also a download if its models
  are not in the cache). Both then stay in memory: watch memory on a 16 GB Mac. Core ML has no memory option and
  runs only some of the speed options; the group lists which, per option.

A switch starts the stream afresh (a new first frame); control softness does not. On the Mac GPU there is no
`--compile` (PyTorch's compiler is not used there), so every switch is immediate.
The choice is saved in the browser. When the page next connects it shows that choice but does not send it, so the
server stays in the mode it was started with (`PRESET=...`) until you press Apply.

The sentences in the page quote speeds measured on a Colab T4. **None of this has run on a Mac.** Not known: what
each mode gains on the Mac GPU (the T4's gains came partly from its high per-layer overhead, which a Mac may not
share), whether every option runs on the Mac GPU at all (the code avoids the operations known to fail there, by a
source scan only), and whether the backend switch works with the real graphs. Useful to send back: the Speed
group's line for Base, Fast, Fastest and Fastest with key frames, on each backend, and any error text.

## 4. The scene agent (talk to change the 3D world)

Double-click `mac/Electric-Sheep-Agent.command`. It does three things:

1. **Makes sure the language model is up.** If Ollama is not running, it starts the Ollama app (or `ollama serve` if
   only the command-line tool is installed). It checks that `nemotron-3.5-bolt:e2b` is there. If it is not, it prints
   the one command, `ollama pull nemotron-3.5-bolt:e2b`, and offers to run it (4.1 GB). Then it sends one short
   request so the model is loaded before you need it.
2. **Starts Electric Sheep on SD-Turbo** with `--llm-url http://127.0.0.1:11434 --llm-model nemotron-3.5-bolt:e2b`.
3. **Opens the studio.**

In the studio, under **2. Source**, choose **Input: 3D scene**. A **Scene agent** section appears. Leave its address
box empty: the page uses the server's model. Type a request, press **Talk**, or hold `B`. Bookmarks are on keys 1 to 9.

When you stop Electric Sheep with Ctrl-C, the launcher asks Ollama to unload the model, so its memory is free.
Ollama itself keeps running.

The setup is the one from mantisclaw: Ollama on port 11434, thinking off, an 8192-token context, the model kept
loaded while in use. mantisclaw measured that Ollama's defaults were already the fast ones, so no speed settings are
added.

Settings:

* `ENGINE=nano` uses Nano instead of SD-Turbo. `ENGINE=edge` uses Cosmos3-Edge.
* `LLM_MODEL=nemotron-3.5-bolt:e4b` uses another Ollama tag.
* `LLM_URL=http://127.0.0.1:8080/v1` uses another server (llama-server, LM Studio). It is checked, not started.
* `LLM_KEEP=1` leaves the model loaded when Electric Sheep stops.
* `SIZE`, `STEPS` and `PORT` work as in section 3.

`mac/LLM-Server.command` does step 1 alone. Use it when you want the model running for something else, or to check
that Ollama and the model are in order. It needs no Python environment.

Without any model: in the Scene agent section open "Language model", type `demo` as the address, then type "make this
a beach at night".

On a Colab L4 this model took 4 to 6 seconds per change. Its speed on the Mac has not been measured. The scenes it
builds are crude (a few boxes, cones and cylinders); the diffusion model paints over them.

## 5. The benchmark (the numbers to send back)

Double-click `mac/Benchmark.command`. It asks nothing and needs no camera. It times SD-Turbo (512 × 512 with and
without memory, two passes, and 640 × 384), prints a table, and writes `results/mac_bench.json` and small clips
`results/mac_bench_*.mp4`. That JSON file is the one thing to send back: it has the chip, the versions and every
timing.

If the Cosmos3-Edge weights are already on the Mac, it times those too, after SD-Turbo (16-, 8- and 4-bit weights,
three sizes). It never downloads them. `EDGE=0` skips them. Nano is not in the benchmark: read its numbers from the
line under the pictures.

## 6. The 3D scene

In the studio, under **2. Source**, choose **Input: 3D scene** and pick a scene, then **Start**.

* With SD-Turbo the page sends the scene's exact depth beside the colour picture, and the model paints from the
  depth and the prompt. Set **View** to "Output large with insets" (key `L`) and tick **depth map** and **3D scene**
  to see what the model is given.
* With the camera as input, the slider **Blend 3D scene into the camera** mixes the two.
* **4. Sound**: choose Microphone (or BlackHole for system audio) and press **Listen**; the abstract scenes (Orbs,
  Tunnel, Bars, Ribbons, Kaleido) then move with the music. Presets: Calm, Pulse, Wild.
* The scenes alone, without a model: open `http://127.0.0.1:8790/world.html?scene=orbs` while a launcher is running.

## 7. Nano (30 GB)

`mac/Electric-Sheep-Nano.command` asks before downloading 30 GB. The PyTorch version of this engine works on an A100
(10 fps at 4 steps). The MLX version on the Mac has never run with the real weights; expect 2.5 to 5 fps if it
works. `QUANT=8` halves its memory (about 7 GB instead of 14). `CONTROL=edge` uses edges instead of depth.

## 8. Cosmos3-Edge (optional, set aside for now)

`mac/Electric-Sheep.command` still works the same way: it asks, then downloads 6.8 GB. It runs on MLX at 640 × 352,
one transformer pass per 4 frames with the student weights. The estimate for the model alone is 40 to 75 fps at
640 × 352; nobody has measured MLX on this model on an M5. Skip it unless you want to compare.

## 9. Where things are stored

| What | Where | Fetched by |
|---|---|---|
| Python packages | `.venv` in the repository (about 1 GB, an estimate) | every launcher except LLM-Server, when needed |
| SD-Turbo, its depth ControlNet, TAESD, Depth Anything V2 Small (about 4.5 GB) | the Hugging Face cache: `~/devlocal/models/coreml/hf_home/hub` if `~/devlocal/models/coreml/hf_home` exists, otherwise `~/.cache/huggingface/hub`. One folder per model, named like `models--stabilityai--sd-turbo`. | the server, when the SD-Turbo engine loads (SD launcher, Agent launcher, Benchmark) |
| Depth Anything V2 Small alone (about 100 MB) | the same cache | the Nano engine with depth as its control |
| Cosmos3-Nano-Sim-Transfer (30 GB) | `~/devlocal/models/nvidia/Cosmos3-Nano-Sim-Transfer` | Nano launcher, after you press `y` |
| Cosmos3-Edge (6.8 GB) | `~/devlocal/models/nvidia/Cosmos3-Edge` | Edge launcher, after you press `y` |
| TAEHV autoencoder (23 MB, from GitHub) | `~/devlocal/models/madebyollin/taehv` | Nano and Edge launchers |
| Nemotron 3.5 Bolt E2B (4.1 GB) | Ollama's own store, `~/.ollama/models` | `ollama pull`, which the Agent and LLM-Server launchers offer |

`MODELS=/some/folder` in front of a launcher replaces `~/devlocal/models` in every row. `HF_HOME=/some/folder` sets
the Hugging Face cache directly. Each launcher prints the cache it uses.

## 10. What was tested, and what was not

Tested on Linux with zsh 5.9, by faking each situation:

* A PATH whose first `python3` is 3.10, as with an active conda `py310`: Python 3.12 was chosen.
* A `.venv` without the ready file; one made from Python 3.10 with no packages; one whose Python is a dead link or
  crashes; a changed `requirements.txt`; a package deleted from it. Each was rebuilt with the right reason printed.
* No usable Python: the uv path, the conda path (with a stand-in for conda), and the two-line message.
* pip failing (a package that does not exist; an index that does not answer) and Ctrl-C during the install: the
  error lines were printed and no `.venv` was left.
* A repository in a nested folder with a space in its path.
* Every launcher end to end with a stand-in for the server: the arguments each one passes were read back.
* The Agent and LLM-Server launchers with a stand-in for `curl` and `ollama`: Ollama not running, model missing,
  model that refuses the "think" field, another server at `/v1`, Ctrl-C followed by the unload.
* The real `mac/requirements.txt` installed through `env.zsh` on Linux (CPU PyTorch), and every engine module
  imported from that environment. For a Mac it was only resolved (Python 3.11, 3.12, 3.13, Apple silicon).

Not tested, because there is no Mac here:

* Any launcher on macOS, in Finder or in Terminal.
* The install on a Mac: its size and its time are estimates.
* Starting the Ollama app with `open -a Ollama`, and a real Ollama answering the warm-up request.
* uv fetching its own Python, and a real `conda create`.
* The engines themselves on the Mac GPU.

## What to send back

1. `results/mac_bench.json`.
2. The stats line from the studio for SD-Turbo, and for Nano if you run it (a screenshot is fine).
3. Any error text from the terminal window, in full. For a setup failure also `$TMPDIR/electric-sheep-setup.log`.
