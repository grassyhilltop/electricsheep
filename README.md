# Electric Sheep: Cosmos 3 as a real-time stream

Can NVIDIA's Cosmos video model run live, the way StreamDiffusion runs Stable Diffusion? This repository restructures
**Cosmos3-Edge** (4 B parameters) into a streaming video-to-video engine, measures it, and ships a studio page, a Mac
launcher and a Colab notebook.

**Site, clips and write-up: https://grassyhilltop.github.io/electricsheep/** · [studio](https://grassyhilltop.github.io/electricsheep/docs/studio.html) · [Colab notebook](https://colab.research.google.com/github/grassyhilltop/electricsheep/blob/main/colab/electricsheep_colab.ipynb)

## The answer (24 Dec 2026)

| | |
|---|---|
| Speed | **15 to 35 fps at 832 × 480** and up to 41 fps at 448 × 256 on one Colab L4. The stock pipeline does 1.0 and 2.7 fps. |
| Steadiness | Flicker ratio 1.0 to 1.1 at 480p; output follows the camera (correlation 0.96). |
| Restyling | **Weak at these speeds.** Edge is not distilled: 1 to 4 unguided steps re-render the camera smoothly with a mild look. A strong restyle needs about 20 guided steps (1 fps) or a distilled model. |
| Mac | An MLX engine is included and matches PyTorch numerically. **Its speed on a Mac has not been measured**; `mac/Benchmark.command` does that. |

Numbers trace to `results/` (`showcase_webcam.json`, `baseline_stock.json`, and the sweeps).

| 832 × 480 on an L4, bfloat16 | fps | ms per 4 frames |
|---|---:|---:|
| Stock diffusers pipeline, 20 steps, guidance 6 | 1.0 | |
| Stream, 4 steps, guided, context re-run each step | 2.2 | 1824 |
| Stream, 4 steps, context re-run each step | 4.7 | 854 |
| Stream, 4 steps, rolling KV cache | 15.5 | 259 |
| Stream, 2 steps | 24.6 | 162 |
| Stream, 1 step | 35.2 | 114 |

## Run it

**Mac (Apple Silicon).** Clone, then double-click `mac/Electric-Sheep.command`. The first run builds `.venv` and, after
asking, downloads 6.8 GB of weights (not gated) to `~/devlocal/models/nvidia/Cosmos3-Edge`; it then opens the studio at
http://127.0.0.1:8790. `ENGINE=torch` in front switches from MLX to PyTorch on MPS. `mac/Benchmark.command` times five
settings on the demo clip and writes `results/mac_bench.json`. This path is verified on Linux, not yet on a Mac.

**Colab.** Open `colab/electricsheep_colab.ipynb`, pick a GPU runtime, run all, click the printed link. It opens the
studio page connected to that GPU through a Cloudflare tunnel. The token rides after the `#` of the link and is only
ever sent inside the WebSocket.

**Anywhere with the weights.**

```bash
python -m cosmos_stream.server --model <Cosmos3-Edge dir> --taehv <taehv dir>   # --engine mlx | torch | mock
```

```bash
python bench/stream_bench.py --video clip.mp4 --out out --sweep bench/sweeps/showcase.json
```

## How it works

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

* StreamDiffusion's "self-negative" residual guidance: unstable here, the error feeds back through the history.
* Reusing the last denoising step's keys as the cache: 17% faster, speckled textures.
* Carrying 90 to 100% of the previous output forward to hold the style: faces ghost.
* Noise levels of 0.8 and above: the camera's structure is gone and few steps cannot rebuild it.
* Guidance on every frame at 4 to 8 steps: half the speed, little gain, smearing on faces.

## Next

1. Run `mac/Benchmark.command` on the M5 Max: the one missing measurement.
2. Distil Edge into a causal 4-step model. NVIDIA's recipe for Nano (Cosmos3-Nano-Sim-Transfer) is public in
   `nvidia/cosmos-framework`; that is what would restore prompt-driven style at these speeds.
3. Condition on edges or depth (which Diffusion Studio already computes) instead of noised pixels.

## Layout

| Path | What |
|---|---|
| `cosmos_stream/engine.py`, `mlx_engine.py` | the stream engine in PyTorch (CUDA, MPS, CPU) and MLX |
| `cosmos_stream/server.py`, `docs/studio.html` | WebSocket server and the studio page (also on GitHub Pages) |
| `mac/` | double-click launcher, benchmark, requirements |
| `colab/`, `cloud/` | the notebook; scripts to run a guarded Colab VM from an agent (`cloud/cx.sh`) |
| `bench/`, `tests/`, `results/` | benchmarks and sweeps, parity test, every measured number |

## Notes

* **Diffusion Studio** (SD-Turbo with depth and canny ControlNets on Core ML) lives in the private repository
  `grassyhilltop/tiny-cua`, branch `rlvr-transfer-eval`, under `demo/fast-eyes/dev/research/diffusion/live/`.
* Colab runs follow `tiny-cua/docs/COLAB.md`: every VM has a hard cap and an idle release, tokens are never printed.
  This work used 4.0 compute units (about US$0.40).
* Weights: Cosmos3-Edge is under OpenMDW 1.1; TAEHV is MIT. No weights are stored here. The demo clip in
  `docs/media/` was generated with Cosmos3-Edge.
