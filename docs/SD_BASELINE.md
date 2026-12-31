# Is 6.4 fps on a T4 a sane baseline for the SD-Turbo engine?

Written 31 Dec 2026. Nothing new was measured for this note: there was no GPU. It compares our T4 numbers
(`results/round6/sd_speed_t4.json`, `results/round7/sd_speed2_t4.json`) with published ones, reads the engine for
waste, and adds a script that times each part alone (`bench/sd_sanity.py`, not yet run on a GPU).

## The short answer

**Yes, 6.4 fps is about what a T4 gives for this pipeline. The base is not broken. It is also not tuned: about
20% is free, and TensorRT might add 20 to 50% more.**

* StreamDiffusion's 91 to 94 fps is an **RTX 4090 with TensorRT, no ControlNet, no depth estimate**. The same
  paper gives 21.3 ms (47 fps) on that card **without** TensorRT [1].
* A T4 runs a Stable Diffusion UNet about **5.9 times slower** than an RTX 4090 in plain PyTorch fp16 [3].
* 21.3 ms x 5.9 = 126 ms. So StreamDiffusion itself, without TensorRT, would do about **8 fps on a T4**. Add our
  ControlNet (about 22 ms) and depth estimate (about 7 ms; both from round 6, where running each on every other
  frame saved half of it): 155 ms, 6.4 fps. **We measure 156 ms, 6.4 fps.**
* The Mac figure fits too. The M5 Max notes quoted in `docs/COREML.md` give UNet 36.7 ms + ControlNet 14.7 ms on
  MPS. The T4 takes 109 ms for the same two. The M5 Max GPU is about twice a T4. 20 fps there and 6 here is
  hardware, not a mistake.
* TensorRT is not the main reason. Published gains over plain PyTorch are 1.8 to 2.0 times on RTX 40 cards
  [1][4]; `torch.compile` already gave us 1.19 to 1.24 times. On the T4 the gain is unmeasured. With it the base
  would be about 8 to 10 fps, not 90.

What is wrong with the base, found by reading the code (section 4): `channels_last` is off by default (measured
worth about 20%, same picture), `cudnn.benchmark` is never set (unmeasured), and the cost of the feature bank has
never been measured alone.

## 1. What the 90 fps is

From the paper (arXiv 2312.12491v2 [1]) and the repository [2]:

| | |
|---|---|
| GPU | RTX 4090, Core i9-13900K, Ubuntu 22.04 |
| Model | SD-Turbo, 1 denoising step. (LCM-LoRA at 4 steps: 37 fps) |
| Acceleration | TensorRT engines for UNet and autoencoder |
| Autoencoder | TAESD |
| ControlNet | none. The paper and README do not mention ControlNet |
| Depth estimate | none |
| Size | the paper's tables do not state it; the README's examples use 512 x 512 |
| Headline | abstract: "up to 91.07 fps" img2img. README: 106.2 fps txt2img, 93.9 fps img2img |
| Stream batch | batches the *steps* of several frames. At 1 step there is nothing to batch |
| Similarity filter | skips the model when the frame barely changed. It lowers GPU load on still input. It does not make a pass faster. Our `skip_similar` is the same idea |

The paper's Table 1, ms per image, img2img, average of 100 images [1]:

| steps | with TensorRT | without TensorRT | diffusers AutoPipeline |
|---|---|---|---|
| 1 | 10.65 (94 fps) | 21.34 (47 fps) | 634 |
| 2 | 16.74 | 30.61 | 653 |
| 4 | 26.93 | 48.15 | 695 |

So on the paper's own numbers TensorRT is worth 2.0 times, and the famous "59 times faster" is against a slow
reference pipeline, not against a tuned PyTorch loop. Which GPU each row was measured on is not stated in the
table; the set-up section lists the 4090 and a 3060, and the 3060 appears only in the power test.

Other cards, same kind of pipeline (SD-Turbo, 512 x 512, batch 1, prebuilt engines, no ControlNet), from a
third-party TouchDesigner wrapper [5]: 4090 55 to 60 fps, 4080 47, 3090 30 to 32, **3060 12 GB 16 fps**. That
includes the host application, so it is lower than the paper.

**With ControlNet:** I found no published fps for StreamDiffusion with a depth ControlNet. Searched: the paper, the
README, two wrapper projects. One wrapper's 2024 changelog says its ControlNet path did not support TensorRT then
[6]. The cost of a ControlNet in general is published: see the next section.

## 2. How slow is a T4

Hugging Face's PyTorch 2.0 table [3]: SD 1.5, 512 x 512, fp16, batch 1 with guidance (so the UNet sees batch 2),
iterations per second. I converted to ms.

| GPU | plain PyTorch it/s | ms per step | times the T4 | compiled (`reduce-overhead`) it/s | ms | with ControlNet, plain it/s | ms |
|---|---|---|---|---|---|---|---|
| T4 | 6.9 | 145 | 1.0 | 7.3 | 137 | 4.89 | 204 |
| V100 | 18.99 | 53 | 2.8 | 20.95 | 48 | 13.48 | 74 |
| RTX 3090 | 22.56 | 44 | 3.3 | 23.84 | 42 | 16.03 | 62 |
| A100 | 21.66 | 46 | 3.1 | 44.03 | 23 | 15.02 | 67 |
| RTX 4090 | 40.5 | 24.7 | 5.9 | 44.65 | 22 | 29.27 | 34 |

What this says:

* **T4 to 4090 is 5.9 times** in plain PyTorch.
* **A ControlNet adds 38 to 44% to a UNet step** on every card (204 / 145 on the T4). It is the UNet's encoder
  half plus the mid block, run a second time.
* **Compiling gives a T4 only 6%** at batch 2, and an A100 100%. The T4 is limited by its arithmetic; the A100
  in plain PyTorch waits for Python.

Those figures are batch 2. We run batch 1 (no guidance). On our T4 runs a 384 px stream has 56% of the pixels of a
512 px one and took 77% of the UNet + ControlNet time (84 against 109 ms). So about half the time does not shrink
with the amount of data, and batch 1 costs about two thirds of batch 2, not half. Two thirds of 204 ms is
**about 134 ms expected** for UNet + ControlNet at batch 1. **We measure 109 to 112 ms.** That is on the fast side
of the published figure, with a newer PyTorch and SD 2.1 in place of SD 1.5 (the two UNets are close to the same
size; I did not find a table for SD 2.1 on a T4).

Other ratios used below:

* **L4**: 1.8 times the T4, from this project's own earlier run (`docs/SD_SPEED.md` section 1; I found no result
  file for it in `results/`).
* **RTX 3060 12 GB**: 16 fps against 55 to 60 on a 4090 in [5], so a 4090 is about 3.6 times a 3060, and a 3060 is
  about 5.9 / 3.6 = **1.6 times a T4**. Two sources chained: rough.
* **M5 Max**: measured by the owner's earlier project and quoted in `docs/COREML.md`: on MPS, TAESD 4.4 +
  ControlNet 14.7 + UNet 36.7 + TAESD 4.6 = 59.1 ms. One fused Core ML graph with TAESD: 44.4 ms.

The T4 is a 2018 card that draws 70 W. I did not look up a FLOPS figure for it.

**Published SD-Turbo fps on a T4:** none found. The nearest: an ONNX Runtime model card with 38.2 ms for one
512 px SD-Turbo step on an A100, static shapes and CUDA graphs [7] (figure from a search summary; I did not open
the card).

**Depth Anything V2 Small:** 60 ms on a V100 in the paper's teaser figure and 40.1 ms on an L4 in Roboflow's
table (both from search summaries; resolution not given, the model's default is 518 px) [8][9]. Ours runs at
364 px (half the tokens) in fp16, and encode + depth together take 23 ms on the T4. That is better than the
published figures, not worse.

## 3. Our frame against that

Measured, T4, 512 x 512, fp16, one pass (round 6 and 7):

| part | ms | expected from published numbers |
|---|---|---|
| TAESD encode + depth estimate | 23 | depth alone 40 to 60 ms in the published tables at a larger input; ours is cheaper |
| UNet + ControlNet | 109 to 112 | about 134 (section 2) |
| TAESD decode | 18 | no T4 figure found |
| whole frame | 152 to 156 (6.4 to 6.6 fps) | StreamDiffusion without TensorRT, scaled to a T4: 126; plus ControlNet 22 and depth 7 (round 6: `control_every2`, `depth_every2`): 155 |

One caveat on our own numbers. In the round 7 run the same base configuration was timed five times: 6.44, 6.07,
5.97, 5.90, 5.86 fps. The card got 9% slower over the run (heat or a power limit is my guess; not checked).
Comparisons between entries far apart in that file carry that error. `bench/sd_sanity.py` repeats its first row at
the end to show it.

### The same pipeline on other hardware (estimates)

Base settings: ControlNet and depth every frame, bank on, plain PyTorch unless said. Arithmetic: 156 ms divided by
the ratio in section 2.

| hardware | ratio to T4 | ms per frame | fps | status |
|---|---|---|---|---|
| T4 | 1 | 156 | 6.4 | **measured** |
| RTX 3060 12 GB | 1.6 | about 98 | about 10 | estimate, two sources chained |
| L4 | 1.8 | about 87 | about 12 | ratio measured earlier in this project; no file |
| A100, plain | 3.1 | about 50 | about 20 | estimate. Plain PyTorch on an A100 waits for the CPU, so the host matters |
| A100, compiled with CUDA graphs | 6.0 | about 26 | about 38 | estimate from [3]'s compiled column. Our `reduce-overhead` path has never run |
| RTX 4090, plain | 5.9 | about 26 | about 38 | estimate. Cross-check: StreamDiffusion's 21.3 ms + ControlNet 4 to 5 + depth 2 to 3 = 28 to 29 ms, 35 fps |
| RTX 4090, TensorRT | | about 17 | about 55 to 60 | estimate: StreamDiffusion's 10.65 ms + ControlNet 4 + depth 2 to 3. Not 90: the ControlNet and depth are extra work |
| M5 Max, PyTorch MPS | | 59 + depth | about 14 to 17 | measured by the earlier project with its own loop (`docs/COREML.md`), not with this engine |
| M5 Max, fused Core ML | | 44 + depth | about 16 to 22 | same source. Our `sd_coreml.py` backend has never run on a Mac |

The fast presets multiply these. On the T4 `fastest` + compile measured 3.4 times base (21.5 fps). Whether the same
factor holds on a faster card is unknown: those presets remove arithmetic, and faster cards are more limited by
Python overhead than the T4.

## 4. Does the engine waste time? (read of `cosmos_stream/sd_engine.py` and `bench/sd_bench.py`)

Line numbers are of the working tree on 31 Dec and will move; another change to the engine was in progress.

Fine:

* **fp16 everywhere on CUDA.** UNet, text encoder, TAESD, ControlNet load with `torch_dtype=float16`
  (`SDTurboStream.__init__`, about line 533 to 546). The depth network too (`depth.py:19`), on the GPU.
* **Fused attention.** Self-attention goes through `F.scaled_dot_product_attention` (lines 408 and 454);
  cross-attention keeps diffusers' stock processor, which uses the same call. No xformers needed. By default no mask
  is passed, so nothing forces the slow path. PyTorch cannot report which kernel ran; the sanity script times fused
  against written-out attention to show it.
* **One pass, batch 1, no guidance.** `steps = 1` (line 63); the ControlNet and the UNet each run once on one
  latent (about lines 1087 to 1097).
* **Prompt embedding cached** (`set_prompt`, `PromptEncoder` cache, line 488). No text-encoder pass per frame.
* **TAESD for encode and decode**, not the full VAE (line 545).
* **Timing is honest.** `_sync()` before every clock read (lines 1061, 1074, 1106, 1119, 1283, 1321). The bench
  runs one frame, then `warmup()`, then drops the first two calls (`sd_bench.py:78-80, 89`).
* **No JPEG or PIL work in the bench's fps.** Frames are decoded to tensors before the loop (`sd_bench.py:75`);
  the copy of the output to the CPU is outside the timed call (`sd_bench.py:87`). The server's JPEG work is a
  separate cost and is not in these numbers. I did not review `server.py`.
* **Depth network** runs at 364 px, fp16, on the GPU, once per frame.

Defects and doubts, largest first:

1. **`channels_last` is off by default** (`SDConfig.channels_last = False`, line 87; applied in `_prepare`, line
   837). Preset `fast` is `channels_last` + `bank_kv` + `skip_similar`. In round 7 it took UNet + ControlNet from
   112 to 89 ms and decode from 18.4 to 14.7 ms, with 0 skipped frames, and `bank_kv` with pooling measured no gain
   by itself (112.2 ms). So nearly all of it is the memory layout: **about 20% for the same picture.** The base
   should have it on for CUDA. `channels_last` was never timed alone; the sanity script does.
2. **`torch.backends.cudnn.benchmark` is never set** anywhere in the repository. Shapes are fixed, so it is safe.
   Gain unknown; often a few percent for convolution-heavy nets. The sanity script times it.
3. **The feature bank's cost has never been measured.** In the base path every self-attention layer with at most
   1,024 tokens attends to three frames' worth of keys, and projects the two banked frames again on every frame
   (line 402 to 405). There is no `bank="none"` entry in any result file. `bank_kv_pool2` changing nothing suggests
   the cost is small. The sanity script measures it (`engine_no_bank`).
4. **Stage syncs.** Four `synchronize` calls per frame, and two `.item()` calls in the depth code (`depth.py:34`),
   stop the CPU from preparing the next stage while the GPU works. On a T4 the GPU is the limit, so this costs
   little there. On an A100 or 4090 it will matter more. Not measured.
5. **Small per-frame work:** the frame is uploaded as float32 from pageable memory (3 MB, line 1303); the
   timestep tensor is rebuilt every frame (line 1087). Together well under 1 ms. They fall in the "total" but in
   no stage, which is why the stages sum to 150 ms and the total is 152 to 156.
6. **Compile mode.** Only `default` has run. `reduce-overhead` (CUDA graphs) is the mode the Hugging Face table
   used [3]. Untested here.

None of these explains a factor of ten. Items 1 and 2 are worth fixing before any more presets are compared.
I did not change the engine.

## 5. TensorRT: what it gives

Published:

| source | card | plain PyTorch | `torch.compile` | TensorRT | TensorRT over plain | over compile |
|---|---|---|---|---|---|---|
| StreamDiffusion Table 1, whole 1-step frame [1] | RTX 4090 | 21.34 ms | | 10.65 ms | 2.0 | |
| stable-fast README, SD 1.5 at 512 px [4] | RTX 4080 | 29.5 it/s | 40.0 it/s | 52.6 it/s (NVIDIA's demo) | 1.8 | 1.3 |
| stable-fast README, first table [4] | not stated | 1897 ms | 1510 ms | 991 ms | 1.9 | 1.5 |

For a T4 I found no published TensorRT figure for an SD UNet.

In this repository TensorRT was measured once, on a different model: one pass of the Cosmos generation tower (a
28-layer transformer) on a T4. Plain 50 to 54 ms, `torch.compile` 27.0 ms, TensorRT 25.5 ms
(`results/round2/tensorrt_fused_attention_t4.json`, `tensorrt_manual_attention_t4.json`). There TensorRT was
about equal to compile (6% better). TensorRT's fused attention layer refused to build on the T4 ("CUDA capability
8.0 or higher"); it worked with attention written out as matmul and softmax. **TensorRT on the SD UNet has never
been measured here.** The engine has a `compile="backend:torch_tensorrt"` path that has never run.

Expected on a T4, my estimate: 1.3 to 1.9 times on UNet + ControlNet, so 109 ms becomes 57 to 84 ms, and the
frame 105 to 130 ms: **8 to 9.5 fps for the base.** `torch.compile` default measured 1.19 to 1.24 times
(6.59 to 8.16 fps in round 6). On the T4 the two may again land close together.

## 6. What would move the base most

| change | factor on the T4 base | cost | status |
|---|---|---|---|
| A faster GPU | L4 1.8, A100 3 to 6, RTX 4090 about 6 | money, availability | L4 ratio measured, others estimated |
| `channels_last` on by default | about 1.2 | none | measured inside preset `fast`, not alone |
| `torch.compile` | 1.19 to 1.24 | 3 to 7 minutes of warm-up on a T4 | measured (round 6) |
| TensorRT for UNet + ControlNet | 1.2 to 1.5 on the frame | a separate environment, a build step, fixed shapes, the bank's inputs must be part of the engine | estimate; never run on the UNet |
| No ControlNet and no depth estimate | about 1.2 (about 29 of 156 ms: ControlNet 22, depth 7) | the picture no longer holds the scene's layout | options exist, picture untried |
| A smaller one-step UNet | 3 to 10 claimed in papers such as SDXS [10] (from memory, not re-read) | a new model, a new look, a new ControlNet | not tried; `docs/SD_SPEED.md` row 10 |

In one sentence: to get from 6 fps to StreamDiffusion's range the lever is the card (6 times) and then TensorRT
(up to 2 times), and the ControlNet plus depth costs about a quarter on top wherever it runs.

## 7. The sanity script

`bench/sd_sanity.py` loads the engine's own models and times, at 512 px, batch 1, fp16, median of 50 after
warm-up, with synchronize: one attention call fused and written out; the bare UNet in both layouts, with
`cudnn.benchmark`, with `torch.compile` default and `reduce-overhead`; the ControlNet alone; UNet + ControlNet;
TAESD encode and decode; the depth network at 364 and 266 px and the whole depth call; the engine's `step()` at
defaults, without the bank, without the ControlNet, without both, with `channels_last`, with preset `fast`, with
`cudnn.benchmark`; the UNet and engine again at the end; and the UNet through TensorRT if it imports. It writes a
JSON file and a text table, with GPU name, versions and which attention kernels are allowed.

```
python bench/sd_sanity.py --out results/sd_sanity_t4.json
bash bench/trt_env.sh && /content/trtenv/bin/python bench/sd_sanity.py --only unet,trt --out results/sd_sanity_t4_trt.json
```

What to read: `unet` should be near 75 to 90 ms and `controlnet` 22 to 35 ms on a T4 if section 2 is right;
`unet_channels_last` should show the 20%; `engine_default` minus the sum of its parts should be a few ms;
`engine_no_bank` gives the bank's cost; `unet_tensorrt` against `unet_compile_default` settles section 5.

Tested: syntax, and `--dry` on a CPU with the tests' tiny random models (every row ran; TensorRT skipped). Not
tested: anything on a GPU, fp16, real weights, CUDA graphs, and both TensorRT routes. The ONNX route is written
from the TensorRT 10 API and may need changes.

## Sources

* [1] StreamDiffusion paper, v2, Table 1 and set-up: https://arxiv.org/html/2312.12491v2 (abstract: https://arxiv.org/abs/2312.12491)
* [2] StreamDiffusion repository, README table: https://github.com/cumulo-autumn/StreamDiffusion
* [3] Hugging Face diffusers, "Torch 2.0" benchmark table (SD 1.5, fp16, T4, V100, 3090, A100, 4090): https://huggingface.co/docs/diffusers/v0.21.0/en/optimization/torch2.0
* [4] stable-fast README, comparison tables: https://github.com/chengzeyi/stable-fast
* [5] TouchDiffusion README, fps by card: https://github.com/olegchomp/TouchDiffusion
* [6] StreamDiffusionTD changelog (search summary only): https://www.patreon.com/dotsimulate/posts/streamdiffusiont-104339324
* [7] ONNX Runtime SD-Turbo model card (search summary only): https://huggingface.co/onnxruntime/sd-turbo ; blog: https://huggingface.co/blog/sdxl_ort_inference
* [8] Depth Anything V2 paper (latency in a figure; search summary only): https://arxiv.org/abs/2406.09414
* [9] Roboflow, Depth Anything V2 latency on an L4 (search summary only): https://docs.roboflow.com/models/supported-models/depth-anything-v2
* [10] SDXS, a small one-step model (from memory, not re-read): https://arxiv.org/abs/2403.16627
