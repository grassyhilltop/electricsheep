# More than one machine: what helps and what does not

Written 31 Dec 2026. Desk research plus arithmetic on this project's measured numbers. **Nothing here was run.**
"Measured" means measured earlier here (file named) or by the cited source; "expected" is arithmetic. Pages were read
through a summarising fetch: re-read a number at its source before quoting it.

## Short answer

* Splitting **one** model across machines (exo, Petals, llama.cpp RPC) buys **memory**, not speed, when the model
  already fits on one device. All of ours fit.
* What scales a live picture stream is **whole copies or whole stages per GPU inside one machine**. That raises frames
  a second. It does not shorten the delay of a frame.
* Across our 100 to 240 ms link, only splits that cross the link once per frame, the way the frame already travels,
  make sense: the language model on the Mac; decode, upscaling or in-between frames on the viewer.
* One faster GPU is usually cheaper and simpler than two slow ones.

## 1. What the distributed systems do today

| System | What it does, and its published numbers | Fit for us |
|---|---|---|
| **exo** [1] | Finds devices and splits a model across them on MLX, with RDMA over Thunderbolt 5 (macOS 26.2+). README: "up to 1.8x on 2 devices and 3.2x on 4", baseline not stated. Four M3 Ultra Mac Studios: Qwen3 235B went from 19.5 tokens/s on one to 31.9 on four; DeepSeek 671B 21.1 to 32.5. [2][3] | Results are for 235 B to 1 T models that need the memory; none for 2 to 5 B. Linux is **CPU only**, so no Colab GPU. |
| **Petals** [4] | Volunteers each serve some layers of a huge language model. BLOOM-176B on 3 servers: 1.71 steps/s under 5 ms round trip, 1.23 at 100 ms; 12 servers at 100 ms: 0.57. [5] | About a second per token. |
| **llama.cpp RPC** [6] | Layers on other hosts over TCP. On the Mac cluster it got slower with nodes: 20.4 to 15.2 tokens/s. [3] | Slower than one device. |
| **MLX distributed** [7] | MPI, ring (TCP), JACCL (RDMA over Thunderbolt, "necessary for things like tensor parallelism"), NCCL. | Needs two Thunderbolt 5 Macs. |
| **vLLM** [8] | Tensor and pipeline parallel. "If the model fits on a single GPU, distributed inference is probably unnecessary." | Our model fits. |
| **Ray, Dynamo-Triton** | Run copies and route requests; Dynamo-Triton 26.07 also runs one TensorRT model across GPUs (section 4). [9] | Copies are the useful part. |

**The rule.** One stream through one model is a chain: layer 2 waits for layer 1. A cut between devices adds a
transfer and removes no work. It helps a single stream only when the model does not fit, or when each layer is big
enough to split sideways over a microsecond link (NVLink, RDMA); even then exo's best is 1.6x from four machines.
More devices do raise throughput: more streams, or more frames in flight.

## 2. Real-time diffusion on more than one GPU

Measured SD-Turbo stages on a T4 (`results/round6/sd_speed_t4.json`):

| | Encode + depth | UNet + ControlNet | Decode | Total |
|---|---|---|---|---|
| base | 23 ms | 109 ms | 18 ms | 152 ms, 6.6 fps |
| faster + compile | 14 ms | 59 ms | 11 ms | 85 ms, 11.7 fps |

**StreamDiffusionV2** [10] splits the transformer's blocks across GPUs in a ring, puts the VAE on the first and last
GPU, and rebalances blocks at run time. On 4 H100 with NVLink: 42 fps at 480p and 62 fps at 512x512 (1.3 B model, one
step), 58 fps for the 14 B model. On 4 RTX 4090 over PCIe: about 16 and 24 fps. It calls the scaling "near-linear";
the per-GPU-count figures are in charts I could not read. It measured sequence parallelism (Ulysses, ring attention)
at 40 to 120 ms of cross-device delay with no throughput gain.

Expected for us, from the table (untested):

| Option | 2 GPUs | Notes |
|---|---|---|
| **Stages**: UNet + ControlNet on A; encode, depth, decode on B | 9.2 / 16.9 fps (1.4x) | The slowest stage sets the rate; a third GPU adds nothing. |
| **Alternate frames** on two full copies | 13.2 / 23.4 fps (2x); four copies 26 / 47 | See below. |
| **Tiles or regions** | no gain | Attention is global and the picture is 64x64 latents. |

Delay per frame is unchanged in every row.

**Is alternating sound with the feature bank?** Partly. Fixed noise and the pinned anchor are identical on both
copies (send the anchor's features once). The "previous frame" slot is the catch: frame n+1 starts before frame n
finishes on the other card, so each copy sees only frame n-1. That makes two interleaved streams that may shimmer
against each other. Depth, anchor and noise pull them together, so it may not show. **Testable on one GPU today**:
a bank lag option (previous = two frames back), then compare warp error and flicker.

**Transfer cost.** Inside one machine a latent or depth map moves in under a millisecond; ControlNet residuals
(about 15 MB, my estimate) in a millisecond or two. Across the tunnel each crossing is 50 to 120 ms.

**Colab.** One GPU per runtime, one GPU session at a time on this account; Google publishes no limits, and a second
account to get round them is disallowed. [11] Not possible on Colab.

**Rented boxes** (list prices seen 31 Dec 2026, rough; some via third-party listings):

| Box | Per hour |
|---|---|
| 2x / 4x L4, Google Cloud g2-standard-24 / -48 [12] | about $2.00 / $4.00 |
| 4x A10G, AWS g5.12xlarge [12] | $5.67 |
| RTX 4090: RunPod [13] / Vast.ai marketplace [14] | $0.89 / $0.35 to $0.48 each, so 2x $0.70 to $1.80, 4x $1.40 to $3.60 |
| L4 / RTX 5090 / A100 / RTX PRO 6000 / H100 / B200, RunPod [13] | $0.69 / $1.39 / $2.09 / $2.69 / $2.89 / $8.99 |

One RTX 4090 costs less than two L4s and should beat them on fps and delay, because a faster card shortens every
stage. We have no 4090 measurement.

## 3. Mac + NVIDIA across the link

Measured through the tunnel: 94 ms link, 0.26 s camera to screen, 9 fps on a T4 (`results/round6/summary.json`).

| Split | Verdict and arithmetic |
|---|---|
| **Language model on the Mac** | Do it; already supported (the agent takes a local address). The T4 stops sharing its GPU with Ollama and requests skip the tunnel. Untested on the Mac. |
| **Exact depth from the 3D scene** | Already done: the page sends colour and depth side by side. |
| **Camera depth on the Mac or in WebGPU** | Small. Halving depth runs saved 3.7 ms a frame, so depth is about 7 of 152 ms: 5% at most. A WebGPU demo exists, with no published frame rate. [15] The server still needs the colour frame while strength is under 1. |
| **Decode on the viewer** (send the latent, run TAESD in WebGPU) | Removes decode and server JPEG: 152 to about 132 ms, 85 to about 73 ms (1.15x). Untested. |
| **Render small, upscale on the viewer** | Measured on the T4: 384 px gives 8.7 fps against 6.6 (1.3x). The browser already stretches the picture for free. A small WebGPU sharpening network exists [16], with no published frame times; it sharpens edges and adds no detail. Delay unchanged. |
| **In-between frames on the Mac** | Interpolation shows 18 fps from 9 but waits for the next frame: about +110 ms. For the 3D scene, borrow re-projection from VR headsets: the page knows camera pose and depth, so it can warp the last painted frame to the current pose at 60 fps with no wait. That hides the delay for camera moves, not for moving objects. Untested. |
| **UNet or tower layers across the link** | No. One cut adds 100 to 240 ms to an 85 to 152 ms frame. Petals lost a quarter to a half of its rate at 100 ms. [5] |

## 4. Nano on two or four GPUs

Measured on one A100 at 832x480 (`results/round3/nano_world_a100.json`): 4 steps, 394 ms per 4 frames, 10.2 fps (6
passes of about 62 ms plus 21 ms of encode and decode); 2 steps, 272 ms, 14.7 fps. 30 fps needs 133 ms.

* **NVIDIA's numbers for Cosmos 3 Nano across GPUs** [9] (Ulysses context parallelism, Dynamo-Triton 26.07; 720p,
  189 frames, 35 steps, 44,160 video tokens; GPU not named): 156.6 s on one, 88.0 s on two (1.78x), 53.1 s on
  four (2.95x), 34.2 s on eight (4.58x). Output drifts from the one-GPU result (PSNR 19 to 21 dB).
* **Why that does not carry over.** Each pass does 108 exchanges between GPUs. Ours handles a few thousand tokens
  in 62 ms, not 44,160, and each exchange has a fixed cost (0.2 to 0.4 ms measured on B200s at large sizes [17]).
  Expected: well under 1.8x on two GPUs, possibly nothing. Untested.
* **Splitting passes of consecutive latents.** Latent t+1 needs the finished latent t. Only the control pass,
  encode and decode can run ahead on a second card: 272 to about 188 ms, 21 fps (1.45x) at best, less the cost of
  moving keys and values between cards. StreamDiffusionV2's staggered batch does better, but denoises a latent
  against unfinished neighbours; Nano was not trained for that.
* **Cheapest route to 30 fps.** One GPU 2.05x faster than an A100 at 2 steps (2.95x at 4). Candidates with room
  for 15 to 18 GB and FP8 kernels: RTX 5090 ($1.39/h), RTX PRO 6000, H100, B200. Whether a 5090 reaches 2x with
  compile, merged passes and FP8 is **not measured**; NVIDIA's stock figure is 8.3 fps on an RTX PRO 6000
  (`docs/RESEARCH.md`). The free route: 14.7 fps from the A100 plus in-between frames on the viewer. Frames
  already arrive four at a time, so that wait exists anyway.

## Ranked: what is worth building

1. **Language model on the Mac** while Colab paints. Supported; needs the Mac test. The T4 keeps its whole GPU.
2. **An hour on one RTX 4090 or 5090** with the existing sweeps, both engines. About $1. Tells us if 30 fps is one
   card away.
3. **Re-projection of the last painted frame** in the page for the 3D scene: camera moves at 60 fps, no GPU.
4. **Bank lag test on one GPU.** Half a day. If steady, two copies on a 2-GPU box give 2x fps (13 to 23 on
   T4-class cards) at the same delay.
5. **Viewer-side in-between frames** for Nano (15 shown as 30).
6. **TAESD decode in WebGPU**: about 1.15x, and a new browser dependency.
7. **Stage split on a 2-GPU box**: 1.4x. Only if item 4 fails.

Not worth building: exo, Petals or llama.cpp RPC for our models; any model cut across the tunnel; tiles; tensor or
context parallel for Nano at streaming sizes (revisit only on an NVLink box with NVIDIA's TensorRT path); camera
depth on the Mac (5%); two Colab accounts.

## Sources

1. exo README: https://github.com/exo-explore/exo
2. Jeff Geerling, "1.5 TB of VRAM on Mac Studio - RDMA over Thunderbolt 5" (Dec 2025): https://jeffgeerling.com/blog/2025/15-tb-vram-on-mac-studio-rdma-over-thunderbolt-5
3. AppleInsider on the same tests (per-node figures, read from Geerling's charts): https://appleinsider.com/articles/25/12/20/ai-calculations-on-mac-cluster-gets-a-big-boost-from-new-rdma-support-on-thunderbolt-5
4. Petals README: https://github.com/bigscience-workshop/petals
5. Petals paper, table 3: https://ar5iv.labs.arxiv.org/html/2209.01188
6. llama.cpp RPC README: https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/tools/rpc/README.md
7. MLX distributed: https://ml-explore.github.io/mlx/build/html/usage/distributed.html
8. vLLM parallelism and scaling: https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
9. NVIDIA blog, one TensorRT model across GPUs in Dynamo-Triton 26.07, Cosmos 3 Nano (21 Sep 2026): https://developer.nvidia.com/blog/?p=122739 ; NIM support matrix: https://docs.nvidia.com/nim/cosmos/3.0.0/support-matrix.html
10. StreamDiffusionV2: https://arxiv.org/html/2511.07399v2
11. Colab FAQ: https://research.google.com/colaboratory/faq.html
12. Google Cloud: https://cloud.google.com/products/compute/pricing/accelerator-optimized ; AWS g5.12xlarge via https://www.doit.com/compute/spot/us-east-1/g5.12xlarge (third-party listing, seen in a search summary)
13. RunPod pricing, Secure Cloud: https://www.runpod.io/pricing
14. RTX 4090 market medians (seen in search summaries only): https://getdeploying.com/gpus/nvidia-rtx-4090 ; https://flopper.io/pricing/nvidia-geforce-rtx-4090
15. Depth Anything V2 in WebGPU: https://huggingface.co/spaces/Xenova/webgpu-realtime-depth-estimation
16. Anime4K in WebGPU: https://npmjs.com/package/anime4k-webgpu ; WebSR: https://github.com/sb2702/websr
17. TensorRT-LLM, video generation across an NVL72 rack: https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog25_Scaling_Video_Generation_Across_NVL72_Rack_with_TensorRT-LLM.html
