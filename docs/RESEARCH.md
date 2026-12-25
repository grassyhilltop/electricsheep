# What other real-time systems do, and what was taken from them

Looked up on 25 Dec 2026 for the second round of this project (speed first, then a distilled student). Each line names
its source. † marks a fact seen only in a search snippet of the cited page; "not verified" means no source was found.
The last column of each table says what this repository does with it.

## Streaming video-to-video

| Source | What they do | Here |
|---|---|---|
| [StreamDiffusionV2](https://arxiv.org/html/2511.07399) ([config](https://github.com/chenfengxu714/StreamDiffusionV2/blob/main/configs/wan_causal_dmd_v2v.yaml)) | One latent frame per block, KV cache of 6 with 3 "sink" entries (fast config: 5 and 2), 2 steps at 480p. Sinks are replaced when their similarity to the new chunk drops. A motion-aware noise controller lowers the noise level when the input moves fast. The VAE is about 30% of the time. 42 fps at 480p on 4 H100 for the 1.3 B model. | Same block size. Window cut to 1 pinned + 2 recent. Motion-aware noise added as `motion_noise`. TAEHV for both encode and decode. |
| [StreamV2V](https://arxiv.org/html/2405.15757v3) | A bank of past features in self-attention: no bank 60 ms and warp error 85.2; a queue of 1 frame 70 ms and 76.4; of 4 frames 100 ms and 72.4. One frame of memory buys most of the consistency. | Supports the short window. |
| [StreamDiffusion](https://arxiv.org/abs/2312.12491)† | Stream batch about 1.5x; residual guidance up to 2x over classifier-free guidance; the similarity filter skips near-identical frames. | No guidance in the student. Similarity filter added as `skip_static`. Residual guidance was tried in round one and was unstable here. |
| [MotionStream](https://arxiv.org/html/2511.01266v3) | 1 sink chunk + 1 recent chunk: 16.9 fps and better quality than a 6-chunk window (15.0 fps). Removing the sink destabilises. A tiny VAE takes 16.7 to 29.5 fps. | Short window, sink kept. |
| [Krea Realtime 14B](https://www.krea.ai/blog/krea-realtime-14b) | Context of 3 latent frames; "attention is by far the biggest source of latency"; video-to-video is the easier case. | Short window. |

**The owner's note that "more look-back causes lag" is what these papers measure**: a pinned frame plus one or two
recent ones is both faster and steadier than a long window.

## Distilling to few steps

| Source | What they do | Here |
|---|---|---|
| [NVIDIA Cosmos distillation](https://research.nvidia.com/labs/cosmos-lab/blog/cosmos-simulation-distillation), [recipe](https://nvidia.github.io/cosmos-framework/training_sim_auto.md) | Teacher forcing, then consistency distillation to 4 steps, then self-forcing with distribution matching; about 4,000 updates a stage. The shipped cache is 2 chunks with 1 sink; larger caches were worse. A timestep embedding on clean history caused checkerboard artifacts. | The student trains through its own KV cache with the same short window. Clean history carries no timestep embedding. The loss is plain regression to the teacher (see the limits below), not distribution matching. |
| [Cosmos3-Nano-Sim-Transfer](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer) | The distilled causal Cosmos 3 that exists: 15 B parameters, 4 steps, edge/depth/segmentation/blur control, 14.6 fps at 480p on an H100. | Too large for a Mac in real time; this project distils the 4 B Edge instead. |
| [LongLive](https://arxiv.org/html/2509.22622v2) | LoRA rank 256 nearly matches full fine-tuning (83.1 vs 83.5); rank 32 scores 81.1. 3,000 iterations. | LoRA of rank 32 (attention) and 16 (MLP): small enough to ship in the repository. |
| [Self-Forcing](https://arxiv.org/abs/2506.08009)†, [One-Forcing](https://arxiv.org/abs/2605.23458), [MirageLSD](https://decart.ai/publications/mirage)† | Train on the student's own history; for one step add an adversarial term because distribution matching alone blurs; corrupt the history during training for robustness. | Own-history training and noised history are in. No adversarial term: expect softness. |

## Memory designs

| Source | What they do | Here |
|---|---|---|
| [SAM 2](https://arxiv.org/html/2408.00714) | Memory = the prompted frames + a queue of 6 recent ones; accuracy is flat from 4 to 8 memories while 8 is 7% slower; memories are compressed to 64 channels; prompted frames carry no temporal position. | The pinned keyframe is the "prompted frame". |
| [SAM 3](https://arxiv.org/html/2511.16719), [SAM 3.1](https://raw.githubusercontent.com/facebookresearch/sam3/main/RELEASE_SAM3p1.md) | Keeps only frames where the object is confidently present and re-anchors the tracker from trusted detections. 3.1 shares one memory across many objects (7x at 128 objects). | Re-anchoring is what starting every frame from the camera latent does. Multiplexing does not apply to one stream. |
| [World Labs RTFM](https://worldlabs.ai/blog/rtfm) | Real time on one H100 through "architecture design, model distillation, and inference optimization" (no numbers). Each frame has a pose; nearby posed frames are retrieved so the context stays bounded. | A fixed camera needs no retrieval; noted for a moving camera. Marble: nothing relevant to streaming found. |
| [Genie 3](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/)† | 24 fps at 720p, frame by frame, about a minute of visual memory. Architecture and distillation unpublished. | Nothing to copy. |
| [Dreamer 4](https://arxiv.org/html/2509.24527) | 4 sampling steps by "shortcut forcing"; past frames lightly noised; temporal attention only in every 4th layer. | Lightly noised history is in. Temporal attention in fewer layers is a pruning idea not tried. |
| Google Gemini Robotics / Veo simulators | not verified | |

## Structure control (depth, edges)

* Streaming depth control costs 20 to 30% (22.3 to 17.2 fps on an RTX 5090), plus the depth estimator, and coherence still
  degrades past about 100 frames ([source](https://arxiv.org/html/2602.14381)). MotionStream says a ControlNet-style
  branch roughly doubles the compute and concatenates channels instead.
* No source compares depth/edge conditioning with starting from the noised camera latent for frame-to-frame stability.
* Here the camera latent itself is the structure signal. The route to depth control, if wanted, is to train it into the
  student as extra input channels (the Mac already computes Depth Pro depth), not to add a ControlNet branch.

## Hardware

### NVIDIA
| Fact | Source |
|---|---|
| `torch.compile(mode="reduce-overhead")` records CUDA graphs; shapes must be fixed, each new shape recompiles; outputs must be copied before the next call. | [docs](https://docs.pytorch.org/docs/2.16/generated/torch.compile.html) |
| TensorRT 11 is strongly typed; bf16 needs Ampere or newer. `torch-tensorrt` 2.15 pins `torch` 2.15. | [support matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html) |
| On a 32-layer diffusion transformer (GR00T on Jetson Thor): eager 68.2 ms, `torch.compile` 46.8 ms, TensorRT bf16 45.0 ms, TensorRT FP8 21.1 ms. TensorRT at equal precision is about the same as compile; the gain is FP8. | [Jetson AI Lab](https://www.jetson-ai-lab.com/tutorials/groot_n17_on_thor/) |
| FP8 matmul needs compute capability 8.9: L4 yes, A100 no, RTX PRO 6000 Blackwell yes (and NVFP4). | [support matrix](https://nvidia.github.io/TransformerEngine/support_matrix.html) |
| torchao skips quantized matmul when a dimension is under 1,024 because the overhead exceeds the saving; this model's 112 to 390 rows fall under that. | [PyTorch blog](https://pytorch.org/blog/faster-diffusion-on-blackwell-mxfp8-and-nvfp4-with-diffusers-and-torchao/) |
| NVIDIA's own Cosmos3-Edge recipes run eager PyTorch; no TensorRT path for the generator is published. | [model card](https://huggingface.co/nvidia/Cosmos3-Edge) |

### Apple
| Fact | Source |
|---|---|
| M5: a Neural Accelerator in each GPU core, "over 4x peak GPU compute for AI". MLX uses them from macOS 26.2 through Metal 4 tensor operations: compute-bound work is 3.3 to 4.1x faster than M4. | [Apple](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/), [Apple ML research](https://machinelearning.apple.com/research/exploring-llms-mlx-m5) |
| Measured on an M5 Max with MLX 0.32: a 27 B-parameter model reads its prompt at 854 to 883 tokens a second, whether 4-bit or 8-bit. That is about 47 TFLOP/s (my arithmetic: 2 x parameters x tokens). Quantized weights do not speed up compute-bound passes. | [benchmark](https://raw.githubusercontent.com/NathanMaine/qwen-mlx-offline/main/docs/BENCHMARKS.md) |
| The Neural Engine is fp16 only, wants fixed shapes and Conv2d layouts; Apple validated its recipe on DistilBERT at 128 tokens, and its own Llama port targets the GPU. No published case of a transformer above 1 B parameters running faster on it than on the GPU. | [Apple](https://machinelearning.apple.com/research/neural-engine-transformers), [Apple](https://machinelearning.apple.com/research/core-ml-on-device-llama) |
| `mx.compile` gave 15.5 to 3.1 ms on the documentation's example; it recompiles when shapes change. | [MLX docs](https://ml-explore.github.io/mlx/build/html/usage/compile.html) |

So on the Mac the transformer belongs on the GPU through MLX in half precision, compiled, with every shape warmed up
before the camera starts. The Neural Engine is not a fit for a 1.4 B-parameter tower; it could host the 11 M-parameter
autoencoder, which is unmeasured and not attempted.

### Memory and "streaming weights"
Cosmos 3 is a mixture of two transformers. Only the generation tower runs per frame; the text tower runs once per
prompt. The whole model is 7 GB in half precision and fits every target, so offloading would only cost speed (diffusers
measures model offload at 3.3x slower on FLUX, [source](https://github.com/huggingface/diffusers/pull/11682)). What is
done instead: the unused text head is dropped at load, and the MLX engine never loads the action or text-head weights.
