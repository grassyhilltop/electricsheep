# Softer control: what could replace or loosen the depth ControlNet

Written 31 Dec 2026. Reading only: nothing here was run, no weights were fetched. Pages were read through a
summarising fetch, so re-read a number before quoting it. "Expected" means reasoning, not a measurement.

## Why a stick figure stays a stick figure

Three things carry the primitive's exact outline into the picture today:

1. **The depth map is exact.** A depth ControlNet was trained on depth from real photos, so a clean capsule edge reads
   as "there is a capsule-shaped thing here". The LooseControl paper reports the same: box-shaped depth gives "boxy"
   pictures that follow the prompt less [1].
2. **The img2img start.** At strength 0.8 the flat-colour render is still 20% of the starting latent. It has the same
   hard silhouette. Loosening depth alone will not help while this stays sharp.
3. **One step.** The usual soft-control trick is to apply control only in the early steps
   (`control_guidance_end`). With one step there is no "early".

What the ControlNet costs us, measured on the T4 (results/round6): running it and the depth estimator on every other
frame lifts 6.59 to 7.26 fps. So both together are about 28 ms of a 152 ms frame, about 18%. That is the ceiling on
any speed gain from a cheaper control with the camera; with the 3D scene (depth supplied) the ceiling is lower.

## 1. Loosening the depth ControlNet, no new weights

| Change | Cost | Expected effect |
|---|---|---|
| `control_scale` 0.3 to 0.6 (the slider exists) | none | Shape loosens, but so does layout; with strength 1.0 the scene may drift between frames. |
| Fewer blocks: scale the 12 down residuals by a ramp (full at the 8×8 and 16×16 levels, near zero at 64×64), keep the mid | none | Coarse levels hold layout and pose; fine levels hold the outline. The best lever in this table. A1111's "my prompt is more important" mode does a per-block decay of this kind (not re-read for this note). |
| Blur, quantise or dilate the depth map (Gaussian 8 to 24 px; 8 to 16 levels; grow near objects by a few px) | under 1 ms | Removes the crisp capsule edge; thin limbs thicken into body-like blobs. |
| **Blur the flat-colour start image too**, or strength 1.0 | none | Needed with all of the above, see point 2. |
| Random drop or jitter per frame | none | Not advised: steadiness here comes from fixed noise and the bank; a flickering control flickers the picture. |
| Rounded proxy: render depth from a blobby version of the scene (capsules fattened, parts merged with a smooth union, ground kept exact) | a second cheap render in the page | Same idea as blur, but in 3D, so it stays right under camera motion. |
| Control on the first of two steps only | about 1.7× the frame time | The real "early steps only" trick. Two steps scored worse on steadiness here (2.4 against 3.7 warp error). |

**LooseControl** [1][2] is the trained answer to this exact problem: a rank-8 LoRA on the attention layers of the
SD 1.5 depth ControlNet (`control_v11f1p_sd15_depth`), trained 200 steps at batch 12 on depth maps re-rendered as
3D boxes fitted to SAM segments. Code MIT, weights Apache-2.0. It is **SD 1.5 only**; nothing exists for SD 2.1.
The recipe is small enough to repeat on our SD 2.1 ControlNet (section 7).

## 2. Cheaper or softer adapters

| Adapter | SD 2.1 / SD-Turbo? | Cost against our ControlNet, one step | Licence | Stick figure |
|---|---|---|---|---|
| T2I-Adapter (depth, sketch, colour, style) [3] | **No.** SD 1.4/1.5 and SDXL only | 77 M parameters (colour 17 M) against a ControlNet of roughly 360 M; its "runs once, not per step" gain is worth nothing at one step | repo page states none | Softer by design (features added to the encoder only); the colour adapter is a true "vague suggestion" |
| ControlNet-XS [4][5] | **Yes**: depth and canny for SD 2.1 (14 M parameters), SDXL | diffusers says 20 to 25% faster and 45% less memory (measured on SDXL, many steps). Here the saving is bounded by the 18% above | openrail (weights) | Tighter, not looser: it exchanges features with the UNet in both directions. A speed option, not a softness option. Untested on SD-Turbo; needs a merged UNet class that collides with our bank hooks |
| thibaud SD 2.1 ControlNets [6] | **Yes**: canny, depth, zoedepth, hed, scribble, openpose, color, lineart, ade20k seg, normal | same as now (same network) | "other": the card says the models cannot be sold, merged or distributed without written agreement. This already applies to the depth one we use | **scribble** and **color** are the off-the-shelf loose options; **ade20k seg** is section 3 |
| SDXS-512-DreamShaper-Sketch [7] | No. One-step, but its own distilled UNet (DreamShaper, an SD 1.5 family model) | their claim: about 100 fps for SDXS-512 on one unnamed GPU | code Apache-2.0, weights openrail++ | A whole different base; our bank, prompts and TAESD tuning would need redoing. Training code is not released |
| pix2pix-turbo (img2img-turbo) [8] | **Yes, it is SD-Turbo**: LoRA in every module, VAE skip connections, retrained first layer; no ControlNet at all | paper: 0.29 s on an A6000, 0.11 s on an A100 at 512 px. Slower than ours as released (full VAE; we use TAESD) but with no control network | code MIT; weights derive from SD-Turbo, so Stability's licence applies (my reading) | Released `edge_to_image` and `sketch_to_image_stochastic` follow drawn lines. The value is the training recipe: section 7 |
| StreamDiffusion-style img2img, no control | yes (`control: none` in our engine) | saves the whole ControlNet (and depth estimator) | ours | Structure comes only from the start image. With a **blurred** start image this is a home-made "blur control" |

## 3. Semantic and region control

* **Segmentation ControlNet** (thibaud ade20k for SD 2.1 [6]). Same cost as depth. The 3D page knows every object, so
  an ADE20K-coloured mask is free to render. It says "person-coloured region here" instead of "capsule-shaped surface
  here". Region borders are still followed, so the mask should be drawn as a rounded blob, not the primitive's
  silhouette. Untested with SD-Turbo.
* **Regional prompting by cross-attention masking** (DenseDiffusion, Omost, regional prompting for FLUX [9]). No new
  network: each object's mask limits which image tokens see which words ("a hiker" only where the capsule figure is).
  Cost: one extra text encoding per region when the scene changes, and a slightly larger cross-attention. The page can
  render an object-ID mask for free, and the scene agent already names its objects. Caveat: published methods steer
  over many steps; whether one SD-Turbo pass obeys the mask is not known.
* **GLIGEN boxes** [10]: SD 1.4 only. Not usable.
* **Attend-and-Excite and other gradient guidance**: each step back-propagates through the UNet, several times the
  cost, and they refine a latent over many steps. Not for a one-step stream.
* **SemanticControl** (2025, training-free) [11] and **SmartControl** (2024, a trained scale predictor) [12] lower the
  ControlNet's weight locally where the prompt and the control disagree. That is our problem exactly, but
  SemanticControl needs an extra denoising run to find the masks, and both were built for many-step sampling. We can
  get the same local scale map for free because the page knows which pixels are "proxy objects" and which are ground.
* **SPADE**: the GAN-era form of the segmentation ControlNet; nothing to use. **Control-LoRA**: SDXL only (from memory).

## 4. Style and reference control

* **IP-Adapter** [13]: SD 1.5 and SDXL only in the official release; no SD 2.1 weights found.
* **Reference-only**: no weights; self-attention also attends to a reference image's features. Our feature bank is
  this mechanism already. Filling the anchor slot from a reference photo (one extra pass when the reference changes)
  would give the texture and look of a real object while depth gives only layout. Untested.

## 5. Cosmos Transfer and Nano-Sim-Transfer

NVIDIA's Cosmos-Transfer1 paper measured how much freedom each control leaves (TransferBench, 600 clips, one model
per control; diversity is LPIPS between outputs, higher is freer) [14]:

| Control | Diversity | Keeps |
|---|---|---|
| blur ("vis") | 0.19 | colours and composition; tightest |
| edge | 0.28 | outlines |
| depth | 0.39 | geometry |
| segmentation | 0.42 | which thing is where; loosest |

So for primitives, **segmentation is the loosest control Nano accepts**, and blur is the tightest, not the softest
(its name misleads). The paper's region rule: tight controls on the objects that must match, depth and seg on the
rest. The current NIM takes a relative `control_weight` per control and a `control_guidance` (0 to 10, default 1.5,
2.0 for seg alone), and says to use one control per request unless a mix has been validated [15]. The Sim-Transfer
recipe runs one control per run [16]. Our distilled checkpoint forces guidance to 1
(docs/NANO_SIM_TRANSFER_SPEC.md), so there is no strength knob: loosening Nano means choosing seg and degrading
the control video (blob masks, rounded proxy depth). Nano's seg training data was SAM2 colour masks (instance
colours, no class palette), so the caption must say what each thing is. Our engine has no seg path yet.

## 6. 2026 work on proxies

* **LooseControlVideo** (June 2026, same first author) [17]: oriented 3D boxes as film "blocking" for video; a
  fine-tune of Wan 2.2. The closest published match to "primitives in, natural objects out", and Nano is also
  Wan-family in its autoencoder. Code release not confirmed. Many-step, not real time.
* **CodeV** (Dec 2026) [18]: code writes a proxy scene, a video model makes it photoreal. The same shape as our
  scene agent plus repaint. **SpatialCrafter** (Aug 2026) [19]: a video model refines a coarse 3D proxy. Both: search
  summary only.

The shared lesson: nobody gets natural objects from boxes by turning a strength knob. They train the model on
(proxy, real) pairs.

## 7. Three things to try, in order

1. **No new weights: "coarse-only, blurred" control.** In `sd_engine.py`: a per-block ramp on the ControlNet
   residuals (new option), a Gaussian blur and slight dilation of the depth map, the same blur on the colour start
   image (or strength 1.0), with scale about 0.6. A day of work plus T4 time. Judge by eye on the stick-figure scene
   and by warp error. Then, with the same blurred start image, try `control: none`: if layout holds, the ControlNet
   and its share of the frame go away.
2. **Regions, still no new weights: object-ID mask from the page plus cross-attention masking**, so "a hiker" lands
   on the capsule group and "pine tree" on the cone. If one pass ignores the masks, fall back to the SD 2.1 ade20k
   segmentation ControlNet [6] fed with blob masks (one download, same cost; check the licence line first). Add a
   seg control path to Nano with the same masks.
3. **Train a small LoRA, LooseControl-style, for SD 2.1.** Rank 8 on the depth ControlNet's attention, about 200
   steps, on depth re-rendered as boxes and capsules fitted to real photos' segments [1]. Minutes on one GPU once
   the pairs exist. Expected to carry to SD-Turbo as the ControlNet itself does; not known. If that falls short, the
   heavier version is pix2pix-turbo's recipe [8] on (primitive render, photo) pairs, which also removes the
   ControlNet.

Not recommended: ControlNet-XS (tighter, small gain), and anything SD 1.5-only (T2I-Adapter, IP-Adapter, GLIGEN,
LooseControl's released weights, SDXS-sketch) unless the base model changes.

## Sources

1. LooseControl paper: https://arxiv.org/abs/2312.03079 (details from https://arxiv.org/html/2312.03079v1)
2. LooseControl code and weights: https://github.com/shariqfarooq123/LooseControl , https://huggingface.co/shariqfarooq/loose-control-3dbox
3. T2I-Adapter: https://github.com/TencentARC/T2I-Adapter , https://huggingface.co/TencentARC/T2I-Adapter/tree/main/models
4. ControlNet-XS in diffusers: https://huggingface.co/docs/diffusers/main/en/api/pipelines/controlnetxs
5. ControlNet-XS code: https://github.com/vislearn/ControlNet-XS
6. SD 2.1 ControlNets: https://huggingface.co/thibaud/controlnet-sd21
7. SDXS: https://github.com/IDKiro/sdxs , https://huggingface.co/IDKiro/sdxs-512-dreamshaper-sketch , https://arxiv.org/abs/2403.16627
8. img2img-turbo / pix2pix-turbo: https://github.com/GaParmar/img2img-turbo , https://arxiv.org/abs/2403.12036 ; SD-Turbo card: https://huggingface.co/stabilityai/sd-turbo
9. Regional prompting: https://arxiv.org/abs/2411.02395 (FLUX; cites DenseDiffusion and Omost)
10. GLIGEN: https://github.com/gligen/GLIGEN
11. SemanticControl: https://arxiv.org/abs/2509.21938
12. SmartControl: https://arxiv.org/abs/2404.06451 , https://github.com/liuxiaoyu1104/SmartControl
13. IP-Adapter: https://huggingface.co/h94/IP-Adapter , https://github.com/tencent-ailab/IP-Adapter
14. Cosmos-Transfer1 paper: https://arxiv.org/abs/2503.14492
15. Cosmos NIM transfer reference: https://docs.nvidia.com/nim/cosmos/latest/transfer.html
16. Cosmos Sim-Transfer recipe: https://nvidia.github.io/cosmos-framework/inference_transfer.md
17. LooseControlVideo: https://arxiv.org/abs/2606.19495
18. CodeV: https://arxiv.org/abs/2612.07890
19. SpatialCrafter: https://arxiv.org/abs/2608.27073

Not verified here: Control-LoRA being SDXL-only, the A1111 per-block decay, the ControlNet's parameter count
(inferred from its 700 MB half-precision file), SDXS-512-DreamShaper's base family, the licence of pix2pix-turbo's
weights, and everything about CodeV and SpatialCrafter beyond a search summary.
