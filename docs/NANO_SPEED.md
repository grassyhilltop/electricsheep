# Nano speed, round two

Written 31 Dec 2026. Engine: `cosmos_stream/transfer_engine.py` (Cosmos3-Nano-Sim-Transfer).
Nothing here was run on a GPU or with the real weights. The code was tested on a small random model on a CPU
(`tests/test_transfer_speed.py`), which can show that the code does what it says and cannot show what the picture looks like.
Every fps figure below marked "expected" is arithmetic from the one A100 measurement we have.

## Where the time goes (measured, A100, 832x480)

- One pass of one latent (390 tokens) through the 7 B generation tower: 62 ms. About 43 ms is the layers' arithmetic,
  14 ms is attention over about 4,780 keys (text, 5 history pairs, the control, the frame itself), 5 ms is launch overhead.
- One latent = 4 frames. It takes `steps + 2` passes: one for the control, the denoise steps, one clean "replay" that
  fills the cache. Plus about 22 ms to encode the control and decode the picture.
- 4 steps: 10.2 fps. 2 steps: 14.8 fps, and it looked as good. An L4 does 3.2 fps at 4 steps.

Cost model used for every expected figure (n = tokens / 390, k = keys / 4,780):

    ms per latent = passes x (43 n + 14 n k) + 5 x forwards + 22 n        fps = 4000 / ms
    L4 = A100 x 3.2 / 10.2

It reproduces the two measured points (10.2 and 14.8 fps) to within 5%.

## Ranked: what is worth a GPU run

| # | Idea | Flag | Expected at 832x480, 2 steps, A100 | Picture | State |
|---|------|------|-----------------------------------|---------|-------|
| 0 | Reference (round one: merged forwards) | `merge_control merge_replay attn_fold` | 15.4 fps (measured 14.8 unmerged) | same as plain | built, exact |
| 1 | Regenerate only changed tokens (still camera) | `reuse_static` (+ `reuse_rolling`) | 30 fps with 30% of the frame changing, 60 fully still | unknown, off-distribution | built, mechanics tested |
| 2 | Generate at 640x352, show at 832x480 | `out_width out_height upscale` | 29 fps | softer; below the trained tier | built |
| 3 | Small history: pool old frames, drop old controls | `hist_pool=2 hist_control_keep=1` | 17.3 fps (+12%) | unknown | built, mechanics tested |
| 4 | One step | `steps=1` | 20.2 fps (22.6 with #3) | unknown; may be a trained exit | existed |
| 5 | FP8 for the MLPs (L4, RTX 40/50, H100; not A100) | `quant="fp8"` | L4: about x1.2 | small loss expected | built, wiring tested with INT8 weights on CPU |
| 6 | Thinned history | `hist_stride=2` | same cost, longer reach | unknown | built |
| - | Feature caching between steps | none | none | unsound for this model | not built, see below |
| - | Same-model cascade (low-res pass, then high-res pass) | none | none: costs more than plain 2 steps | - | not built, see below |

All of 1, 2, 3 stack: `combo_352_up480_reuse` in the sweep is 54 fps expected on an A100 (17 on an L4) for a still camera.
None of the expected figures is measured.

## (a) Hierarchical: small canvas, bigger picture

Built: `out_width`, `out_height`, `upscale`.

- `"bicubic"` / `"bilinear"`: resize the decoded frames (`upscale_sharpen` adds an unsharp mask). Costs about 1 ms.
- `"latent"`: resize the latent with bicubic interpolation and let TAEHV decode at the larger size. TAEHV is
  convolutional, so it accepts any size. No model was trained to upsample these latents, so expect softness or ringing.
  Costs the larger decode (about 8 ms at 832x480, about 18 ms at 1280x720, by pixel count; not measured).

Tokens fall from 390 to 220 at 640x352 and to 112 at 448x256. Expected: 29 fps and 52 fps at 2 steps on an A100.
The model was trained at the 480 tier only. Round three found 320x192 too small for faces on the Edge model.

What the field does, and why we cannot copy it today:

- LTX-Video ships a trained latent upsampler: generate low, upsample the latent 2x, refine with a few steps
  (https://huggingface.co/docs/diffusers/main/en/api/pipelines/ltx_video). It works on LTX's own latents.
- Ultra Flash (https://arxiv.org/abs/2606.09150): a streaming 480p generator, then a causal latent upsampler, a
  one-step super-resolution transformer and a high-resolution decoder. About 30 fps at 960x1664 on a B200, 17 fps on an
  H200. It is built on Wan 2.1 latents. The page I read does not say whether weights are released.
- FlashVSR (https://arxiv.org/abs/2510.12747, https://github.com/OpenImagingLab/FlashVSR): one-step streaming video
  super resolution, about 17 fps at 768x1408 on an A100 by itself. The model card says Apache-2.0; I did not check the
  repository's licence file. It is a Wan-based transformer and would need the whole GPU, so it cannot share one with Nano.
- I found no public upsampler for Wan 2.2's 48-channel latents, which is what Nano uses.

The cheapest real upscaler is the viewer's own GPU: the browser can scale a 640x352 stream with a sharpening shader for
free, and a smaller frame is also a smaller JPEG. That is a change in `docs/studio.html`, not in the engine (see Wiring).

Not built, with the reason:

- **A second pass of the same model at high resolution.** Low pass at 448x256 (4 passes of 112 tokens = 448
  token-passes) plus a high pass at 832x480 that needs its own control pass, one denoise step and a replay
  (3 x 390 = 1,170): 1,618 in all. Plain 2 steps at 832x480 is 4 x 390 = 1,560. The clean passes make it a loss.
- **The control video at lower resolution.** Control and picture tokens share positions one to one, so the control
  pass has as many tokens as the picture whatever the control's source resolution. It only saves depth-estimation
  time, and a 3D scene supplies depth for free.

## (b) Attention over history

Attention is 14 of 62 ms, so no change here can gain more than 23%. Built, all in the context builder:

| Option | What a denoise pass attends to (window 6) | Keys | Attention | 2-step fps expected |
|--------|-------------------------------------------|------|-----------|---------------------|
| plain | text, pinned pair, 4 recent pairs, control, itself | 4,780 | 14.0 ms | 15.4 |
| `hist_pool=2` | pairs older than the newest: 2x2 mean of keys and values (104 tokens instead of 390) | 3,064 | 9.0 ms | 16.7 |
| `hist_control_keep=1` | older latents (pinned too) seen through RGB tokens only | 3,220 | 9.4 ms | 16.5 |
| both | | 2,362 | 6.9 ms | 17.3 |
| `hist_stride=2`, window 4 | pinned, newest, one even-indexed latent | 3,220 | 9.4 ms | 16.5 |

Details that matter:

- A pooled key stands for up to four tokens. `hist_pool_bias` (on by default) adds log(count) to its attention score,
  which is token merging's "proportional attention" (Bolya et al., https://arxiv.org/abs/2210.09461). The test shows
  that a key with weight n gives exactly the result of n copies of that key. The weight needs an attention mask, and
  PyTorch's fastest attention kernel does not take one, so the sweep also has `pool2_nobias` to time the difference.
- The 832x480 grid is 15 x 26 tokens. The odd row is pooled in cells of two; positions are the mean row and column.
- The pinned first latent and the newest latent are never pooled.
- With these options the clean replay of latent t sees the history as latent t+1 will see it. That keeps a merged
  replay and a separate one the same computation.
- `hist_stride=2` keeps the newest latent and those with an even index. Window 6 then reaches 5 latents back
  instead of 3 for the same cost; window 4 reaches 2 to 3 back at the cost of plain window 4.
- The saving can be spent on memory instead: window 9, pooled, controls dropped is 2,674 keys.

What the test shows: which entries are kept, the key counts above (on the small model's sizes), that merged, padded,
folded and separate passes agree to 4e-7, that `hist_pool_keep` or `hist_control_keep` set high gives the plain engine
exactly. What it cannot show: whether the video stays consistent. NVIDIA's guide says a window with no recent pair
"can wash out"; these options keep the newest pair whole for that reason. The model was trained with every control in
the window present, so dropping old controls is outside training.

## (c) Fewer passes per latent

**Which noise levels.** The schedule 1, 15/16, 5/6, 5/8 is the uniform 1, 3/4, 1/2, 1/4 under a flow shift of 5,
the same as Self Forcing (https://arxiv.org/abs/2506.08009) and CausVid (https://arxiv.org/abs/2412.07772).
Every latent starts from pure noise, so the first level must be 1.0: with one step there is no better level to pick.
NVIDIA's training code (`trainer/pipelines/interactive/self_forcing_dmd.py`, lines 257 to 268 and 337 to 340) has
`sf_rollout_step_mode = "cycle"` as its default: each training iteration rolls out 1, 2, 3 or 4 steps in turn, and
a shorter rollout uses the first levels of the list. If the released checkpoint was trained with that default
(not determined), then `steps=1` and `steps=2` (levels 1, 15/16) are trained exits, and that would explain why 2 steps
looked as good as 4. `sigmas=[1.0, 0.625]` is not a trained exit; its second step keeps 37% of the first step's
picture where 15/16 keeps 6%. Both are in the sweep at the same cost. So the 1-step run is worth doing: 20 fps expected.

**Caching layers between denoise steps: unsound here.** TeaCache (https://arxiv.org/abs/2411.19108) and its
relatives skip layers when two neighbouring steps have nearly the same input. That holds for 30 to 50 step sampling.
Here each step re-noises with fresh noise: the input of step 2 is 94% new noise, nearly unrelated to step 1's input.
DisCa (https://arxiv.org/abs/2602.05449) reports the same for step-distilled models and answers with a trained
predictor. TGuide (https://arxiv.org/abs/2610.14657) does it for causal video models: a small trained predictor
that reuses the previous chunk's features, up to 1.89x on 4-step Self Forcing. Both need training. Not built.

**A control pass shared by two latents: no.** Each latent's noisy tokens must attend to their own control at their
own position. Two latents in one forward (a chunk of 2) is possible but saves no token-passes and adds 4 frames of delay.

**The clean passes are the real cost at 2 steps: half of the 4 passes.** They cannot be skipped: NVIDIA's code warns
that caching keys from a denoise step makes later frames "collapse to noise". The only way to shrink them without
training is to run them on fewer tokens, which is (e).

## (d) The arithmetic: 8-bit

Built: `quant` = `"fp8"`, `"fp8wo"`, `"int8"`, `"int8wo"` through torchao, and `quant_layers` = `"mlp"` (the gated
MLP's three linears, 78% of the tower's weights) or `"all"` (attention projections too). `proj_in`, `proj_out`, the
timestep embedder and the text tower are left alone. If torchao is missing or the GPU has no kernels, the engine says
so and changes nothing. Tested on CPU: the right 9 or 21 modules of the small model are picked, INT8 weights change the
latents by 0.2%, FP8 on a CPU is refused with the reason. FP8 itself has never run: it needs a GPU.

Facts (sources checked 31 Dec 2026):

- torchao's FP8 matmul needs CUDA compute capability 8.9 or more
  (https://docs.pytorch.org/ao/stable/workflows/inference.html). An L4 is 8.9. An A100 is 8.0: **no FP8 on the A100.**
- Published gains: torchao's table has Flux-schnell 1.21x with FP8 (same page); its README says 1.54x for Flux-dev and
  1.27x for CogVideoX-5b on an H100 (read from a fork's copy of the README). PyTorch's "flux-fast" stack reaches about
  2.5x on an H100 from compile, CUDA graphs, fused projections and FP8 together
  (https://pytorch.org/blog/presenting-flux-fast-making-flux-go-brrr-on-h100s/). At our matrix width (4,096 to 12,288)
  torchao's own roofline table has FP8 at about 1.5x per matmul.
- INT8 in plain PyTorch is not a speed-up: torchao's own table has INT8 weights at 0.65x to 0.91x of BF16 on an H100.
  On an A100 the real INT8 route is TensorRT with calibration, which means exporting the tower with its cache inputs.
  Not attempted.
- NVIDIA's FP8 Nano is the `fp8` branch of `nvidia/Cosmos3-Nano` (https://huggingface.co/nvidia/Cosmos3-Nano/tree/fp8),
  made with NVIDIA Model Optimizer. Per their post
  (https://developer.nvidia.com/blog/how-to-run-nvidia-cosmos-3-on-local-ai-devices-using-hugging-face-diffusers/):
  8-bit weights and 8-bit activations for the middle denoise steps, 8-bit weights with 16-bit activations for the
  first three and last three steps, attention kept in BF16. Their numbers on an RTX 5070: 207.6 s to 170.6 s at
  432x240 and 849.5 s to 716.2 s at 848x480, so 1.19x to 1.22x. That is the base model, not Sim-Transfer.
  A community build (https://huggingface.co/wfen/Cosmos3-Nano-FP8-Blockwise) also keeps attention in BF16.
- A warning from that recipe: NVIDIA does not trust 8-bit activations in the first and last steps. Our distilled
  model has only first and last steps. `quant="fp8wo"` is their careful mode (memory only); `quant="fp8"` is the fast
  one and may cost more quality here than their numbers suggest.

Expected: on an L4 about 1.2x (4.8 to about 5.8 fps at 2 steps). On an A100 nothing.

Other arithmetic items:

- `torch.compile` with CUDA graphs exists (`--compile` with `pad_context`); measured once, 4 steps: 11.05 against
  10.2 fps. NVIDIA's own serving config for this model uses the same things: `use_cuda_graphs: true`, regional compile
  of the transformer blocks, decode overlapped with generation
  (https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-simulation-transfer/references/vllm-omni.md).
  Their published 14.6 fps on an H100 at 4 steps is in line with our 10.2 on an A100.
- Memory format (channels-last) does nothing for a transformer. It is why their VAE has a `channels_last` path; we
  use TAEHV, whose decode is 8 ms.
- Several GPUs: Block Cascading (https://arxiv.org/abs/2511.20426) starts the next block before the current one is
  clean and runs them on separate GPUs: Krea's 14 B model goes from 4.5 to 12.6 fps on five H100s, about 10% on one.
  Not for a single Colab GPU.

## (e) Layered: regenerate only what changed

Built: `reuse_static`. This is the largest lever when the camera is still, and the least certain.

How it works, per latent:

1. Compare the control latent with the control each token's cached keys were made from. A token "changed" if the
   difference is more than `reuse_threshold` (0.05 of the control's RMS). Grow the changed set by `reuse_dilate` tokens.
2. Unchanged tokens keep the previous latent's values, and their cached control and RGB keys and values move to the
   new time slot. Keys are cached before the position rotation, so this move is exact.
3. Changed tokens run alone: a control pass (sees history and the reused control tokens), the denoise steps (see
   history, the whole control frame and the reused RGB tokens of their own frame), a replay.
4. Refresh: every `reuse_refresh`-th latent in full, or with `reuse_rolling` each latent also redoes the 1/n of the
   tokens that waited longest. Rolling has even cost. The periodic kind stalls for a full latent time (270 ms on an A100).
5. More than `reuse_max_fraction` changed, a prompt change, or the first two latents: the latent is made in full.

Cost: `(steps + 2) x changed share` token-passes instead of `steps + 2`. With 30% changing and a rolling eighth:
30 fps expected on an A100 at 832x480, 2 steps; a fully still scene 60 fps; an L4 9 and 19 fps.

Is it sound? I read NVIDIA's code for this. Conditioning is per frame (`condition_frame_indexes_vision`); noise
levels are per sample; there is no mask inside a frame. So the model has never seen a frame that is part clean and
part noisy. Each kind of token on its own is familiar: clean tokens at the frame's own time slot are what the
control tokens are, and clean RGB one slot back is the history. It may work the way image inpainting by token
replacement works on models never trained for it, or it may show seams or a frozen look. Region-Adaptive Sampling
(https://arxiv.org/abs/2502.10389) does the related thing inside one image (updates only the regions in focus, reuses
the rest, up to 2.4x on SD3) and reports little loss, on 28-step models.

Known limits: motion the control does not show (fire, water, a face talking in front of a still depth map) freezes
between refreshes. Depth from a camera flickers, so most tokens will count as changed; this is for the 3D scene.
The changed count varies per latent, so `torch.compile` graphs would multiply; `reuse_bucket` rounds the count up to
a few sizes, but compile with reuse was not tried. `merge_replay` is not used in this mode.

What the test shows: all tokens changed gives the plain engine exactly; a still control gives no forward and the same
latent; one changed token runs 1 token (9 with dilation 1) and leaves every other token's latent and keys bit-equal;
the context holds history + control + the reused tokens; refresh patterns; and the identity the method rests on, that
a clean pass over part of a frame, given the true keys of the rest, equals the pass over the whole frame (3.7e-7).

## (f) Delay rather than throughput

The model makes 4 frames per latent and the causal encoder needs all 4 control frames first. With frames arriving at
the rate the engine makes them:

- The oldest frame of a group waits 3 frame times for the group, then one latent time of compute.
- The newest waits one latent time, and is shown last of its group, 3 frame times later, if frames are paced evenly.
- Either way a frame is on screen about 7 frame times = 1.75 latent times after it was captured: 470 ms at 14.8 fps,
  240 ms at 29 fps. The benchmark now reports this as `delay_ms`. Network and JPEG are extra.
- The floor is one latent time (270 ms at 2 steps on an A100), for the newest frame shown at once.
- Showing frames "as each latent decodes" is already what happens: one call makes one latent and decodes its 4
  frames in 8 ms. There is nothing inside a latent to show earlier.

Two things would cut the 3 frame times of waiting; neither is in the engine:

- **A 3D scene can render ahead.** Scene time is virtual. The page can render the next 4 control frames in one burst
  (t, t+dt, t+2dt, t+3dt) and send them at once. The wait for the group disappears; input lag becomes one latent time
  plus playout. This is a `docs/world.js` change (see Wiring).
- **Hold one control frame for 4.** No wait, but motion then updates once per latent and looks stepped.

## Ceiling

Measured: 14.8 fps at 832x480 with 2 steps on an A100. Everything below is expected, not measured.

Without retraining, same picture size, A100:
- 2 steps, merged, compiled, small history: 17 to 19 fps. The picture changes only through the history options.
- 1 step: 20 to 23 fps, if the picture holds.
- Still camera with reuse: 30 to 60 fps, if the picture holds.
- No 8-bit gain on an A100. On an L4 FP8 lifts each of these by about 1.2x from a base of 4.8 fps.
- So a moving camera at 832x480 on one A100 tops out near 20 fps without retraining. The tower's arithmetic is
  130 TFLOPS of the A100's 312 at 43 ms per pass; a perfect kernel would not double it.

Without retraining, smaller canvas shown bigger: 29 fps (640x352, 2 steps), about 40 fps with 1 step.

With retraining (none of this is planned work, each is days on several GPUs):
- A proper 1-step distillation removes the doubt about `steps=1`: 3 passes per latent, 20 fps on an A100.
- A smaller student tower is the big one. Cosmos3-Edge's generation tower is 1.4 B against 7 B, 4.9x cheaper per
  token-pass; our Edge student runs 65 fps eager on the same A100. A Sim-Transfer student of that size would be
  near 50 fps at 832x480. NVIDIA has not released one.
- Training with mixed clean and noisy tokens inside a frame would make (e) in-distribution.
- A small trained predictor in the style of TGuide: up to 1.9x on the denoise passes (which are half of ours).
- A trained upsampler for Wan 2.2 latents would make (a) sharp.

## What to run first

`bench/sweeps/transfer_speed2_short.json` has eight runs; `transfer_speed2.json` has all 37. Each note says what to
look for and the expected fps. The reuse entries freeze the control from frame 9 (except a box) by themselves.
Entries with `quant="fp8"` are recorded as skipped on an A100.

    python bench/transfer_bench.py --model <Nano dir> --taehv <taehv dir> --video <clip.mp4> --depth-video <depth.mp4> \
        --out results/round7/nano2_short --sweep bench/sweeps/transfer_speed2_short.json

Read in `results.json`: `fps`, `ms_per_group`, `context_keys`, `token_passes_mean`, `changed_fraction_mean`, `delay_ms`,
`peak_gb`. Read in the sheets (`sheet_<group>.jpg`) and the mp4s: seams and frozen patches (reuse), a background that
drifts or smears over the orbit (history), softness (upscale), colour shifts (fp8).

## Wiring not done here

- `--nano-opts '<json>'` on the server sets any of these fields. The studio has no controls for them.
- With `out_width` the engine returns bigger frames than `--width`; the server and page were not checked for that.
- Browser-side upscaling and render-ahead control frames are page changes (`docs/studio.html`, `docs/world.js`).
- The MLX twin (`nano-mlx`) does not have the round-two options and refuses them by name.
