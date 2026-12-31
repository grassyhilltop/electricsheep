# SD-Turbo engine: more speed, and softer control

Written 31 Dec 2026. Code: `cosmos_stream/sd_engine.py`. Sweep: `bench/sweeps/sd_speed2.json`. Tests:
`tests/test_sd_speed.py` (200 checks, CPU, tiny random models).

**Nothing in the second set below has run on a GPU or on real weights.** Every speed figure for it is an estimate
from the round 6 timings; every statement about how it looks is reasoning. The numbers marked "measured" are from
`results/round6/sd_speed_t4.json` (T4, 512x512, fp16, one pass per frame). The survey of softer control is in
`docs/CONTROL.md`; this file says what of it is now in the engine.

## 0. What each mode does

Added 31 Dec 2026, after the T4 run of that day. The numbers here are measured: `results/round7/sd_speed2_t4.json`,
a Colab T4, 512 px, fp16, a recorded webcam clip of 61 frames, one model pass per frame. The base run was repeated
at the start of each group and came out between 5.9 and 6.4 frames a second; each option is compared with the base
of its own group. "Sharpness" is the output's mean edge strength divided by the camera's (base: 0.80). "Follow" is
how well the output's brightness tracks the camera's (base: 0.83). Nothing here has been judged on a second clip.

**Base.** Every camera frame goes through the whole chain: depth estimate, TAESD encode, ControlNet, UNet, TAESD
decode. 155 ms a frame, 6.4 fps.

**Fast** (7.9 fps). The same picture as base, to three digits in every measure. Three changes:

| option | what it does | cost |
|---|---|---|
| `channels_last` | stores the picture tensors in the order the GPU's convolutions prefer | none |
| `bank_kv` | the memory keeps each layer's finished keys and values of earlier frames, not the raw features that would have to be projected again every frame | none |
| `skip_similar=0.02` | if no 16-pixel block of the camera frame changed, the last output is sent again without a model pass | none; it never fired in the test clip (0 of 61 frames) |

Together: 155 to 126 ms a frame.

**Faster** (9.0 fps) is fast plus:

| option | what it does | measured alone | cost |
|---|---|---|---|
| `control_every=2` | the depth ControlNet (and the depth estimate) run on every 2nd frame; the frames between reuse its result | 6.6 to 7.3 fps (round 6) | the layout can lag one frame behind fast motion; follow 0.831 to 0.826 |
| `bank_pool=2` | the memory keeps a quarter of the tokens (2x2 averages) | no gain alone (6.42 against 6.44) | sharpness 0.80 to 0.75 |
| `depth_size=266` | the depth estimator gets a smaller picture | no gain alone (6.32 against 6.44) | sharpness 0.75 |

As a set: sharpness 0.70, follow 0.83. The last two rows cost sharpness and gained nothing when run alone, so they
are candidates to leave out of the preset. I have not changed the preset: that needs a look at the pictures.

**Fastest** (16.6 fps; 21.5 on a server started with `--compile`) is faster plus:

| option | what it does | measured alone | cost |
|---|---|---|---|
| `gen_scale=0.75`, `upscale=guided` | the model paints at 384 px, not 512. The picture is enlarged, and the fine edges of the camera frame are added back where the painting has the same edge | 6.0 to 8.4 fps | detail finer than about 1.3 pixels is the camera's or is gone; follow 0.83 to 0.79 |
| `deep_every=2` | the UNet's inner, coarse layers run on every 2nd frame; the frames between run only the outer layers on the inner result of the frame before | 6.1 to 8.6 fps together with `control_every=2` | coarse shapes can lag one frame behind fast motion; frame times alternate between a short pass and a full one (163 ms) |
| `attn_down=2` | the largest attention layers look at every 2nd token in each direction | 6.07 to 6.28 fps | sharpness 0.80 to 0.73 |

As a set: sharpness 0.68, follow 0.80, and hair colour changed between frames in the test clip. The options gain
more together than the sum of each alone, because a smaller picture makes every other step cheaper too.

**`--compile`** (torch.compile, at server start) changes no picture: 16.6 to 21.5 fps for fastest. It costs about
190 s of warm-up on the T4 for each set of options it compiles.

**Key frames** (`key_every=2`, a separate switch) are not skipped frames. The model paints every 2nd camera frame.
The frame between is the last painting moved to where things are now: optical flow between the two camera frames
(OpenCV DIS on the CPU) says where each pixel went; flow, warp and blending took about 6 ms a moved frame. Where the flow cannot be trusted, the pixel takes
the painting's local colours applied to the new camera pixel, without painted texture. Every camera frame gets an
output frame. Measured alone: 5.9 to 11.2 fps, sharpness 0.77, follow 0.83. With fastest and `--compile`: 26.2 fps.
Costs: fast motion can smear or leave trails; texture is frozen between paintings and then steps.

Three things to know about key frames:

1. **26.2 fps is 13 paintings and 13 moved frames a second.** A painting took about 65 to 70 ms in that run.
2. **With key frames at 2, `deep_every=2` and `control_every=2` do nothing.** They count camera frames, and the
   painted frames are exactly the ones on which they run in full (the run shows 0 shallow passes and a ControlNet
   pass on every painting). So "fastest + key frames" is the 384 px painting on every 2nd frame, plus warps.
3. **Live, the gain is in delay, not yet in smoothness.** The bench feeds every frame of a clip. The live server
   takes the newest camera frame when it is free, so a moved frame is sent a few ms after its painting and then
   nothing comes until the next painting: frames arrive in pairs. Even pacing needs the server to warp on a second
   thread while a painting runs (section 5). Not built, so not measured.

**Not in any preset.** `roi` (repaint only a square around what moved): never tried on a real clip; it can only
help with a still camera and a small subject. `control_soft` is not a speed option; it loosens how closely the
picture follows the scene's outlines, at no cost in time.

### 0.1 Switching while the stream runs

The studio page has a **Speed** group: a mode (base, fast, faster, fastest), a key-frames choice, and under
"Advanced" the single options: paint size and how to enlarge, inner layers, depth control, repaint only the part
that moved, memory, control softness. Each has a sentence on what it does and what it costs. The group shows the
frames per second that the server counts for the current mode, and keeps the figures of the modes used earlier in
the session beside it. The choice is saved in the browser. On the next connection it is shown but not sent: the server keeps the mode it was started with until Apply is pressed.

How it works:

* The page sends `{"type":"config","speed":{"preset":"fastest","key_every":2}}` (any subset; `clean_speed` in
  `sd_engine.py` lists what is taken). The answer is the usual config message; its `speed` part has the presets,
  the allowed values, the state now, and how long the switch took. The server's hello has the same, so the page
  shows only what this engine and backend can do. Engines without these options (Cosmos, Nano) send `null` and the
  group is hidden.
* A mode sets every field that any mode touches, so "fastest" then "base" switches all of it off again. It leaves
  key frames, the square and softness as they are.
* **What is reset.** Any change except softness starts the stream afresh: the memory (anchor and previous frame),
  the held ControlNet result and depth map, the reused inner layers, the key frame, the cached picture and the fixed
  noise are dropped. The next frame is painted as the first frame of a stream with the new options. The models
  stay loaded. On a T4 that should cost one frame; not measured. The look can shift, because the anchor is new.
* **With `--compile`.** Each set of options that changes shapes or layers has its own compiled graphs. The first
  time such a set is chosen the server compiles it and the stream pauses: about 190 s on a T4, going by the
  warm-up at start. The page therefore does not send those changes at once on such a server: it shows an Apply
  button and a warning, then "Compiling", then the time it took. Key frames, depth control every Nth frame and
  softness need no new graph and switch at once. Going back to a set that was compiled before should cost nothing
  (PyTorch keeps the graphs). PyTorch stops compiling after about eight variants of one function and then runs
  the next ones uncompiled without saying so on the page; restart the server if modes stop getting faster.
* The server's frame header now has `fps`: output frames a second over the last 3 s, counted by the server.
* **Backends.** On a Mac with the Core ML graphs the group has a "Runs on" choice: PyTorch or Core ML. The other
  backend is loaded the first time it is chosen and both then stay in memory. Core ML says per option whether it
  can run it (docs/COREML.md).

Tested (CPU, tiny random models, `tests/test_speed_switch.py`, 98 checks): after a switch the frames are exactly
those of a new stream started with those options; after switching back to base they are exactly those of a stream
that never switched; softness alone resets nothing; with torch.compile (the aot_eager backend) a new set asks for a
compile, a known set does not, and both give the uncompiled engine's frames to 1e-4. In headless Chromium against
the mock engine: the group appears, each switch is echoed, the reported fps changes, the saved choice is shown
after a reload (it waits for Apply), the Apply path with a pretend 3 s compile, and the backend switch.

Not tested: any switch on a GPU or on real weights; how long a compile after a switch really takes, and whether a
compiled set is still there when you come back to it under CUDA; CUDA graphs (`reduce-overhead`) and TensorRT with
switching; the backend switch on a Mac.

## 1. Where the time goes (measured, T4)

| | ms per frame |
|---|---|
| encode (TAESD) + depth estimate | 23 |
| UNet + ControlNet | 109 (the ControlNet is about 22 of it: running it every other frame saved 11) |
| decode (TAESD) | 18 |
| total | 152 = 6.6 fps |

Two facts from the same run shape everything below:

* **The T4 is not bound by pixels at small sizes.** A 384 px stream has 44% fewer latents than 512 px, but its
  UNet + ControlNet time fell only 23% (109 to 84 ms). A ControlNet on a quarter of the latents saved 4 ms of about
  22. The rest is per-layer overhead. So compiling (`compile`, CUDA graphs, TensorRT) and running fewer layers
  matter as much as running fewer pixels.
* An L4 ran base at about 12 fps, 1.8 times the T4. 30 fps on an L4 needs about 2.5 times base.

## 2. What made the round 6 presets soft, and the new presets

Measured, one option at a time:

| | fps | follow (camera to output correlation) | flicker ratio |
|---|---|---|---|
| base | 6.59 | 0.831 | 1.14 |
| control_every 2 | 7.26 | 0.826 | 1.01 |
| control_half | 6.70 | **0.747** | 0.96 |
| old fast (control_half, bank_pool 2, depth 266, bank_kv, channels_last) | 8.97 | 0.736 | 0.89 |

`control_half` alone accounts for 0.084 of the 0.095 that "fast" lost in follow, and for 4 of the 31 ms it saved.
It is the cause of the weaker camera following. Why, from the code and the arithmetic:

1. The ControlNet was given a 256 px picture (32x32 latents). SD 2.1 and its ControlNet were trained at 512 px and
   up; at 256 px objects are half the size the network expects.
2. Its residuals were then enlarged 2x with bilinear interpolation. The UNet's 64x64 skip connections got maps
   with no detail finer than 16 pixels. Fine structure could no longer come from the control side.
3. A bug: the noisy latent was taken at every other sample (positions 0, 2, 4...), the depth map was averaged
   (centres 0.5, 2.5...). The two were half a latent (4 pixels) apart, and the picture part was aliased.

Point 3 is fixed (`_half_latent`: the clean part is averaged 2x2, the noise is taken at every other sample so its
level stays right; tested). Points 1 and 2 cannot be fixed without training, and the option buys 4 ms. **It is out
of every preset.** It stays as an option.

`bank_pool` and `depth_size` were never measured alone. Both remove detail by construction (banked values become
2x2 averages; the depth map comes from a smaller picture), so they are the suspects for the softness that is left
(flicker ratio 0.96 to 0.89). `bank_pick` is new: the same saving as `bank_pool` but with one real token per 2x2
cell, so banked values stay sharp. The "attrib" group of the sweep measures each alone, with sharpness numbers.

New presets (`--sd-preset`):

| preset | options | cost in the picture |
|---|---|---|
| `fast` | channels_last, bank_kv, skip_similar | none by construction: the arithmetic is the plain engine's (checked to 1e-5 on the tiny models). Speed gain unknown until run; smaller than the old fast |
| `faster` | fast + bank_pool 2, depth_size 266, control_every 2 | small: softer banked texture, one frame of lag in structure on fast motion |
| `fastest` | faster + gen_scale 0.75 with the guided upscaler, deep_every 2, attn_down 2 | never run on real weights |
| `fast-r6`, `faster-r6` | the round 6 option sets. They use the corrected half-size sampling of `control_half` (point 3 above), so their picture and their `follow` will not match results/round6 exactly | close to round 6; not re-measured |

`--compile` stays separate.

## 3. The ideas, ranked by expected gain for the risk

Estimates are for a T4 at 512 px unless said. "Risk" is risk to the picture.

| # | Idea | Option | Expected gain | Risk | State |
|---|---|---|---|---|---|
| 1 | Paint at 384 px, enlarge with the camera frame as guide | `gen_scale=0.75 upscale=guided` | 152 to about 117 ms (a 384 px stream measured 115) | low to medium: detail finer than 1.3 px is the camera's or none | implemented |
| 2 | Compile, and try CUDA graphs and TensorRT | `compile=default`, `reduce-overhead`, `backend:torch_tensorrt` | measured 16 to 19% with default; the others unmeasured. NVIDIA reports 1.5x for Torch-TensorRT fp16 on FLUX [20] | none | default was there; TensorRT path added, never run |
| 3 | Inner UNet blocks every other frame | `deep_every=2` (+ `control_every=2`) | about 20 to 30 ms per frame on average; frame times alternate | medium: coarse structure one frame late on motion | implemented |
| 4 | Key frames, optical-flow warp in between | `key_every=2` | mean frame time nearly halves (a warp is 5 to 10 ms) | medium to high: ghosting, texture that swims; needs the server to pace frames (section 5) | implemented in the engine; server pacing not wired |
| 5 | Fewer keys in the 64x64 self-attention | `attn_down=2` | 8 to 15 ms | low to medium: fine texture | implemented |
| 6 | Repaint only the square that changed | `roi=256` | 2x or more on those frames | low when it applies; applies only with a still camera and a small subject | implemented |
| 7 | Pooled bank with real tokens | `bank_pool=2 bank_pick` | as bank_pool | low | implemented |
| 8 | No ControlNet, layout from a blurred start image | `control=none start_blur=12` | 22 ms (+ the depth estimate, about 15) | high: may not hold layout | options exist, untried |
| 9 | A learned 2x upscaler | `upscale=model` | negative at 384 to 512 on a T4 (see 4.1) | low | loader implemented, no weights |
| 10 | A smaller one-step model with built-in control | none | 3x to 10x | new model, new look | needs training or a new base (section 7) |

A rough budget, all estimates: `fast` + `gen_scale 0.75 guided` + `compile` is about 85 ms on a T4 (12 fps), about
21 fps on an L4, with little cost. `fastest` + `compile` is about 60 ms on a T4 (16 fps), about 30 fps on an L4,
with the costs of rows 3 and 5. Warped in-between frames on top double the frame count on either.

## 4. What each one is

### 4.1 Paint small, show large (`gen_scale`, `upscale`, `sharpen`)

Encode, UNet, ControlNet and decode run at `gen_scale` times the size (rounded to 16 px); the result is enlarged to
the stream's size. The stream, the depth input and the page do not change size. Ways to enlarge:

* `bilinear`, `bicubic`: free, soft.
* `latent`: enlarge the latent, decode at full size. The decoder draws the detail. Decode costs the full 18 ms.
* `guided`: bilinear, plus the fine detail the camera frame lost when it was made small, times a gain per place and
  per colour channel. The gain is the local slope of painted colour against camera brightness (the guided filter's
  "a" [1][2]). Where the painting does not follow the camera the slope is about 0 and nothing is added, so painted
  texture is never blurred and camera texture is never copied in. Where both have the same edge, the edge gets the
  camera's sharpness, with the painting's colours, also when the contrast is inverted. The same idea as joint
  bilateral upsampling [3] and as pan-sharpening in satellite imaging. With `upscale_guide=depth` and a supplied
  depth map (the 3D scene) the guide is the exact depth map. A few box filters: about 1 ms on a GPU (estimate; 27
  ms on two busy CPU cores here).
* `model`: Real-ESRGAN's compact network (SRVGGNetCompact, BSD-3-Clause [4]); `upscale_model` is a checkpoint path.
  The arithmetic says it does not pay here: a 16-layer, 64-channel compact net on a 384 px picture is about 87
  G multiply-adds, against a saving of about 175 G in the UNet (400 G at 512 px, a figure from memory). SPAN, the NTIRE 2024
  winner, reports 13 to 50 ms per image depending on scale on its test GPU [5]. On an overhead-bound T4 that eats
  the gain. It would pay at 256 to 512, but SD 2.1 does not paint well at 256 px. NVIDIA's RTX Video Super
  Resolution is a driver and SDK feature, not usable from PyTorch on Colab.
* `sharpen`: an unsharp mask on the final picture. Games do the same pair: FSR 1 is a spatial upscale plus
  contrast-adaptive sharpening [6].

What games do beyond this, DLSS 2 and FSR 2, is temporal accumulation: render each frame at low resolution with a
sub-pixel jitter and add it to a history that is moved along motion vectors. It needs motion vectors and a jittered
render. The 3D page could supply both; the camera cannot. Not implemented.

### 4.2 Key frames and warping (`key_every`, `flow`, `warp_to`)

With `key_every=N` only every Nth frame is painted. The others are the last painted frame moved along the optical
flow between the two camera frames. Flow is OpenCV's DIS [7] on the CPU at 256 px: 3 to 8 ms on a busy core here,
and it found a 6 by 4 px shift to within 0.2 px. Where the moved camera frame does not match the real one (something
new came into view, or the flow is wrong), the pixel is not trusted. There the engine shows `a * brightness + b` of
the new camera pixel, with a and b the key frame's local colour fit. That is bilateral guided upsampling's trick of
carrying an expensive operator to new pixels with local affine models [8]. It has the right shapes and colours and
no painted texture. `flow=none` uses the fit everywhere: exact motion, soft texture, no CPU work.

Analogies: DLSS 3 and FSR 3 frame generation interpolate between two rendered frames, which adds a frame of delay.
VR headsets instead re-project the last rendered frame to the newest head pose (asynchronous timewarp), which adds
none. This is the second kind. Learned flow would be better at occlusions: NeuFlow v2 reports over 20 fps at 512x384
on a Jetson Orin Nano [9]; it needs weights and its licence was not confirmed. RAFT-small is in torchvision.

Honest limits. Texture that the model paints differently every frame is frozen between key frames and then jumps:
with fixed noise and the bank the jump should be small, but it is not measured. Thin moving things leave trails
where the flow is wrong and the match test does not catch it. The warp follows the camera's motion, not the model's.

### 4.3 Region of interest (`roi`)

The engine keeps the last picture and the camera frame it shows. If every 16 px block that changed since then fits,
with padding, inside one `roi` x `roi` square, only that square goes through the model. It is cut from the whole
frame's control map and from the whole frame's fixed noise, it reads the feature bank without writing it, and it is
blended in with a feathered edge. A full pass runs when too much changed, when a setting or the prompt changed, and
every `roi_refresh` frames. A frame in which nothing changed costs no pass.

It wins with a still camera and a small moving subject: a 256 px square is a quarter of the latents. It cannot win
when the camera moves, when the subject fills the frame (a webcam head and shoulders), or when lighting changes
everywhere. Risks: the square is painted with less context than the full frame, so its colours can differ from the
cached background; the feather hides the seam, not a colour shift. The background does not update between
refreshes. The depth estimate still runs on the whole frame.

### 4.4 The UNet itself (`attn_down`, `deep_every`)

* **`attn_down=2`** is ToDo [10]: in the largest self-attention layers the queries stay, the keys and values are
  every other token in each direction. The paper reports about 2x for SD at common sizes over many steps, with
  better high-frequency detail than token merging. ToMe [11] merges up to 60% of tokens for up to 2x; its gain
  shrinks with efficient attention and small images, and it needs an unmerge step, so I chose ToDo. Here only the
  five 64x64 layers qualify, so the gain is a fraction of the UNet.
* **`deep_every=N`** is DeepCache [12] turned sideways. DeepCache reuses the UNet's inner features between adjacent
  denoising steps (2.3x on SD 1.5 at 50 steps). We have one step, but adjacent *frames* share the noise and the
  timestep, and differ only by motion, so the inner features (16x16 and 8x8) change slowly. On frames in between
  only conv_in, the first down block and the last up block run. Those are the 64x64 blocks, the expensive ones, so
  a shallow pass is still 40 to 50% of a full one. Sound as long as coarse structure moves less than a coarse cell
  (32 to 64 px) per frame; beyond that, coarse structure lags a frame while fine detail is current. On a still
  scene it is exact (tested). Pair it with `control_every`, which holds the ControlNet residuals on the same frames.
* Dropping the bank from the 32x32 layers (`bank_max_tokens=256`) was already possible; it is in the sweep.

### 4.5 Softer control (`control_soft` and friends)

The owner's observation is right: a depth ControlNet at full weight reproduces the primitive's outline. There are
two more carriers of that outline (docs/CONTROL.md): the start image (at strength 0.8 a fifth of the starting latent
is the camera frame) and the fact that one step leaves no "early steps only".

In the engine now, all free:

| option | what it does | published method it approximates |
|---|---|---|
| `control_blur` (px) | Gaussian blur of the depth map | what LooseControl [13] gets by training on box-shaped depth: layout without outline. Ours is a blur, not their LoRA |
| `control_grow` (px) | near things grow before the blur | none; thickens thin limbs |
| `control_fine` (0..1) | weight of the finest residual, rising geometrically to 1 at the mid block | 0.1 is exactly diffusers' `guess_mode` weights; the same shape as A1111's "my prompt is more important" |
| `control_blocks` | `mid`, `coarse` (mid + 16x16 and 8x8), `down` | coarse-only control |
| `start_blur` (px) | blur of the frame the picture is started from | none; removes the outline from the img2img start |
| `control_soft` (0..1) | one knob: map blur and start blur of 16 px times the value, fine weight (1 - value) squared | the three above together. Live: the page can send `{"type":"mod","control_soft":0.6}` |

SmartControl [14] lowers the control weight locally where prompt and control disagree, with a trained predictor;
that is the principled version of this knob. Not implemented.

More modern control, and whether it is cheaper than our ControlNet (about 22 ms):

* **ControlNet-XS** [15]: SD 2.1 depth weights exist, 14 M parameters against about 360 M. Cheaper, but tighter, not
  looser, and its diffusers pipeline is deprecated. A speed option only.
* **T2I-Adapter**: no SD 2.1 weights. **IP-Adapter**, **GLIGEN**: no SD 2.1 weights (docs/CONTROL.md).
* **Region prompts by cross-attention masks** [16]: no new network and almost no cost. The 3D page knows each
  object, so it can render an object-ID mask. This is the best next step for "semantic regions"; whether one
  SD-Turbo pass obeys the masks is not known. Not implemented: it needs the mask from the page.
* **One-step models with control built in**: pix2pix-turbo [17] is SD-Turbo with LoRA and no ControlNet (edges and
  sketches; depth would need training). FlashControl [18] (NeurIPS 2026) is a one-step SD 2.1 student with depth,
  canny, segmentation and pose in a single stream. It reports 0.043 s per 512 px image on an A100 (the table does
  not say for which of its three backbones). No code or weights found.
  SDXS [19] shows depth and canny in the paper but released only a sketch ControlNet for its own small UNet.

So: no drop-in today is both softer and faster. The free knob above is the practical answer; a trained
loose-control LoRA or a single-stream student is the real one (section 7).

## 5. What the server would need for warped frames to look smooth

`step()` answers one camera frame at a time and the server always takes the newest. So with `key_every=2` a painted
frame (100 ms) is followed 5 ms later by a warp of it to the then-newest camera frame, then nothing for 100 ms.
That lowers the delay of what is on screen. It does not make motion smoother.

For smooth motion the server should call `eng.warp_to(frame)` from a second thread for each camera frame that
arrives while a pass is running, and send those. `warp_to` only reads the stored key frame, so this is safe. Not
wired: it changes the server's work loop, which was outside this task.

## 6. Running the sweeps

```
python bench/sd_bench.py --video bench/clips/webcam_person.mp4 --out out/sd_speed2 --sweep bench/sweeps/sd_speed2_short.json
python bench/sd_bench.py --video bench/clips/webcam_person.mp4 --out out/sd_speed2_full --sweep bench/sweeps/sd_speed2.json
python bench/sd_bench.py --video bench/clips/world_rgb.mp4 --depth-video bench/clips/world_depth.mp4 --out out/sd_soft --sweep bench/sweeps/sd_speed2_soft.json
```

Per entry the result has fps, the time split (`ms.post` is flow, warp and compositing), the counts of warped, roi
and shallow frames, and sharpness: `sharp` (mean gradient), `sharp_rms` (RMS gradient), `sharp_at_edges` (output
gradient where the camera has its strongest edges), `edge_corr` (how well output edges sit on camera edges). Use
`sharp_rms`, not `sharp`, to see blur: the mean gradient of a clean edge does not change when the edge widens.
Each group starts with its own baseline. Each entry has a `note` with what I expect.

Live: `python -m cosmos_stream.server --engine sd --sd-preset fast --sd-opt gen_scale=0.75 --sd-opt upscale=guided --compile`.

## 7. What would need training

1. **A student for this exact pipeline**: one small UNet that takes the depth map directly (pix2pix-turbo's or
   FlashControl's single-stream form), distilled from SD-Turbo + ControlNet + bank outputs. Removes the ControlNet
   and can halve the UNet. SDXS reports 6.3 ms for its UNet [19]; its training code is not released, DMD2's is.
2. **A loose-control LoRA for the SD 2.1 depth ControlNet** (LooseControl's recipe: rank 8, about 200 steps, depth
   re-rendered as boxes and capsules). Minutes on one GPU once the pairs exist.
3. **An upscaler trained on this style** (384 px paint to 512 px paint pairs from the engine itself), small enough to
   beat the arithmetic in 4.1: a few 32-channel layers.
4. **A ControlNet-XS-sized control for SD-Turbo**, if the ControlNet's 22 ms is still worth chasing after 1.

## 8. Not tested

* Any of the second set on a GPU, in fp16, or on real weights: speed, look, steadiness.
* `compile` with CUDA graphs or TensorRT together with the new options (only the aot_eager and inductor CPU
  backends ran here).
* MPS. The new code avoids operations the project knows to fail there (bicubic falls back to bilinear), by a source
  scan only.
* The learned upscaler with a real checkpoint (the loader was tested with random weights in Real-ESRGAN's layout).
* DIS flow on real camera footage; `key_every` with the live server.
* `roi` on a real clip. Neither test clip has a still camera with a small subject.

## Sources

Pages were read through a summarising fetch on 31 Dec 2026; re-read a number before quoting it. [1][2][3][6] are
from memory, not fetched.

1. Guided image filtering, He, Sun, Tang, TPAMI 2013: https://kaiminghe.github.io/eccv10/
2. Fast guided filter: https://arxiv.org/abs/1505.00996
3. Joint bilateral upsampling, Kopf et al., SIGGRAPH 2007: https://johanneskopf.de/publications/jbu/
4. Real-ESRGAN (BSD-3-Clause; compact "general-x4v3" and "animevideov3" models): https://github.com/xinntao/Real-ESRGAN
5. SPAN: https://arxiv.org/abs/2311.12770 , https://github.com/hongyuanyu/SPAN
6. FidelityFX Super Resolution 1 (EASU + RCAS): https://github.com/GPUOpen-Effects/FidelityFX-FSR
7. DIS optical flow: https://arxiv.org/abs/1603.03590 ; OpenCV class: https://docs.opencv.org/4.x/de/d4f/classcv_1_1DISOpticalFlow.html
8. Bilateral guided upsampling: https://research.google/pubs/bilateral-guided-upsampling/ ; HDRNet: https://arxiv.org/abs/1707.02880
9. NeuFlow v2: https://arxiv.org/abs/2408.10161
10. ToDo, token downsampling: https://arxiv.org/abs/2402.13573
11. Token merging for Stable Diffusion: https://arxiv.org/abs/2303.17604
12. DeepCache: https://arxiv.org/abs/2312.00858
13. LooseControl: https://arxiv.org/abs/2312.03079
14. SmartControl: https://arxiv.org/abs/2404.06451
15. ControlNet-XS: https://arxiv.org/abs/2312.06573 , https://huggingface.co/UmerHA/ConrolNetXS-SD2.1-depth , https://huggingface.co/docs/diffusers/main/en/api/pipelines/controlnetxs
16. Training-free regional prompting: https://arxiv.org/abs/2411.02395 ; layout guidance: https://arxiv.org/abs/2304.03373
17. pix2pix-turbo: https://arxiv.org/abs/2403.12036 , https://github.com/GaParmar/img2img-turbo
18. FlashControl: https://arxiv.org/abs/2610.22537
19. SDXS: https://arxiv.org/abs/2403.16627 , https://github.com/IDKiro/sdxs
20. Torch-TensorRT for diffusion models (NVIDIA): https://developer.nvidia.com/blog/double-pytorch-inference-speed-for-diffusion-models-using-torch-tensorrt/ ; as a torch.compile backend: https://pytorch.org/TensorRT/tutorials/_rendered_examples/dynamo/torch_compile_stable_diffusion.html
21. StreamDiffusion (similarity filter, TensorRT): https://arxiv.org/abs/2312.12491
