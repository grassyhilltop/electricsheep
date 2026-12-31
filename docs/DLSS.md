# Can DLSS make the stream faster?

Written 31 Dec 2026. Research plus one script. **Nothing here has been timed on a GPU yet**; section 6 says what was
run. Numbers marked "published" are the vendor's, not ours.

## 1. Short answer

* **DLSS itself: no.** It is a game-engine feature. It needs things a painted video frame does not have, and it has no
  Python or CUDA entry point.
* **NVIDIA does ship the thing the owner imagined**, under another name: Video Super Resolution in the Video Effects
  (Maxine) SDK. Since 2026 it has a Python package that takes a torch tensor on the GPU. It is worth one test on Colab.
* **An upscaler saves time only if we paint fewer pixels.** We already do (`gen_scale=0.75`: paint 384, show 512). A
  better upscaler makes that mode look better, or lets us show 768. It does not make the UNet faster.
* **The larger win is frame rate, not pixels, and only for the 3D scene:** the page knows exact depth and camera
  motion, so it could re-project each painted frame to 60 fps itself. That is the idea behind DLSS frame generation and
  VR "timewarp", done in WebGL. Not built.

## 2. Why DLSS does not fit

* **Inputs.** DLSS Super Resolution needs, per frame: the low-resolution colour, a depth buffer, per-pixel motion
  vectors, and the sub-pixel camera jitter used for that frame [1]. It builds detail from several jittered frames. A
  diffusion output has no jitter and no motion vectors. Frame Generation needs depth and motion vectors too [2]. Ray
  Reconstruction is for ray-traced noise.
* **Integration.** It is called through Streamline/NGX from a Direct3D 11/12 or Vulkan device [1]. There is no CUDA or
  Python interface. On Linux it works for Vulkan and Proton games [3]; the Frame Generation guide lists Windows
  requirements only [2].
* **GPUs.** RTX cards. DLSS 4.5 (January 2026) brought a second-generation transformer model to all of them, at a
  larger cost on RTX 20 and 30 [4]. Whether NGX loads on a T4 or L4 in a headless Colab VM, I could not confirm from a
  primary source. Given the above it does not matter.

## 3. What does upscale plain video

| Product | Takes plain frames | Linux | Python | T4 | Note |
|---|---|---|---|---|---|
| **Video Effects SDK, `VideoSuperRes`** | yes | yes | `pip install nvidia-vfx`, `import nvvfx` [5] | yes, except the two "streaming" modes [6] | up to 4x; also denoise and deblur modes; proprietary licence; Linux driver 570.190+, 580.82+ or 590.44+ |
| Video Effects SDK, `VideoFrameGeneration` | yes (two frames in, one between out) | yes | same package | **no**; Ada, Hopper, Blackwell only (L4 yes, A100 no) [5][6] | published 1.29 ms at 720p on an L40 |
| RTX Video SDK, and RTX Video in Chrome/Edge/Firefox | SDK yes; browsers: video they play | no (Windows) [7][8] | no | n/a | our page draws frames to a canvas; I found no source that the browser filter applies there, and expect not |
| Optical Flow SDK, NvOFFRUC | yes (frame interpolation) | yes | no official binding | Turing and later [9] | C library, CUDA or D3D11 surfaces |

Published T4 times: the SDK's plain "Upscale" filter 0.53 ms (720p to 1080p) [6]; the older "Super Resolution" effect
3.11 ms (360p to 720p) [10]. The current tables give **no T4 time for `VideoSuperRes`**. So: expected a few
milliseconds for 384 to 512; not known until run. The risk is Colab's driver version.

`VideoSuperRes.run()` takes a `(3, H, W)` float32 CUDA tensor in 0..1 and returns DLPack [5]: no copy to the CPU.

## 4. Does it buy speed? The arithmetic

Measured on a T4 (results/round7): at 512 px the UNet and ControlNet take 109 ms, the decode 18 ms. The fastest mode
runs at 21.5 fps, about 46 ms a frame, already painting at 384 px.

* An upscaler that costs 3 ms instead of the guided upscaler's cost (not yet timed alone on a T4) changes the frame
  rate by a few percent at most.
* What it could change is the picture. "Fastest" is soft (sharpness ratio 0.67 against 0.80). A learned upscaler
  redraws edges; it may also shimmer or change the painted style.
* Painting at 256 px and enlarging 2x would be a real speed gain, but an upscaler cannot bring back what was never
  painted. Not recommended without a look.

## 5. The 3D scene: re-projection in the page

For the 3D scene the page renders depth itself and knows every camera move. That is exactly what frame generation
needs. Method (asynchronous reprojection, as in VR headsets [11]):

1. The page keeps the depth map and camera matrices of each frame it sends. Painted frame *k* comes back as a texture.
2. On every display refresh (60 Hz) the page renders the scene's depth for the camera **now**. A fragment shader
   takes each pixel's depth, finds its 3D point, projects it into camera *k* and reads the painted colour there. For
   moving objects it uses the object's pose at time *k*.
3. If the depth stored for frame *k* at that spot is clearly nearer than the point, the point was hidden then: a
   **disocclusion**. Fill from neighbours or from the previous painted frame.

Result: 60 fps motion from 10 to 20 painted frames, and the camera responds at once, which hides most of the network
delay. Costs: smeared strips where something was hidden (until the next painted frame, 50 to 100 ms); paint that
sticks to surfaces and then jumps when a new painting arrives. Scenes made by model code in the sandbox give the page
pictures, not matrices, so only the built scenes can do this. The engine's `key_every` does a rough version on the
server with estimated flow; this one uses exact geometry and costs the server nothing.

A webcam has no depth or motion vectors: only interpolation between two painted frames is possible, which adds one
frame of delay.

## 6. Verdict, ranked by gain for effort

**Colab GPU server**

1. **Re-projection in the page for the 3D scene.** Largest visible gain (60 fps, instant camera). Medium effort: one
   shader and frame bookkeeping. Not built, not tested.
2. **Enlarge and sharpen in the browser** (an FSR 1 or CAS shader in WebGL/WebGPU; FSR 1 is MIT [12]). The server
   sends the 384 px picture: a smaller JPEG and no server time. Small effort. Works on the Mac too. Not built.
3. **`nvvfx` Video Super Resolution on the server**, if the test shows a better picture than `guided` for a few
   milliseconds. Small effort after the test. Not wired into the engine yet, on purpose: no number supports it.
4. **`nvvfx` frame generation on an L4** for webcam input. Not on a T4. Adds a frame of delay. Untested.
5. **DLSS proper.** No.

**Mac**

* MetalFX (with frame interpolation in macOS 26) is the DLSS twin: it needs a Metal renderer with depth and motion
  [13]. Not reachable from a Python server or a browser.
* Video Toolbox `VTFrameProcessor` in macOS 26 has **low-latency super resolution** and **low-latency frame
  interpolation** for plain frames, made for video calls [14][15][16]. This is the Mac's match for `nvvfx`. It takes
  pixel buffers; from Python it would need PyObjC or a small Swift helper. Untested; I did not confirm PyObjC covers it.
* Items 1 and 2 above run in the browser, so they apply to the Mac unchanged.

## 7. The test

`bench/upscale_bench.py` enlarges small frames with plain filters, the engine's guided upscaler,
FSR 1 rewritten in torch, two Real-ESRGAN compact nets [17], a 2x SPAN net [18] and `nvvfx`. It reports milliseconds
per frame, sharpness, flicker and a side-by-side sheet. Its header has the details and licences. The default run is
360 to 480 px and 360 to 720 px, not 384 to 512: the test clip is 480 px high, so 480 is the only size with a true
frame to compare against (psnr, sharpness ratio). The ratio is the engine's 0.75. For times at the engine's own
sizes add `--small 384 --targets 512,768`; that run has no picture scores against a true frame.

Run so far, CPU only: `--dry` on random frames; the filters on the real clip; the two Real-ESRGAN checkpoints through
the engine's loader (3 frames; at 384 to 480 they scored 32 to 33 dB against the true frame, bicubic 43.5: they
redraw the picture). **Not run:** any GPU timing, `nvvfx`, SPAN. The FSR 1 code follows AMD's shader but was not
compared with its output.

## Sources

1. Streamline, DLSS programming guide: https://github.com/NVIDIA-RTX/Streamline/blob/main/docs/ProgrammingGuideDLSS.md
2. Streamline, DLSS Frame Generation guide: https://github.com/NVIDIA-RTX/Streamline/blob/main/docs/ProgrammingGuideDLSS_G.md
3. NVIDIA data-centre driver guide, DLSS on Linux: https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/620/gaming.html
4. NVIDIA, DLSS 4.5 announcement: https://www.nvidia.com/en-us/geforce/news/dlss-4-5-dynamic-multi-frame-gen-6x-2nd-gen-transformer-super-res/
5. nvidia-vfx on PyPI (0.2.1.0, 18 Dec 2026): https://pypi.org/project/nvidia-vfx/ ; API: https://docs.nvidia.com/maxine/vfx-python/latest/api.html
6. Video Effects SDK, Linux performance reference: https://docs.nvidia.com/maxine/vfx/latest/LinuxVFXSDK/PerformanceReference.html ; supported GPUs: https://docs.nvidia.com/maxine/vfx/latest/LinuxVFXSDK/InstalltheVFXSDK.html
7. RTX Video SDK: https://developer.nvidia.com/rtx-video-sdk/getting-started
8. NVIDIA, RTX Video Super Resolution: https://blogs.nvidia.com/blog/rtx-video-super-resolution
9. Optical Flow SDK, NvOFFRUC guide: https://docs.nvidia.com/video-technologies/optical-flow-sdk/nvfruc-programming-guide/index.html
10. Video Effects SDK 1.1.0, performance reference: https://docs.nvidia.com/maxine/vfx/1.1.0/LinuxVFXSDK/PerformanceReference.html
11. Meta, Asynchronous Timewarp Examined: https://developers.meta.com/horizon/blog/asynchronous-timewarp-examined/ ; ASW 2.0: https://developers.meta.com/horizon/blog/developer-guide-to-asw-20/
12. AMD FidelityFX FSR 1: https://github.com/GPUOpen-Effects/FidelityFX-FSR
13. Apple, MetalFX frame interpolation: https://developer.apple.com/documentation/metalfx/interpolating-frames-with-metalfx
14. Apple, VTLowLatencySuperResolutionScalerConfiguration: https://developer.apple.com/documentation/videotoolbox/vtlowlatencysuperresolutionscalerconfiguration
15. Apple, VTLowLatencyFrameInterpolationConfiguration: https://developer.apple.com/documentation/videotoolbox/vtlowlatencyframeinterpolationconfiguration
16. Apple, WWDC 2025 session 300: https://developer.apple.com/videos/play/wwdc2025/300/
17. Real-ESRGAN: https://github.com/xinntao/Real-ESRGAN (weights: release v0.2.5.0)
18. SPAN: https://arxiv.org/abs/2311.12770 ; checkpoint: https://huggingface.co/Phips/2xHFA2kSPAN ; spandrel: https://github.com/chaiNNer-org/spandrel

Sources 3 to 16 were read through a summarising fetch; re-read a number before quoting it elsewhere.
