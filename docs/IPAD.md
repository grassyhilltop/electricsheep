# Electric Sheep on an iPad

Written 31 Dec 2026 on Linux, with no iPad, Mac or Xcode. Nothing here ran on an iPad. "Published" is someone
else's number, "expected" is arithmetic. One thing was built and tested here: the studio as a home-screen app.

## The short answer

* **Yes, an iPad Pro can run both models. No, it cannot be a true always-on server.** iPadOS only lets an app serve
  while it is on screen. With the app in front, plugged in, auto-lock off, it works as an appliance.
* **No existing app runs our diffusion pipeline.** None offers a frame-by-frame SD-Turbo + ControlNet API. For the
  language model there is one: a store app that serves GGUF models over an Ollama and OpenAI style API.
* **Linux-shell apps cannot reach the GPU.** Safari can (WebGPU), with no published SD-Turbo speed on Apple chips.
* **The real route is a small Swift app**: a web view with our studio, Core ML for the graphs the owner already
  converted, MLX Swift or llama.cpp for the language model. Two to three weeks.
* **Today**: the iPad is a good front end to a Mac or Colab server. The studio is now installable for that.

## 1. Hardware

| | iPad Pro M4 (2024) | iPad Pro M5 (Oct 2025) |
|---|---|---|
| Memory | 8 GB (256, 512 GB) or 16 GB (1, 2 TB) | 12 GB (256, 512 GB) or 16 GB (1, 2 TB) [1][2] |
| Memory bandwidth | 120 GB/s | 153 GB/s [3] |
| GPU, Neural Engine | 10-core, 16-core | 10-core, 16-core [1] |

**Memory an app may use.** Apple publishes no figure. Reported: about 5 GB by default, about 12 GB with the
increased-memory-limit entitlement on a 16 GB iPad [4]; a 2026 thread says iPadOS 26.4 cut the default on an 8 GB
iPad from 6 to 3 GB (title only read) [5]. Ask `os_proc_available_memory()` at run time [6]. Our load, expected: UNet + depth ControlNet in fp16 about 2.3 GB, text
encoder 0.65 GB, depth model and TAESD under 0.2 GB (sizes from `docs/COREML.md`), plus the language model: Gemma 4
E2B (the base of Bolt E2B) took 3.0 GB in MLX Swift 4-bit and far less resident with llama.cpp's memory mapping on
an iPhone 17 Pro [7]. About 6 to 7 GB in all. **Use a 16 GB model.** 12 GB is tight; 8 GB needs 6-bit weights,
which Apple recommends on iOS anyway [8] (our own bit-depth test was on Cosmos, not SD-Turbo).

**Diffusion speed, published.** Apple's table: SD 2.1-base, 512 px, 6-bit, Neural Engine, 3.07 steps/s on an iPad
Pro M2 and 2.19 on an M1 [8]. That is 0.33 s per UNet step, without a ControlNet, three chip generations back.
Apple recommends the Neural Engine on iPadOS [8]. Nobody publishes SD-Turbo + ControlNet on an M4 or M5 iPad; the
one Draw Things iPad timing found is an unclear forum post [10]. **Expected**: the M5 Max does the fused graph in 44
to 47 ms on a 40-core GPU; the iPad's M5 has 10 GPU cores, so roughly 150 to 200 ms, 5 to 7 fps, before heat. The
Neural Engine may beat that. It has to be measured.

**Language model speed, published.** iPhone 17 Pro, Gemma 4 E2B: 61 tokens/s LiteRT-LM, 49 MLX Swift 4-bit, 39
llama.cpp Q4_K_M; no iPad result exists [7]. Expect at least these on an M5 iPad. Apple measured M5 against M4 in
MLX: 19 to 27 % faster generation, up to 4× faster first token [3].

**Heat.** Published: 3DMark's stress test drops the M5 iPad Pro from 8,881 to 6,860 (23 %) [11]; in a game the M4
throttled after 9 minutes, the M5 after about 17 [12]; the iPhone's MLX run fell from 46 to 25 tokens/s in ten
minutes [7]. Plan on about three quarters of the first minute's speed.

## 2. Can a server run on iPadOS

* **In front: yes.** An app may listen on a socket; store apps do. The Local Network prompt must be accepted and
  Bonjour needs `NSBonjourServices`; loopback (127.0.0.1) is exempt [13].
* **In the background: no.** A suspended app's listening socket may be reclaimed; Apple says close it [14]. The
  store app that serves models "runs while LLM Server is open on screen" [15].
* **iPadOS 26 `BGContinuedProcessingTask`** can use the GPU in the background, only on iPads with an M3 or newer
  [16]. It is for a job the user starts, with a progress bar, that ends. Not a server.
* **Silent audio, location, PiP** tricks are rejected by App Review under 2.5.4 [17]. A personal build is not
  reviewed, but background GPU use exists only for the task type above [16].
* **What works**: the app in front, Auto-Lock "Never", on power, optionally Guided Access [18]. In Stage Manager
  or Split View it stays active while visible beside Safari (expected, untested).
* **Safari on the same iPad** can reach the app at 127.0.0.1 only while the app is visible too (expected). Simpler:
  the page lives inside the app (section 6).

## 3. Existing apps

* **LLM Server** (Linosec, $24.99, v5.2.0 of 16 Dec 2026): llama.cpp with Metal, GGUF from Hugging Face, OpenAI,
  Anthropic and Ollama style endpoints, also `/v1/images/generations` with Stable Diffusion; foreground only [15].
  **This can serve Bolt E2B's GGUF to our scene agent today** (the studio's Address field, or `--llm-url` on our
  server). Untested. Its image endpoint is prompt-to-image per request: no ControlNet input listed, not real time.
* **AI Chat: Local LLM, GGUF & MLX** and **Local LLM Server** list a similar server mode [19]. Not checked further.
* **Draw Things**: its own engine (open source, GPL-3), ControlNet, a gRPC server for **Mac and Linux** that an
  iPad can *offload to*, and an HTTP API on port 7860 on the Mac [9][20][21]. I found no evidence that the iPad app
  can itself serve. It is the wrong direction for us.
* **Apple's Foundation Models** gives an app Apple's own model; iOS 27's **Core AI** is the new way to bring your
  own [22]. Neither is a server; LLM Server wraps both [15].
* PocketPal, LLM Farm, Enchanted, Locally AI, MLC Chat: no server mode found (not proof of absence). Shortcuts: not
  researched.

## 4. Linux-shell apps

* **a-Shell**: native commands, Python with pure-Python `pip` only, C compiled to WebAssembly with "no sockets, no
  forks"; suspended in the background [23]. No torch, no GPU.
* **iSH**: user-mode x86 emulation by threaded interpretation, no code generation [24]. CPU only and slow.
* **UTM SE**: emulation without JIT. On iOS 26, JIT for side-loaded apps needs a debugger trick (StikDebug) that
  differs per chip and breaks between releases [25].

None of these can run our Python with the GPU, with or without JIT: an emulated Linux guest has no Metal device.
Metal is only open to a native app's own process.

## 5. All in the browser

* **WebGPU ships in Safari 26 on iPadOS**; WebKit names Transformers.js and ONNX Runtime as working [26].
* **SD-Turbo in a page**: ONNX Runtime Web's demo takes "within one second" on an RTX 4090 [27]. No Apple-chip
  figure is published. Expect about 1 fps or less on an iPad (a guess), and 2.5 GB of weights in a tab. Safari's
  per-tab memory limit is not published; a WebGPU leak that got the GPU process killed on iPadOS 26 was fixed in
  December 2025 [28].
* **A small model in a page**: WebLLM reports about 90 tokens/s for a 4-bit 3 B model on an M3 laptop [29]. An
  E2B-size model in Safari on an iPad is plausible. Untested. wllama (CPU only) would be slower.
* **Background**: a service worker is stopped when idle and has no long-lived GPU job; a hidden page is paused. A
  page cannot listen on a socket. So no server from a page.
* **Installable page**: on iPadOS 26 any site added to the Home Screen opens as an app [26]. Built, below.

## 6. The native wrapper (recommended build)

A Swift app with three parts. (a) `WKWebView` loads the studio from the app bundle: camera, 3D scene, sound and
scene agent reused unchanged. (b) A local WebSocket server (`NWListener`) speaks our protocol, so the page needs no
change and other devices can use the iPad as a server. (c) Core ML runs the graphs from `docs/COREML.md`; MLX Swift
[30] or llama.cpp runs the language model behind the page's Address field.

To re-implement from Python (`sd_engine.py`, `sd_coreml.py`, `server.py`):

| Piece | Work |
|---|---|
| Server protocol: hello, frames, `need`/acks, `mod`, preview, `/health` | 3 to 4 days |
| One-step scheduler maths, fixed noise, `coef` | half a day (the graph already returns x0) |
| Prompt encode: CLIP tokenizer, text-encoder package, embedding cache | 1 to 2 days |
| `+++` emphasis | half a day |
| Depth: Depth Anything V2 Small as Core ML (Apple publishes one), or the scene's exact depth from the page | 1 day |
| TAESD encode and decode, JPEG in and out, pixel buffers | 1 day |
| Live modulation | 1 day |
| Memory (feature bank) | not portable as is: needs the re-exported graph described in `docs/COREML.md`; 3 to 5 days, uncertain |
| Language model endpoint | 1 to 2 days |
| Re-convert for iPad: 6-bit weights, Neural Engine variant, measure | 2 to 3 days |

**Honest total: two to three weeks for one person with a Mac, without the memory.** A free Apple account installs
it for 7 days at a time [31]; the paid programme gives year-long profiles and TestFlight. Whether a free account may
use the increased-memory entitlement is not verified. **No build was possible here**: Xcode needs macOS.

## Ranked path

1. **This week, zero code.** Add the studio to the iPad's Home Screen and use it as the front end to the Mac or
   Colab server. Camera, touch and sound are on the iPad; the models are elsewhere.
2. **This week, zero code, one purchase.** LLM Server on the iPad with a Bolt E2B or Gemma 4 E2B GGUF; point the
   scene agent at it. This measures tokens/s and heat on the real device.
3. **One day with a Mac.** Run Apple's Core ML Stable Diffusion sample or MLX Swift's `StableDiffusionExample` [30]
   on the iPad with the owner's packages to get a real ms per step, GPU against Neural Engine. This number decides
   whether step 4 is worth it. Under about 4 fps it is not.
4. **Build the wrapper** (section 6), language model first, diffusion second, memory last.

## Built here: the studio as a home-screen app

Files: `docs/manifest.webmanifest`, `docs/sw.js`, `docs/icons/` (192, 512, maskable 512, 180 px touch icon).
`studio.html` is not edited; it needs the lines below.

In `<head>`, after the stylesheet link:

```html
<link rel="manifest" href="manifest.webmanifest">
<meta name="theme-color" content="#0e1013">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="Sheep">
<link rel="apple-touch-icon" href="icons/apple-touch-icon.png">
```

Before `</body>`:

```html
<script>
if ('serviceWorker' in navigator && window.isSecureContext) navigator.serviceWorker.register('sw.js').catch(() => {});
</script>
```

The service worker keeps a copy of the page's own static files, network first, used only when the network fails.
It never answers `/health`, `/ws`, another origin, a non-GET or a partial (video) request, and stores no query
string, so a link's token is not written to disk.

**Measured** (headless Chromium 159, our server with the mock engine on localhost:8748, a patched copy of the
page): the manifest parses, no installability errors; icons load at their stated sizes; the worker registers and
takes the page; the 3D scene streams to the server and back; three `/health` calls made three requests at the
server; the cache held 15 static files, no `/health`, `/ws`, token or video; a changed file was served new; with
the server stopped the page opened from the copy and `/health` failed as it should; with the server back the page
connected again; no page errors.

**Not tested**: Safari, any iPad, the Add to Home Screen flow, the camera inside a home-screen app, the scene
agent's code sandbox while offline.

Things to know:

* The manifest has no `start_url` on purpose. The icon then reopens the address that was added, including
  `?token=`. The token sits in the icon. Add a `start_url` if that is unwanted; the link must then be pasted each time.
* A service worker needs https or localhost. Served by a Mac at `http://192.168.x.x` the page still installs on
  iPadOS 26 (no worker needed [26]) but has no offline copy.
* The GitHub Pages copy is https, so it can only reach `wss://` servers (a tunnel or relay), not `ws://` on the LAN.

## Sources

1. Apple, iPad Pro (M5) announcement: https://www.apple.com/newsroom/2025/10/apple-introduces-the-powerful-new-ipad-pro-with-the-m5-chip/
2. Macworld, M5 iPad Pro specs: https://www.macworld.com/article/2599594/m5-ipad-pro-specs-features-design-release.html
3. Apple ML Research, LLMs with MLX on M5: https://machinelearning.apple.com/research/exploring-llms-mlx-m5
4. MacRumors, iPadOS 15 memory limits: https://www.macrumors.com/2021/09/17/ipados-15-up-to-12gb-ram-high-end-ipad-pro/
5. Apple forums, iPadOS 26.4 per-app limit: https://developer.apple.com/forums/thread/826325
6. Apple, increased-memory-limit entitlement: https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.kernel.increased-memory-limit
7. apple-silicon-llm-bench: https://github.com/john-rocky/apple-silicon-llm-bench
8. Apple, ml-stable-diffusion: https://github.com/apple/ml-stable-diffusion
9. Draw Things, App Store: https://apps.apple.com/us/app/id6444050820
10. MacRumors forum, iPad Pro M4 and SD: https://forums.macrumors.com/threads/ipad-pro-m4-10-core-16gb-much-faster-than-9-core-8gb-for-sd.2426657
11. PhoneArena, iPad Pro M5 review: https://www.phonearena.com/reviews/apple-ipad-pro-13-inch-m5-review-a-fantastic-overkill_id7762
12. Notebookcheck, M5 against M4 under load: https://www.notebookcheck.net/iPad-Pro-M5-AAA-gaming-test-shows-Death-Stranding-running-at-1080p-high-settings-without-any-upscaling-or-thermal-throttling.1145228.0.html
13. Apple, TN3179 local network privacy: https://developer.apple.com/documentation/technotes/tn3179-understanding-local-network-privacy ; loopback: https://developer.apple.com/forums/thread/650810
14. Apple, TN2277 Networking and Multitasking: https://developer.apple.com/library/archive/technotes/tn2277/_index.html
15. LLM Server, App Store: https://apps.apple.com/us/app/llm-server/id6762212937
16. Apple forums, background GPU: https://developer.apple.com/forums/thread/801229 ; entitlement: https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.background-tasks.continued-processing.gpu
17. Apple forums, 2.5.4 rejections: https://developer.apple.com/forums/thread/826849 , https://developer.apple.com/forums/thread/709722
18. Apple, Guided Access: https://support.apple.com/en-us/111795 (from memory, not re-read)
19. App Store: https://apps.apple.com/app/id6756705802 , https://apps.apple.com/app/id6757007308 (search summaries only)
20. Draw Things community repository: https://github.com/drawthingsai/draw-things-community
21. Draw Things HTTP API notes: https://gist.github.com/xeoncross/a84b2ebcf48f13d4f9cb2f87fba0407b
22. Apple, WWDC26 frameworks: https://www.apple.com/newsroom/2026/06/apple-aids-app-development-with-new-intelligence-frameworks-and-advanced-tools/
23. a-Shell: https://github.com/holzschu/a-shell
24. iSH: https://github.com/ish-app/ish
25. StikDebug: https://github.com/StephenDev0/StikDebug ; iOS 26.4 report: https://piunikaweb.com/2026/03/26/ios-26-4-may-break-jit-for-sideloaded-apps/
26. WebKit, Safari 26.0 features: https://webkit.org/blog/17333/webkit-features-in-safari-26-0/
27. Microsoft, ONNX Runtime Web with WebGPU: https://opensource.microsoft.com/blog/2024/02/29/onnx-runtime-web-unleashes-generative-ai-in-the-browser-using-webgpu/
28. WebKit bug 303203 (search summary): https://bugs.webkit.org/show_bug.cgi?id=303203
29. WebLLM paper: https://arxiv.org/abs/2412.15803
30. MLX Swift examples: https://github.com/ml-explore/mlx-swift-examples
31. Apple, membership comparison: https://developer.apple.com/support/compare-memberships

Pages were read through a summarising fetch. Re-read a number before quoting it elsewhere.
