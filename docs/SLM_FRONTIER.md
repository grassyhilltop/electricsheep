# The 30 B class of open models: what makes them fast, and what we can use

Written 31 Dec 2026. Reading only: nothing here was run. No GPU, no Mac and no weights were on hand. Each number
is marked **vendor** (the maker's claim), **third party** or **ours**. `[n]` points to the sources. The model cards
and posts were downloaded and read as raw text, not through a summariser. Earlier notes cover engines
(`LLM_SPEED.md`), community tricks (`LLM_COMMUNITY.md`), small models (`LLM_MODELS.md`) and streamed edits
(`LLM_FAST.md`); this note adds the big end.

## Short answer

* The site is **slmarena.org** (SLM Arena). `slmarea.org` does not resolve. It ranks open models by **ECI**, Epoch
  AI's Capabilities Index. It has **no speed column**.
* The top three use three speed ideas. **Muse Glimmer 1.5** (dense): trained-in 4-bit weights and a shipped
  drafter. **Qwen4-35B-A3B**: about 3.8 B of 35 B weights read per token, and a built-in multi-token head.
  **Inkling 2 Mini**: sparse, with middle layers that run three times so it writes fewer tokens.
* On the M5 Max, published decode speeds are **91 to 118 tokens/s for Qwen4** (third party) and **about 50 for
  Muse Glimmer 1.5** (vendor, with its drafter). Our 2 B model is expected at 100 to 200. So a 35 B sparse model
  costs little or no speed on the Mac.
* For one-line scene edits the small model is enough. For **code scenes** a 30 B model should be much better.
  That is expected, not tested.
* Try first on the Mac: **Qwen4-35B-A3B with thinking off**.

## 1. The leaderboard

* **What it lists** [1]: every open-weights model Epoch has scored that fits one 32 GB card at 4-bit, which the
  site takes as at most 48 B parameters in total. Sparse models count all experts. 81 models on 30 Dec 2026.
* **ECI** [1][2]: one scale built from more than 50 benchmarks. Two anchors: Claude 3.5 Sonnet = 130, GPT-5 = 150.
  Each score has an interval. It measures general capability, not speed, and not our task.
* **Top of the table on 30 Dec** [1] (ECI, interval):

| Rank | Model | Size, active | ECI | Kind |
|---|---|---|---|---|
| 1 | Muse Glimmer 1.5 (Meta, 18 Dec) | 30 B dense | 156.4 (154.2 to 158.8) | dense |
| 2 | Muse Glimmer 1.5 INT4 | same, 4-bit | 154.7 | dense |
| 3 | Inkling 2 Mini (Thinking Machines, 20 Nov) | 26.4 B, 3.4 B active, 5.4 B with loops | 150.9 | looped sparse |
| 4 | Qwen4-35B-A3B (Alibaba, 4 Dec) | 35 B, about 3 to 3.8 B active | 150.7 | sparse |
| 5 | Qwen 3.8 27B (14 Aug) | 27 B dense | 150.7 | dense |
| 7, 8 | Gemma 4 31B, and its QAT 4-bit build | 31 B dense | 145.9, 145.4 | dense |
| 11 | Gemma 4 26B-A4B | 25.2 B, 3.8 B active | 141.2 | sparse |

  Ranks 3 to 5 overlap; treat them as tied. On the watch list, not yet scored: Cascade-3 30B-A3B, Dory 2.0 4B,
  Flint 1.1, K2 Horizon, Nanbeige4.3-33B.

## 2. What each one does for speed

**Muse Glimmer 1.5** [3][4][5]. Dense, 52 layers, 29.6 B with its vision encoder. Apache 2.0 plus a usage policy.
* Three of every four layers look back only 2,048 tokens. This helps long prompts, not our short ones.
* Two 4-bit builds trained by distillation: NVFP4 for RTX 50 cards, INT4 for the rest, Apple included. Vendor
  loss: 1.3% and 2.0%; the ECI gap is 1.7 points [1]. Re-quantising costs about 3% perplexity; use their files.
* A shipped **DFlash-2 drafter** (2.8 B, 5 layers, 1.9 GB) for every build.
* Speed (vendor, one request, with the drafter): decode about **50 tokens/s on an M5 Max** up to 8 K of prompt,
  259 on an RTX 5090, 212 to 219 on an A100. Prefill 1,400 tokens/s on the M5 Max [4]. The engine behind the
  chart is not stated; Meta's own `muse-inference` is likely.
* Thinking: `reasoning_effort` low to xhigh, default xhigh. No "off" is listed.
* Files: `meta-models/Muse-Glimmer-1.5-30B-GGUF` (17.4 GB + 1.9 GB drafter). llama.cpp needs two draft pull
  requests today; Meta says "do not expect optimal speed" yet [5]. Ollama has only version 1.0 [6]. No MLX build
  found.

**Qwen4-35B-A3B** [7][8][9]. Apache 2.0.
* 256 experts a layer, 8 routed plus 1 shared per token. The card says 3 B active; the Hugging Face post says
  about 3.8 B.
* A **20 B n-gram embedding table**, looked up, not multiplied. Runtimes keep it on the SSD
  (`-ot per_layer_token_embd=CPU` with lazy mmap in llama.cpp; oMLX does the same) [8][9].
* Three of four layers are linear attention; the fourth picks at most 2,048 past tokens. A long-prompt saving.
* A built-in **multi-token head** (MTP, 2 B, one layer), updated 7 Dec. llama.cpp:
  `--spec-type draft-mtp --spec-draft-n-max 2`.
* Thinking: `reasoning_effort` xhigh, high (default), low, **off**.
* Speed, third party (Unsloth, UD-Q4_K_XL, greedy, thinking off, mainline llama.cpp) [9]: **M5 Max 91 tokens/s
  plain, 118 on code with MTP** (1.3 times). Prose: 111 at draft depth 1 (1.22 times), 96 at depth 3 (1.05 times).
  Depth 2, the depth in the command above, is given only as ratios: 1.40 times on code, 1.21 on prose. The test
  machine had 128 GB; ours has 48. RTX 5090: 175, 224 with MTP.
* Files: `unsloth/Qwen4-35B-A3B-GGUF`, `ggml-org/Qwen4-35B-A3B-GGUF`, `mlx-community/Qwen4-35B-A3B-4bit-text`,
  Ollama `qwen4` (37 GB, table included) [10]. Memory at 4-bit with the table on SSD: 21 to 25 GB [9].

**Inkling 2 Mini** [11][12][13][14]. Apache 2.0 plus a use policy.
* 24 layers; the middle 12 run **three times** with shared weights (48 layer passes). 8 of 128 experts per token.
  The aim is more thinking per token, so fewer tokens written.
* Trained in 4-bit from the start (NVFP4; last four layers 8-bit). About 20 GB. No quantisation loss to pay.
* A small **DSpark drafter** (0.4 GB): 1.1 to 1.24 times (third party, on a B200) [14].
* Speed, third party (Unsloth build, Q4, 1,024 tokens) [14]: **L4 42.9 tokens/s, A100 67, T4 23.9** with five
  layers on the CPU; a 2-bit build fits a T4 whole at 31.5. Mainline llama.cpp is 1.2 to 1.6 times slower.
  **No M-series number found.**
* Limits from its own card [12]: minimum effort "does not fully disable reasoning"; it can get stuck in long
  reasoning loops; "support for looped models in local runtimes is new".
* Files: Ollama `inkling-2-mini` (MLX and GGUF tags) [13], `ggml-org/Inkling-2-Mini-GGUF:IQ4_NL`.
* A research twin, `TML-d24-varloop-research`, takes 1 to 5 passes: a speed dial, lightly tested [11].

**Nearby.**
* **Dory 2.0 4B** (NVIDIA, 22 Dec, OpenMDW 1.1) [15]: a 4 B looped model with the loop count (1 to 4) set per
  request. Vendor LiveCodeBench v6: 57.8 at one loop, 72.8 at two. It can draft at one loop and check at more,
  with no second model (vLLM branch only). Needs a llama.cpp branch build. No speed published.
* **Nemotron-Labs Cascade-3 30B-A3B** (18 Dec, OpenMDW 1.1) [16]: Mamba plus sparse layers; vLLM only on its card.
* **Gemma 4 31B QAT**: trained-in 4-bit costs 0.5 ECI points [1].

**Not found in any of the top five:** early exit, nested (matryoshka) sub-models, diffusion or block-parallel
decoding, or a special structured-output mode. Structured output is the runtime's job (grammars), as today.

## 3. What transfers to us today, with no retraining

1. **Few active weights.** Decode speed is roughly memory bandwidth divided by bytes read per token. The
   figure used here is 614 GB/s, the one in Thinking Machines' chart [11]. Their page does not name the chip (its
   demos run on an M5 Pro, 48 GB), and 614 GB/s is not confirmed for the 48 GB M5 Max (`RESEARCH.md`). If ours has
   less, every ceiling and estimate below is lower by the same ratio. At about 4.8 bits a weight:
   * Muse, dense, 17.4 GB a token: ceiling 614 / 17.4 = **35 tokens/s**. Its drafter is what lifts it to 50.
   * Qwen4, 3.8 B active, about 2.3 GB: ceiling about 270. Published: 91. So real speed is about a third of the
     ceiling for a sparse model (routing, attention and sampling cost time too).
   * Inkling, 5.4 B effective, about 3 GB: ceiling about 200. A third of that is **60 to 70 tokens/s. This is
     my estimate; nobody has published it.**
2. **Drafters pay most on dense models.** DFlash-2 claims 3.1 to 4.6 times on Muse and 2.7 to 3.4 on Qwen 3.8
   27B (its maker's figures) [17]. On sparse models the gain is 1.05 to 1.4 times, least on prose (about 1.2 at depth 1 or 2) [9][14]. Our
   own drafter test lost on a T4 (`LLM_SPEED.md`). So: shipped drafter on for code on the Mac; no help on a T4.
3. **Use the maker's own 4-bit file.** Three makers now train in 4-bit. This is free quality.
4. **Thinking off, or low.** Only Qwen4 has a true off. For us every thinking token is delay.
5. **Prompt caching.** Our prompt-cache settings in `LLM_FAST.md` should carry over in llama.cpp. Not verified for
   Qwen4's linear-attention layers; one server cache (LMCache) is stated not to support them [8]. Measure.
6. **Runtime builds matter for new designs.** Unsloth's build is 1.2 times mainline on a T4 or L4 for Inkling [14].

What does **not** transfer: looping, n-gram tables, sparse attention and 4-bit training are all trained in.
Loop count as a dial exists only in Dory 2.0 and the Inkling research twin.

## 4. Would a 30 B model on the M5 Max matter?

* **Memory:** 17 to 25 GB at 4-bit fits in 48 GB beside the Core ML image model. Expected, not measured; both
  share the Mac's GPU, which will slow each.
* **Quality:** for JSON edits, no need. For code scenes, likely yes. Gemma 4 E2B, the base of our model, scores
  44.0 on LiveCodeBench v6 (`LLM_MODELS.md`); Qwen3.6-35B-A3B scores 79.3 in NVIDIA's table [15]. Qwen4's card names
  3D and game code as a target [7]. Hugging Face shows Inkling writing a WebGL scene from one prompt, over 24
  rounds of checks [11]. None of this is our scene kit.
* **Wait.** Ours, measured on a T4: a whole scene is 596 tokens and took 1.9 s, written at 349 tokens/s because
  n-gram drafting copies the unchanged JSON (`results/round7/edits_llamacpp.json`). An edit is 30 to 60 tokens.
  "Whole scene" below is 596 divided by the tokens per second, with no drafting. Drafting may shorten it on any
  llama.cpp model; that is measured only for Bolt E2B on a T4.

| Model on M5 Max | Tokens/s | Edit | Whole scene |
|---|---|---|---|
| Bolt E2B today | 100 to 200 (expected) | 0.2 to 0.6 s | 3 to 6 s (T4 with drafting, measured: 1.9 s) |
| Qwen4, thinking off, MTP | 91 to 118 (third party) | 0.3 to 0.7 s | 5.1 to 6.5 s |
| Inkling 2 Mini | 60 to 70 (my estimate) | 0.5 to 1 s, plus thinking | 8.5 to 10 s, plus thinking |
| Muse Glimmer 1.5 + drafter | about 50 (vendor) | 0.6 to 1.2 s, plus thinking | about 12 s, plus thinking |

  Add prefill on a cold prompt: about 1 s for 1,400 tokens on Muse. Bigger models may need fewer retries; untested.

## 5. Shortlist

**Mac, in order**

1. **Qwen4-35B-A3B**, Apache 2.0. `ollama run qwen4`, or
   `llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --jinja --spec-type draft-mtp --spec-draft-n-max 2`
   with `reasoning_effort` off and non-thinking sampling (temperature 0.7, top-p 0.8, top-k 20) [7][9]. Fastest of
   the three, and the only one with thinking truly off.
2. **Inkling 2 Mini**, Apache 2.0. `ollama run inkling-2-mini` [13]. Best public evidence for graphics code.
   Cap its output tokens; it cannot stop thinking.
3. **Muse Glimmer 1.5**, Apache 2.0. `muse-inference pull glimmer_1_5` then `muse-inference serve`, or the GGUF
   with Meta's `llama-server` command once the pull requests land [3][5]. Highest score, slowest, not in Ollama.

**Colab:** **Inkling 2 Mini on an L4 by itself**, `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL` with Unsloth's llama.cpp
build: 42.9 tokens/s (third party) [14]. That is under half of Bolt E2B's 110 there, so use it only for code scenes.
It will not share a T4 with SD-Turbo. Qwen4 at UD-IQ4_XS should also fit an L4; no L4 number exists. The one small
model worth a test beside SD-Turbo on a T4 is Dory 2.0 4B at two loops.

## 6. Not worth our time

* Any 30 B model on the T4 that also paints.
* The full-precision (BF16) weights, or our own re-quantising.
* High or xhigh thinking for live edits.
* 1M context, 4-bit KV caches, sparse-attention flags: for long prompts. Ours are short.
* Dense 27 to 31 B models without a drafter on the Mac: about 35 tokens/s at best.
* Choosing by ECI alone. Six points says little about our kit code. Run our own ten requests.

## Not verified

* Nothing was run. Every speed is someone else's.
* Inkling on any Mac; Qwen4 on a T4 or L4; Dory 2.0 at any speed.
* That Unsloth's `:UD-Q4_K_XL` tag and SSD flags work as written on the owner's Mac.
* Output quality on our scene kit, for every model here.
* slmarena.org is one person's site on Epoch's data; its watch-list estimates are its own.

## Sources

1. https://slmarena.org/ (data embedded in the page, generated 30 Dec 2026)
2. https://epoch.ai/eci and https://epoch.ai/data/eci-documentation
3. https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B
4. https://research.meta.ai/blog/muse-glimmer-1-5
5. https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md
6. https://ollama.com/library/muse-glimmer
7. https://huggingface.co/Qwen/Qwen4-35B-A3B
8. https://huggingface.co/blog/qwen4
9. https://unsloth.ai/docs/models/qwen4
10. https://ollama.com/library/qwen4
11. https://thinkingmachines.ai/news/inkling-2-mini/ and https://hf.co/blog/inkling2mini
12. https://huggingface.co/thinkingmachines/Inkling-2-Mini
13. https://ollama.com/library/inkling-2-mini
14. https://unsloth.ai/docs/models/inkling-2-mini
15. https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
16. https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B
17. https://inco.ai/blog/dflash2/
18. https://buttondown.com/tinylm/archive/new-no-1-single-gpu-model-muse-glimmer-15-eci-1563/ (the site's newsletter)
