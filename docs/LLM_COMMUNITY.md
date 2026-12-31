# What the local-model community does for speed, and what fits the scene agent

Written 31 Dec 2026. Reading only; nothing here was run. A number with a source in brackets is **published**
(someone else measured it). **Expected** means a guess. Generic settings are in `LLM_SPEED.md`; this note covers
what is new. The target: Nemotron 3.5 Bolt E2B (a Gemma-4-E2B post-train), about 200 tokens of JSON or short code
after a mostly fixed 700 to 1,000-token prompt, one request at a time.

## The short version

* The big news of 2026 for this model family is **Gemma 4's own drafter** ("MTP"), in llama.cpp since June.
  Published gains for E2B are 1.7 to 2.0 times on other hardware. No number for E2B on a T4 or L4 was found.
* **QAT exists for Gemma 4 E2B.** It gives a smaller file at near-full quality. It is not a speed-up on a GPU for a
  model this small. No Nemotron QAT was found.
* **Sparsity is still research.** No runtime we could use turns it into speed.
* The sure win is still **fewer output tokens**. Code that calls helpers cut tokens by 70 to 90% in one tool-use
  study [S17]. That matches the owner's wish for an agent that writes short code.

## 1. Speculative decoding

A cheap guesser proposes the next few tokens; the real model checks them in one pass. Output is unchanged.

**Gemma 4 MTP drafters** (Google, 5 May 2026) [S1]. A 4-layer drafter per model that reads the target's activations
and shares its KV cache [S2][S3]. The E2B drafter has 76 M parameters [S3].

| Where | E2B plain | E2B with drafter | Gain | Source |
|---|---|---|---|---|
| H100, vLLM 0.26, one request, BF16 | 279 tok/s | 550 tok/s | 1.97× | published [S3] |
| Galaxy S26 Ultra GPU, draft 3 | 50.5 | 85.4 | 1.69×, acceptance 0.54 | published [S3] |
| llama.cpp, Galaxy S26+ | not given | "about 1-2 TPS bump" | small | published, PR author [S5] |
| llama.cpp, E4B, Jetson Orin Nano | 19.7 | 27.7 | 1.4× | published, one commenter [S5] |
| llama.cpp, T4 / L4 / Mac, E2B | | | **not found** | |

* **llama.cpp**: merged 7 June 2026 for 31B and 26B [S4], and 8 June for E2B and E4B [S5]. Use
  `--spec-type draft-mtp --spec-draft-n-max 2..4`; the default for `--spec-draft-n-max` is 3 [S6]. The llama.cpp port
  uses the drafter's full-vocabulary head, not Google's cheaper clustered one [S5]. Known trouble: 0% acceptance with
  an 8-bit KV cache until a fix; a flash-attention crash with the E4B drafter on a Jetson [S4][S5].
* **Ollama**: MTP is on by default since 0.31, but only in the MLX runner on a Mac. It picks the draft length itself
  and falls back when drafts miss. Published: "nearly 90% faster" on Gemma 4 12B, M5 Max, coding [S7]. For the
  GGUF runner on NVIDIA: not found.
* **Unsloth**: Gemma 4 MTP is on automatically in its Studio. Its docs say: start at depth 2, try 1 to 6, expect 1.4
  to 2.2 times, allow 2 GB more memory, expect less on slow-memory machines [S8].
* **MLX, vLLM, SGLang, Transformers, LiteRT-LM**: supported [S1]. ExLlamaV3 and TensorRT-LLM: not found.
* **Nemotron**: the E4B ships NVIDIA's DFlash drafter, "up to 21%" faster than the Gemma MTP drafter by NVIDIA's own
  number [S9]. The E2B card lists no drafter [S10]. Whether Google's E2B drafter works on Nemotron E2B is untested.
  Expect lower acceptance: when only the target was fine-tuned, the drafter's block efficiency fell 21 to 36% [S3].
  Our own E4B DFlash test was 1.7 times slower on a T4 and 16% faster on an L4 (`LLM_SPEED.md`, row 9).

**N-gram drafting (no drafter model).** llama.cpp has `ngram-simple`, `ngram-map-k`, `ngram-mod` and `ngram-cache`;
`--spec-default` turns on `ngram-mod` [S6]. It proposes tokens copied from the context, and a whole-scene answer
repeats most of `Scene now`. One catch: the `ngram-mod` defaults (match 24 tokens, draft 48 to 64) suit long code
edits, not 200-token answers. The docs allow lower values for dense models and warn against a very small match
length [S6]. It can be combined with a drafter and takes precedence [S6]. Gain on our JSON: untested.

**"Predicted outputs"** (the client sends the text it expects back) exist at OpenAI, Fireworks and Mistral
[S11]. No such field was found in llama-server's README [S12]. N-gram drafting is the local stand-in.

**Early exit / self-speculation** (LayerSkip) needs a specially trained checkpoint [S13]. No Gemma 4 or Nemotron
checkpoint and no llama.cpp or vLLM support was found.

**When it loses.** A drafter adds GPU work per step. E2B is already fast, and our GPU also runs the diffusion
model. Expected: n-gram drafting is safe (a miss costs almost nothing); a drafter model can lose on a T4 or a shared
GPU. Measure tokens per second, not acceptance.

## 2. Quantization

* **Gemma 4 QAT** (5 June 2026): Q4_0 checkpoints for every size, plus a "mobile" mix with 2-bit parts that puts E2B
  in about 1 GB under LiteRT-LM. Google gives no quality or speed numbers in text [S14].
* **Unsloth's numbers for E2B QAT** (published [S15]): its `UD-Q4_K_XL` file is 2.62 GB, mean KL divergence 0.0017,
  98.2% top-1 agreement with BF16. A naive llama.cpp Q4_0 conversion is 3.35 GB and 89.3%. The 2-bit mobile mix
  (`UD-Q2_K_XL`) is 2.19 GB and 97.8%.
* **Nemotron is not QAT.** The E4B report says Q4_K_M with an importance matrix from about 1 M tokens of its own
  rollouts [S9]. The E2B file is 4.09 GB [S10], against 2.62 GB for the Gemma QAT file. Why it is larger was not checked.
* **Unsloth Dynamic** is at 3.5 (28 Dec 2026). It picks a bit width per layer. Its claims are about quality at a
  given size, not speed [S16].
* **Ternary / BitNet**: Microsoft's largest own model is 2.4 B parameters; 2.4 to 6.2 times faster than full
  precision on x86 CPUs, no GPU figure [S18]. No ternary Gemma was found. Not for us.
* **FP8 and NVFP4** (TensorRT-LLM, vLLM): Qwen3-8B, RTX 5090, one request: 99.8 tok/s BF16, 170 FP8, 223 NVFP4, with
  1.5 to 2 points lost on GSM8K at NVFP4. NVFP4 needs a Blackwell card, so not a T4, L4 or A100 [S19]. Ollama's MLX
  tags on the Mac also use nvfp4 [S7].
* **Speed or only memory?** One stream reads every weight once per token, so fewer bytes is faster until fixed
  per-token costs take over. The 5090 numbers show it for an 8 B model. For E2B the fixed costs seem to dominate
  already: LiteRT-LM decodes it at 160 tok/s on a MacBook Pro M4 GPU and 143 on an RTX 4090 [S20]. Expected: 2-bit
  buys little over 4-bit on an L4, and something on a CPU or an older Mac.
* **KV-cache quantization**: no gain in our own test (`LLM_SPEED.md`, row 8), and it broke MTP at first [S4]. Skip.

## 3. Sparsity and pruning

* **What "E2B" means.** "E" is "effective". Gemma 4 E2B has 2.3 B parameters in the transformer and 5.1 B when its
  per-layer embedding tables are counted. The tables are looked up by token id, not multiplied, so the compute is
  that of a 2.3 B model [S21]. This is the one "sparsity" idea already paying off for us. Whether Gemma 4 is also a
  nested ("matryoshka") model: not found.
* **Activation sparsity**: WiSparse reports 21.4% faster at 50% sparsity keeping 97% of quality on Llama 3.1 [S22].
  A vLLM patch for mixture-of-experts models reports 1.37 times [S23]. Both are research code. No support in
  llama.cpp, Ollama or MLX-LM was found. MTP gave no gain on Gemma 4's own mixture-of-experts model in llama.cpp [S4].
* **Structured pruning, layer skipping, sparse attention** for Gemma 4 E2B: nothing usable found.

## 4. Output side

* **Constrained output.** llguidance computes a token mask in about 50 µs, and about 1.5 ms for a full JSON-schema
  mask [S24]. A token takes 9 ms at 110 tok/s, so that is under 1%. It is in llama.cpp only when built with
  `-DLLAMA_LLGUIDANCE=ON`; the stock grammar engine is a slower backtracking parser [S24]. Which one Ollama's
  `format: "json"` uses was not checked.
* **Fast-forwarding forced tokens.** When the grammar allows one continuation (`,"color":"#`), the runtime can add
  those tokens without sampling. In llguidance's benchmark 12.7% of tokens were forced [S25]. A fixed-key format
  like ours should have a higher share (expected). Guidance and SGLang do this [S25]. For llama-server: not found.
* **Shorter formats.** Token-saving notations cut up to 27% but cost up to 14 points of accuracy on five open
  models [S26]. Code that calls helpers cut tokens 70 to 90% for Qwen, Gemma and Nemotron agents, and return-shape
  hints in the stubs moved success by up to 39.5 points [S17]. So: a few well-named scene helpers with typed
  one-line stubs, not a new notation.
* **Tool-call format.** Nemotron Bolt is trained for tool calls (E4B: 68.5 on BFCL-v3) [S9]. Staying close to its
  native call format is the safe choice (expected).
* **Streaming.** The page can add each object as its closing brace arrives. Same total; the first shape shows after
  about 30 tokens. Design note, not measured.

## 5. Prompt side

* **Prefix cache**: on by default in llama-server, with slot save and restore to disk [S12]. Our fixed prefix
  already hits it.
* **A LoRA so the prompt can be 50 tokens.** Prefill is already under 0.3 s here (`LLM_SPEED.md`, section 1), so the
  prompt saving is small. The real gain would be a terse answer format the model follows without examples (expected).
  Published costs: E2B LoRA fits in 8 to 10 GB with Unsloth [S27]; one T4 adapter used rank 16, 31 M trainable
  parameters, 3 epochs [S28]. Wall-clock time on a T4 or a Mac: not found. llama-server loads adapters with
  `--lora` [S12]. A fine-tuned target lowers drafter acceptance (section 1).
* **Soft prompts and prompt compression** in a local runtime: not found.

## 6. Runtime news since mid 2026

* **llama.cpp**: MTP, EAGLE-3 and the DFlash family as draft types; `--backend-sampling` to sample on the GPU [S6];
  a WebGPU backend [S29].
* **Ollama**: MLX runner with MTP and a 2 to 2.5 times faster matmul kernel on M5 Max [S7].
* **LiteRT-LM** (Google's own runtime): E2B at 160 tok/s decode and 7,835 tok/s prefill on a MacBook Pro M4 GPU,
  with MTP adding up to 2.2 times on mobile GPUs [S20]. A real option for the Mac side. Untested here.
* **In the browser.** Gemma 4 E2B has an ONNX build for Transformers.js on WebGPU [S30]. A measured tokens-per-second
  figure for it from a primary source: not found. Nearest published: Llama 3.2 1B Q4_K_M at about 52 tok/s in Chrome
  on an M3; native Metal about 50% faster than WebGPU on an M4 Pro; the llama.cpp WebGPU backend 54% faster than
  WebLLM and 69% faster than Transformers.js on average [S29]. Expected for E2B in a Mac browser: 30 to 80 tok/s.
  The point is not raw speed: it takes the language model off the GPU that paints. Cost: a multi-GB download per visitor.
* **NIM / TensorRT-LLM for a 2 to 5 B model on a T4 or L4**: no numbers found.

## Five experiments, in order

| # | Experiment | Expected gain | Effort |
|---|---|---|---|
| 1 | Helper-call answers (short code or calls against a small scene library), applied as they stream | 2 to 4× fewer tokens; first shape in under 1 s | medium |
| 2 | `llama-server` with `--spec-type ngram-mod` and short lengths (match 6 to 12, draft 8 to 24) on whole-scene answers | unknown, 1.2 to 2× if the scene is mostly copied | small |
| 3 | MTP: Gemma 4 E2B QAT (`UD-Q4_K_XL`) with its drafter, and the same drafter on Nemotron E2B, depth 1 to 4, GPU idle and shared | 1.0 to 1.7× idle; may lose on a T4 or shared | small |
| 4 | Language model on the viewer's Mac (LiteRT-LM or llama.cpp native, then Transformers.js in the page) | removes GPU sharing, which costs about half today | medium |
| 5 | LoRA on a few thousand synthetic request-to-helper-call pairs | prompt 855 to about 100 tokens; fewer retries | large |

## Sources

* [S1] Google, MTP drafters for Gemma 4: https://blog.google/innovation-and-ai/technology/developers-tools/multi-token-prediction-gemma-4/
* [S2] Google, MTP docs: https://ai.google.dev/gemma/docs/mtp/mtp
* [S3] "Efficient and Robust Drafting with Multi-Token Prediction": https://arxiv.org/abs/2611.25813
* [S4] llama.cpp PR 23398, Gemma 4 MTP: https://github.com/ggml-org/llama.cpp/pull/23398
* [S5] llama.cpp PR 24282, E2B and E4B drafters: https://github.com/ggml-org/llama.cpp/pull/24282
* [S6] llama.cpp speculative decoding docs: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md
* [S7] Ollama, faster Gemma 4 on MLX with MTP: https://ollama.com/blog/faster-gemma-4-mlx-mtp
* [S8] Unsloth, MTP guide: https://unsloth.ai/docs/models/mtp
* [S9] NVIDIA Nemotron 3.5 Bolt E4B 4GB: https://research.nvidia.com/labs/nemotron/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB/
* [S10] Nemotron 3.5 Bolt E2B model card: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB
* [S11] Predicted outputs: https://developers.openai.com/api/docs/guides/predicted-outputs , https://docs.fireworks.ai/guides/predicted-outputs.md , https://docs.mistral.ai/capabilities/predicted-outputs
* [S12] llama-server README (first 100,000 characters read): https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md
* [S13] LayerSkip in Transformers: https://huggingface.co/blog/layerskip
* [S14] Google, Gemma 4 QAT: https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/
* [S15] Unsloth, Gemma 4 QAT: https://unsloth.ai/docs/models/gemma-4/qat
* [S16] Unsloth Dynamic GGUFs: https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs
* [S17] "Beyond Plain MCP" (abstract read): https://arxiv.org/abs/2611.19123
* [S18] bitnet.cpp: https://github.com/microsoft/BitNet
* [S19] NVFP4 in TensorRT-LLM, one blog, one GPU: https://computingforgeeks.com/nvfp4-quantization-tensorrt-llm/
* [S20] LiteRT-LM, Gemma 4 benchmarks: https://developers.google.com/edge/litert-lm/models/gemma-4
* [S21] Per-layer embeddings explained: https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings/ ; model card: https://huggingface.co/google/gemma-4-E2B-it
* [S22] WiSparse (abstract read): https://arxiv.org/abs/2602.14452
* [S23] Activation sparsity inside experts, vLLM (abstract read): https://arxiv.org/abs/2605.08575
* [S24] llguidance: https://github.com/guidance-ai/llguidance
* [S25] llguidance, fast-forward tokens: https://github.com/guidance-ai/llguidance/blob/main/docs/fast_forward.md
* [S26] "Notation Matters" (abstract read): https://arxiv.org/abs/2605.29676
* [S27] Unsloth, Gemma 4 fine-tuning (VRAM figure seen in a search summary of the translated page): https://unsloth.ai/docs/models/gemma-4/train
* [S28] A community E2B LoRA trained on a T4 (search summary only): https://huggingface.co/TarunNagaSai007/gemma4-e2b-pokemon
* [S29] "Llamas on the Web": https://arxiv.org/abs/2605.20706
* [S30] Gemma 4 E2B ONNX: https://huggingface.co/onnx-community/gemma-4-E2B-it-ONNX ; tutorial: https://pyimagesearch.com/2026/07/27/running-gemma-4-in-the-browser-with-transformers-js-and-webgpu/

## Not verified

* Nothing was run. Every "expected" line is a guess.
* Pages were read through a summarising fetch tool, not line by line. PR states and numbers should be re-read
  before they are quoted elsewhere.
* A claim of 255 tok/s for Gemma 4 in a browser comes from one secondary article and is left out.
* [S27] and [S28] rest on search summaries.
* ExLlamaV3, TabbyAPI, NIM and TensorRT-LLM were searched only lightly.
