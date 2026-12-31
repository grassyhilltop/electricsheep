# Which language model for the scene agent

Written 31 Dec 2026. This is reading only. Nothing here was run for this note: no GPU and no language model were on
hand. Each number is marked **vendor** (the maker's own claim), **third party** (someone else measured it) or **ours**
(measured in this project, see `LLM_SPEED.md`). `[n]` points to the sources at the end. `LLM_SPEED.md` covers engine
settings; this note covers which model.

## Short answer

* **"Decision models" is a real, new kind of model, and it is neither of the two readings we started with.** Since
  about October 2026 the name means a model that reads a state and some typed questions (pick one of these options,
  yes or no, a level on a scale) and gives back probabilities in **one forward pass, with no text written**. Vendors
  call them "System 1" models [1][2]. NVIDIA's is **Nemotron 3.5 Decision 8B**, out 15 Dec 2026 [3]. **Glance** is one
  too [4].
* **A decision model cannot write a scene.** It only picks from options we list. It can be a fast first step in front
  of the writer: which kind of edit, which object, which bookmark, which colour. That step costs about 0.1 to 0.2 s.
* **Diffusion language models are not ready for us.** The open one in our size class is NVIDIA's
  Nemotron-Labs-Diffusion-3B, with no speed number found on a T4, L4 or Mac.
* **The writer should stay a small ordinary model.** Keep Nemotron 3.5 Bolt E2B, make the answer shorter, and try
  LFM3-1.7B next to it.

## What we run today

**Nemotron 3.5 Bolt** is NVIDIA's family of small models for local assistants. They are Google's Gemma 4 models with
more training on top [5][6]:

| Member | Built from | Parameters | Q4_K_M file | Note |
|---|---|---|---|---|
| Bolt E4B "4GB" (23 Oct 2026) | Gemma 4 E4B | 8 B, 4 B effective | 7.2 to 7.9 GB in Ollama [7] | trained with reinforcement learning; ships a DFlash drafter [6] |
| Bolt E2B "2GB" (card says 12/4/2026) | Gemma 4 E2B | 5 B, 2 B effective | 4.09 GB [8] | distilled from Bolt E4B; **no drafter** [5][7] |
| Bolt 74B-A9B "24GB" | not read | 74 B, 9 B active | 25 GB in Ollama [7] | too big for us |

"Effective" is Gemma's word: about half the weights are per-layer embedding tables [9]. The "2GB" in the name does not
match the 4.09 GB file; the card does not explain it [8]. Licence: OpenMDW 1.1, commercial use allowed; Gemma 4 itself
is Apache 2.0 [5]. The E2B card says the BF16 weights are meant for further training [5].

Vendor scores at Q4_K_M with thinking on [5]: StructEval-T 79.13 (Gemma 4 E2B 79.50, Qwen3.5-2B 49.75), BFCL-v3
62.26 (59.74, 56.41), IFBench 49.83 (35.88, 46.04). With thinking off, as we run it, IFBench is 41.33 [5]. NVIDIA
publishes no speed for E2B [8]. **Ours:** 46 to 54 tokens/s on an L4 shared with
the image model, 110 alone, 87 on a T4.

## The three kinds of model

### A. Diffusion language models (write many tokens at once)

* **DiffusionGemma 26B-A4B** (Google, 10 Jun 2026). Vendor: over 700 tokens/s on an RTX 5090, 18 GB when quantized,
  and "unified-memory Apple Silicon may not see the same acceleration" [10]. It scores below the ordinary Gemma 4 of
  the same size on Google's own card [11]. llama.cpp support is still a draft pull request on 28 Dec 2026, command
  line only. People in that thread measured 326 ms per step on an RTX 3090 and about 27 tokens/s on two other cards
  [12], far below the claim. Too big for a T4 that also holds an image model.
* **Nemotron-Labs-Diffusion 3B / 8B / 14B** (NVIDIA). One set of weights runs three ways: token by token, diffusion,
  or diffusion drafting with token-by-token checking. Vendor, 8B: 112 against 41.8 tokens/s on a DGX Spark [13]. Its
  quality figures are images I could not read. Community GGUF files exist, but I found no proof they run in llama.cpp.
  No T4, L4 or Mac number found.
* **Others.** Nemotron-Labs-Sigma (NVIDIA, Nov 2026) is research weights at 8B [14]. Mercury 2 and 3 are hosted only
  [15]. Gemini Diffusion is still a demo [16]. LLaDA and Dream (7 to 8 B) run in llama.cpp's diffusion example [17];
  no speed numbers found.

### B. Small ordinary models that are good at tool calls

See the table. The strongest claims are for LFM3-1.7B. They are the maker's own.

### C. Decision models (the reading the evidence fits)

Same request format everywhere: a `state` and `questions` of type `choice`, `noul` (yes or no) or `score` [3][18].
Ollama now has an endpoint for it, `/v1/systemone` [19].

* **Nemotron 3.5 Decision 8B** (NVIDIA). 8.49 B parameters. It was trained from Nemotron-Labs-Diffusion-8B, which is
  where readings A and C meet, but it does not do diffusion steps: one two-way pass per read. Output is "JSON only,
  with no generated text, code, or streaming". Up to 256 options a question. BF16 is 17 GB, the Blackwell-only NVFP4 is
  7.09 GB, Ollama's builds are 7.2 to 8.9 GB. OpenMDW 1.1. NVIDIA's card gives **no latency** [3][19][20]. The 18 ms in
  press reports is not on NVIDIA's pages I read. Third party, T4, one 139-token
  state: 160 ms warm for one question and 447 ms for three in stock llama.cpp; one read of 3,035 tokens took 5.1 s in
  another engine [21]. So it is fast only when the state is short. No Mac number found.
* **Strands Decider 2B** (AWS Strands Labs, 1 Oct 2026, Apache 2.0). Qwen3.5-2B with the text head removed. Vendor:
  about 115 ms on an RTX 3090 and 153 ms on an M3 MacBook; 167 of 231 right on its public benchmark. Runs on CUDA, MPS
  or CPU; training scripts are included [22][23].
* **Laya** (421 M): 39.5 ms on a T4 (vendor), but near chance without fine-tuning by its own card [18], and 10.8 to
  46 points behind the hosted **Jev** on 9 of 11 tasks in an independent paper [1]. **GLiDE** and the other leaders
  are 26 B and up [24].

### What "Glance" is

`Vision-Decision/Glance-4B-preview` on Hugging Face: "Calibrated typed decisions about an image or a text, in one
forward pass" [4]. It is a LoRA adapter (122 M) and small heads (12 M) on Qwen3.5-4B. Four question types: `box`
(find this thing in the picture), `choice`, `yesno`, `score`. Vendor: 8 box questions on one image in about 86 ms on an
RTX PRO 6000, against 3,161 ms for the base model; about **1.4 s per image on Apple Silicon** and 6 s on a CPU.
RefCOCO mean 91.8. Runs only through its own Python package; no GGUF or MLX. The adapter is **CC BY-NC 4.0
(non-commercial)**; a paper is "in preparation" [4].

Fit: it cannot write a scene. Its special skill is pointing at things in a picture, so a person could say "make that
tower taller" and it would find the object in the rendered view. Not needed for typed edits, slow on a Mac today, and
the licence rules out commercial use. Two unrelated research items share the name [25][26].

## Candidates

Sizes are parameters. "Fit" is my judgement, not a test.

| Model | Maker | Size | Kind | Licence | Runs in | Speed | Evidence for JSON, code, tool calls | Fit | Src |
|---|---|---|---|---|---|---|---|---|---|
| Nemotron 3.5 Bolt E2B (today) | NVIDIA | 5 B (2 B eff.) | ordinary | OpenMDW 1.1 | llama.cpp, Ollama, vLLM | ours: 46 to 110 tok/s L4, 87 T4 | StructEval-T 79.13, BFCL-v3 62.26 (vendor, Q4_K_M) | keep | [5][8] |
| Nemotron 3.5 Bolt E4B | NVIDIA | 8 B (4 B eff.) | ordinary | OpenMDW 1.1 | same, plus DFlash | vendor: 133 tok/s RTX 5070, 50 tokens out | StructEval-T 80.4, BFCL-v3 68.5, IFBench 63.8 | Mac only; better at instructions | [6] |
| Gemma 4 E2B | Google | 5.1 B (2.3 B eff.) | ordinary | Apache 2.0 | llama.cpp, MLX, Ollama | not on card | LiveCodeBench v6 44.0; native tool use | base to fine-tune | [9] |
| Qwen3.5-2B | Alibaba | 2 B | ordinary | Apache 2.0 | llama.cpp, vLLM, MLX | 174 tok/s on M4 Pro (a quantizer's own number) | BFCL-V4 43.6 thinking; StructEval-T 49.75 in NVIDIA's table | weak at structure | [27][28][5] |
| Qwen3.5-4B | Alibaba | 4 B | ordinary | Apache 2.0 | same | not found | BFCL-v3 70.9, StructEval-T 76.0 (NVIDIA's table) | code fallback on Mac | [6] |
| LFM3-1.7B | Liquid AI | 1.73 B | ordinary | LFM Open License 1.0 (terms not read) | llama.cpp, Ollama, MLX | numbers only in a chart; "1.8 times faster decode" than peers on M5 Max (vendor) | BFCL V4 71.39, IFBench 73.03, LiveCodeBench v6 73.46 (vendor) | **try first** | [29][30] |
| LFM2.5-1.2B-Instruct | Liquid AI | 1.17 B | ordinary | lfm1.0 | llama.cpp, MLX | vendor: 70 tok/s on a phone CPU | BFCLv3 49.12; "not recommended for programming" | superseded | [31] |
| Granite 4.0 1B | IBM | 1 to 1.5 B | ordinary | Apache 2.0 | llama.cpp, MLX, vLLM | not found | BFCLv3 52.43 (Liquid's table) | no gain over today | [31][32] |
| Phi-4-mini | Microsoft | 3.8 B | ordinary | MIT (secondary source) | llama.cpp | not found | 92.9% valid JSON alone, 100% with a grammar (a paper's summary) | no clear gain | [33] |
| FunctionGemma | Google | 270 M | function calls | Gemma terms | llama.cpp, LiteRT | not found | 58% before, 85% after fine-tuning on its task; BFCL simple 61.6 | only after fine-tuning | [34] |
| Nemotron-Labs-Diffusion-3B | NVIDIA | 3 to 4 B | diffusion, three modes | NVIDIA Open Model | Transformers, vLLM, SGLang | 8B only: 2.7 times on DGX Spark (vendor) | not on card | one experiment | [13] |
| DiffusionGemma 26B-A4B | Google | 25.2 B, 3.8 B active | diffusion | Apache 2.0 | Transformers, vLLM, MLX; llama.cpp draft | vendor: over 700 tok/s RTX 5090. Third party: 326 ms a step on RTX 3090 | LiveCodeBench 69.1 against 77.1 | too big | [10][11][12] |
| Mercury 2 / 3 | Inception | not stated | diffusion | hosted only | none locally | vendor: about 1,000 tok/s | not checked | not local | [15] |
| Nemotron 3.5 Decision 8B | NVIDIA | 8.49 B | decision | OpenMDW 1.1 | Transformers, vLLM, SGLang, Ollama; GGUF by others | third party: 160 ms on T4, 139-token state | BFCL 98.05 on its public index (vendor) | router on the Mac | [3][19][21] |
| Strands Decider 2B | AWS | 2 B | decision | Apache 2.0 | own package (CUDA, MPS, CPU) | vendor: 115 ms RTX 3090, 153 ms M3 | 167 of 231 on JevBench public | **router to try first** | [22][23] |
| Laya | Convai Innovations | 421 M | decision | Apache 2.0 | own package, ONNX | vendor: 39.5 ms T4 | near chance until fine-tuned | no | [18][1] |
| Glance 4B preview | Vision-Decision | 4 B + 134 M | decision with vision | CC BY-NC 4.0 | own package | vendor: 86 ms RTX PRO 6000; 1.4 s on a Mac | RefCOCO 91.8, ScreenSpot-v2 91.0 | no, see above | [4] |

Not found: a small Qwen coder model from 2026, "Phi-5", an NVIDIA "nano" agent model newer than Nemotron 3 Nano 4B
(which Bolt E4B beats in NVIDIA's own table [6]), and any decision-model speed on an M5 Max.

## Recommendation

The wait is output tokens divided by decode speed (`LLM_SPEED.md`). No model here gives 5 times the speed at the same
quality. The plan that reaches 1 second is a shorter answer, with a decision model for the easy cases.

**(i) JSON scene edits as tool calls**

1. **Keep Bolt E2B, and ask for an edit, not the whole scene.** Offer three or four tools (`add`, `change`, `remove`,
   `replace_all`). An edit is 30 to 60 tokens: 0.3 to 0.6 s at 110 tokens/s, about 1 s at 50. Run as today:
   `ollama pull nemotron-3.5-bolt:e2b`, or `llama-server -hf nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB:Q4_K_M --jinja`
   [8]. Pass a JSON schema so the shape cannot break. A 2026 paper found a grammar fixes every structural failure in
   models of 0.6 to 4 B but not wrong content [33]. Untested here.
2. **Try LFM3-1.7B beside it**: `ollama run hf.co/LiquidAI/LFM3-1.7B-GGUF:Q4_K_M` (1.1 GB; needs Ollama 0.40.12 or
   llama.cpp b11960) with `--temp 0.1 --top-k 50 --repeat-penalty 1.1` [30]. It is a quarter of the file size, so it
   should decode faster and leave more room for the image model. Expected, not measured. Its scores are the maker's
   own and its licence must be read before any commercial use.
3. **Optional fast path:** `pip install strands-decider`, then ask in one read: which tool (`choice`), which object
   (`choice` over the scene's object list), which colour or bookmark (`choice`). If it is confident, apply the edit
   with no writer at all. Keep the state to the scene only (about 200 tokens); these models reread everything each
   time and slow down with length [21]. On the Mac, `ollama run nemotron-3.5-decision` is the NVIDIA option [19].
   Untested: accuracy on our requests, and anything with free numbers such as positions.

**(ii) Short JavaScript using a kit**

1. **Bolt E2B first**, same commands, with the kit's function list in the constant prompt. Gemma 4 E2B scores 44.0 on
   LiveCodeBench v6 [9]; kit calls are much easier than that test, but this is the weaker side of the model.
2. **On the M5 Max, Bolt E4B** (`ollama pull nemotron-3.5-bolt:e4b`): better at following instructions (IFBench 63.8
   against 49.8) [6][5]. On a shared T4 or L4, try LFM3-1.7B instead; its maker says it is "not recommended for
   agentic coding", though short kit code is not that [29].

**What would need fine-tuning**

* Nothing, for steps 1 and 2 of each list.
* The biggest likely gain: a LoRA on Bolt E2B's BF16 weights (the card says they are for this [5]) from a few thousand
  (request, scene, edit) examples written by a large model and checked by `world.setSpec`. A tuned model needs a
  shorter prompt and fewer retries. FunctionGemma only makes sense this way [34].
* Decision models on our own questions: Strands Decider ships its training recipe (about 11 hours on one RTX 3090)
  [23]; NVIDIA names a NeMo recipe for Nemotron 3.5 Decision [3].

## Sources

1. https://arxiv.org/abs/2610.02267 (paired evaluation of Laya and Jev)
2. https://arxiv.org/abs/2610.33775 (guide to System 1 models)
3. https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16
4. https://huggingface.co/Vision-Decision/Glance-4B-preview
5. https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16
6. https://research.nvidia.com/labs/nemotron/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB/
7. https://ollama.com/library/nemotron-3.5-bolt
8. https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB
9. https://huggingface.co/google/gemma-4-E2B-it
10. https://blog.google/innovation-and-ai/technology/developers-tools/diffusion-gemma-faster-text-generation/
11. https://huggingface.co/google/diffusiongemma-26B-A4B-it
12. https://github.com/ggml-org/llama.cpp/pull/24423
13. https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-3B
14. https://ai-tldr.dev/models/nemotron-labs-sigma/ (secondary)
15. https://openrouter.ai/models/inception/mercury-coder and
    https://rits.shanghai.nyu.edu/ai/inception-launches-mercury-2-diffusion-powered-reasoning-at-1000-tokens-per-second/ (secondary)
16. https://deepmind.google/models/gemini-diffusion/
17. https://github.com/ggml-org/llama.cpp/discussions/12208
18. https://huggingface.co/convaiinnovations/laya
19. https://ollama.com/library/nemotron-3.5-decision
20. https://build.nvidia.com/nvidia/nemotron-3.5-decision-8b.md
21. https://github.com/lateos-ai/reflex/pull/77
22. https://strandsagents.com/blog/introducing-strands-decider/
23. https://huggingface.co/StrandsAgents/strands-decider-2B-hobson-v19
24. https://huggingface.co/datasets/multimodalart/decision-index-leaderboard and https://fastino.ai/blog/decision-models-explained
25. https://eccv.ecva.net/virtual/2026/poster/3879
26. https://arxiv.org/html/2612.08952
27. https://huggingface.co/Qwen/Qwen3.5-2B
28. https://huggingface.co/trymirai/Qwen3.5-2B-M
29. https://huggingface.co/LiquidAI/LFM3-1.7B
30. https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF
31. https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct
32. https://huggingface.co/blog/ibm-granite/granite-4-nano
33. https://arxiv.org/abs/2609.23742
34. https://ai.google.dev/gemma/docs/functiongemma/model_card
