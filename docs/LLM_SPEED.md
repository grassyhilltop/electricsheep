# Making the scene agent's language model faster

Written 31 Dec 2026. This is reading and research. Nothing here was run on a GPU or a Mac for this note. Each claim is
marked **measured** (with the file or link it comes from), **published** (someone else's number) or **expected** (a guess).

## What runs today

* **The engine is llama.cpp's `llama-server`, started by Ollama.** Not vLLM. The owner's own logs show it: Ollama 0.40.23
  prints `using llama-server for model` and starts `/usr/local/lib/ollama/llama-server ... -np 1 --flash-attn auto
  -b 2048 -ub 2048 --no-jinja` (mantisclaw `results/nemoclaw/codespace_twin/20261217T1911Z/nc-logs/ollama-serve.log:30-31`),
  and `ollama ps` on the L4 lists `RUNNER llamacpp`, `100% GPU`, context 8192 (`results/colab_l4/load.log:2-3`). The
  bundled build prints commit `467be7e23` (same log, line 38). Ollama renders the chat template itself
  (`renderer gemma4-nemotron`, `results/colab_l4/bench/ollama_show_e2b.txt:8`). Ollama 0.30's notes say it moved to
  llama.cpp [S1]. Which Ollama version served this project's L4 run is not recorded here.
* **There is no patched llama.cpp in mantisclaw.** I read its README, docs, `colab/bench/`, `results/`, the server and
  both commits. It uses stock Ollama 0.40.23, pinned by SHA-256 (`colab/make_notebook.py:96-97`), and stock llama.cpp
  release `b12110` binaries for comparison (`colab/bench/llamacpp_bench.sh:6-9`). The "updates" are settings and
  packaging: NVIDIA's DFlash drafter, which ships inside the E4B tag and is upstream as `--spec-type draft-dflash` [S2];
  a prebuilt CUDA kernel cache that cuts first load (README:185); and Ollama environment settings. The latest commit
  (`d349966`, 30 Dec) is about error messages and tool calls written as text, not speed.
* **What this project sends** (`docs/scene_agent.js:241-242, 272`; `cosmos_stream/llm.py:252-268`): one system message
  (2,450 characters, about 855 tokens by a GPT-2 count; the format, the rules and two examples) and one user message,
  `Scene now: <scene JSON>` plus the request. To Ollama's `/api/chat`: `stream: false`, `think: false`,
  `format: "json"`, temperature 0.2, `num_ctx` 8192, `num_predict` 2000, `keep_alive` -1. One request at a time.
  The system message is byte-stable. The scene changes after every edit, so it is never a cache hit.

## 1. What decides the wait

Wait = load (zero when kept loaded) + prompt tokens not in the cache ÷ prefill speed + output tokens ÷ decode speed.

* **Measured here, L4** (`results/round4/live_30dec.json:47-63`): 190, 225, 242 output tokens in 4.0, 5.0, 5.8 s at
  54, 49, 46 tokens/s. Output alone is 3.5, 4.6, 5.3 s. So about 90% of the wait is writing the answer.
* **Measured in mantisclaw, same model, an L4 with nothing else on it:** 110 tokens/s for 233 tokens through Ollama,
  110 through llama-server (`results/colab_l4/bench/llm_ollama_default_nemotron-3.5-bolt_e2b.json:153`,
  `llm_llamacpp_e2b.json:152`); 87 and 86 on a T4. **This project gets half of that.** The same record lists SD-Turbo
  at 12.2 fps, so the likely cause is sharing the GPU. Not tested. The other difference is `format: "json"`.
* **Prefill is small.** On a T4 a 415-token prompt took 92 ms, and 100 ms with the cache defeated on purpose
  (`results/colab_t4/bench/tricks.json:5,21`). Expected for our 1,100 tokens with no cache: under 0.3 s on a T4.

So: 200 tokens ÷ 50 = 4 s today; ÷ 110 = 1.8 s with the GPU to itself; 50 tokens ÷ 110 = 0.5 s with patch-style answers.
Time to first token does not matter much while the page waits for the whole JSON (`stream: false`).

## 2. NVIDIA (T4, L4, A100): the order

| # | Change | Expected gain | Effort | Status of the evidence |
|---|---|---|---|---|
| 1 | **Fewer output tokens**: answer with an edit ("add", "change", "remove" by index) instead of the whole scene; shorter keys | 2 to 4 times on edits | medium (prompt, parser, tests) | arithmetic above; HANDOFF lists patches as not tested |
| 2 | **Get the lost half back**: do not decode while the diffusion model is drawing | up to 2 times | small to medium | expected; cause not confirmed |
| 3 | **Thinking off** | 12 times | done | measured: 0.32 s against 3.76 s (mantisclaw `tricks.json:4,12`) |
| 4 | **Keep the model loaded, warm it at start** | removes 3.5 s (L4) to 57 s (T4) from the first request | tiny | measured `load_ms` in the two `llm_ollama_default` files |
| 5 | **N-gram drafting** (`--spec-type ngram-simple` or `ngram-mod`): a whole-scene answer mostly copies the scene in the prompt | unknown; could be large | small, needs llama-server | llama.cpp says it suits rewriting text already in context and shows 70% acceptance in one log [S2]; untested on JSON |
| 6 | **Prefix cache, stable system prompt** | under 0.2 s here | done | llama-server `cache_prompt` defaults to true [S3]; it read 13 new tokens of 415 (mantisclaw README:237) |
| 7 | **llama-server instead of Ollama** | none for E2B | small | measured: 0.22 s against 0.23 s, 110 against 110 tokens/s (README:235). A third party reports 143 against 61 on an L40S [S4] |
| 8 | **Flash attention, 8-bit KV cache, `GGML_CUDA_GRAPH_OPT=1`** | none, or slightly worse | tiny | measured together: 82 against 87 tokens/s on a T4, 106 against 110 on an L4 (README:231-234). `-fa` is already `auto`. A commenter on llama.cpp also saw the graph option lose 11% on a small model [S5] |
| 9 | **Draft model** | none for E2B | n/a | E2B ships no drafter. For E4B, DFlash was 1.7 times slower on a T4 and 16% faster on an L4 (README:225-230); acceptance was 16 to 40% (`results/colab_t4/bench/llamacpp_e4b_dflash7_acceptance.log`) |
| 10 | **Quantization** | small either way | small | not measured for this model. Decoding is bound by memory traffic [S5], so Q4_K_M is the fast choice and Q8 or FP16 read more bytes per token. Published numbers disagree [S6]; treat as open |
| 11 | **vLLM, TensorRT-LLM, ExLlama** | about equal for one stream | large | published: vLLM 57, llama.cpp 50, SGLang 47 tokens/s, one request, one RTX 4090 [S7]; llama.cpp decoded 15 to 21% faster than ExLlamaV3, which prefilled 2.5 times faster [S8]. Their gains are for many users at once. FP8 and AWQ belong to those engines. No current TensorRT-LLM number for one stream found |

Notes on the rest of the list:

* **Full offload, batch sizes.** Already 100% on the GPU. Ollama sets `-b 2048 -ub 2048`; llama-server's default
  `-ub` is 512 [S3]. A 1,100-token prompt fits one batch in Ollama and three in a default llama-server. Expected effect: a few ms.
* **Grammar cost.** `format: "json"` builds a token mask each step on the CPU. llama.cpp's grammar guide warns of slow
  cases and tells you how to write around them [S9]. A full JSON schema is a bigger grammar than "any JSON".
  Its cost for this model is not measured; it is experiment 1.
* **CUDA graphs** are on by default for single-request decoding; NVIDIA reports up to 1.2 times, more for small
  models on fast GPUs [S10]. Kernel fusion in the CUDA backend gave 17 to 43% on RTX 4090/5090 [S5]. Both are in stock builds.
* **Sliding-window attention.** This model keeps a short window for most layers (`ollama-serve.log:212-217`), and
  llama.cpp cannot shift such a cache (line 232). Reusing a prefix then depends on saved checkpoints. There are open
  reports of full re-processing with such models [S11]. With an 855-token prefix the cost is small.
* **Sharing the GPU.** Two processes on one GPU take turns by default. MPS lets their kernels overlap, which raises
  use but also adds contention [S12]. Neither was tried. The simple fix is in our own server: pause or slow the
  diffusion loop for the two seconds a request takes.
* **A100.** No number for this model. Expected above the L4, but a 2 GB model does not fill it; expect less than the
  bandwidth ratio.

## 3. Apple Silicon (M5 Max)

Nothing was measured on the Mac. Published:

* **Prefill** is compute-bound and gains most: Apple reports 3.3 to 4.1 times faster time to first token on M5 than M4
  with MLX, thanks to the GPU neural accelerators. **Decoding** is bound by memory bandwidth: 19 to 27% faster, tracking
  153 against 120 GB/s on the base chip [S13]. The M5 Max has more bandwidth; Apple's post did not test it.
* **Ollama has an MLX engine** since 0.19: 58 to 112 tokens/s decode and 1,154 to 1,810 prefill on one 35 B model
  [S14]; a June update adds 20% and cache snapshots for shared system prompts [S15]. It runs models published as
  `-mlx` tags, not GGUF tags. `nemotron-3.5-bolt:e2b` is GGUF, so on the Mac it runs on llama.cpp's Metal backend.
  Whether an MLX build of this model exists: not verified.
* **MLX-LM** offers 4-bit, 8-bit and mixed quantization, and a draft model per request (`draft_model`,
  `num_draft_tokens`, default 3). Its server guide does not describe prompt caching or JSON-constrained output, and
  says it is not for production [S16]. So strict JSON would rest on our repair code.
* **MLX against llama.cpp Metal for small Gemma models:** only weak sources (one claims 1.4 to 1.8 times for MLX on
  an M4 Max [S17]). Expected for E2B on the M5 Max: 100 to 200 tokens/s either way. Measure before choosing.

## 4. Checklist for this project

| Item | State |
|---|---|
| Thinking off (`think: false`) | done, `llm.py:267-268` |
| Model kept loaded (`keep_alive: -1`) | done, `llm.py:59, 259` |
| Context 8192, not the tag's 65536 | done, `llm.py:56, 252` |
| System prompt byte-stable, scene in the user message | done, `scene_agent.js:272` |
| JSON-constrained output | done (`format: "json"`), `llm.py:262-263` |
| Prompt asks for one line and no unused fields | done, `scene_agent.js:21` |
| Timing passed to the page (`prompt_ms`, `output_ms`, `tokens_per_s`) | done, `llm.py:134-139` |
| Warm-up request at server start, so the first edit does not pay the load | **not done** |
| `OLLAMA_KEEP_ALIVE=-1 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192` where Ollama is started | **not done here**: no script in this repository starts Ollama |
| Patch-style answers | **not done** |
| Diffusion paused or slowed during a request | **not done** |
| A JSON schema in place of "any JSON" (`response_format: json_schema` already passes through, `llm.py:264-266`) | **not done**; could cut repair retries, cost unknown |
| Streaming (to show progress, and to get past the Gradio tunnel's 60 s cut) | **not done**; does not shorten the wait |

**Three experiments first.** Use ten fixed requests on the same scene, discard the first, report medians. Read
`timing.prompt_ms`, `timing.output_ms`, `output_tokens` and `tokens_per_s` from each `/llm/v1` answer; they come from
Ollama's own counters, so the tunnel is not in them.

1. **Where did half the speed go?** L4, four runs: diffusion engine streaming or idle (`--engine mock`), each with
   `format: "json"` and without. Expect about 110 tokens/s idle. This splits GPU sharing from grammar cost.
2. **Patch answers.** Same ten requests with a patch prompt. Compare output tokens, seconds, and how many answers
   apply cleanly. Target: under 60 tokens and under 1 s.
3. **llama-server with n-gram drafting.** Run mantisclaw's `colab/bench/llamacpp_bench.sh` pattern on the Ollama blob
   with `--spec-type ngram-simple` (try `--spec-ngram-simple-size-n 4` to `12`), point `--llm-url` at it with
   `--llm-extra '{"chat_template_kwargs":{"enable_thinking":false}}'`, and read "draft acceptance" in its log.
   Only worth it if whole-scene answers stay.

## 5. Contributing to llama.cpp

Where a small model on one stream loses time in stock llama.cpp, by the tracker:

* **Per-token fixed costs on the GPU**: kernel launches and memory traffic. Work so far: CUDA graphs (#6766) [S10];
  fusion of small operations (#14800, #14907, #15631, #16715); concurrent streams (#16991, switch in #18496) [S5];
  a graphs guard fix worth 5% (#26802) [S18]. The author puts stock at about 80% of the bandwidth limit on a 5090 [S5].
  The concurrent-streams switch helps large models and hurt a small one, so small-model tuning is open ground.
* **Cache reuse for sliding-window models** (#22384, #24587, #21690) [S11].
* **Grammar sampling on the CPU** (#4218, and the llguidance option) [S9].
* **Drafting for small targets**: DFlash and n-gram types exist; acceptance on short structured output is low in the
  owner's logs.

A tuned build today is mostly a stock build: `-DGGML_CUDA=ON` (or Metal), a release build, `-ngl all -np 1 -fa on`,
then per-GPU choices of drafter and `GGML_CUDA_GRAPH_OPT`. The owner's data says these flags change little for E2B.

**Keeping a clean delta.** Pin an upstream tag (mantisclaw already pins `b12110`). Keep changes as a numbered patch
queue on top (`git format-patch`, one idea per patch). For each patch store one result file from the same script
(`bench_llm.py` plus `llama-bench`), on a T4 and an L4, next to the stock number for the same tag. Rebase on each new
tag and re-run; drop a patch when upstream catches up. Today the queue is empty.

## Not verified

* The cause of 50 against 110 tokens/s on the L4.
* Anything on the Mac, an A100, vLLM, TensorRT-LLM or ExLlama with this model.
* Whether Ollama passes n-gram drafting options to llama-server.
* Issue and PR states were read from summaries on 31 Dec 2026, not from each page; #26802's merge date comes from a blog.
* Token counts use a GPT-2 tokenizer, not Gemma's.

## Sources

Owner's measurements: `/home/user/grassyhilltop/mantisclaw` at `d349966` (paths above); this repository's
`results/round4/live_30dec.json`.

* [S1] Ollama 0.30.0 release notes: https://github.com/ollama/ollama/releases/tag/v0.30.0
* [S2] llama.cpp speculative decoding: https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
* [S3] llama-server README (flags, `cache_prompt`): https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
* [S4] Third-party llama.cpp against Ollama on an L40S (search summary only, page not read): https://computingforgeeks.com/ollama-vs-vllm-vs-llama-cpp/
* [S5] "Optimizing Token Generation in llama.cpp's CUDA Backend": https://github.com/ggml-org/llama.cpp/discussions/17621
* [S6] Quantization speed write-ups that disagree: https://ai-muninn.com/en/blog/fp16-vs-q8-rtx5090-2026 and https://dev.to/kunal_d6a8fea2309e1571ee7/llm-quantization-levels-compared-q4km-vs-q80-vs-fp16-2026-3kg2
* [S7] vLLM, SGLang, llama.cpp, one request: https://dev.to/kartalioai/vllm-vs-sglang-vs-llamacpp-the-32-user-gap-was-one-default-flag-1c7l
* [S8] ExLlamaV3 against GGUF (search summary only): https://atomic.chat/blog/guides/exl3-vs-gguf
* [S9] llama.cpp grammar guide: https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md and llguidance: https://github.com/guidance-ai/llguidance
* [S10] NVIDIA, CUDA graphs in llama.cpp: https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs
* [S11] Cache re-processing reports: https://github.com/ggml-org/llama.cpp/issues/22384 , https://github.com/ggml-org/llama.cpp/issues/24587 , https://github.com/ggml-org/llama.cpp/issues/21690 , https://github.com/ggml-org/llama.cpp/issues/23322
* [S12] GPU sharing: https://docs.nvidia.com/dynamo/gpu-sharing/overview and https://arxiv.org/pdf/2110.00459
* [S13] Apple, LLMs with MLX on the M5: https://machinelearning.apple.com/research/exploring-llms-mlx-m5
* [S14] Ollama on MLX, preview: https://ollama.com/blog/mlx
* [S15] Ollama MLX update, June 2026: https://ollama.com/blog/mlx-performance ; Ollama FAQ: https://docs.ollama.com/faq
* [S16] MLX-LM server guide: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md
* [S17] Weak source, MLX against llama.cpp on an M4 Max (search summary only): https://markaicode.com/benchmarks/cuda-gemma-4-m4-max-memory-benchmark/
* [S18] Write-up of llama.cpp PR #26802: https://www.turintech.ai/blog/inside-llama-cpp-pr-26802
