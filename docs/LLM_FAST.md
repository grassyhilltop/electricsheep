# The scene agent, faster: edits that apply as they stream

Written 31 Dec 2026. This note says what was built, what was measured, and what is still a guess.
**Nothing here ran on a GPU, on a Mac or with a real language model.** Every time below that comes from this work
was taken with a pretend model that writes at a set rate. Numbers from the owner's earlier runs are marked as such.

## The short version

* A request used to cost a whole scene: 190 to 240 tokens and 4 to 6 s on a shared L4 (measured, round four). The
  built-in scenes are bigger: about 800 to 1,800 tokens to write out again (rough count, see below).
* Now a change to the scene on screen is answered with a few **edit lines**: `set sky night`, `scale moon.1 1.5`.
  The example answer in the prompt is about 31 tokens. At 50 tokens a second that is 0.6 s; at 110, 0.3 s. **Expected,
  not measured.**
* The answer is **streamed**, and each line is applied when it is whole. So the first change shows after the first
  line: about 10 tokens, 0.2 s of writing at 50 tokens a second. **Expected.**
* Measured with the pretend model at 50 pieces a second and 150 ms before the first piece, in headless Chromium
  through the real server (`tests/edits_page_test.js`): four edits, **first change on screen after 0.27 s, last after
  0.58 s**. The same answer not streamed: first change after 0.56 s. A whole description of a two-object scene,
  streamed: sky after 0.53 s, the scene after 1.42 s.
* Whether Nemotron 3.5 Bolt E2B keeps to the edit language is **not known**. That is the first thing to test on a GPU.
  If an answer has no usable line, Auto asks once more for the whole scene and says so.

## 1. Edits

The model reads the scene as a list, one object a line, with a short name the page gives each object:

```
tree.1 tree x30 at 0 0 0 size 6 #2f6b3f
moon.1 moon at -12 18 -30 size 4 #f5f3d7
tower.1 tower at 5 0 2 size 8 #8890a0
world: sky #0b1026, ground hills #2f4a2c, fog 0.3, cam orbit r=18 h=5
```

It answers with lines from a fixed list of eleven verbs:

```
add KIND [xN] [name NAME] [at X Y Z | near NAME] [size S] [COLOR]
remove NAME                     move NAME to X Y Z | by X Y Z | near NAME
scale NAME K                    turn NAME DEGREES
recolor NAME COLOR              count NAME N
anim NAME spin|bob|sway|pulse|orbit|drift|none [SPEED]
set sky COLOR | set ground COLOR | set ground flat|hills|water|none | set fog 0..1
cam orbit|dolly|fly|still [r=..] [h=..] [speed=..]
caption ONE SENTENCE
```

* `NAME` is a name from the list (`tower.2`), a kind for all of them (`towers`), or `all`.
* `KIND` is a shape, or one of 18 things the page builds from two or three shapes (tree, palm, house, tower, …).
  An unknown kind becomes a box, and the status line says so.
* The parser is forgiving: a leading dash or number, commas, brackets, quotes, `r: 20`, plurals, "the second tower",
  `fog 30`, `sky night`, verbs such as `delete` or `paint`. A line it cannot use is skipped and reported; the lines
  around it still apply.
* **Scenes from a description**: an edit changes the JSON and goes through `world.setSpec`. The whole scene is
  rebuilt for each line (at most 400 instanced shapes; no incremental path was added, because `world.js` was not in
  this task's files).
* **Code scenes**: an edit becomes one kit line placed before the code's final `return`, and the sandbox runs the
  code again. `move basket to 4 0 -3` becomes `basket.at(4, 0, -3);` when the code has a variable of that name,
  otherwise `K.find('tree.2')…`. The kit gained `K.find(name)` and `K.where(x)` for this. A line that already is kit
  code (`K.fog(0.2)`) is taken as it is. Limits: the scene restarts on every line (a game's score goes back to zero);
  the list for a code scene has names and kinds but no positions (the page cannot see inside the sandbox); `count`
  is refused with a hint.
* **Auto** picks the form (`pickForm`): a request that starts with add, move, remove, paint, turn, "make the …",
  or says bigger, darker, more fog → edits. "a beach at sunset", "make it a …", "turn it into", "new scene",
  an empty scene → a whole answer. A game, keys or a rule → whole code. The person can fix the form under
  "Answer as".
* **Undo** takes back the whole request in one step, also when it changed the scene in several steps, when the answer
  broke off half way, or when a newer request ended it.
* Prompt sizes (rough: counted with a CLIP tokenizer that was at hand, not Gemma's): the edit prompt 395 tokens
  against 1,029 for the whole-JSON prompt; the list for the built-in scenes 166 to 412 tokens against 778 to 1,774 for
  their JSON.

Files: `docs/scene_agent.js` (the language, `EDIT_PROMPT`, `parseEdit`, `applyEdit`, `editToCode`, `pickForm`,
`lineFeed`), `docs/scene_kit.js` (`K.find`, `K.where`), `docs/studio.html` (the Scene agent section).

## 2. Streaming

* The page asks with `"stream": true` and reads server-sent events. Edits apply line by line. A whole JSON answer
  shows a token count while it is written, and its sky, ground, fog and camera are applied as soon as their values
  are whole (they come before `objects` in the format). If that answer then fails, they are taken back.
* `cosmos_stream/llm.py` passes each piece on the moment the upstream sends it, for Ollama's own API (one JSON object
  a line) and for the OpenAI shape. The rules are the same as before: the token, the origin, one request at a time,
  the time limit, and a page that goes away (the upstream request is closed, which stops the model). An error before
  the first piece is an ordinary JSON error. An error after it is one more event, and the page keeps what it applied.
  The in-process model streams through transformers' `TextStreamer`. `"stream": false` works as before.
* The last event carries `usage` and `timing`, now with `first_token_ms` and, from llama-server, `cached_tokens`.
* A newer request ends the one that is streaming. The page then asks again four times a second at first (it was once
  a second), so the new answer starts about 0.3 s after the old one is dropped (seen in the page test).

Not tested: a stream through a Cloudflare or Gradio tunnel (a proxy that holds back small chunks would delay the
first change, not break it), and a real Ollama or llama-server.

## 3. The low-hanging fruit from LLM_SPEED.md

| Item | State | Note |
|---|---|---|
| Fewer output tokens (edits) | **done** | section 1; token saving expected, not measured on a model |
| Streaming | **done** | section 2 |
| Byte-stable prompt prefix | **done** | The three system messages are constants. The parts list of code mode moved out of the system message into the user message. A test checks the edit prompt is byte for byte the same on every request. |
| Prefix cache switched on | **done** for llama-server (`cache_prompt: true`, `id_slot: 0` in every request; `--llm-slot`), nothing to set for Ollama | see "How the cache is keyed" below |
| `keep_alive`, `num_ctx` | **done before** (Ollama: -1 and 8192); `cloud/llm_up.sh` now also starts Ollama with `OLLAMA_KEEP_ALIVE=-1 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192` | |
| Warm-up at server start | **done** | `--llm-url` servers send one 1-token request at start (`--no-llm-warm` to skip). It loads the model: 3.5 s on an L4, 57 s on a T4 in the owner's runs. |
| Max tokens sized to the form | **done** | edits 220; JSON and code 3 × the scene + 400, at least 600 / 700, never over the person's limit. This only stops a runaway answer; it does not speed a normal one. |
| Stop sequences | **done** | `\nRequest:`, `\nScene:` / `\nExample`: stops a model that goes on to write the next example |
| Thinking off | **done before** for Ollama (`think: false`); now also for llama-server (`chat_template_kwargs`) through the proxy | 12 × in the owner's measurement |
| Temperature and top-k for edits | **done** | temperature 0, top_k 1: the answer is a few words from a fixed list. top_k goes to Ollama and llama-server only. Effect on speed: none expected. |
| JSON schema instead of "any JSON" | **not done** | see "Grammar" below: no measured cost for this model, and the repair code already takes what a schema would forbid |
| Grammar for the edit language | **written, off by default** | `EDIT_GRAMMAR` (GBNF, three rules); the box "Hold edit answers to a grammar" sends it; only llama-server gets it |
| Language model off the diffusion GPU | **done as one choice** | Scene agent → Language model → "Where it runs": on the model server, on this computer (Ollama or llama-server), another address, or the demo. See section 5. |
| Diffusion paused while the model writes | **not done** | It needs `server.py` and the engines, which were not in this task's files. Running the model on the viewer's machine gets the same effect. |
| N-gram drafting for whole answers | **an option, not default** | `DRAFT=ngram` in `cloud/llm_up.sh`. With edits the whole-scene answer is rare, so this matters less. Untested. |

### How the cache is keyed

* **llama-server** compares the new prompt with what the slot last held and only evaluates the part after the
  common start ("the prompt is compared to the previous completion and only the 'unseen' suffix is evaluated";
  `cache_prompt` defaults to true) [S1]. With one slot, a request with a different system message replaces the cached
  start. Since late 2025 it also keeps prompts in RAM (`--cache-ram`, 8,192 MiB by default) and swaps one back into
  the slot when its start matches better [S2]. So the three prompts (JSON, code, edits) can each stay warm.
  `cloud/llm_up.sh` sets `--cache-ram 2048`.
* **Ollama** starts the same llama-server with one slot (`-np 1` in the owner's log) and adds nothing of its own for
  GGUF models; its FAQ describes a cache only for the MLX runner [S3]. In the owner's run the llama.cpp server read
  13 new tokens of a 415-token prompt (mantisclaw README, line 237). Ollama renders the chat template itself, so
  whether its prefix is as stable as llama-server's is **not verified**.
* What the cache is worth here: little. Reading 1,100 tokens takes under 0.3 s on a T4 (expected from the owner's
  92 ms for 415). The edit prompt is 395 tokens.
* This model uses sliding-window attention in most layers; llama.cpp cannot shift such a cache and falls back on
  saved checkpoints (LLM_SPEED.md, [S11] there). With a prefix this short the cost of a miss is small.

### Grammar: what was found

* llama.cpp's built-in grammar sampler has "performance gotchas", and some ways of writing a grammar are "extremely
  slow" [S4]. The mask is computed on the CPU for every token.
* llguidance, the faster engine, reports 50 µs a token on average and 0.5 ms at the 99th percentile for a 128k
  vocabulary [S5]. It is a build option (`-DLLAMA_LLGUIDANCE=ON`, needs Rust). Whether the prebuilt release has it:
  **not found**.
* No end-to-end number (tokens a second with and without a grammar) was found for a small model. At 110 tokens a
  second one token takes 9 ms, so a 50 µs mask is 0.5%, and a slow grammar path could be a large share.
* Decision: JSON answers keep `format: json` as before (already in the measured 4 to 6 s). No schema. Edits use no
  grammar by default. The GBNF for edits pins only the verb and "one edit a line", written with `{0,11}` and one
  character class, the forms the guide calls fast. Measure before turning it on (run 5 below).

## 4. NVIDIA's own fast path

**What was "patched"?** Nothing. mantisclaw runs stock Ollama 0.40.23 and, for comparison, stock llama.cpp release
`b12110`. What it adds is settings (thinking off, context 8192, kept loaded), NVIDIA's **DFlash drafter** (it ships
inside the E4B Ollama tag and is upstream in llama.cpp as `--spec-type draft-dflash`), and a prebuilt **CUDA kernel
cache** that cuts the first model load on a T4 from 149 s to 5.6 s. The kernel cache changes start-up, not tokens a
second.

**What NVIDIA recommends, by source:**

* **Model card, E2B 2 GB (the GGUF)** [S6]: "Runtime Engine(s): llama.cpp". The recipe is the stock container
  `ghcr.io/ggml-org/llama.cpp:server-cuda13-b11459` with `-c 65536 -ngl 999 --jinja`; thinking through
  `chat_template_kwargs` or `--reasoning-budget`; temperature 1.0, top_p 0.95. Test hardware: H100, H200, GB200,
  RTX 5090, DGX Spark, RTX Spark. No T4 or L4. No drafter for E2B. The file is public on Hugging Face (4.09 GB, no
  token needed; checked with a HEAD request).
* **Model card, E2B BF16** [S6]: vLLM 0.31.0, "intended primarily for customization and post-training rather than
  direct production inference".
* **DFlash** [S7][S8]: a small block-diffusion model that proposes several tokens in one pass; the main model checks
  them in one pass, so the output is unchanged. For Bolt **E4B**: five layers, 360 M parameters, 7 tokens a step.
  NVIDIA's numbers: 2.39 × (thinking off) to 2.74 × per-user decode on an RTX PRO 6000 in the NIM (BF16, vLLM);
  3.1 to 3.6 × on DGX Spark; Q4_K_M with DFlash 272.6 tokens/s on an RTX 5070. The blog's large numbers (up to 15 ×)
  are for 120 B models on Blackwell servers.
  **The owner's own numbers on small GPUs differ:** E4B with the drafter was 1.7 × slower on a T4 and 16% faster on
  an L4, with 16 to 40% of drafted tokens accepted on short answers. **There is no DFlash drafter for E2B**, so for
  today's model this lever does not exist. llama.cpp flags: `--spec-type draft-dflash --spec-draft-model <gguf>
  --spec-draft-n-max 7 -fa on --jinja` [S9].
* **NIM** [S8][S10]: one container for Bolt **E4B** only (BF16, built on vLLM 0.30.0, DFlash on by default, 12.9 GB
  compressed), verified on DGX Spark, RTX PRO 6000 / 4500 Blackwell and H100. No E2B NIM was found. No T4 or L4 in
  its table. It is a Docker image; Colab has no Docker. NVIDIA measured the NIM at 0.99 to 1.01 × of plain vLLM. So
  NIM is not a faster engine; it is vLLM packaged. Licence: NVIDIA Software License for the container, OpenMDW 1.1
  for the model, "no Enterprise support".
* **TensorRT-LLM**: NVIDIA's recipes are for 31 B and larger models on B200/H200 class servers [S11]. No engine or
  recipe for Gemma 4 E2B or Bolt on a T4 or L4 was found. TensorRT-RTX for language models: nothing found.
* **vLLM against llama.cpp, one stream**: published tests put them level at one request (a tie on RTX 4090, L40S and
  RTX 5090 in one; 57 against 50 tokens/s in another; "comparable at concurrency 1" on an H200) [S12]. vLLM's gains
  are for many users. vLLM would also load the BF16 weights (10 GB), which do not fit beside SD-Turbo on a T4.
* **Apple silicon**: NVIDIA publishes nothing for it. On a Mac the GGUF runs on llama.cpp's Metal backend (inside
  Ollama or as llama-server). See LLM_SPEED.md section 3.

**What was implemented: `cloud/llm_up.sh`.** One script for a Colab VM:

* `ENGINE=llamacpp` (default): the pinned prebuilt CUDA release `b12110` of llama-server (the one mantisclaw measured;
  the archive's SHA-256 is printed, and checked when `LLAMA_SHA256` is set), started with `-ngl 999 -fa on -np 1
  -c 8192 --jinja -b 2048 -ub 2048 --cache-ram 2048`, thinking off by default, on 127.0.0.1 only. If the build refuses
  a flag it starts again with the plain flags mantisclaw benchmarked.
* The drafter: used when its file is there (`DRAFT_GGUF`, or the "draft" part of the Ollama tag) and the GPU is not
  a T4. For E2B there is none, and the script says so. `DRAFT=dflash|mtp|ngram|off` forces a choice.
* The model file: `GGUF`, else the file Ollama already has, else NVIDIA's file from Hugging Face, else an Ollama pull.
* `ENGINE=ollama`, and the fallback when llama-server does not start: Ollama 0.40.23 with mantisclaw's notebook
  settings.
* It sends one warm request and one timed 200-token request, prints `LLM READY … tokens/s=…`, and writes
  `/content/llm_url.txt` for `--llm-url`.
* Tested with stand-in binaries only (`tests/test_llm_up.sh`, 23 checks).

**Is more llama.cpp tuning worth it?** For E2B on one stream: no, not in the engine. The owner measured Ollama and
llama-server at the same 110 tokens/s on an L4, and the "tuned" flags slightly slower. The author of the CUDA work
puts stock llama.cpp near 80% of the memory-bandwidth limit on a fast card (LLM_SPEED.md, S5 there). The places that
can still pay:

1. **Tokens not written** (this work). 5 to 10 × on an edit, if the model keeps to the language.
2. **The lost half on a shared GPU** (50 against 110 tokens/s): move the model off the GPU (section 5) or pause the
   picture for the 0.5 s an edit takes.
3. **A drafter that fits E2B**: Google's MTP drafter for Gemma 4 E2B (LLM_COMMUNITY.md) may or may not work on
   NVIDIA's post-trained weights. `DRAFT=mtp` is there to try; untested.
4. **A LoRA on the BF16 weights** that teaches the edit language, so that fewer lines are skipped. That is quality,
   and it is the lever NVIDIA's own card points at.

## 5. The language model off the diffusion GPU

On one L4 the two models share the GPU, and the language model wrote 46 to 54 tokens/s where it writes 110 alone
(measured; the cause is not confirmed). The page can talk to a model on the viewer's own machine while the picture
still comes from Colab:

1. In the studio: Scene agent → Language model → **Where it runs** → "On this computer: Ollama" (or llama-server).
2. Start it so the page may use it. Ollama: `OLLAMA_ORIGINS=<the page's origin> OLLAMA_KEEP_ALIVE=-1
   OLLAMA_CONTEXT_LENGTH=8192 ollama serve`, or `mac/LLM-Server.command`. llama-server: `LLM_ENGINE=llamacpp
   mac/LLM-Server.command` (Homebrew's `llama.cpp`; new option, never run on a Mac).
3. Nothing else changes. Requests go straight from the page to `http://127.0.0.1:…`; the Colab server is not asked.

The choice only fills the address field, which worked before. Expected on an M5 Max: 100 to 200 tokens/s for E2B
(LLM_SPEED.md), so an edit in well under half a second. Not measured.

## 6. What to measure on a GPU

On a T4 and on an L4, with the real model. Nothing below has been run.

```
cd /content/es
# 1. tokens a second, the model alone: Ollama, llama-server, llama-server with a drafter
LLM_ENGINE=ollama bash cloud/llm_up.sh;                       cp /content/out/llm_up.json /content/out/llm_ollama_alone.json
LLM_ENGINE=llamacpp FALLBACK=0 bash cloud/llm_up.sh;          cp /content/out/llm_up.json /content/out/llm_llamacpp_alone.json
LLM_ENGINE=llamacpp FALLBACK=0 DRAFT=mtp bash cloud/llm_up.sh;   cp /content/out/llm_up.json /content/out/llm_llamacpp_mtp_alone.json
LLM_ENGINE=llamacpp FALLBACK=0 DRAFT=ngram bash cloud/llm_up.sh; cp /content/out/llm_up.json /content/out/llm_llamacpp_ngram_alone.json
# 2. edits against a whole scene, straight at the model server (ten requests each; first change, last change, tokens)
LLM_ENGINE=llamacpp FALLBACK=0 bash cloud/llm_up.sh
node tests/edits_bench.mjs --base http://127.0.0.1:8091/v1 --model nemotron-3.5-bolt:e2b --out /content/out/edits_llamacpp_alone.json
node tests/edits_bench.mjs --base http://127.0.0.1:11434/v1 --model nemotron-3.5-bolt:e2b --out /content/out/edits_ollama_alone.json
node tests/edits_bench.mjs --base http://127.0.0.1:8091/v1 --model nemotron-3.5-bolt:e2b --forms edits --grammar --out /content/out/edits_llamacpp_grammar.json
# 3. the same next to SD-Turbo: start the picture server with the model behind its door, keep frames flowing, ask again
SERVER_ARGS="--llm-url $(cat /content/llm_url.txt)" ENGINE=sd bash cloud/serve_up.sh
python3 bench/ws_client.py --url ws://127.0.0.1:8790/ws --token "$(cat /content/esheep_token)" --video bench/clips/webcam_person.mp4 --frames 3000 > /content/out/ws_load.json &
node tests/edits_bench.mjs --base http://127.0.0.1:8790/llm/v1 --token-file /content/esheep_token --out /content/out/edits_llamacpp_beside_sd.json
```

What to read: `tokens_per_s` in each `llm_up.json` (expect about 110 on an L4 and 87 on a T4 alone, for both
engines); in each `edits_*.json` the medians `median_first_change_ms`, `median_last_change_ms`,
`median_output_tokens`, `lines_applied` against `lines_skipped`, `fell_back_to_whole`, and `median_cached_tokens`
(above zero means the prompt's start was reused). Then read a few `raw` answers: does the model keep to the language?

## Not verified

* Anything with a real model: whether E2B writes valid edit lines, how many tokens it uses, how often Auto has to
  fall back.
* `cloud/llm_up.sh` on a real VM; whether release `b12110` takes `--cache-ram`, `--chat-template-kwargs`,
  `--no-webui` (if not, the script falls back to plain flags); `draft-mtp` and `ngram-simple` on this model.
* The Mac launchers' llama-server option (checked with `zsh -n` and a stand-in binary on Linux only).
* Streaming through a tunnel. Safari.
* Token counts (a CLIP tokenizer, not Gemma's).
* Web pages were read through a summarising fetch except the Bolt E4B paper, llama.cpp's server README and grammar
  guide, and the E2B model card, which were read as text. Re-read numbers before quoting.
* One mistake to know about: a first version of `tests/test_llm_up.sh` let the script download the real 4.09 GB model
  file from Hugging Face into a temporary folder. The folder was deleted when the test ended and the test now
  switches the download off (`HF_REPO=`). It did show that the file needs no token.

## Sources

Owner's measurements: `/home/user/grassyhilltop/mantisclaw` at `d349966`; this repository's `results/round4/live_30dec.json`.

* [S1] llama.cpp server README (`cache_prompt`, `id_slot`, `timings`, `chat_template_kwargs`, `--cache-ram`, `--cors-origins`, `/props`): https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
* [S2] llama.cpp PR 16391, host-memory prompt cache: https://github.com/ggml-org/llama.cpp/pull/16391
* [S3] Ollama FAQ: https://docs.ollama.com/faq
* [S4] llama.cpp grammar guide: https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md
* [S5] llama.cpp llguidance notes: https://github.com/ggml-org/llama.cpp/blob/master/docs/llguidance.md ; JSONSchemaBench: https://arxiv.org/pdf/2501.10868
* [S6] NVIDIA model cards: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB and https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16
* [S7] NVIDIA blog on DFlash (23 June 2026): https://developer.nvidia.com/blog/boost-inference-performance-up-to-15x-on-nvidia-blackwell-using-dflash-speculative-decoding/
* [S8] Nemotron 3.5 Bolt E4B 4GB technical report (sections 8 and 9, tables 11 and 12): https://arxiv.org/abs/2611.20771
* [S9] llama.cpp speculative decoding: https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
* [S10] NIM: https://catalog.ngc.nvidia.com/orgs/nim/teams/nvidia/containers/nemotron-3.5-bolt-e4b-4gb and https://docs.nvidia.com/nim/large-language-models/latest/reference/support-matrix.html
* [S11] NVIDIA Dynamo recipe, Gemma 4 31B on TensorRT-LLM: https://docs.nvidia.com/dynamo/v1.7.1/recipes/gemma-4-31b
* [S12] One-request comparisons: https://computingforgeeks.com/ollama-vs-vllm-vs-llama-cpp/ ; https://dev.to/kartalioai/vllm-vs-sglang-vs-llamacpp-the-32-user-gap-was-one-default-flag-1c7l ; https://developers.redhat.com/articles/2025/09/30/vllm-or-llamacpp-choosing-right-llm-inference-engine-your-use-case (search summaries, pages not read)
