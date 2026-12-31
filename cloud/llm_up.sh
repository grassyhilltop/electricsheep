#!/usr/bin/env bash
# On a GPU VM (Colab): start the language model for the scene agent next to the diffusion engine, and print how fast
# it writes.
#   bash cloud/llm_up.sh                  llama.cpp's own llama-server (a pinned prebuilt CUDA release) on port 8091
#   ENGINE=ollama bash cloud/llm_up.sh    Ollama, set up the way mantisclaw runs it, on port 11434
# Then start the stream server with the address it prints:   --llm-url "$(cat /content/llm_url.txt)"
# (the server finds out by itself whether that is a llama-server or an Ollama; see cosmos_stream/llm.py).
#
# Why llama-server first: it is the engine NVIDIA's card for this model names (Runtime Engine: llama.cpp), Ollama
# starts the very same program underneath, and run directly it lets us set what Ollama hides: one slot, the prompt
# cache with room for our three system prompts, the batch size, and a drafter when there is one. For this model the
# owner measured the two at the same speed (110 tokens a second each on an L4), so do not expect more than a few
# percent from the switch itself. NOT RUN ON A GPU: tested with stand-in binaries only (tests/test_llm_up.sh).
#
# Settings (all optional):
#   ENGINE=llamacpp|ollama        default llamacpp. If llama-server cannot be started, Ollama is tried (FALLBACK=0: no).
#                                 LLM_ENGINE means the same and wins: use it where ENGINE already names the picture
#                                 engine for cloud/serve_up.sh (ENGINE=sd is simply ignored here).
#   LLM_MODEL=nemotron-3.5-bolt:e2b   the Ollama tag; also names the model file to look for
#   GGUF=/path/model.gguf         use this model file. Without it: the file Ollama already downloaded for the tag,
#                                 else a download from Hugging Face (HF_REPO, HF_FILE; HF_TOKEN is used if set and
#                                 never printed), else Ollama is installed just to pull the tag.
#   DRAFT=auto|off|dflash|mtp|ngram   speculative decoding. auto: NVIDIA's DFlash drafter when its file is there
#                                 (DRAFT_GGUF, or the "draft" part of the Ollama tag: E4B has one, E2B has none) and
#                                 the GPU is not a T4, where the owner measured it 1.7 times SLOWER. mtp and ngram are
#                                 experiments: llama.cpp's --spec-type draft-mtp and ngram-simple, untested here.
#   DRAFT_GGUF=/path/drafter.gguf     DRAFT_N=7 (tokens drafted per step, DFlash's trained block)
#   LLM_PORT=8091  LLM_CTX=8192  LLAMA_REL=b12110
#   LLAMA_SHA256, CUDART_SHA256   sha256 of the two llama.cpp archives. For b12110 they are pinned below (taken from
#                                 the GitHub files on 31 Dec 2026); for another release set them, or they are not
#                                 checked. Set one to nothing (LLAMA_SHA256=) to switch its check off.
#   The default model file from Hugging Face is checked too (size and sha256, from the Hugging Face API, same day).
#   CUDA_GRAPH_OPT=1              set GGML_CUDA_GRAPH_OPT=1 (the owner measured no gain, slightly worse; off by default;
#                                 only the value 1 turns it on)
#   BENCH_TOKENS=200              length of the timed request
# It writes /content/out/llm_up.json (what ran, the flags, tokens a second) and /content/llm_url.txt, prints
# "LLM READY …", and leaves the server running detached. It stops only a llama-server it started itself (pid file).
set -uo pipefail
OUT=${OUT:-/content/out}; URL_FILE=${URL_FILE:-/content/llm_url.txt}; mkdir -p "$OUT"
# cloud/serve_up.sh reads ENGINE as the picture engine (sd, torch, nano). If that is what ENGINE holds, it is not ours.
case "${ENGINE:-}" in sd|torch|nano|nano-mlx|mlx|mock|edge) ENGINE= ;; esac
ENGINE=${LLM_ENGINE:-${ENGINE:-llamacpp}}; TAG=${LLM_MODEL:-nemotron-3.5-bolt:e2b}; CTX=${LLM_CTX:-8192}
PORT=${LLM_PORT:-8091}; OLLAMA_PORT=${OLLAMA_PORT:-11434}; OLLAMA_VERSION=${OLLAMA_VERSION:-0.40.23}
L=${LLAMA_DIR:-/content/llama}; REL=${LLAMA_REL:-b12110}; DRAFT=${DRAFT:-auto}; DRAFT_N=${DRAFT_N:-7}
# The Hugging Face file is NVIDIA's own GGUF for the default tag only; another tag gets none unless HF_REPO says so.
# HF_REPO= (empty) switches the download off.
if [ "$TAG" = nemotron-3.5-bolt:e2b ]; then HF_REPO=${HF_REPO-nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB}; else HF_REPO=${HF_REPO-}; fi
HF_FILE=${HF_FILE:-Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf}
# What the pinned downloads must be. The model file: only NVIDIA's default one is known.
HF_SIZE=; HF_SHA256=
if [ "$HF_REPO" = nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB ] && [ "$HF_FILE" = Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf ]; then
  HF_SIZE=4094252352; HF_SHA256=ca72b685d193c997f7a118aa00d95bf82b6ca69de7b91e540b4b602ac570c014
fi
if [ "$REL" = b12110 ]; then
  LLAMA_SHA256=${LLAMA_SHA256-4af1e1da23661db4a5b84b29aae16ebc053df689c5b8b1427c4670f2c6406d8c}
  CUDART_SHA256=${CUDART_SHA256-6f1d562086d84ae85df880d3711079ec225602b51d530608e5001600625067dd}
fi
MODELS=${MODELS:-/content/models/llm}; BENCH_TOKENS=${BENCH_TOKENS:-200}; WAIT=${WAIT:-240}
say() { echo "$(date -u +%FT%TZ) llm: $*" | tee -a "$OUT/status.log"; }
case "$TAG$CTX$PORT$REL$DRAFT_N" in *[!A-Za-z0-9._:/@-]*) echo "LLM_MODEL, LLM_CTX, LLM_PORT, LLAMA_REL or DRAFT_N has characters that cannot be right."; exit 2 ;; esac
case "$ENGINE" in llamacpp|ollama) ;; *) echo "ENGINE must be llamacpp or ollama (it is \"$ENGINE\")."; exit 2 ;; esac
case "$DRAFT" in auto|off|dflash|mtp|ngram) ;; *) echo "DRAFT must be auto, off, dflash, mtp or ngram (it is \"$DRAFT\")."; exit 2 ;; esac
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -1); GPU=${GPU:-unknown}

# ---- the file Ollama keeps for a tag: $1 = model | draft | projector -------------------------------------------------
blob() {
  python3 - "$TAG" "$1" << 'PY'
import json, os, sys
tag, kind = sys.argv[1], sys.argv[2]
name, _, ver = tag.partition(":")
for root in (os.environ.get("OLLAMA_MODELS", ""), "/usr/share/ollama/.ollama/models", os.path.expanduser("~/.ollama/models")):
    p = f"{root}/manifests/registry.ollama.ai/library/{name}/{ver or 'latest'}"
    if root and os.path.exists(p):
        for l in json.load(open(p)).get("layers", []):
            if l.get("mediaType", "").endswith("image." + kind):
                f = f"{root}/blobs/{l['digest'].replace(':', '-')}"
                if os.path.exists(f):
                    print(f); sys.exit(0)
PY
}

# ---- Ollama, as mantisclaw's notebook starts it (colab/make_notebook.py: version pinned, one request at a time, kept
# loaded, flash attention, the context set once) -------------------------------------------------------------------------
ollama_serve() {
  if ! command -v ollama > /dev/null; then
    say "installing Ollama $OLLAMA_VERSION"
    curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=$OLLAMA_VERSION sh > "$OUT/ollama_install.log" 2>&1 || { say "Ollama did not install (see $OUT/ollama_install.log)"; return 1; }
  fi
  if ! curl -sf -m 3 -o /dev/null "http://127.0.0.1:$OLLAMA_PORT/api/version"; then
    OLLAMA_HOST=127.0.0.1:$OLLAMA_PORT OLLAMA_KEEP_ALIVE=-1 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_FLASH_ATTENTION=1 \
      OLLAMA_CONTEXT_LENGTH=$CTX setsid nohup ollama serve > "$OUT/ollama_serve.log" 2>&1 < /dev/null &
    for _ in $(seq 1 60); do curl -sf -m 2 -o /dev/null "http://127.0.0.1:$OLLAMA_PORT/api/version" && break; sleep 1; done
  fi
  curl -sf -m 3 -o /dev/null "http://127.0.0.1:$OLLAMA_PORT/api/version" || { say "Ollama does not answer on port $OLLAMA_PORT"; return 1; }
}
ollama_pull() {
  OLLAMA_HOST=127.0.0.1:$OLLAMA_PORT ollama list 2> /dev/null | grep -q "^$TAG" && return 0
  say "pulling $TAG"
  OLLAMA_HOST=127.0.0.1:$OLLAMA_PORT ollama pull "$TAG" 2>&1 | tr '\r' '\n' | grep -oE 'success|[Ee]rror.*' | tail -1 | grep -q success || { say "the pull of $TAG failed"; return 1; }
}
ollama_chat() {   # $1 = num_predict. Prints Ollama's JSON answer.
  curl -sf -m 600 "http://127.0.0.1:$OLLAMA_PORT/api/chat" -H 'Content-Type: application/json' -d \
    "{\"model\":\"$TAG\",\"stream\":false,\"think\":false,\"keep_alive\":-1,\"options\":{\"num_ctx\":$CTX,\"num_predict\":$1,\"temperature\":0},\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}]}"
}
GRAPH=; [ "${CUDA_GRAPH_OPT:-0}" = 1 ] && GRAPH=GGML_CUDA_GRAPH_OPT=1
PROMPT="Write the numbers from one to two hundred as English words, one per line."

# ---- llama.cpp's llama-server ----------------------------------------------------------------------------------------
llama_get() {
  local fresh=0
  SERVER=$(find "$L" -name llama-server -type f 2> /dev/null | head -1)
  if [ -z "$SERVER" ]; then
    fresh=1
    mkdir -p "$L" || return 1       # no cd: paths the user gave (GGUF, OUT) may be relative to where they stand
    say "downloading llama.cpp $REL (prebuilt, CUDA 12.8)"
    local f sum want
    for f in llama-$REL-bin-ubuntu-cuda-12.8-x64.tar.gz cudart-llama-$REL-bin-ubuntu-cuda-12.8-x64.tar.gz; do
      curl -fsSL -o "$L/$f" "https://github.com/ggml-org/llama.cpp/releases/download/$REL/$f" || { say "could not download $f"; rm -f "$L/$f"; return 1; }
      sum=$(sha256sum "$L/$f" | cut -d' ' -f1); echo "$sum  $f" >> "$OUT/llama_sha256.txt"
      case "$f" in cudart-*) want=${CUDART_SHA256:-} ;; *) want=${LLAMA_SHA256:-} ;; esac
      if [ -n "$want" ] && [ "$sum" != "$want" ]; then say "$f is not the file that was pinned (sha256 $sum, expected $want): not used"; rm -f "$L/$f"; return 1; fi
      [ -z "$want" ] && say "$f is not checked: no sha256 is known for release $REL (it is $sum)"
      tar -xzf "$L/$f" -C "$L" || { say "could not unpack $f"; rm -f "$L/$f"; return 1; }
      rm -f "$L/$f"
    done
    SERVER=$(find "$L" -name llama-server -type f | head -1)
  fi
  [ -n "$SERVER" ] || { say "no llama-server for release $REL"; return 1; }
  LIBS="$(find "$L" -name '*.so*' -printf '%h\n' 2> /dev/null | sort -u | tr '\n' ':')"
  # asked once, on the run that downloaded it: which build this is, for the log
  [ "$fresh" = 1 ] && say "llama-server says: $(LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:-}" timeout 20 "$SERVER" --version 2>&1 < /dev/null | grep -iE 'version|built' | head -2 | tr '\n' ' ' | cut -c1-200)"
  return 0
}
model_file() {
  if [ -n "${GGUF:-}" ]; then [ -s "$GGUF" ] && return 0; say "GGUF=$GGUF is not a file"; return 1; fi
  GGUF=$(blob model); [ -n "$GGUF" ] && { say "using the model file Ollama already has"; return 0; }
  if [ -n "$HF_REPO" ]; then
    mkdir -p "$MODELS"; GGUF="$MODELS/$HF_FILE"
    if [ -s "$GGUF" ]; then
      [ -z "$HF_SIZE" ] || [ "$(stat -c %s "$GGUF")" = "$HF_SIZE" ] && return 0
      say "$GGUF has the wrong size ($(stat -c %s "$GGUF") bytes, expected $HF_SIZE): downloading it again"; rm -f "$GGUF"
    fi
    say "downloading $HF_REPO/$HF_FILE (about 4 GB)"
    auth=(); [ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $HF_TOKEN")
    if curl -fL -sS "${auth[@]}" -o "$GGUF.part" "https://huggingface.co/$HF_REPO/resolve/main/$HF_FILE"; then
      if [ -n "$HF_SHA256" ] && [ "$(sha256sum "$GGUF.part" | cut -d' ' -f1)" != "$HF_SHA256" ]; then
        say "the downloaded model file is not the one that was pinned ($(stat -c %s "$GGUF.part") bytes, expected $HF_SIZE; sha256 differs): deleted"
      else
        [ -z "$HF_SHA256" ] && say "the model file is not checked: no sha256 is known for $HF_REPO/$HF_FILE"
        mv "$GGUF.part" "$GGUF" && return 0
      fi
    else
      say "that download failed (a gated repository needs HF_TOKEN)"
    fi
    rm -f "$GGUF.part"; say "pulling the tag with Ollama instead"
  fi
  ollama_serve && ollama_pull || return 1
  GGUF=$(blob model); [ -n "$GGUF" ] || { say "Ollama has no model file for $TAG"; return 1; }
}
draft_flags() {   # sets DRAFT_ARGS and DRAFT_USED from DRAFT, the GPU and what files there are
  DRAFT_ARGS=(); DRAFT_USED=none
  local file=${DRAFT_GGUF:-}; [ -z "$file" ] && file=$(blob draft)
  case "$DRAFT" in
    off) ;;
    auto)
      if [ -z "$file" ]; then DRAFT_WHY="no drafter file for $TAG (NVIDIA ships one with E4B, not with E2B)"
      elif echo "$GPU" | grep -qi 'T4'; then DRAFT_WHY="a drafter file is there, but on a T4 the owner measured it 1.7 times slower: left off (DRAFT=dflash forces it)"
      else DRAFT_ARGS=(--spec-type draft-dflash --spec-draft-model "$file" --spec-draft-n-max "$DRAFT_N" --spec-draft-ngl 999); DRAFT_USED=dflash; fi ;;
    dflash)
      if [ -z "$file" ]; then DRAFT_WHY="DRAFT=dflash, but there is no drafter file (set DRAFT_GGUF)"
      else DRAFT_ARGS=(--spec-type draft-dflash --spec-draft-model "$file" --spec-draft-n-max "$DRAFT_N" --spec-draft-ngl 999); DRAFT_USED=dflash; fi ;;
    mtp)
      DRAFT_ARGS=(--spec-type draft-mtp --spec-draft-n-max 3); [ -n "$file" ] && DRAFT_ARGS+=(--spec-draft-model "$file" --spec-draft-ngl 999); DRAFT_USED=mtp ;;
    ngram)        # copies from the prompt: for whole-scene answers, which repeat most of "Scene now"
      DRAFT_ARGS=(--spec-type ngram-simple --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 24); DRAFT_USED=ngram ;;
  esac
}
llama_stop() {    # stops the llama-server this script started, and waits until it is gone (it has gigabytes and a port to free)
  [ -s "$OUT/llama_server.pid" ] || return 0
  local pid; pid=$(cat "$OUT/llama_server.pid")
  kill "$pid" 2> /dev/null
  for _ in $(seq 1 30); do kill -0 "$pid" 2> /dev/null || break; sleep 0.5; done
  kill -0 "$pid" 2> /dev/null && { kill -9 "$pid" 2> /dev/null; sleep 1; }
  rm -f "$OUT/llama_server.pid"
}
llama_try() {     # $1 = label, the rest = flags. Returns 0 when the server answers.
  local label=$1 pid; shift
  llama_stop
  # Whatever answers on the port now is not ours: starting next to it would fail to bind, and its /health would be
  # taken for the new server's.
  if curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/health"; then
    say "port $PORT is already in use by a server this script did not start ($label): stop it, or set LLM_PORT"; return 1
  fi
  FLAGS="$*"; [ -n "$GRAPH" ] && FLAGS="$GRAPH $FLAGS"
  env LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:-}" ${GRAPH:+$GRAPH} setsid nohup "$SERVER" "$@" > "$OUT/llama_server.log" 2>&1 < /dev/null &
  pid=$!; echo "$pid" > "$OUT/llama_server.pid"
  for _ in $(seq 1 "$WAIT"); do
    kill -0 "$pid" 2> /dev/null || break            # ours must be alive before a health answer counts
    curl -sf -m 2 "http://127.0.0.1:$PORT/health" 2> /dev/null | grep -q ok && kill -0 "$pid" 2> /dev/null && { say "llama-server is up ($label)"; return 0; }
    sleep 1
  done
  say "llama-server did not start ($label): $(tail -2 "$OUT/llama_server.log" | tr '\n' ' ' | cut -c1-200)"
  llama_stop; return 1
}
llama_chat() {    # $1 = max_tokens. Prints llama-server's JSON answer.
  curl -sf -m 600 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d \
    "{\"model\":\"$TAG\",\"stream\":false,\"temperature\":0,\"max_tokens\":$1,\"cache_prompt\":true,\"id_slot\":0,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}]}"
}
llama_up() {
  llama_get && model_file || return 1
  draft_flags
  # Full offload, flash attention, one slot (all of the context and the prompt cache for our one stream), a batch
  # that takes our 1,100-token prompt in one go (Ollama's own setting), room in RAM for the prompts of the other
  # answer forms, thinking off unless a request asks for it, this computer only.
  local base=(-m "$GGUF" --alias "$TAG" --host 127.0.0.1 --port "$PORT" -c "$CTX" -np 1 -ngl 999 -fa on --jinja)
  local tuned=(-b 2048 -ub 2048 --cache-ram 2048 --chat-template-kwargs '{"enable_thinking":false}' --no-webui)
  if [ ${#DRAFT_ARGS[@]} -gt 0 ]; then llama_try "tuned, drafter $DRAFT_USED" "${base[@]}" "${tuned[@]}" "${DRAFT_ARGS[@]}" && return 0; DRAFT_WHY="the server did not start with the $DRAFT_USED drafter: running without it"; DRAFT_USED=none; fi
  llama_try "tuned" "${base[@]}" "${tuned[@]}" && return 0
  llama_try "plain, as mantisclaw benchmarked it" "${base[@]}" && return 0      # an older or newer build that refuses one of the flags above
  return 1
}

# ---- one warm request, then the timed one ------------------------------------------------------------------------------
report() {        # $1 = engine  $2 = address  $3 = api; reads the timed answer on stdin
  python3 -c '
import json, sys
engine, url, api, gpu, draft, why, flags, out, urlfile, tag = sys.argv[1:11]
try:
    d = json.load(sys.stdin)
except ValueError:
    d = {}
if api == "ollama":
    n, ms = d.get("eval_count") or 0, (d.get("eval_duration") or 0) / 1e6
    pn, pms = d.get("prompt_eval_count") or 0, (d.get("prompt_eval_duration") or 0) / 1e6
else:
    t = d.get("timings") or {}
    n, ms, pn, pms = t.get("predicted_n") or 0, t.get("predicted_ms") or 0, (t.get("prompt_n") or 0) + (t.get("cache_n") or 0), t.get("prompt_ms") or 0
tps = round(n / (ms / 1000), 1) if n and ms else None
res = {"engine": engine, "url": url, "api": api, "model": tag, "gpu": gpu, "draft": draft, "draft_note": why, "flags": flags,
       "output_tokens": n, "output_ms": round(ms, 1), "tokens_per_s": tps, "prompt_tokens": pn, "prompt_ms": round(pms, 1)}
json.dump(res, open(out + "/llm_up.json", "w"), indent=1)
if tps:
    open(urlfile, "w").write(url + "\n")
print(f"LLM READY engine={engine} url={url} gpu={gpu!r} draft={draft} tokens/s={tps} ({n} tokens in {ms / 1000:.2f} s, warm)" if tps else
      f"LLM NOT READY engine={engine}: the timed request gave no tokens")
sys.exit(0 if tps else 1)
' "$1" "$2" "$3" "$GPU" "${DRAFT_USED:-none}" "${DRAFT_WHY:-}" "${FLAGS:-}" "$OUT" "$URL_FILE" "$TAG"
}
run_llamacpp() {
  llama_up || return 1
  [ -n "${DRAFT_WHY:-}" ] && say "drafter: $DRAFT_WHY"
  llama_chat 8 > /dev/null || { say "llama-server did not answer the warm-up request"; llama_stop; return 1; }
  llama_chat "$BENCH_TOKENS" | report llamacpp "http://127.0.0.1:$PORT/v1" llamacpp || { llama_stop; return 1; }
}
run_ollama() {
  DRAFT_USED="ollama's own choice"; DRAFT_WHY="Ollama decides by the tag: the E4B tag turns its DFlash drafter on, the E2B tag has none"; FLAGS="OLLAMA_KEEP_ALIVE=-1 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_FLASH_ATTENTION=1 OLLAMA_CONTEXT_LENGTH=$CTX"
  ollama_serve && ollama_pull || return 1
  ollama_chat 8 > /dev/null || { say "Ollama did not answer the warm-up request"; return 1; }
  ollama_chat "$BENCH_TOKENS" | report ollama "http://127.0.0.1:$OLLAMA_PORT" ollama
}

rm -f "$URL_FILE"
say "engine $ENGINE, model $TAG, GPU $GPU"
if [ "$ENGINE" = llamacpp ]; then
  run_llamacpp && exit 0
  [ "${FALLBACK:-1}" = 0 ] && { say "llama-server is not running, and FALLBACK=0"; exit 1; }
  say "falling back to Ollama"
fi
run_ollama && exit 0
say "no language model is running"
exit 1
