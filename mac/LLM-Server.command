#!/bin/zsh
# Double-click: start the language model that the studio's scene agent talks to, and nothing else.
#   It makes sure Ollama is running (starts the Ollama app, or "ollama serve", if it is not), checks that the model
#   is there (and says the one command to get it if not), and loads it into memory so the first request is fast.
# The same setup as in mantisclaw: Ollama at http://127.0.0.1:11434, the tag nemotron-3.5-bolt:e2b, thinking off,
# an 8192-token context, kept loaded. Ollama keeps its models in ~/.ollama/models.
#   LLM_MODEL=nemotron-3.5-bolt:e4b ./LLM-Server.command     another Ollama tag
#   LLM_URL=http://127.0.0.1:11434 ./LLM-Server.command      another address (ending in /v1: only checked, not started)
#   LLM_CTX=8192 ./LLM-Server.command                        context length in tokens
#   LLM_ENGINE=llamacpp ./LLM-Server.command                 llama.cpp's own llama-server instead of Ollama (an option;
#       the default is unchanged). It needs Homebrew's build: brew install llama.cpp. Without it, Ollama is used.
#       It listens on 127.0.0.1, port LLM_PORT (8080), with one slot, everything on the GPU (Metal), flash attention
#       and thinking off. The model file: LLM_GGUF=/path/model.gguf, else the file Ollama already has for LLM_MODEL,
#       else NVIDIA's own file is fetched from Hugging Face (4.1 GB, to ~/devlocal/models/nvidia/...; default tag only).
#       Pages that may use it: LLM_ORIGINS (default: the public studio page and this Mac's own Electric Sheep page).
#       Why try it: the page can then be told "On this computer: llama-server", and llama-server reports how much of
#       the prompt came from its cache. Whether it is faster than Ollama on a Mac is not measured (on NVIDIA GPUs the
#       owner measured the two the same for this model).
# Needs no Python environment. To start this AND Electric Sheep in one go, use Electric-Sheep-Agent.command.
source "${0:A:h}/env.zsh" || { echo "mac/env.zsh is missing beside this launcher."; exit 1 }

# ---- the llama-server option. Never run on a Mac: written from llama.cpp's server README. ----
es_llamacpp_up() {
  local bin port=${LLM_PORT:-8080} tag=${LLM_MODEL:-nemotron-3.5-bolt:e2b} ctx=${LLM_CTX:-8192} gguf=${LLM_GGUF:-} log=${TMPDIR:-/tmp}/electric-sheep-llama-server.log
  ES_LLAMA_PID=${TMPDIR:-/tmp}/electric-sheep-llama-server.pid
  [[ $tag =~ '^[A-Za-z0-9._:/@-]+$' && $ctx =~ '^[0-9]+$' && $port =~ '^[0-9]+$' ]] || { echo "LLM_MODEL, LLM_CTX or LLM_PORT has characters that cannot be right."; return 1 }
  bin=$(command -v llama-server) || bin=/opt/homebrew/bin/llama-server
  [[ -x $bin ]] || { echo "llama-server is not installed. The one command to get it:  brew install llama.cpp"; return 1 }
  if curl -s -m 3 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q ok; then echo "llama-server already answers on port $port."; return 0; fi
  if [[ -z $gguf ]]; then                # the file Ollama keeps for the tag, if it has one
    local root=${OLLAMA_MODELS:-$HOME/.ollama/models} man dig
    man=$root/manifests/registry.ollama.ai/library/${tag%%:*}/${${tag#*:}:-latest}
    [[ -f $man ]] && dig=$(tr '{' '\n' < $man | grep 'ollama.image.model"' | sed -n 's/.*"digest":"sha256:\([0-9a-f]*\)".*/\1/p' | head -1)
    [[ -n $dig && -s $root/blobs/sha256-$dig ]] && gguf=$root/blobs/sha256-$dig && echo "Using the model file Ollama already has."
  fi
  if [[ -z $gguf && $tag == nemotron-3.5-bolt:e2b ]]; then
    local dir=$HOME/devlocal/models/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB file=Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf
    gguf=$dir/$file
    if [[ ! -s $gguf ]]; then
      echo "Fetching NVIDIA's model file (4.1 GB) to $dir …"
      mkdir -p $dir && curl -fL --progress-bar -o $gguf.part "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB/resolve/main/$file" && mv $gguf.part $gguf || { rm -f $gguf.part; echo "The download failed."; return 1 }
    fi
  fi
  [[ -s $gguf ]] || { echo "There is no model file for $tag. Set LLM_GGUF=/path/model.gguf, or run: ollama pull $tag"; return 1 }
  local origins=${LLM_ORIGINS:-https://grassyhilltop.github.io,http://127.0.0.1:${PORT:-8790},http://localhost:${PORT:-8790}}
  local -a base=(-m $gguf --alias $tag --host 127.0.0.1 --port $port -c $ctx -np 1 -ngl 999 -fa on --jinja)
  local -a tuned=(--chat-template-kwargs '{"enable_thinking":false}' --cors-origins $origins)
  local try i
  for try in tuned plain; do
    echo "Starting llama-server ($try settings; its output is in $log) …"
    if [[ $try == tuned ]]; then nohup $bin $base $tuned >> $log 2>&1 &! else nohup $bin $base >> $log 2>&1 &! fi
    echo $! > $ES_LLAMA_PID
    for i in {1..120}; do
      curl -s -m 2 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q ok && break
      kill -0 $(<$ES_LLAMA_PID) 2>/dev/null || break
      sleep 1
    done
    if curl -s -m 2 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q ok; then
      [[ $try == plain ]] && echo "  This build did not take the extra settings: any web page open in this browser can use the model while it runs, and each request must switch thinking off itself (Electric Sheep does)."
      curl -s -m 300 -o /dev/null -H 'Content-Type: application/json' "http://127.0.0.1:$port/v1/chat/completions" \
        -d "{\"model\":\"$tag\",\"max_tokens\":8,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}]}"
      echo "  llama-server is up and warm on http://127.0.0.1:$port/v1"
      return 0
    fi
    kill $(<$ES_LLAMA_PID) 2>/dev/null
  done
  echo "llama-server did not start: $(tail -3 $log 2>/dev/null)"; rm -f $ES_LLAMA_PID; return 1
}
if [[ ${LLM_ENGINE:-ollama} == llamacpp ]]; then
  if es_llamacpp_up; then export LLM_URL=http://127.0.0.1:${LLM_PORT:-8080}/v1
  else echo "Using Ollama instead."; unset LLM_ENGINE; fi
fi
es_llm_up || { echo; echo "The language model is not ready (the reason is above)."; es_close 1 }
echo
echo "Ready. Any Electric Sheep launcher can use it with these two options added:"
echo "    --llm-url $LLM_URL --llm-model $LLM_MODEL"
echo "(Electric-Sheep-Agent.command adds them for you.)"
echo "The model stays in memory after this window closes."
if [[ ${LLM_ENGINE:-} == llamacpp ]]; then
  echo "In the studio, under Scene agent, Language model, \"Where it runs\": choose \"On this computer: llama-server\" to use it straight from the page."
  if [[ -t 0 && -z $ES_NO_PAUSE && -s ${ES_LLAMA_PID:-/nonexistent} ]]; then
    echo; read -k1 "?Press s to stop llama-server now and free its memory, any other key to leave it running and close: " ans; echo
    [[ $ans == s ]] && kill $(<$ES_LLAMA_PID) 2>/dev/null && rm -f $ES_LLAMA_PID && echo "Stopped."
  fi
  exit 0
fi
if [[ -t 0 && -z $ES_NO_PAUSE && $LLM_URL != */v1 ]]; then
  echo; read -k1 "?Press u to unload it now and free its memory, any other key to leave it loaded and close: " ans; echo
  [[ $ans == u ]] && es_llm_unload
fi
exit 0
