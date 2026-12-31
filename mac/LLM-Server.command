#!/bin/zsh
# Double-click: start the language model that the studio's scene agent talks to, and nothing else.
#   It makes sure Ollama is running (starts the Ollama app, or "ollama serve", if it is not), checks that the model
#   is there (and says the one command to get it if not), and loads it into memory so the first request is fast.
# The same setup as in mantisclaw: Ollama at http://127.0.0.1:11434, the tag nemotron-3.5-bolt:e2b, thinking off,
# an 8192-token context, kept loaded. Ollama keeps its models in ~/.ollama/models.
#   LLM_MODEL=nemotron-3.5-bolt:e4b ./LLM-Server.command     another Ollama tag
#   LLM_URL=http://127.0.0.1:11434 ./LLM-Server.command      another address (ending in /v1: only checked, not started)
#   LLM_CTX=8192 ./LLM-Server.command                        context length in tokens
# Needs no Python environment. To start this AND Electric Sheep in one go, use Electric-Sheep-Agent.command.
source "${0:A:h}/env.zsh" || { echo "mac/env.zsh is missing beside this launcher."; exit 1 }
es_llm_up || { echo; echo "The language model is not ready (the reason is above)."; es_close 1 }
echo
echo "Ready. Any Electric Sheep launcher can use it with these two options added:"
echo "    --llm-url $LLM_URL --llm-model $LLM_MODEL"
echo "(Electric-Sheep-Agent.command adds them for you.)"
echo "The model stays in memory after this window closes."
if [[ -t 0 && -z $ES_NO_PAUSE && $LLM_URL != */v1 ]]; then
  echo; read -k1 "?Press u to unload it now and free its memory, any other key to leave it loaded and close: " ans; echo
  [[ $ans == u ]] && es_llm_unload
fi
exit 0
