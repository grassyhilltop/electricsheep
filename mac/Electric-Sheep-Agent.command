#!/bin/zsh
# Double-click: Electric Sheep with the scene agent. You talk (or type), a language model changes the 3D scene,
# and the diffusion model paints over it.
#   1. Makes sure the language model is up: Ollama running, nemotron-3.5-bolt:e2b present, loaded and warm
#      (the same setup as mantisclaw; see LLM-Server.command and mac/env.zsh).
#   2. Starts the Electric Sheep server with the SD-Turbo engine and --llm-url / --llm-model pointing at it.
#   3. Opens the studio. There, under "2. Source", choose "Input: 3D scene"; the "Scene agent" section appears.
#      Leave its address box empty: the page uses this server's model.
# If the language model cannot be started, Electric Sheep still starts; the agent then says what is wrong.
#   ENGINE=nano ./Electric-Sheep-Agent.command     Nano-Sim-Transfer instead of SD-Turbo (ENGINE=edge: Cosmos3-Edge)
#   LLM_MODEL=nemotron-3.5-bolt:e4b ./Electric-Sheep-Agent.command     another Ollama tag
#   LLM_URL=http://127.0.0.1:8080/v1 ./Electric-Sheep-Agent.command    another server (llama-server, LM Studio)
#   LLM_CTX=8192                                   context length asked of Ollama
#   LLM_KEEP=1                                     leave the model loaded in Ollama when Electric Sheep stops
#   LLM_ENGINE=llamacpp                            llama.cpp's own llama-server instead of Ollama, when Homebrew has it
#                                                  (see LLM-Server.command; the default, Ollama, is unchanged)
#   SIZE, STEPS, PORT and the other settings of the engine's own launcher work here too.
#   Extra arguments go to cosmos_stream.server. Stop with Ctrl-C.
source "${0:A:h}/env.zsh" || { echo "mac/env.zsh is missing beside this launcher."; exit 1 }
case ${ENGINE:-sd} in
  sd)   launcher=Electric-Sheep-SD.command ;;
  nano) launcher=Electric-Sheep-Nano.command ;;
  edge) launcher=Electric-Sheep.command ;;
  *)    echo "ENGINE must be sd, nano or edge (it is \"$ENGINE\")."; es_close 1 ;;
esac
unset ENGINE          # Electric-Sheep.command reads ENGINE as mlx or torch; do not hand it "edge"
llm_ok=1
llama_pid=${TMPDIR:-/tmp}/electric-sheep-llama-server.pid
if [[ ${LLM_ENGINE:-ollama} == llamacpp ]]; then       # start llama-server (or learn that it cannot be), then go on as with any /v1 address
  had_llama=0; [[ -s $llama_pid ]] && kill -0 $(<$llama_pid) 2>/dev/null && had_llama=1
  if ES_NO_PAUSE=1 zsh "$ES_ROOT/mac/LLM-Server.command" && curl -s -m 3 "http://127.0.0.1:${LLM_PORT:-8080}/health" 2>/dev/null | grep -q ok; then
    LLM_URL=http://127.0.0.1:${LLM_PORT:-8080}/v1
  else LLM_ENGINE=ollama; fi
fi
es_llama_stop() { [[ ${LLM_ENGINE:-} == llamacpp && ${had_llama:-1} == 0 && -z $LLM_KEEP && -s $llama_pid ]] && kill $(<$llama_pid) 2>/dev/null && rm -f $llama_pid && echo "llama-server was stopped: its memory is free." }
es_llm_up || { llm_ok=0; echo "Going on without the language model. Fix the line above and start this again to use the scene agent." }
echo
trap ':' INT
# The Terminal window was closed (HUP), or this was told to stop (TERM): unload the model as after Ctrl-C. Otherwise
# Ollama would keep it in memory for good (keep_alive -1) with nothing on screen to say so. Not yet tried on a Mac.
trap '[[ $llm_ok == 1 && -z $LLM_KEEP ]] && es_llm_unload >/dev/null 2>&1; es_llama_stop >/dev/null 2>&1; exit 129' HUP TERM
ES_NO_PAUSE=1 zsh "$ES_ROOT/mac/$launcher" --llm-url "$LLM_URL" --llm-model "$LLM_MODEL" --llm-ctx "$LLM_CTX" "$@"
rc=$?
if [[ $llm_ok == 1 && -z $LLM_KEEP ]]; then es_llm_unload; fi
es_llama_stop
es_close $rc
