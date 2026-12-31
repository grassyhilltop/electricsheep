# mac/env.zsh: the part every launcher in this folder shares. A launcher sources it; it is not run by itself.
#
#   es_setup_env        make sure .venv in this repository is usable, building it when it is not
#   es_hf_cache         choose and print the Hugging Face cache folder
#   es_port_free PORT   stop early when something already answers on the port
#   es_open_when_ready PORT SECONDS    open the studio in the browser once the server answers
#   es_llm_up           make sure the language-model server (Ollama) is running, has the model, and is warm
#   es_llm_unload       have Ollama let go of the model's memory
#   es_close [CODE]     "Press any key to close", then exit
#
# Rules it keeps:
#   * Python is 3.11, 3.12 or 3.13. The packages need 3.11 or later (diffusers), and 3.14 is too new for some wheels.
#     An active conda environment with an older Python (a "py310") is never used: the search looks at named
#     interpreters and fixed places first, and tests the version of every candidate by running it.
#   * .venv counts as ready only when (1) its Python runs and is 3.11 to 3.13, (2) the file .venv/.electric-sheep-ready,
#     written after a successful install, holds the hash of mac/requirements.txt as it is now, and (3) the key
#     packages can be found. Anything else is rebuilt from scratch, with a line saying why.
#   * A failed or interrupted install removes .venv, so the next start begins clean.
#   * One window at a time builds .venv: the folder .venv.lock beside it holds the builder's process number. A second
#     launcher waits for it. A .venv that a running program was started from (a server in another window) is not
#     rebuilt under it: the launcher says so and stops.
#   * Nothing assumes where the repository is; paths with spaces work.
#
# Settings (environment variables):
#   ES_PYTHON=/path/to/python3.12   use this interpreter to build .venv
#   ES_REBUILD=1                    rebuild .venv even if it looks ready
#   ES_NO_PAUSE=1                   do not wait for a key at the end (used when one launcher starts another)
#
# Tested on Linux with zsh 5.9 by faking each situation (see docs/MAC_TESTING.md). Not yet run on a Mac.

ES_ROOT=${${(%):-%x}:A:h:h}
ES_VENV=$ES_ROOT/.venv
ES_VPY=$ES_VENV/bin/python
ES_REQ=$ES_ROOT/mac/requirements.txt
ES_MARK=$ES_VENV/.electric-sheep-ready
ES_LOCK=$ES_ROOT/.venv.lock
ES_SETUP_LOG=${TMPDIR:-/tmp}/electric-sheep-setup.log
MODELS=${MODELS:-$HOME/devlocal/models}

# A conda environment or a shell profile may point Python or pip somewhere else. The launchers use .venv only.
unset PYTHONHOME PYTHONPATH PIP_USER PIP_TARGET PIP_PREFIX
export PIP_DISABLE_PIP_VERSION_CHECK=1
# PyTorch is used on the Mac too: for SD-Turbo and the depth model (on the Mac GPU, "MPS"), and for the small
# autoencoder beside the MLX engines. This lets an operation the Mac GPU lacks run on the processor instead of failing.
export PYTORCH_ENABLE_MPS_FALLBACK=1

ES_VERSION_TEST='import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)'
# Imported for real at every start (cheap), and only looked up (not loaded) for the heavy ones: loading PyTorch here
# would add seconds to every start, and the server loads it a moment later anyway.
ES_QUICK_TEST='
import sys, importlib.util as u, platform
if not ((3, 11) <= sys.version_info[:2] <= (3, 13)): sys.exit("Python %d.%d" % sys.version_info[:2])
import numpy, aiohttp, huggingface_hub
need = ["torch", "diffusers", "transformers", "safetensors", "PIL", "cv2", "imageio", "imageio_ffmpeg"]
if sys.platform == "darwin" and platform.machine() == "arm64": need.append("mlx")
missing = [m for m in need if u.find_spec(m) is None]
if missing: sys.exit("missing: " + ", ".join(missing))
'
# Run once, right after the install: load everything, so a broken package shows up now and not in the middle of a run.
ES_FULL_TEST='
import sys, platform
import numpy, aiohttp, huggingface_hub, safetensors, PIL, cv2, imageio, imageio_ffmpeg, torch, transformers, diffusers
from diffusers import UNet2DConditionModel, ControlNetModel, AutoencoderTiny, Cosmos3OmniTransformer
line = "torch %s, diffusers %s, transformers %s" % (torch.__version__, diffusers.__version__, transformers.__version__)
if sys.platform == "darwin" and platform.machine() == "arm64":
    import mlx.core as mx
    line += ", mlx %s" % getattr(mx, "__version__", "?")
    line += ", Mac GPU for PyTorch: %s" % ("yes" if torch.backends.mps.is_available() else "NO")
print(line)
'

es_close() {
  local rc=${1:-0}
  if [[ -z $ES_NO_PAUSE && -t 0 ]]; then echo; read -k1 "?Press any key to close."; echo; fi
  exit $rc
}

es_req_hash() {
  local out
  out=$(shasum -a 256 "$ES_REQ" 2>/dev/null) || out=$(sha256sum "$ES_REQ" 2>/dev/null) || out=$(cksum "$ES_REQ" 2>/dev/null)
  print -r -- "${out%% *}"
}

# True when $1 is a Python 3.11 to 3.13 that can make a virtual environment.
es_python_ok() {
  [[ -n $1 && -x $1 && ! -d $1 ]] || return 1
  [[ $1 == /usr/bin/python3 && $OSTYPE == darwin* ]] && return 1     # Apple's stub: 3.9, or a pop-up asking to install developer tools
  "$1" -c "$ES_VERSION_TEST; import venv, ensurepip" >/dev/null 2>&1
}

# Sets ES_PY to an interpreter that passes es_python_ok, or returns 1.
es_find_python() {
  setopt local_options null_glob
  local -a cands
  local v p
  ES_PY=""
  if [[ -n $ES_PYTHON ]]; then
    es_python_ok "$ES_PYTHON" && { ES_PY=$ES_PYTHON; return 0 }
    echo "ES_PYTHON=$ES_PYTHON is not a Python 3.11 to 3.13 that can make a virtual environment. Looking for another."
  fi
  for v in 3.12 3.11 3.13; do                                   # by name on PATH: never plain "python3" first
    p=$(whence -p python$v) && cands+=("$p")
  done
  for v in 3.12 3.11 3.13; do
    cands+=(/opt/homebrew/bin/python$v /opt/homebrew/opt/python@$v/bin/python$v                      # Homebrew, Apple silicon
            /usr/local/bin/python$v /usr/local/opt/python@$v/bin/python$v                            # Homebrew on Intel, and others
            /Library/Frameworks/Python.framework/Versions/$v/bin/python$v                            # the python.org installer
            $HOME/.pyenv/versions/$v.*/bin/python(On)                                                # pyenv, newest patch first
            $HOME/.local/bin/python$v)                                                               # uv python install
  done
  # conda's base Python (often 3.12 or 3.13) is fine even while an older environment is the active one
  cands+=(${CONDA_EXE:+${CONDA_EXE:h}/python3} /opt/anaconda3/bin/python3 /opt/miniconda3/bin/python3 $HOME/anaconda3/bin/python3
          $HOME/miniconda3/bin/python3 $HOME/miniforge3/bin/python3 /opt/homebrew/Caskroom/miniconda/base/bin/python3
          /opt/homebrew/Caskroom/miniforge/base/bin/python3)
  p=$(whence -p python3) && cands+=("$p")                       # last: whatever "python3" is, if its version is right
  p=$(whence -p python) && cands+=("$p")
  for p in $cands; do
    es_python_ok "$p" && { ES_PY=$p; return 0 }
  done
  return 1
}

es_find_conda() {
  local p
  for p in "$(whence -p conda)" "$CONDA_EXE" /opt/anaconda3/bin/conda /opt/miniconda3/bin/conda $HOME/anaconda3/bin/conda \
           $HOME/miniconda3/bin/conda $HOME/miniforge3/bin/conda /opt/homebrew/Caskroom/miniconda/base/bin/conda; do
    [[ -n $p && -x $p ]] && { print -r -- "$p"; return 0 }
  done
  return 1
}

# Why .venv cannot be used as it is; prints nothing and returns 1 when it can.
es_venv_problem() {
  local out
  [[ -n $ES_REBUILD ]] && { echo "ES_REBUILD is set"; return 0 }
  [[ -e $ES_VENV ]] || { echo "there is none yet"; return 0 }
  [[ -x $ES_VPY ]] || { echo "it has no Python in it"; return 0 }
  "$ES_VPY" -c "$ES_VERSION_TEST" >/dev/null 2>&1 || {
    out=$("$ES_VPY" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)
    if [[ -n $out ]]; then echo "its Python is $out, and 3.11 to 3.13 is needed"; else echo "its Python no longer runs"; fi
    return 0 }
  [[ -f $ES_MARK ]] || { echo "an earlier setup did not finish"; return 0 }
  [[ "$(head -n 1 "$ES_MARK" 2>/dev/null)" == "$(es_req_hash)" ]] || { echo "mac/requirements.txt has changed since it was built"; return 0 }
  out=$("$ES_VPY" -c "$ES_QUICK_TEST" 2>&1) || { echo "a package does not load (${out##*$'\n'})"; return 0 }
  return 1
}

es_remove_venv() {
  [[ $ES_VENV == */.venv && -e $ES_VENV ]] && rm -rf -- "$ES_VENV"
}

# Only one launcher at a time may build or remove .venv. Without this, a second window started during the first
# setup would read the unfinished .venv as "an earlier setup did not finish" and delete it under the first.
es_lock() {
  local pid said="" n=0
  while ! mkdir "$ES_LOCK" 2>/dev/null; do
    [[ -d $ES_LOCK ]] || return 0                # no folder can be made here at all: the build will say so itself
    pid=$(cat "$ES_LOCK/pid" 2>/dev/null)
    if [[ $pid == <-> ]]; then
      kill -0 $pid 2>/dev/null || { rm -rf -- "$ES_LOCK"; continue }      # its owner is gone: a lock left behind
    elif (( ++n > 5 )); then                     # no owner written after 10 s: left behind too
      rm -rf -- "$ES_LOCK"; continue
    fi
    [[ -z $said ]] && { echo "Another Electric Sheep window is setting up .venv. Waiting for it to finish (Ctrl-C stops the wait)…"; said=1 }
    sleep 2
  done
  print -r -- $$ > "$ES_LOCK/pid"
  ES_LOCKED=1
}

es_unlock() {
  [[ -n $ES_LOCKED ]] && rm -rf -- "$ES_LOCK"
  ES_LOCKED=""
}

# True when some program was started from .venv and is still running (a server in another window).
es_venv_in_use() {
  [[ "$(ps -axww -o command= 2>/dev/null)" == *"$ES_VENV/bin/"* ]]
}

es_setup_failed() {
  echo
  echo "$1"
  es_remove_venv
  es_unlock
  echo "Nothing half-made is left behind: .venv was removed. Starting this launcher again begins from scratch."
  trap - INT TERM HUP
  es_close 1
}

es_build_venv() {
  local why=$1 how conda rc t0=$SECONDS
  echo
  if [[ -e $ES_VENV ]]; then
    if es_venv_in_use; then
      echo ".venv has to be rebuilt ($why), but a program started from it is still running:"
      echo "most likely an Electric Sheep server in another window. Stop it there with Ctrl-C, then start this again."
      es_unlock
      es_close 1
    fi
    echo "Rebuilding .venv from scratch: $why."
    es_remove_venv
  else
    echo "Building .venv: $why."
  fi
  trap 'echo; echo "Stopped during setup."; es_remove_venv; es_unlock; echo "The unfinished .venv was removed."; exit 130' INT TERM HUP

  if es_find_python; then
    echo "Python: $ES_PY ($("$ES_PY" -c 'import sys; print(sys.version.split()[0])'))"
    "$ES_PY" -m venv "$ES_VENV" || es_setup_failed "Could not make a virtual environment with $ES_PY (the error is above)."
  elif whence -p uv >/dev/null; then
    echo "No Python 3.11 to 3.13 was found. uv is installed, so it fetches Python 3.12 (about 30 MB)."
    uv venv --seed --python 3.12 "$ES_VENV" || es_setup_failed "uv could not make the environment (the error is above)."
  elif conda=$(es_find_conda); then
    echo "No Python 3.11 to 3.13 was found. conda is installed, so it makes one: $conda create -p .venv python=3.12"
    "$conda" create -y -q -p "$ES_VENV" python=3.12 pip || es_setup_failed "conda could not make the environment (the error is above)."
  else
    echo "No Python 3.11, 3.12 or 3.13 was found on this Mac (looked at PATH, Homebrew, python.org, pyenv, conda)."
    echo "Get one with:   brew install python@3.12      (or the installer from python.org), then start this again."
    trap - INT TERM HUP
    es_unlock
    es_close 1
  fi
  [[ -x $ES_VPY ]] || es_setup_failed "The new environment has no bin/python. That is unexpected."
  "$ES_VPY" -c "$ES_VERSION_TEST" || es_setup_failed "The new environment's Python is not 3.11 to 3.13. That is unexpected."

  echo "Installing the packages from mac/requirements.txt into $ES_VENV"
  echo "A few hundred MB of downloads and a few minutes, once (an estimate: not yet timed on a Mac)."
  echo "pip prints each package as it goes. One quiet stretch is normal: \"Installing collected packages\" at the end."
  echo
  "$ES_VPY" -m pip install -q --upgrade pip || es_setup_failed "pip could not update itself (the error is above). Is the network reachable?"
  rm -f -- "$ES_SETUP_LOG"
  "$ES_VPY" -m pip install --progress-bar on --log "$ES_SETUP_LOG" -r "$ES_REQ"
  rc=$?
  if [[ $rc -ne 0 ]]; then
    echo
    echo "---- pip failed (code $rc). Its last error lines:"
    if [[ -f $ES_SETUP_LOG ]]; then
      { grep -E 'ERROR|error:' "$ES_SETUP_LOG" || tail -n 15 "$ES_SETUP_LOG" } | tail -n 12 | sed -E 's/^[0-9T:,-]{19,} +//' | cut -c1-300
      echo "---- The whole log: $ES_SETUP_LOG"
    fi
    es_setup_failed "Setting up the Python environment failed."
  fi
  echo
  echo "Checking that the packages load (up to half a minute)…"
  how=$("$ES_VPY" -c "$ES_FULL_TEST" 2>&1) || {
    echo "$how" | tail -n 8
    es_setup_failed "The packages installed, but one of them does not load (the error is above)."
  }
  echo "$how" | tail -n 1
  { es_req_hash; "$ES_VPY" -c 'import sys; print(sys.version.split()[0], sys.executable)'; date } > "$ES_MARK"
  trap - INT TERM HUP
  echo "The environment is ready (took $(( (SECONDS - t0) / 60 )) min $(( (SECONDS - t0) % 60 )) s)."
  echo
}

es_setup_env() {
  cd "$ES_ROOT" || { echo "Cannot enter $ES_ROOT"; es_close 1 }
  [[ -f $ES_REQ ]] || { echo "mac/requirements.txt is missing from $ES_ROOT. Is the checkout complete?"; es_close 1 }
  local why
  if why=$(es_venv_problem); then
    es_lock
    # Asked again once the lock is held: a window that was waited for has usually just finished the job.
    if why=$(es_venv_problem); then es_build_venv "$why"; fi
    es_unlock
  fi
  echo "Python $("$ES_VPY" -c 'import sys; print(sys.version.split()[0])') in $ES_VENV"
}

# Models that come from the Hugging Face hub (SD-Turbo, the ControlNet, TAESD, Depth Anything) are kept in its cache.
# Diffusion Studio's cache is used when it is there, so models already on this Mac are not downloaded again.
es_hf_cache() {
  local d
  for d in "$MODELS/coreml/hf_home" "$HOME/devlocal/models/coreml/hf_home"; do      # the second: where it is when MODELS points elsewhere
    if [[ -z $HF_HOME && -d $d ]]; then export HF_HOME=$d; fi
  done
  echo "Hugging Face cache: ${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
}

es_port_free() {
  if curl -s -m 2 -o /dev/null "http://127.0.0.1:$1/health"; then
    echo "Something already answers on port $1: most likely another Electric Sheep window."
    echo "Stop it there with Ctrl-C, or start this one on another port:  PORT=$(( $1 + 1 )) ${ZSH_ARGZERO:t}"
    es_close 1
  fi
}

es_open_when_ready() {
  local port=$1 secs=${2:-600} parent=$$
  ( for i in {1..$secs}; do
      sleep 1
      kill -0 $parent 2>/dev/null || break
      if curl -s -m 2 -o /dev/null "http://127.0.0.1:$port/health"; then
        whence -p open >/dev/null && open "http://127.0.0.1:$port/"
        break
      fi
    done ) &!
}

# ---- the language model (for talking to the 3D scene) ------------------------------------------------------------------
# The same setup as the owner's mantisclaw project (server/mantis_server.py): Ollama on its usual port, the tag
# nemotron-3.5-bolt:e2b, thinking off, an 8192-token context, kept loaded (keep_alive -1). mantisclaw measured that
# Ollama's own defaults were already the fast ones, so no speed settings are added here.
#   LLM_URL    default http://127.0.0.1:11434   (an address ending in /v1 is taken as an OpenAI-style server, for
#              example llama-server or LM Studio: it is only checked, never started)
#   LLM_MODEL  default nemotron-3.5-bolt:e2b
#   LLM_CTX    default 8192
es_llm_defaults() {
  LLM_URL=${${LLM_URL:-http://127.0.0.1:11434}%/}
  LLM_MODEL=${LLM_MODEL:-nemotron-3.5-bolt:e2b}
  LLM_CTX=${LLM_CTX:-8192}
}

es_find_ollama() {
  local p
  for p in "$(whence -p ollama)" /opt/homebrew/bin/ollama /usr/local/bin/ollama /Applications/Ollama.app/Contents/Resources/ollama; do
    [[ -n $p && -x $p ]] && { print -r -- "$p"; return 0 }
  done
  return 1
}

es_ollama_answers() { curl -s -m 3 -o /dev/null -f "$LLM_URL/api/version" }

# One short request with the settings the server will use, so the model is loaded with the right context size.
# Prints the HTTP status; the answer is in $ES_LLM_REPLY (a file).
es_llm_chat() {
  curl -s -m 600 -o "$ES_LLM_REPLY" -w '%{http_code}' -H 'Content-Type: application/json' "$LLM_URL/api/chat" -d \
    "{\"model\":\"$LLM_MODEL\",\"stream\":false,$1\"keep_alive\":-1,\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}],\"options\":{\"num_ctx\":$LLM_CTX,\"num_predict\":8,\"temperature\":0.2}}"
}

# Returns 0 when the model is up and warm, 1 when the scene agent will not work yet (the reason is printed).
es_llm_up() {
  es_llm_defaults
  local ollama tags code t0 i
  ES_LLM_REPLY=${TMPDIR:-/tmp}/electric-sheep-llm-reply.json
  [[ $LLM_MODEL =~ '^[A-Za-z0-9._:/@-]+$' && $LLM_CTX =~ '^[0-9]+$' ]] || { echo "LLM_MODEL or LLM_CTX has characters that cannot be right: $LLM_MODEL, $LLM_CTX"; return 1 }
  echo "Language model: $LLM_MODEL at $LLM_URL"

  if [[ $LLM_URL == */v1 ]]; then                              # not Ollama: someone else's server, only checked
    if curl -s -m 5 -o /dev/null -f "$LLM_URL/models"; then echo "  It answers."; return 0; fi
    echo "  Nothing answers at $LLM_URL/models. Start that server first."; return 1
  fi

  ollama=$(es_find_ollama)
  if ! es_ollama_answers; then
    if [[ $LLM_URL != http://127.0.0.1:* && $LLM_URL != http://localhost:* ]]; then
      echo "  Nothing answers at $LLM_URL, and it is not on this Mac, so it cannot be started from here."; return 1
    fi
    if [[ -d /Applications/Ollama.app || -d $HOME/Applications/Ollama.app ]] && whence -p open >/dev/null; then
      echo "  Ollama is not running. Starting the Ollama app (its icon appears in the menu bar)…"
      open -g -a Ollama
    elif [[ -n $ollama ]]; then
      echo "  Ollama is not running. Starting it: ollama serve   (log: ${TMPDIR:-/tmp}/ollama-serve.log)"
      OLLAMA_HOST=${${LLM_URL#http://}%%/*} nohup "$ollama" serve >> "${TMPDIR:-/tmp}/ollama-serve.log" 2>&1 &!
    else
      echo "  Ollama is not installed. Get it from https://ollama.com/download (or: brew install ollama), then start this again."
      return 1
    fi
    for i in {1..40}; do es_ollama_answers && break; sleep 0.5; done
    es_ollama_answers || { echo "  Ollama did not answer within 20 s. Open the Ollama app by hand and start this again."; return 1 }
  fi
  echo "  Ollama is running."

  tags=$(curl -s -m 10 "$LLM_URL/api/tags")
  if [[ $tags != *"\"$LLM_MODEL\""* && $tags != *"\"$LLM_MODEL:latest\""* ]]; then
    echo "  Ollama has no model called $LLM_MODEL. The one command to get it:"
    echo "      ollama pull $LLM_MODEL"
    [[ -n $ollama && -t 0 ]] || return 1
    read -k1 "?  Press y to run that now (nemotron-3.5-bolt:e2b is 4.1 GB), any other key to go on without it: " i; echo
    [[ $i == y ]] || return 1
    "$ollama" pull "$LLM_MODEL" || { echo "  The download failed (see above)."; return 1 }
  fi

  echo "  Loading the model into memory (a few seconds if it is on disk already)…"
  t0=$SECONDS
  code=$(es_llm_chat '"think":false,')
  # A model that cannot think refuses the "think" field; the server leaves it out then, and so does this.
  [[ $code == 400 ]] && grep -qi think "$ES_LLM_REPLY" 2>/dev/null && code=$(es_llm_chat '')
  if [[ $code != 200 ]]; then
    echo "  The warm-up request failed (HTTP ${code:-none}): $(head -c 300 "$ES_LLM_REPLY" 2>/dev/null)"
    return 1
  fi
  echo "  Warm: it answered in $(( SECONDS - t0 )) s and stays loaded until it is unloaded."
  return 0
}

es_llm_unload() {
  es_llm_defaults
  [[ $LLM_URL == */v1 ]] && return 0
  curl -s -m 10 -o /dev/null -H 'Content-Type: application/json' "$LLM_URL/api/generate" -d "{\"model\":\"$LLM_MODEL\",\"keep_alive\":0}" \
    && echo "Ollama has unloaded $LLM_MODEL: its memory is free. (Ollama itself keeps running.)"
}
