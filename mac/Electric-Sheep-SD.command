#!/bin/zsh
# Double-click: Electric Sheep on SD-Turbo. Strong, prompt-controlled styling that holds from frame to frame.
#   webcam -> depth (Depth Anything V2 Small) -> SD-Turbo + depth ControlNet, one pass per frame (PyTorch on the
#   Mac GPU) with fixed noise and a feature bank (each frame also attends to the first and the previous frame)
#   -> TAESD -> the studio page at http://127.0.0.1:8790
# This is the "StreamDiffusion plus a memory" route: slower than the Cosmos student, much stronger styling.
# Models (about 4.5 GB: stabilityai/sd-turbo, thibaud/controlnet-sd21-depth-diffusers, madebyollin/taesd,
# depth-anything/Depth-Anything-V2-Small-hf) come from the Hugging Face cache. If Diffusion Studio's cache is at
# ~/devlocal/models/coreml/hf_home it is used, so models you already have are not downloaded again.
#   SIZE=640x384 ./Electric-Sheep-SD.command     (default 512x512; sizes are multiples of 64)
#   STEPS=2 ./Electric-Sheep-SD.command          two passes per frame: more style, about half the speed
#   Extra arguments go to cosmos_stream.server. Stop with Ctrl-C. Run one GPU app at a time.
setopt null_glob
ROOT=${0:A:h:h}; SIZE=${SIZE:-512x512}; PORT=${PORT:-8790}; STEPS=${STEPS:-1}
cd "$ROOT"
if [[ -z $HF_HOME && -d $HOME/devlocal/models/coreml/hf_home ]]; then export HF_HOME=$HOME/devlocal/models/coreml/hf_home; fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "Electric Sheep (SD-Turbo): $SIZE, $STEPS step(s), http://127.0.0.1:$PORT   Hugging Face cache: ${HF_HOME:-default}"
if [[ ! -x .venv/bin/python ]]; then
  PY=""
  for c in python3.12 python3.11 python3.10 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 python3; do
    if command -v $c >/dev/null 2>&1 && $c -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)'; then PY=$c; break; fi
  done
  [[ -n $PY ]] || { echo "Need Python 3.10 to 3.12 (for example: brew install python@3.12)."; read -k1 "?Press any key to close."; exit 1; }
  echo "Creating .venv with $PY and installing packages (a few minutes, once)…"
  $PY -m venv .venv && .venv/bin/pip -q install --upgrade pip && .venv/bin/pip -q install -r mac/requirements.txt \
    || { echo "Setting up the Python environment failed (see above). Delete .venv to try again."; read -k1 "?Press any key to close."; exit 1; }
fi
echo "The first run downloads any model that is not in the cache yet. Loading takes about 20 s; the page opens when ready."
( for i in {1..600}; do sleep 1; curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && { open "http://127.0.0.1:$PORT/"; break; }; done ) &
.venv/bin/python -m cosmos_stream.server --engine sd --port "$PORT" --width ${SIZE%x*} --height ${SIZE#*x} --steps $STEPS \
  --style anime --model "$ROOT" "$@"
rc=$?; [[ $rc -ne 0 ]] && echo "The server stopped with code $rc (the error is printed above)."
echo; read -k1 "?Stopped. Press any key to close."
