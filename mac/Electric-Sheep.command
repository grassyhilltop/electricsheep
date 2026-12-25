#!/bin/zsh
# Double-click: Electric Sheep, live Cosmos 3 on this Mac.
#   webcam -> TAEHV encoder -> Cosmos3-Edge generation tower (MLX, on the GPU) -> TAEHV decoder
#   -> the studio page at http://127.0.0.1:8790 (camera, style, strength, steps, size).
# If weights/edge_student.safetensors is in this repository (the distilled student), it is used: ONE pass of the
# transformer per 4 frames. Without it the plain model runs with 2 steps and a keyframe.
# First run: makes a Python environment in this repository (.venv) and downloads the weights (about 6.8 GB, not
# gated) to ~/devlocal/models/nvidia/Cosmos3-Edge. Later runs start in about 20 s.
#   SIZE=448x256 ./Electric-Sheep.command      smaller and faster (default 640x352; 832x480 is the sharpest).
#                                              The size can also be changed in the page while it runs.
#   STEPS=2 ./Electric-Sheep.command           two steps per frame group (default 1 with the student)
#   CACHE=replay ./Electric-Sheep.command      steadier: one extra pass per frame group
#   LORA=weights/edge_student_pruned16.safetensors ./Electric-Sheep.command    the pruned student: 16 of 28 layers
#   LORA= ./Electric-Sheep.command             the plain model, no student
#   ENGINE=torch ./Electric-Sheep.command      PyTorch on MPS instead of MLX (slower; the fallback)
#   DTYPE=fp32  ./Electric-Sheep.command       full precision (slower, if half precision ever misbehaves)
#   QUANT=8 ./Electric-Sheep.command           8-bit weights for the generation tower (or 4, mxfp8, mxfp4): half the memory;
#                                              whether it is faster is what Benchmark.command measures
#   Extra arguments go to cosmos_stream.server. Stop with Ctrl-C. Run one GPU app at a time.
# Needs macOS 26.2 or later for the M5 GPU's neural accelerators to be used by MLX.
setopt null_glob
ROOT=${0:A:h:h}
MODELS=${MODELS:-$HOME/devlocal/models}
EDGE=$MODELS/nvidia/Cosmos3-Edge
TAE=$MODELS/madebyollin/taehv
ENGINE=${ENGINE:-mlx}; SIZE=${SIZE:-640x352}; PORT=${PORT:-8790}
LORA=${LORA-weights/edge_student.safetensors}
if [[ -n $LORA && -f $ROOT/$LORA ]]; then STEPS=${STEPS:-1}; else STEPS=${STEPS:-2}; fi
cd "$ROOT"
echo "Electric Sheep: Cosmos3-Edge, engine $ENGINE, $SIZE, http://127.0.0.1:$PORT"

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

weights=($EDGE/transformer/*.safetensors)
if [[ ! -f $EDGE/transformer/config.json || ${#weights} -eq 0 ]]; then
  echo "The Cosmos3-Edge weights are not in $EDGE."
  echo "Download about 6.8 GB from huggingface.co/nvidia/Cosmos3-Edge (license: OpenMDW 1.1, not gated)?"
  read -k1 "?Press y to download, any other key to stop: " ans; echo
  [[ $ans == y ]] || exit 0
  .venv/bin/python mac/download.py "$EDGE" "$TAE" || { echo "The download failed (see above)."; read -k1 "?Press any key to close."; exit 1; }
fi
[[ -f $TAE/taew2_2.pth ]] || .venv/bin/python mac/download.py "$EDGE" "$TAE"

echo "Camera: the first time, macOS asks whether your browser may use the camera. Allow it."
echo "Loading the model takes about 20 s; the page opens when it is ready. Ctrl-C stops."
( for i in {1..180}; do sleep 1; curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && { open "http://127.0.0.1:$PORT/"; break; }; done ) &
.venv/bin/python -m cosmos_stream.server --engine "$ENGINE" --model "$EDGE" --taehv "$TAE" --port "$PORT" \
  --width ${SIZE%x*} --height ${SIZE#*x} --steps $STEPS --lora "${LORA:+$ROOT/$LORA}" ${CACHE:+--cache=$CACHE} ${DTYPE:+--dtype=$DTYPE} ${QUANT:+--quant=$QUANT} "$@"
rc=$?; [[ $rc -ne 0 ]] && echo "The server stopped with code $rc (the error is printed above)."
echo; read -k1 "?Stopped. Press any key to close."
