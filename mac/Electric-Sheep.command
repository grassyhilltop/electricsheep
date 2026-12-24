#!/bin/zsh
# Double-click: Electric Sheep, live Cosmos 3 on this Mac.
#   webcam -> TAEHV encoder -> Cosmos3-Edge generation tower (MLX), 1 latent = 4 frames at a time -> TAEHV decoder
#   -> the studio page at http://127.0.0.1:8790 (camera, prompt/style, strength, steps, keyframe, size).
# First run: makes a Python environment in this repository (.venv) and downloads the weights (about 6.8 GB, not
# gated) to ~/devlocal/models/nvidia/Cosmos3-Edge. Later runs start in about 20 s.
#   ENGINE=torch ./Electric-Sheep.command     PyTorch on MPS instead of MLX (slower; the fallback)
#   DTYPE=fp32  ./Electric-Sheep.command      full precision (slower, if half precision ever misbehaves)
#   SIZE=832x480 ./Electric-Sheep.command     start at 480p (default 448x256)
#   Extra arguments go to cosmos_stream.server. Stop with Ctrl-C. Run one GPU app at a time.
setopt null_glob
ROOT=${0:A:h:h}
MODELS=${MODELS:-$HOME/devlocal/models}
EDGE=$MODELS/nvidia/Cosmos3-Edge
TAE=$MODELS/madebyollin/taehv
ENGINE=${ENGINE:-mlx}; SIZE=${SIZE:-448x256}; PORT=${PORT:-8790}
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
  --width ${SIZE%x*} --height ${SIZE#*x} ${DTYPE:+--dtype $DTYPE} "$@"
rc=$?; [[ $rc -ne 0 ]] && echo "The server stopped with code $rc (the error is printed above)."
echo; read -k1 "?Stopped. Press any key to close."
