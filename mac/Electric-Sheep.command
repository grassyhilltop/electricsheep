#!/bin/zsh
# OPTIONAL: the Cosmos3-Edge line is set aside for now. SD-Turbo (Electric-Sheep-SD.command) and Nano
# (Electric-Sheep-Nano.command) are the two in use. This launcher is kept working for when Edge comes back.
#
# Double-click: Electric Sheep, live Cosmos3-Edge on this Mac.
#   webcam -> TAEHV encoder -> Cosmos3-Edge generation tower (MLX, on the GPU) -> TAEHV decoder
#   -> the studio page at http://127.0.0.1:8790 (camera, style, strength, steps, size).
# If weights/edge_student.safetensors is in this repository (the distilled student), it is used: ONE pass of the
# transformer per 4 frames. Without it the plain model runs with 2 steps and a keyframe.
# First run: builds .venv in this repository if needed, then asks before downloading the weights (about 6.8 GB, not
# gated) to ~/devlocal/models/nvidia/Cosmos3-Edge and the 23 MB TAEHV autoencoder to ~/devlocal/models/madebyollin/taehv.
#   SIZE=448x256 ./Electric-Sheep.command      smaller and faster (default 640x352; 832x480 is the sharpest).
#                                              The size can also be changed in the page while it runs.
#   STEPS=2 ./Electric-Sheep.command           two steps per frame group (default 1 with the student)
#   CACHE=replay ./Electric-Sheep.command      steadier: one extra pass per frame group
#   LORA=weights/edge_student_pruned16.safetensors ./Electric-Sheep.command    the pruned student: 16 of 28 layers
#   LORA= ./Electric-Sheep.command             the plain model, no student
#   ENGINE=torch ./Electric-Sheep.command      PyTorch on the Mac GPU instead of MLX (slower; the fallback)
#   DTYPE=fp32  ./Electric-Sheep.command       full precision (slower, if half precision ever misbehaves)
#   QUANT=8 ./Electric-Sheep.command           8-bit weights for the generation tower (or 4, mxfp8, mxfp4): half the memory;
#                                              whether it is faster is what Benchmark.command measures
#   MODELS=/some/folder ./Electric-Sheep.command    keep the weights somewhere else
#   Extra arguments go to cosmos_stream.server. Stop with Ctrl-C. Run one GPU app at a time.
# Needs macOS 26.2 or later for the M5 GPU's neural accelerators to be used by MLX.
source "${0:A:h}/env.zsh" || { echo "mac/env.zsh is missing beside this launcher."; exit 1 }
setopt null_glob
EDGE=$MODELS/nvidia/Cosmos3-Edge
TAE=$MODELS/madebyollin/taehv
ENGINE=${ENGINE:-mlx}; SIZE=${SIZE:-640x352}; PORT=${PORT:-8790}
LORA=${LORA-weights/edge_student.safetensors}
if [[ -n $LORA && -f $ES_ROOT/$LORA ]]; then STEPS=${STEPS:-1}; else STEPS=${STEPS:-2}; fi
echo "Electric Sheep: Cosmos3-Edge, engine $ENGINE, $SIZE, http://127.0.0.1:$PORT"
es_port_free "$PORT"
es_setup_env

weights=("$EDGE"/transformer/*.safetensors)
if [[ ! -f $EDGE/transformer/config.json || ${#weights} -eq 0 ]]; then
  echo "The Cosmos3-Edge weights are not in $EDGE."
  echo "Download about 6.8 GB from huggingface.co/nvidia/Cosmos3-Edge into that folder (license: OpenMDW 1.1, not gated)?"
  read -k1 "?Press y to download, any other key to stop: " ans; echo
  [[ $ans == y ]] || exit 0
  "$ES_VPY" mac/download.py "$EDGE" "$TAE" || { echo "The download failed (see above). Starting again continues where it stopped."; es_close 1 }
fi
[[ -f $TAE/taew2_2.pth ]] || "$ES_VPY" mac/download.py "$EDGE" "$TAE" || { echo "Fetching the TAEHV autoencoder failed (see above)."; es_close 1 }

echo "Camera: the first time, macOS asks whether your browser may use the camera. Allow it."
echo "Loading the model takes about 20 s; the page opens when it is ready. Ctrl-C stops."
es_open_when_ready "$PORT" 600
trap ':' INT
"$ES_VPY" -m cosmos_stream.server --engine "$ENGINE" --model "$EDGE" --taehv "$TAE" --port "$PORT" \
  --width "${SIZE%x*}" --height "${SIZE#*x}" --steps "$STEPS" --lora "${LORA:+$ES_ROOT/$LORA}" ${CACHE:+--cache=$CACHE} ${DTYPE:+--dtype=$DTYPE} ${QUANT:+--quant=$QUANT} "$@"
rc=$?; [[ $rc -ne 0 ]] && echo "The server stopped with code $rc (the error is printed above)."
echo "Stopped."
es_close $rc
