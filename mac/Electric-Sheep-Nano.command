#!/bin/zsh
# Double-click: Cosmos3-Nano-Sim-Transfer on this Mac (MLX). NVIDIA's distilled, causal, 4-step Cosmos 3.
#   It takes NO picture as input: the camera frames are turned into a control signal (depth by default, or edges)
#   and the video is generated from noise, guided by that structure and by the caption. 832x480, 4 frames per
#   6 transformer passes. Expect a few frames a second on an M5 Max (estimate: 2.5 to 5), not camera rate.
# UNTESTED WITH THE REAL WEIGHTS: the engine follows NVIDIA's reference code and passes a mechanics test on a small
# model (tests/test_transfer_parity.py), but no GPU large enough was available to run the 30 GB checkpoint.
# First run downloads 30 GB (nvidia/Cosmos3-Nano-Sim-Transfer, license OpenMDW 1.1, not gated) after asking.
#   CONTROL=edge ./Electric-Sheep-Nano.command    Canny edges instead of estimated depth
#   STEPS=2 ./Electric-Sheep-Nano.command         2 of the 4 distilled steps (faster; quality unknown)
#   QUANT=8 ./Electric-Sheep-Nano.command         8-bit weights: 7 GB in memory instead of 14 (QUANT=4: 4 GB)
setopt null_glob
ROOT=${0:A:h:h}; MODELS=${MODELS:-$HOME/devlocal/models}
NANO=$MODELS/nvidia/Cosmos3-Nano-Sim-Transfer; TAE=$MODELS/madebyollin/taehv
PORT=${PORT:-8790}; STEPS=${STEPS:-4}; CONTROL=${CONTROL:-depth}
cd "$ROOT"
echo "Electric Sheep (Nano-Sim-Transfer, MLX): control $CONTROL, $STEPS steps, http://127.0.0.1:$PORT"
[[ -x .venv/bin/python ]] || { echo "Run Electric-Sheep.command once first (it creates .venv)."; read -k1 "?Press any key to close."; exit 1; }
weights=($NANO/transformer/*.safetensors)
if [[ ${#weights} -eq 0 ]]; then
  echo "The weights are not in $NANO."
  echo "Download 30 GB from huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer?"
  read -k1 "?Press y to download, any other key to stop: " ans; echo
  [[ $ans == y ]] || exit 0
  .venv/bin/python mac/download.py "$NANO" "$TAE" nvidia/Cosmos3-Nano-Sim-Transfer || { echo "The download failed (see above)."; read -k1 "?Press any key to close."; exit 1; }
fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "Loading reads 30 GB once per prompt change (the text tower) and keeps 14 GB in memory. The page opens when ready."
( for i in {1..900}; do sleep 1; curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && { open "http://127.0.0.1:$PORT/"; break; }; done ) &
.venv/bin/python -m cosmos_stream.server --engine nano-mlx --model "$NANO" --taehv "$TAE" --port "$PORT" --width 832 --height 480 \
  --steps $STEPS --control $CONTROL --style photo ${QUANT:+--quant=$QUANT} "$@"
rc=$?; [[ $rc -ne 0 ]] && echo "The server stopped with code $rc (the error is printed above)."
echo; read -k1 "?Stopped. Press any key to close."
