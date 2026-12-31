#!/bin/zsh
# Double-click: Cosmos3-Nano-Sim-Transfer on this Mac (MLX). NVIDIA's distilled, causal, 4-step Cosmos 3.
#   It takes NO picture as input: the camera frames are turned into a control signal (depth by default, or edges)
#   and the video is generated from noise, guided by that structure and by the caption. 832x480, 4 frames per
#   6 transformer passes. Expect a few frames a second on an M5 Max (estimate: 2.5 to 5), not camera rate.
# The PyTorch engine works with the real weights (A100: 10 fps at 4 steps). THIS MLX ENGINE HAS NOT RUN WITH THEM:
# it matches PyTorch on a small model (tests/test_transfer_parity.py) only.
# First run: builds .venv in this repository if needed, then asks before downloading 30 GB
# (nvidia/Cosmos3-Nano-Sim-Transfer, license OpenMDW 1.1, not gated) to ~/devlocal/models/nvidia/Cosmos3-Nano-Sim-Transfer,
# and the 23 MB TAEHV autoencoder to ~/devlocal/models/madebyollin/taehv. With depth as the control, the small
# Depth Anything model (about 100 MB) goes to the Hugging Face cache; the launcher prints where that is.
#   CONTROL=edge ./Electric-Sheep-Nano.command    Canny edges instead of estimated depth
#   STEPS=2 ./Electric-Sheep-Nano.command         2 of the 4 distilled steps (faster; quality unknown)
#   QUANT=8 ./Electric-Sheep-Nano.command         8-bit weights: 7 GB in memory instead of 14 (QUANT=4: 4 GB)
#   MODELS=/some/folder ./Electric-Sheep-Nano.command    keep the weights somewhere else
#   Extra arguments go to cosmos_stream.server. Stop with Ctrl-C. Run one GPU app at a time.
source "${0:A:h}/env.zsh" || { echo "mac/env.zsh is missing beside this launcher."; exit 1 }
setopt null_glob
NANO=$MODELS/nvidia/Cosmos3-Nano-Sim-Transfer; TAE=$MODELS/madebyollin/taehv
PORT=${PORT:-8790}; STEPS=${STEPS:-4}; CONTROL=${CONTROL:-depth}
echo "Electric Sheep (Nano-Sim-Transfer, MLX): control $CONTROL, $STEPS steps, http://127.0.0.1:$PORT"
es_port_free "$PORT"
es_setup_env
es_hf_cache
weights=("$NANO"/transformer/*.safetensors)
if [[ ${#weights} -eq 0 ]]; then
  echo "The weights are not in $NANO."
  echo "Download 30 GB from huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer into that folder?"
  read -k1 "?Press y to download, any other key to stop: " ans; echo
  [[ $ans == y ]] || exit 0
  "$ES_VPY" mac/download.py "$NANO" "$TAE" nvidia/Cosmos3-Nano-Sim-Transfer || { echo "The download failed (see above). Starting again continues where it stopped."; es_close 1 }
fi
[[ -f $TAE/taew2_2.pth ]] || "$ES_VPY" mac/download.py "$NANO" "$TAE" nvidia/Cosmos3-Nano-Sim-Transfer || { echo "Fetching the TAEHV autoencoder failed (see above)."; es_close 1 }
echo "Loading reads 30 GB once per prompt change (the text tower) and keeps 14 GB in memory. The page opens when ready."
es_open_when_ready "$PORT" 1800
trap ':' INT
"$ES_VPY" -m cosmos_stream.server --engine nano-mlx --model "$NANO" --taehv "$TAE" --port "$PORT" --width 832 --height 480 \
  --steps "$STEPS" --control "$CONTROL" --style photo ${QUANT:+--quant=$QUANT} "$@"
rc=$?; [[ $rc -ne 0 ]] && echo "The server stopped with code $rc (the error is printed above)."
echo "Stopped."
es_close $rc
