#!/bin/zsh
# Double-click: time Cosmos3-Edge streaming on this Mac with a recorded clip (no camera needed).
# Writes results/mac_bench.json and results/mac_bench_*.mp4, and prints a table. Takes a few minutes.
ROOT=${0:A:h:h}; MODELS=${MODELS:-$HOME/devlocal/models}
cd "$ROOT"
[[ -x .venv/bin/python ]] || { echo "Run Electric-Sheep.command once first (it sets up .venv and the weights)."; read -k1 "?Press any key to close."; exit 1; }
.venv/bin/python mac/bench_mac.py --model "$MODELS/nvidia/Cosmos3-Edge" --taehv "$MODELS/madebyollin/taehv" "$@"
echo; read -k1 "?Done. Press any key to close."
