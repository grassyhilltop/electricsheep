#!/bin/zsh
# Double-click: time the engines on this Mac with a recorded clip (no camera needed).
#   1. Cosmos3-Edge on MLX: the distilled student, the 16-layer student and the plain model at three sizes.
#   2. On request: SD-Turbo + depth ControlNet + memory (PyTorch on the Mac GPU).
# Writes results/mac_bench.json and results/mac_bench_*.mp4, and prints a table. Takes a few minutes.
#   ./Benchmark.command --quick      448x256 only
ROOT=${0:A:h:h}; MODELS=${MODELS:-$HOME/devlocal/models}
cd "$ROOT"
[[ -x .venv/bin/python ]] || { echo "Run Electric-Sheep.command once first (it sets up .venv and the weights)."; read -k1 "?Press any key to close."; exit 1; }
if [[ -z $HF_HOME && -d $HOME/devlocal/models/coreml/hf_home ]]; then export HF_HOME=$HOME/devlocal/models/coreml/hf_home; fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
read -k1 "?Also time SD-Turbo? It downloads about 4.5 GB if the models are not cached. Press y for yes: " ans; echo
SD=(); [[ $ans == y ]] && SD=(--sd)
if [[ -f $MODELS/nvidia/Cosmos3-Edge/transformer/config.json ]]; then
  .venv/bin/python mac/bench_mac.py --model "$MODELS/nvidia/Cosmos3-Edge" --taehv "$MODELS/madebyollin/taehv" $SD "$@"
elif [[ ${#SD} -gt 0 ]]; then
  echo "Cosmos3-Edge is not downloaded; timing SD-Turbo only."
  .venv/bin/python mac/bench_mac.py --model none --taehv none --only-sd "$@"
else
  echo "Cosmos3-Edge is not in $MODELS/nvidia/Cosmos3-Edge. Run Electric-Sheep.command once first."
fi
echo; read -k1 "?Done. Press any key to close."
