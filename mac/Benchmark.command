#!/bin/zsh
# Double-click: time the engines on this Mac with a recorded clip (no camera needed). It asks nothing.
#   1. SD-Turbo + depth ControlNet + memory, at 512x512 and 640x384. This part runs in PyTorch on the Mac GPU.
#      It downloads the four models (about 4.5 GB) if they are not in the Hugging Face cache yet.
#      Then a sweep over the SD-Turbo speed modes at 512x512 (base, fast, faster, fastest, key frames, paint small):
#      first in PyTorch, then on the Core ML graphs if they are on this Mac (docs/COREML.md). It ends with one table:
#      frames a second per mode and backend, and how many frames were painted, warped or skipped.
#   2. Cosmos3-Edge on MLX (the distilled student, the 16-layer student, the plain model, three sizes), but only if
#      its weights are already in ~/devlocal/models/nvidia/Cosmos3-Edge. It is never downloaded from here.
# Writes results/mac_bench.json and results/mac_bench_*.mp4, and prints a table. Takes a few minutes.
#   ./Benchmark.command --quick        Cosmos3-Edge at 448x256 only
#   ./Benchmark.command --sweep-only   only the SD-Turbo speed-mode sweep (the quickest way to the table)
#   ./Benchmark.command --no-sweep     everything but that sweep
#   EDGE=0 ./Benchmark.command         skip Cosmos3-Edge even if its weights are there
# Nano-Sim-Transfer is not timed here: read its numbers from the line under the pictures in the studio.
source "${0:A:h}/env.zsh" || { echo "mac/env.zsh is missing beside this launcher."; exit 1 }
EDGEDIR=$MODELS/nvidia/Cosmos3-Edge
echo "Electric Sheep benchmark"
es_setup_env
es_hf_cache
trap ':' INT
if [[ ${EDGE:-1} != 0 && -f $EDGEDIR/transformer/config.json ]]; then
  echo "Timing SD-Turbo (PyTorch on the Mac GPU), then Cosmos3-Edge (MLX) from $EDGEDIR."
  "$ES_VPY" mac/bench_mac.py --model "$EDGEDIR" --taehv "$MODELS/madebyollin/taehv" --sd "$@"
else
  echo "Timing SD-Turbo (PyTorch on the Mac GPU). Cosmos3-Edge is skipped: it is set aside for now, or its weights are not here."
  "$ES_VPY" mac/bench_mac.py --only-sd "$@"
fi
rc=$?; [[ $rc -ne 0 ]] && echo "The benchmark stopped with code $rc (the error is printed above)."
es_close $rc
