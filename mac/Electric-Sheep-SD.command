#!/bin/zsh
# Double-click: Electric Sheep on SD-Turbo. Strong, prompt-controlled styling that holds from frame to frame.
#   webcam or 3D scene -> depth (Depth Anything V2 Small) -> SD-Turbo + depth ControlNet, one pass per frame
#   (PyTorch on the Mac GPU) with fixed noise and a feature bank (each frame also attends to the first and the
#   previous frame) -> TAESD -> the studio page at http://127.0.0.1:8790
# First run: builds .venv in this repository (a few minutes) and downloads any of the four models that is not in
# the Hugging Face cache yet (about 4.5 GB in all: stabilityai/sd-turbo, thibaud/controlnet-sd21-depth-diffusers,
# madebyollin/taesd, depth-anything/Depth-Anything-V2-Small-hf). The cache is ~/devlocal/models/coreml/hf_home if
# that folder exists (Diffusion Studio's), otherwise ~/.cache/huggingface. The launcher prints which.
#   SIZE=640x384 ./Electric-Sheep-SD.command     (default 512x512; sizes are multiples of 64)
#   STEPS=2 ./Electric-Sheep-SD.command          two passes per frame: more style, about half the speed
#   PORT=8791 ./Electric-Sheep-SD.command        another port
#   BACKEND=coreml ./Electric-Sheep-SD.command   passes --sd-backend=coreml: the Core ML graphs of docs/COREML.md.
#                                                Only works once the server has that option; see that page.
#   Extra arguments go to cosmos_stream.server. Stop with Ctrl-C. Run one GPU app at a time.
# To talk to the 3D scene through a language model, use Electric-Sheep-Agent.command instead.
source "${0:A:h}/env.zsh" || { echo "mac/env.zsh is missing beside this launcher."; exit 1 }
SIZE=${SIZE:-512x512}; PORT=${PORT:-8790}; STEPS=${STEPS:-1}
echo "Electric Sheep (SD-Turbo): $SIZE, $STEPS step(s), http://127.0.0.1:$PORT"
es_port_free "$PORT"
es_setup_env
es_hf_cache
echo "The first run downloads any model that is not in that cache yet (about 4.5 GB in all)."
echo "Loading takes about 20 s; the page opens when it is ready. Ctrl-C stops."
echo "Camera: the first time, macOS asks whether your browser may use the camera. Allow it."
es_open_when_ready "$PORT" 1800
trap ':' INT
"$ES_VPY" -m cosmos_stream.server --engine sd --port "$PORT" --width "${SIZE%x*}" --height "${SIZE#*x}" --steps "$STEPS" \
  --style anime --model "$ES_ROOT" ${BACKEND:+--sd-backend=$BACKEND} "$@"
rc=$?; [[ $rc -ne 0 ]] && echo "The server stopped with code $rc (the error is printed above)."
echo "Stopped."
es_close $rc
