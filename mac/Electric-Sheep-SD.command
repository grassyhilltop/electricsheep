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
#   PRESET=fast ./Electric-Sheep-SD.command      start in a faster mode: fast, faster or fastest (default: base, every
#                                                speed option off). The mode can be changed in the page while it
#                                                runs, so this only chooses where it starts. docs/SD_SPEED.md says
#                                                what each mode does; docs/COREML.md what of it runs on this Mac.
#   BACKEND=coreml ./Electric-Sheep-SD.command   the compiled Core ML graphs of docs/COREML.md instead of PyTorch: faster
#                                                per pass, no memory, 512x512 only. BACKEND=auto uses them when
#                                                they are on this Mac and PyTorch when not. With the graphs there,
#                                                the page can also switch between the two while it runs.
#   Both together work: PRESET=faster BACKEND=coreml ./Electric-Sheep-SD.command
#   Extra arguments go to cosmos_stream.server (for a single option: --sd-opt key_every=2). Stop with Ctrl-C.
#   Run one GPU app at a time.
# To talk to the 3D scene through a language model, use Electric-Sheep-Agent.command instead.
source "${0:A:h}/env.zsh" || { echo "mac/env.zsh is missing beside this launcher."; exit 1 }
SIZE=${SIZE:-512x512}; PORT=${PORT:-8790}; STEPS=${STEPS:-1}
PRESET=${${PRESET:-base}:l}; BACKEND=${${BACKEND:-torch}:l}
[[ $PRESET == (none|off|"") ]] && PRESET=base
if [[ $PRESET != (base|fast|faster|fastest) ]]; then
  echo "PRESET=$PRESET is not a speed mode. Use base, fast, faster or fastest."; es_close 2
fi
if [[ $BACKEND != (torch|coreml|auto) ]]; then
  echo "BACKEND=$BACKEND is not known. Use torch (PyTorch, the default), coreml or auto."; es_close 2
fi
echo "Electric Sheep (SD-Turbo): $SIZE, $STEPS step(s), speed mode $PRESET, backend $BACKEND, http://127.0.0.1:$PORT"
echo "Speed: this starts in mode \"$PRESET\". You can switch it while it runs, in the page under Speed (base, fast, faster, fastest, and single options)."
es_port_free "$PORT"
es_setup_env
es_hf_cache
echo "The first run downloads any model that is not in that cache yet (about 4.5 GB in all)."
echo "Loading takes about 20 s; the page opens when it is ready. Ctrl-C stops."
echo "Camera: the first time, macOS asks whether your browser may use the camera. Allow it."
es_open_when_ready "$PORT" 1800
trap ':' INT
"$ES_VPY" -m cosmos_stream.server --engine sd --port "$PORT" --width "${SIZE%x*}" --height "${SIZE#*x}" --steps "$STEPS" \
  --style anime --model "$ES_ROOT" --sd-backend="$BACKEND" ${${PRESET:#base}:+--sd-preset=$PRESET} "$@"
rc=$?; [[ $rc -ne 0 ]] && echo "The server stopped with code $rc (the error is printed above)."
echo "Stopped."
es_close $rc
