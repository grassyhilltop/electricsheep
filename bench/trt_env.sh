#!/usr/bin/env bash
# A separate environment for the TensorRT attempt: torch-tensorrt 2.15 pins torch 2.15 and tensorrt-cu13 11.4.
set -uo pipefail
pip -q install uv 2>/dev/null
[ -d /content/trtenv ] || uv venv -q /content/trtenv --python "$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
uv pip install -q --python /content/trtenv/bin/python torch==2.15.0 torch-tensorrt==2.15.0 "diffusers @ git+https://github.com/huggingface/diffusers.git" \
  transformers safetensors accelerate pillow numpy imageio imageio-ffmpeg 2>&1 | tail -3
/content/trtenv/bin/python -c "import torch, torch_tensorrt, tensorrt; print('torch', torch.__version__, 'torch_tensorrt', torch_tensorrt.__version__, 'tensorrt', tensorrt.__version__)"
