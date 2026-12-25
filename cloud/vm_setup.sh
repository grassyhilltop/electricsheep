#!/usr/bin/env bash
# One-time VM setup, run detached: Python deps, model weights from the Hugging Face Hub (nothing on Google Drive).
OUT=/content/out; mkdir -p "$OUT" /content/models
log() { echo "$(date -u +%FT%TZ) setup: $*" >> "$OUT/status.log"; }
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0} HF_HUB_ENABLE_HF_TRANSFER=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" 2>&1
log "gpu $(cat $OUT/gpu.txt)"
log "pip start"
pip -q install "diffusers @ git+https://github.com/huggingface/diffusers.git" accelerate av imageio imageio-ffmpeg \
  huggingface_hub safetensors transformers aiohttp >> "$OUT/pip.log" 2>&1 && log "pip ok" || log "pip FAIL"
python3 - >> "$OUT/pip.log" 2>&1 <<'PY'
import torch, diffusers, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "diffusers", diffusers.__version__, "transformers", transformers.__version__)
PY
log "$(tail -1 $OUT/pip.log)"
log "download start"
python3 - >> "$OUT/download.log" 2>&1 <<'PY' && log "download ok" || log "download FAIL"
import os, urllib.request
from huggingface_hub import snapshot_download
if os.environ.get("SETUP_MODEL", "edge") == "nano":       # SETUP_MODEL=nano: Cosmos3-Nano-Sim-Transfer (30 GB) instead of Edge
    p = snapshot_download("nvidia/Cosmos3-Nano-Sim-Transfer", local_dir="/content/models/Cosmos3-Nano-Sim-Transfer",
                          allow_patterns=["*.json", "transformer/*", "vae/*", "text_tokenizer/*"])
    print("nano at", p)
else:
    p = snapshot_download("nvidia/Cosmos3-Edge", local_dir="/content/models/Cosmos3-Edge",
                          allow_patterns=["*.json", "*.jinja", "*.txt", "transformer/*", "vae/*", "text_tokenizer/*", "scheduler/*",
                                          "assets/example_i2v_input.jpg", "assets/*.json"])
    print("edge at", p)
os.makedirs("/content/models/taehv", exist_ok=True)
for f in ("taew2_2.pth", "taehv.py"):
    urllib.request.urlretrieve(f"https://github.com/madebyollin/taehv/raw/main/{f}", f"/content/models/taehv/{f}")
print("taehv ok")
PY
du -sh /content/models/* >> "$OUT/status.log" 2>&1
touch /content/SETUP_DONE; log "setup done"
