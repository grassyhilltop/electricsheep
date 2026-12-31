#!/usr/bin/env bash
# One-time VM setup, run detached: Python deps, model weights from the Hugging Face Hub (nothing on Google Drive).
OUT=/content/out; mkdir -p "$OUT" /content/models
log() { echo "$(date -u +%FT%TZ) setup: $*" >> "$OUT/status.log"; }
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0} HF_HUB_ENABLE_HF_TRANSFER=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" 2>&1
log "gpu $(cat $OUT/gpu.txt)"
log "pip start"
pip -q install "diffusers @ git+https://github.com/huggingface/diffusers.git" accelerate av imageio imageio-ffmpeg \
  huggingface_hub safetensors transformers aiohttp gradio aiortc opencv-python-headless >> "$OUT/pip.log" 2>&1 && log "pip ok" || log "pip FAIL"
python3 - >> "$OUT/pip.log" 2>&1 <<'PY'
import torch, diffusers, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "diffusers", diffusers.__version__, "transformers", transformers.__version__)
PY
log "$(tail -1 $OUT/pip.log)"
log "download start"
python3 - >> "$OUT/download.log" 2>&1 <<'PY' && log "download ok" || log "download FAIL"
import os, urllib.request
from huggingface_hub import snapshot_download
which = os.environ.get("SETUP_MODEL", "edge")
if which == "sd":                                           # SETUP_MODEL=sd: SD-Turbo and its helpers (about 4.5 GB), no Cosmos
    for repo, pats in (("stabilityai/sd-turbo", ["*.json", "*.txt", "unet/*.fp16.safetensors", "unet/config.json", "text_encoder/*.fp16.safetensors", "text_encoder/config.json", "tokenizer/*", "scheduler/*"]),
                       ("thibaud/controlnet-sd21-depth-diffusers", None), ("madebyollin/taesd", None), ("depth-anything/Depth-Anything-V2-Small-hf", None)):
        try:
            print("sd model", repo, snapshot_download(repo, allow_patterns=pats))
        except Exception as e:                              # the server downloads whatever is missing when it starts
            print("could not pre-download", repo, type(e).__name__, e)
elif which == "nano":       # SETUP_MODEL=nano: Cosmos3-Nano-Sim-Transfer (30 GB) instead of Edge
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
case "${SETUP_MODEL:-edge}" in
  sd)   log "engine sd: SD-Turbo, its depth ControlNet, TAESD and Depth Anything V2 Small are in the Hugging Face cache:"
        du -shL /root/.cache/huggingface/hub/models--* 2>/dev/null | sed "s#/root/.cache/huggingface/hub/models--##" >> "$OUT/status.log" ;;
  nano) log "engine nano: Cosmos3-Nano-Sim-Transfer:"; du -sh /content/models/Cosmos3-Nano-Sim-Transfer >> "$OUT/status.log" 2>&1 ;;
  *)    log "engine torch: Cosmos3-Edge:"; du -sh /content/models/Cosmos3-Edge /content/models/taehv >> "$OUT/status.log" 2>&1 ;;
esac
touch /content/SETUP_DONE; log "setup done"
