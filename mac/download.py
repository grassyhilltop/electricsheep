"""Fetch what the engine needs: the Cosmos3-Edge transformer and tokenizer (about 6.8 GB) and the TAEHV autoencoder
(23 MB). The 1.4 GB Wan VAE and the 1 GB vision encoder of the checkpoint are not used and not downloaded."""
import sys, urllib.request
from pathlib import Path
from huggingface_hub import snapshot_download

edge, tae = Path(sys.argv[1]), Path(sys.argv[2])
repo = sys.argv[3] if len(sys.argv) > 3 else "nvidia/Cosmos3-Edge"      # or nvidia/Cosmos3-Nano-Sim-Transfer (32 GB)
snapshot_download(repo, local_dir=str(edge),
                  allow_patterns=["transformer/*", "text_tokenizer/*", "vae/config.json", "model_index.json",
                                  "assets/negative_prompt.json", "LICENSE*", "README.md"])
tae.mkdir(parents=True, exist_ok=True)
for f in ("taew2_2.pth", "taehv.py", "LICENSE"):
    if not (tae / f).exists():
        urllib.request.urlretrieve(f"https://github.com/madebyollin/taehv/raw/main/{f}", tae / f)
print("weights ready:", edge, tae)
