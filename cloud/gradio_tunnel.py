"""Expose a local port through Gradio's share tunnel (*.gradio.live), with no Gradio app and no account.

    python3 cloud/gradio_tunnel.py 8790 /content/out/gradio_url.txt

Writes the public https address to the file and then stays alive: the tunnel lives as long as this process.
Cloudflare's quick tunnels have been slow to get a working name since mid December 2026 (cloudflared issue 1835),
so the notebook opens both and uses whichever answers first.
"""
import secrets, sys, time
port, out = int(sys.argv[1]), sys.argv[2]
from gradio import networking
url = networking.setup_tunnel("127.0.0.1", port, secrets.token_urlsafe(32), None, None)
open(out, "w").write(url.rstrip("/") + "\n")
print("gradio tunnel", url, flush=True)
while True:
    time.sleep(3600)
