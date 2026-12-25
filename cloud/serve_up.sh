#!/usr/bin/env bash
# On a GPU VM (Colab): start the stream server and a Cloudflare quick tunnel, detached.
#   bash cloud/serve_up.sh            -> writes /content/studio_link.txt as soon as the tunnel has an address, prints
#                                        READY once that address answers from outside (a new one can take minutes),
#                                        and then touches /content/studio_ready
# Gates, because a public address can spend GPU time: every stream needs the token in /content/esheep_token
# (mode 600, made here if absent, never logged); one client at a time; the server touches /content/heartbeat only
# while frames flow, so cloud/vm_guard.sh releases an idle VM; sessions end after MAX_MINUTES.
set -uo pipefail
OUT=/content/out; ES=${ES:-/content/es}; PORT=${PORT:-8790}; mkdir -p "$OUT"
MODEL=${MODEL:-/content/models/Cosmos3-Edge}; TAE=${TAE:-/content/models/taehv}
SITE=${SITE:-https://grassyhilltop.github.io/electricsheep/docs/studio.html}
log() { echo "$(date -u +%FT%TZ) serve: $*" >> "$OUT/status.log"; }
if [ ! -s /content/esheep_token ]; then (umask 077; python3 -c "import secrets; print(secrets.token_urlsafe(24))" > /content/esheep_token); fi
chmod 600 /content/esheep_token
if ! command -v cloudflared >/dev/null; then
  curl -fsSL -o /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared
fi
pkill -f "cosmos_stream.server" 2>/dev/null; pkill -f "cloudflared tunnel" 2>/dev/null; sleep 1
rm -f /content/studio_link.txt /content/studio_ready      # a failed start must not leave an old link behind
echo "Starting the model server (the first start downloads and loads the model)…"
cd "$ES"
# ENGINE=torch: Cosmos3-Edge (with the student adapter in weights/ if present). ENGINE=sd: SD-Turbo + depth + memory.
nohup python3 -m cosmos_stream.server --engine "${ENGINE:-torch}" --model "$MODEL" --taehv "$TAE" --host 127.0.0.1 --port "$PORT" \
  --token-file /content/esheep_token --heartbeat /content/heartbeat --max-minutes "${MAX_MINUTES:-120}" \
  --width "${WIDTH:-832}" --height "${HEIGHT:-480}" --idle-minutes "${IDLE_MIN:-20}" ${SERVER_ARGS:-} \
  > "$OUT/server.log" 2>&1 &
log "server starting"
for i in $(seq 1 300); do curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && break; sleep 1; done
curl -s "http://127.0.0.1:$PORT/health" >/dev/null || { log "server FAIL"; echo "The server did not start. Its last lines:"; tail -15 "$OUT/server.log"; exit 1; }
log "server ok"; echo "Server is up. Opening a tunnel…"
nohup cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" > "$OUT/tunnel.log" 2>&1 &
URL=""
for i in $(seq 1 60); do URL=$(grep -a -o -m1 'https://[a-z0-9-]*\.trycloudflare\.com' "$OUT/tunnel.log" || true); [ -n "$URL" ] && break; sleep 1; done
[ -n "$URL" ] || { log "tunnel FAIL"; echo "The tunnel did not start. Its last lines:"; tail -8 "$OUT/tunnel.log"; exit 1; }
echo "$URL" > "$OUT/tunnel_url.txt"; log "tunnel $URL"
# The token travels after the '#': browsers never send that part to a web server. The file is mode 600 and not logged.
(umask 077; echo "$SITE#server=$URL&token=$(cat /content/esheep_token)" > /content/studio_link.txt)
echo "Tunnel: $URL"
echo "LINK"       # the notebook shows the link now; the page waits by itself until the address answers
for i in $(seq 1 120); do
  if curl -fsS --max-time 8 "$URL/health" 2>/dev/null | grep -q electric-sheep; then touch /content/studio_ready; log "tunnel answers"; echo "READY"; exit 0; fi
  [ $((i % 6)) -eq 0 ] && echo "Waiting for the new address to answer… $((i * 5)) s"
  sleep 5
done
log "tunnel did not answer in 10 min"; echo "NOT READY after 10 minutes: run this cell again for a new address."; exit 2
