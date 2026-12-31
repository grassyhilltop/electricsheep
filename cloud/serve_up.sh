#!/usr/bin/env bash
# On a GPU VM (Colab): start the stream server and a Cloudflare quick tunnel, detached.
#   bash cloud/serve_up.sh            -> writes /content/studio_link.txt as soon as the tunnel has an address, prints
#                                        READY once that address answers from outside (a new one can take minutes),
#                                        and then touches /content/studio_ready
# Gates, because a public address can spend GPU time: every stream needs the token in /content/esheep_token
# (mode 600, made here if absent, never logged); one client at a time; the server touches /content/heartbeat only
# while frames flow, so cloud/vm_guard.sh releases an idle VM; sessions end after MAX_MINUTES.
# Options for the network path (all optional; without them everything is as before):
#   RELAY_URL=wss://relay.example.com   a relay of your own (relay/README.md). The server dials out to it and the link
#                                       points at a room there. First choice when set; the tunnels are the fallback.
#   RELAY_SECRET=...                    the relay's shared secret, if you gave it one (kept in a mode 600 file)
#   RELAY_HINT=weur                     where the relay should keep the room (default: near this VM)
#   RTC=0                               do not install aiortc and do not offer the direct path (WebRTC)
#   ICE_SERVERS='[{"urls":"turn:…","username":"…","credential":"…"}]'   STUN and TURN servers for the direct path
#                                       (default: two public STUN servers). python3 cloud/nat_probe.py says whether
#                                       this VM's network can do direct with STUN alone.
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
NET_ARGS=()
if [ "${RTC:-1}" != 0 ]; then       # the direct path needs aiortc; without it the server runs and says it has none
  python3 -c "import aiortc" 2>/dev/null || pip -q install aiortc >> "$OUT/pip.log" 2>&1 || echo "aiortc did not install: no direct path this time."
  [ -n "${ICE_SERVERS:-}" ] && NET_ARGS+=(--ice-servers "$ICE_SERVERS")
else
  NET_ARGS+=(--no-rtc)
fi
RELAY_WS=""; ROOM=""
if [ -n "${RELAY_URL:-}" ]; then
  RELAY_WS=$(printf '%s' "$RELAY_URL" | sed -e 's#^http#ws#' -e 's#/*$##')
  case "$RELAY_WS" in      # never unencrypted to another machine: the relay secret and the room key go over this connection
    wss://*|ws://127.0.0.1*|ws://localhost*) ;;
    ws://*) RELAY_WS="wss://${RELAY_WS#ws://}"; echo "RELAY_URL was not https or wss: using $RELAY_WS instead." ;;
    *) echo "RELAY_URL has to start with wss:// or https:// (it is \"$RELAY_URL\")."; exit 1 ;;
  esac
  ROOM=$(python3 -c "import secrets; print(secrets.token_urlsafe(18))")
  NET_ARGS+=(--relay "$RELAY_WS" --relay-room "$ROOM" --site "$SITE")
  if [ -n "${RELAY_SECRET:-}" ]; then (umask 077; printf '%s' "$RELAY_SECRET" > /content/relay_secret); NET_ARGS+=(--relay-secret-file /content/relay_secret); fi
  [ -n "${RELAY_HINT:-}" ] && NET_ARGS+=(--relay-hint "$RELAY_HINT")
fi
# ENGINE=torch: Cosmos3-Edge (with the student adapter in weights/ if present). ENGINE=sd: SD-Turbo + depth + memory.
nohup python3 -m cosmos_stream.server --engine "${ENGINE:-torch}" --model "$MODEL" --taehv "$TAE" --host 127.0.0.1 --port "$PORT" \
  --token-file /content/esheep_token --heartbeat /content/heartbeat --max-minutes "${MAX_MINUTES:-120}" \
  --width "${WIDTH:-832}" --height "${HEIGHT:-480}" --idle-minutes "${IDLE_MIN:-20}" ${NET_ARGS[@]+"${NET_ARGS[@]}"} ${SERVER_ARGS:-} \
  > "$OUT/server.log" 2>&1 &
log "server starting"
for i in $(seq 1 300); do curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && break; sleep 1; done
curl -s "http://127.0.0.1:$PORT/health" >/dev/null || { log "server FAIL"; echo "The server did not start. Its last lines:"; tail -15 "$OUT/server.log"; exit 1; }
log "server ok"; echo "Server is up. Opening a tunnel…"
# Getting a public https address for the server. In order:
#   1. A named Cloudflare tunnel on a domain you own, if TUNNEL_TOKEN and TUNNEL_HOSTNAME are set (in Colab: add them
#      as secrets; the notebook passes them on). The most dependable way, for you only: the token must stay private.
#   2. Gradio's share tunnel (*.gradio.live): no account, and on a Colab T4 it answered 4 s after starting.
#   3. A Cloudflare quick tunnel (*.trycloudflare.com). Since mid December 2026 its names can take from seconds to
#      20 minutes to exist in DNS (cloudflared issue 1835; measured here: registered after 4 s, no DNS after 150 s).
#      Restarting it only restarts the wait, so it is started once and given 10 minutes.
answers() {     # does $URL/health answer from outside? The name is looked up over HTTPS, not by this VM's resolver.
  local host=${URL#https://} ip
  ip=$(curl -s --max-time 5 -H 'accept: application/dns-json' "https://1.1.1.1/dns-query?name=$host&type=A" 2>/dev/null \
       | python3 -c "import sys,json; a=[x['data'] for x in json.load(sys.stdin).get('Answer',[]) if x.get('type')==1]; print(a[0] if a else '')" 2>/dev/null || true)
  if [ -n "$ip" ]; then curl -fsS --max-time 8 --resolve "$host:443:$ip" "$URL/health" 2>/dev/null | grep -q electric-sheep && return 0; fi
  curl -fsS --max-time 8 "$URL/health" 2>/dev/null | grep -q electric-sheep
}
offer() {       # $1 = what kind of address. Writes the link file and tells the notebook to show it.
  echo "$URL" > "$OUT/tunnel_url.txt"; log "tunnel $1 $URL"
  # The token travels after the '#': browsers never send that part to a web server. The file is mode 600 and not logged.
  (umask 077; echo "$SITE#server=$URL&token=$(cat /content/esheep_token)" > /content/studio_link.txt)
  echo "Address ($1): $URL"; echo "LINK"
}
wait_ready() {  # $1 = seconds
  for i in $(seq 1 $(( $1 / 5 ))); do
    if answers; then touch /content/studio_ready; log "tunnel answers"; echo "READY"; return 0; fi
    [ $((i % 6)) -eq 0 ] && echo "Waiting for the address to answer… $((i * 5)) s"
    sleep 5
  done
  return 1
}
pkill -f "cloudflared tunnel" 2>/dev/null; pkill -f "gradio_tunnel.py" 2>/dev/null; sleep 1

#   0. A relay of your own (RELAY_URL), when set: the server has already dialled out to it; no tunnel is started.
if [ -n "$RELAY_WS" ]; then
  URL="$(printf '%s' "$RELAY_WS" | sed 's#^ws#http#')/room/$ROOM"
  echo "$URL" > "$OUT/tunnel_url.txt"; log "relay room at ${RELAY_WS}"
  (umask 077; echo "$SITE#relay=$RELAY_WS&room=$ROOM&token=$(cat /content/esheep_token)" > /content/studio_link.txt)
  echo "Address (your relay): $RELAY_WS"; echo "LINK"
  for i in $(seq 1 15); do
    if curl -fsS --max-time 5 "$URL/health" 2>/dev/null | grep -q '"server":true'; then touch /content/studio_ready; log "relay shows the server"; echo "READY"; exit 0; fi
    sleep 2
  done
  echo "The relay did not show the server in 30 s ($(grep -a 'relay:' "$OUT/server.log" | tail -1 | cut -c1-120)). Trying the tunnels."
  rm -f /content/studio_link.txt
fi

if [ -n "${TUNNEL_TOKEN:-}" ] && [ -n "${TUNNEL_HOSTNAME:-}" ]; then
  TUNNEL_TOKEN="$TUNNEL_TOKEN" nohup cloudflared tunnel --no-autoupdate run > "$OUT/tunnel.log" 2>&1 &
  URL="https://${TUNNEL_HOSTNAME#https://}"; offer "your own domain"
  wait_ready 60 && exit 0
  echo "Your named tunnel did not answer in 60 s (is its public hostname set to http://127.0.0.1:$PORT?). Trying the others."
fi

python3 -c "import gradio" 2>/dev/null || pip -q install gradio >> "$OUT/pip.log" 2>&1
rm -f "$OUT/gradio_url.txt"
nohup python3 "$ES/cloud/gradio_tunnel.py" "$PORT" "$OUT/gradio_url.txt" > "$OUT/gradio_tunnel.log" 2>&1 &
for i in $(seq 1 45); do [ -s "$OUT/gradio_url.txt" ] && break; sleep 1; done
if [ -s "$OUT/gradio_url.txt" ]; then
  URL=$(head -1 "$OUT/gradio_url.txt"); offer "Gradio share tunnel"
  wait_ready 60 && exit 0
  echo "The Gradio address did not answer in 60 s. Trying a Cloudflare quick tunnel."
else
  echo "No Gradio tunnel ($(tail -1 "$OUT/gradio_tunnel.log" | cut -c1-120)). Trying a Cloudflare quick tunnel."
fi
pkill -f "gradio_tunnel.py" 2>/dev/null

nohup cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" > "$OUT/tunnel.log" 2>&1 &
URL=""
for i in $(seq 1 60); do URL=$(grep -a -o -m1 'https://[a-z0-9-]*\.trycloudflare\.com' "$OUT/tunnel.log" || true); [ -n "$URL" ] && break; sleep 1; done
if [ -n "$URL" ]; then
  offer "Cloudflare quick tunnel"
  echo "Cloudflare's quick-tunnel names have been slow to appear lately: this can take up to 20 minutes."
  wait_ready 600 && exit 0
fi
log "no address answered"
echo "NOT READY: no public address answered. Run this cell again, or use the second link below (Colab's own port forwarding)."
exit 2
