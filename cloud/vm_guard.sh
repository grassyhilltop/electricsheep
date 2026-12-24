#!/usr/bin/env bash
# Runs detached on the Colab VM from its first second. No VM outlives its job:
#   * hard cap: release the VM CAP_MIN minutes after start, whatever is running;
#   * idle release: release it when /content/heartbeat has not been touched for IDLE_MIN minutes.
# Anything that talks to the VM on purpose (cloud/cx.sh, the stream server on each frame) touches the heartbeat.
CAP_MIN=${CAP_MIN:-180}; IDLE_MIN=${IDLE_MIN:-30}
OUT=/content/out; mkdir -p "$OUT"; touch /content/heartbeat
log() { echo "$(date -u +%FT%TZ) guard: $*" >> "$OUT/status.log"; }
release() { log "release ($1)"; python3 -c "from google.colab import runtime; runtime.unassign()" >> "$OUT/release.log" 2>&1 || true; }
log "armed cap=${CAP_MIN}m idle=${IDLE_MIN}m"
start=$(date +%s)
while true; do
  sleep 60
  now=$(date +%s); hb=$(stat -c %Y /content/heartbeat 2>/dev/null || echo "$start")
  if [ $(( (now - start) / 60 )) -ge "$CAP_MIN" ]; then release cap; sleep 120; fi
  if [ $(( (now - hb) / 60 )) -ge "$IDLE_MIN" ]; then release idle; sleep 120; fi
done
