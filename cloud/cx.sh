#!/usr/bin/env bash
# Thin wrapper around the colab CLI for this project: one state file per VM, tokens redacted, heartbeat touched.
#   cloud/cx.sh new [GPU]          start the VM (default A100), arm the guard, start setup
#   cloud/cx.sh py  'python code'  run a snippet in the VM kernel
#   cloud/cx.sh sh  'shell cmd'    run a shell command on the VM
#   cloud/cx.sh bg  name 'cmd'     run a shell command detached; output in /content/out/<name>.log
#   cloud/cx.sh sync              upload this repo's code to /content/es
#   cloud/cx.sh put local remote   upload (<=16 MB each) ;  cloud/cx.sh get remote local
#   cloud/cx.sh status | usage | stop
set -uo pipefail
export PATH=/root/.local/bin:$PATH
S=${ESHEEP_STATE_DIR:-${TMPDIR:-/tmp}/esheep-colab}; NAME=${ESHEEP_VM:-esheep}
mkdir -p "$S"; C="colab --config $S/$NAME.state.json"
redact() { grep -v -i keyring | sed -E 's/(token)=[^& ]*/\1=REDACTED/g'; }
HERE=$(cd "$(dirname "$0")" && pwd)
# The kernel connection drops now and then ("Connection was lost"); CX_RETRY=n retries such calls (only safe for
# calls that can run twice, so `bg` does not retry).
runpy() {
  local f o n=0; f=$(mktemp --suffix=.py); cat > "$f"
  while :; do
    o=$(timeout "${CX_TIMEOUT:-280}" $C exec -s "$NAME" --timeout "${CX_EXEC_TIMEOUT:-240}" -f "$f" 2>&1 | redact)
    if echo "$o" | grep -q "Connection was lost" && [ $n -lt "${CX_RETRY:-2}" ]; then n=$((n + 1)); sleep 4; continue; fi
    echo "$o" | grep -v "│\|╭\|╰"; break
  done; rm -f "$f"
}
cmd=${1:-status}; shift || true
case $cmd in
  new)
    gpu=${1:-A100}; echo "usage before: $($C usage 2>&1 | redact | head -1)" | tee -a "$S/run.log"
    timeout 300 $C new -s "$NAME" --gpu "$gpu" ${HIGH_MEM:+--high-mem} 2>&1 | redact | tee -a "$S/run.log" || exit 1
    timeout 60 $C sessions 2>&1 | redact | tee -a "$S/run.log"
    timeout 120 $C upload -s "$NAME" "$HERE/vm_guard.sh" /content/vm_guard.sh 2>&1 | redact
    timeout 120 $C upload -s "$NAME" "$HERE/vm_setup.sh" /content/vm_setup.sh 2>&1 | redact
    runpy <<PY
import subprocess, os
os.makedirs('/content/out', exist_ok=True)
env = dict(os.environ, CAP_MIN='${CAP_MIN:-180}', IDLE_MIN='${IDLE_MIN:-30}', SETUP_MODEL='${SETUP_MODEL:-edge}')
subprocess.Popen(['bash', '/content/vm_guard.sh'], start_new_session=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.Popen(['bash', '/content/vm_setup.sh'], start_new_session=True, env=env, stdout=open('/content/out/setup.log', 'w'), stderr=subprocess.STDOUT)
print('guard + setup started')
PY
    ;;
  py) runpy <<PY
import os; os.utime('/content/heartbeat') if os.path.exists('/content/heartbeat') else None
$1
PY
    ;;
  sh) runpy <<PY
import subprocess, os
if os.path.exists('/content/heartbeat'): os.utime('/content/heartbeat')
r = subprocess.run($(printf '%s' "$1" | python3 -c 'import sys,json; print(json.dumps(sys.stdin.read()))'), shell=True, capture_output=True, text=True, errors='replace', executable='/bin/bash')
print(r.stdout[-${CX_TAIL:-6000}:]); print(r.stderr[-3000:]) if r.returncode else None
PY
    ;;
  bg) name=$1; CX_RETRY=0 runpy <<PY
import subprocess, os
if os.path.exists('/content/heartbeat'): os.utime('/content/heartbeat')
os.makedirs('/content/out', exist_ok=True)
subprocess.Popen(['bash', '-c', $(printf '%s' "$2" | python3 -c 'import sys,json; print(json.dumps(sys.stdin.read()))')], start_new_session=True, stdout=open('/content/out/$name.log', 'w'), stderr=subprocess.STDOUT, cwd='/content')
print('started $name')
PY
    ;;
  sync) tar czf "$S/es.tgz" --exclude="docs/media/show_*" --exclude="__pycache__" -C "$HERE/.." cosmos_stream bench cloud tests train docs && timeout 300 $C upload -s "$NAME" "$S/es.tgz" /content/es.tgz 2>&1 | redact
    runpy <<'PY'
import subprocess, os
os.makedirs('/content/es', exist_ok=True)
print(subprocess.run('tar xzf /content/es.tgz -C /content/es && ls /content/es', shell=True, capture_output=True, text=True).stdout)
PY
    ;;
  put) timeout "${CX_TIMEOUT:-300}" $C upload -s "$NAME" "$1" "$2" 2>&1 | redact ;;
  get) timeout "${CX_TIMEOUT:-300}" $C download -s "$NAME" "$1" "$2" 2>&1 | redact ;;
  status) runpy <<'PY'
import os, subprocess
if os.path.exists('/content/heartbeat'): os.utime('/content/heartbeat')
print(open('/content/out/status.log').read()[-2500:] if os.path.exists('/content/out/status.log') else 'no status yet')
print(subprocess.run('nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader; df -h /content | tail -1', shell=True, capture_output=True, text=True).stdout)
PY
    ;;
  usage) timeout 60 $C usage 2>&1 | redact ;;
  sessions) timeout 60 $C sessions 2>&1 | redact ;;
  stop) timeout 120 $C stop -s "$NAME" 2>&1 | redact | tee -a "$S/run.log"; echo "usage after: $($C usage 2>&1 | redact | head -1)" | tee -a "$S/run.log" ;;
  *) echo "unknown: $cmd"; exit 2 ;;
esac
