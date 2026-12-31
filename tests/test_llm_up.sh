#!/usr/bin/env bash
# cloud/llm_up.sh without a GPU or a model: stand-ins for nvidia-smi, llama-server and ollama (small Python programs
# made here in a temporary folder) answer on ports 8759 and 8757, and the script's choices are checked: which flags it
# starts llama-server with, when it uses a drafter, how it falls back, what it prints and writes.
#   bash tests/test_llm_up.sh
# This checks the script's logic only. It says nothing about a real llama-server, a real Ollama or any speed.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; T=$(mktemp -d); FAILS=0
trap 'pkill -f "$T/" 2> /dev/null; rm -rf "$T"' EXIT
mkdir -p "$T/bin" "$T/llama" "$T/out" "$T/ollama_models"
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; FAILS=$((FAILS + 1)); [ -n "${3:-}" ] && echo "     $(eval "$3" 2>&1 | head -5)"; fi; }

cat > "$T/bin/nvidia-smi" << 'PY'
#!/usr/bin/env bash
echo "${STUB_GPU:-Tesla L4}"
PY
cat > "$T/llama/llama-server" << 'PY'
#!/usr/bin/env python3
"""A stand-in for llama-server: takes the flags, refuses the ones named in STUB_REJECT, answers /health and one chat."""
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
open(os.environ["STUB_LOG"], "a").write(json.dumps({"argv": args, "graph": os.environ.get("GGML_CUDA_GRAPH_OPT")}) + "\n")
for bad in os.environ.get("STUB_REJECT", "").split():
    if bad in args:
        print(f"error: invalid argument: {bad}"); sys.exit(1)
port = int(args[args.index("--port") + 1])
tps = 127.0 if "--spec-type" in args else 110.0
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, obj):
        b = json.dumps(obj).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self._send({"status": "ok"} if self.path == "/health" else {"build_info": "stub"})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        open(os.environ["STUB_LOG"], "a").write(json.dumps({"chat": {k: v for k, v in body.items() if k != "messages"}}) + "\n")
        n = body["max_tokens"]
        self._send({"choices": [{"message": {"content": "one\n" * n}, "finish_reason": "length"}], "timings": {"cache_n": 0, "prompt_n": 20, "prompt_ms": 12.0, "predicted_n": n, "predicted_ms": n / tps * 1000}})
HTTPServer(("127.0.0.1", port), H).serve_forever()
PY
cat > "$T/bin/ollama" << 'PY'
#!/usr/bin/env python3
"""A stand-in for ollama: serve, list, pull. A pull writes a manifest and files the way Ollama lays them out."""
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
root, log = os.environ["OLLAMA_MODELS"], os.environ["STUB_LOG"]
cmd = sys.argv[1]
if cmd == "list":
    for d, _, files in os.walk(root + "/manifests"):
        for f in files: print(f"{os.path.basename(d)}:{f}   abc   4 GB")
elif cmd == "pull":
    name, _, ver = sys.argv[2].partition(":")
    os.makedirs(f"{root}/manifests/registry.ollama.ai/library/{name}", exist_ok=True); os.makedirs(f"{root}/blobs", exist_ok=True)
    layers = [("model", "sha256:aaa")] + ([("draft", "sha256:ddd")] if ver == "e4b" else [])
    for kind, dig in layers: open(f"{root}/blobs/{dig.replace(':', '-')}", "w").write("gguf")
    json.dump({"layers": [{"mediaType": f"application/vnd.ollama.image.{k}", "digest": d} for k, d in layers]}, open(f"{root}/manifests/registry.ollama.ai/library/{name}/{ver}", "w"))
    print("pulling manifest\nsuccess")
elif cmd == "serve":
    host, port = os.environ["OLLAMA_HOST"].split(":")
    open(log, "a").write(json.dumps({"ollama_env": {k: v for k, v in os.environ.items() if k.startswith("OLLAMA_") and k != "OLLAMA_MODELS"}}) + "\n")
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _send(self, obj):
            b = json.dumps(obj).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self): self._send({"version": "0.40.23"})
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            open(log, "a").write(json.dumps({"ollama_chat": {k: v for k, v in body.items() if k != "messages"}}) + "\n")
            n = body["options"]["num_predict"]
            self._send({"message": {"content": "one\n" * n}, "done": True, "eval_count": n, "eval_duration": int(n / 87.0 * 1e9), "prompt_eval_count": 20, "prompt_eval_duration": 9000000})
    HTTPServer((host, int(port)), H).serve_forever()
PY
chmod +x "$T/bin/nvidia-smi" "$T/bin/ollama" "$T/llama/llama-server"
echo gguf > "$T/model.gguf"; echo gguf > "$T/drafter.gguf"

run() {   # the settings come as VAR=value words; everything the script touches is inside $T
  rm -f "$T/out/llm_up.json" "$T/url.txt"; : > "$T/stub.log"
  env PATH="$T/bin:$PATH" OUT="$T/out" URL_FILE="$T/url.txt" LLAMA_DIR="$T/llama" LLM_PORT=8759 OLLAMA_PORT=8757 OLLAMA_MODELS="$T/ollama_models" STUB_LOG="$T/stub.log" \
    MODELS="$T/models" HF_REPO= WAIT=15 "$@" bash "$ROOT/cloud/llm_up.sh" > "$T/run.out" 2>&1
  RC=$?
}
argv() { python3 -c 'import json,sys; rows=[json.loads(l) for l in open(sys.argv[1]) if "argv" in l]; print(" ".join(rows[-1]["argv"]) if rows else "")' "$T/stub.log"; }
starts() { grep -c '"argv"' "$T/stub.log"; }
field() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]))' "$T/out/llm_up.json" "$1"; }

run GGUF="$T/model.gguf"
check "llama-server, no drafter: ready, 110 tokens a second printed" '[ $RC = 0 ] && grep -q "LLM READY engine=llamacpp url=http://127.0.0.1:8759/v1 .*draft=none tokens/s=110.0 (200 tokens" "$T/run.out"' 'cat "$T/run.out"'
check "the flags: the model, one slot, full offload, flash attention, the batch, the prompt cache, thinking off, this computer only" \
  'a=$(argv); for f in "-m $T/model.gguf" "--host 127.0.0.1" "--port 8759" "-c 8192" "-np 1" "-ngl 999" "-fa on" "--jinja" "-b 2048 -ub 2048" "--cache-ram 2048" "--chat-template-kwargs {\"enable_thinking\":false}"; do case "$a" in *"$f"*) ;; *) echo "missing $f"; exit 1 ;; esac; done' 'argv'
check "no drafter flag, and the reason is written down" '! argv | grep -q spec-type && field draft_note | grep -q "not with E2B"' 'field draft_note'
check "the address for --llm-url is written, and the result file" '[ "$(cat "$T/url.txt")" = "http://127.0.0.1:8759/v1" ] && [ "$(field tokens_per_s)" = 110.0 ] && [ "$(field gpu)" = "Tesla L4" ]'
check "the timed request: 200 tokens, the prompt cache, slot 0, thinking off" 'grep -q "\"max_tokens\": 200" "$T/stub.log" && grep "\"max_tokens\": 200" "$T/stub.log" | grep -q "\"cache_prompt\": true.*\"id_slot\": 0.*\"enable_thinking\": false"' 'cat "$T/stub.log"'
first_pid=$(cat "$T/out/llama_server.pid")

run GGUF="$T/model.gguf" DRAFT_GGUF="$T/drafter.gguf"
check "a drafter file on an L4: DFlash is used (7 tokens a step, on the GPU)" '[ $RC = 0 ] && argv | grep -q -- "--spec-type draft-dflash --spec-draft-model $T/drafter.gguf --spec-draft-n-max 7 --spec-draft-ngl 999" && grep -q "draft=dflash tokens/s=127.0" "$T/run.out"' 'cat "$T/run.out"; argv'
check "a second run stops the server the first one started, and only that" '! kill -0 $first_pid 2> /dev/null && kill -0 "$(cat "$T/out/llama_server.pid")"'

run GGUF="$T/model.gguf" DRAFT_GGUF="$T/drafter.gguf" STUB_GPU="Tesla T4"
check "the same on a T4: the drafter is left off, and it says why" '[ $RC = 0 ] && ! argv | grep -q spec-type && grep -q "on a T4 the owner measured it 1.7 times slower" "$T/run.out" && grep -q "draft=none" "$T/run.out"' 'cat "$T/run.out"'
run GGUF="$T/model.gguf" DRAFT_GGUF="$T/drafter.gguf" STUB_GPU="Tesla T4" DRAFT=dflash
check "DRAFT=dflash forces it on a T4" 'argv | grep -q "draft-dflash" && grep -q "draft=dflash" "$T/run.out"' 'cat "$T/run.out"'
run GGUF="$T/model.gguf" DRAFT=ngram
check "DRAFT=ngram: llama.cpp's n-gram drafting, no drafter file" 'argv | grep -q -- "--spec-type ngram-simple" && grep -q "draft=ngram" "$T/run.out"' 'cat "$T/run.out"'
run GGUF="$T/model.gguf" DRAFT_GGUF="$T/drafter.gguf" STUB_REJECT="--spec-type"
check "a build that refuses the drafter flags: the server is started again without them" '[ $RC = 0 ] && [ "$(starts)" = 2 ] && ! argv | grep -q spec-type && argv | grep -q -- "--cache-ram" && grep -q "running without it" "$T/run.out" && grep -q "draft=none" "$T/run.out"' 'cat "$T/run.out"'
run GGUF="$T/model.gguf" STUB_REJECT="--cache-ram"
check "a build that refuses a tuning flag: the plain flags mantisclaw benchmarked" '[ $RC = 0 ] && [ "$(starts)" = 2 ] && ! argv | grep -q -- "--cache-ram" && argv | grep -q -- "-np 1 -ngl 999 -fa on --jinja"' 'cat "$T/run.out"; argv'
run GGUF="$T/model.gguf" CUDA_GRAPH_OPT=1
check "CUDA_GRAPH_OPT=1 reaches the server's environment; without it, it is not set" 'grep -q "\"graph\": \"1\"" "$T/stub.log"' 'cat "$T/stub.log"'

run LLM_MODEL=nemotron-3.5-bolt:e4b
check "no model file given: the tag is pulled with Ollama and its files are used, drafter included (E4B has one)" \
  '[ $RC = 0 ] && argv | grep -q -- "-m $T/ollama_models/blobs/sha256-aaa" && argv | grep -q -- "--spec-draft-model $T/ollama_models/blobs/sha256-ddd" && grep -q "engine=llamacpp" "$T/run.out"' 'cat "$T/run.out"; argv'
run LLM_MODEL=nemotron-3.5-bolt:e4b
check "the second time the file Ollama already has is found without a pull" 'grep -q "using the model file Ollama already has" "$T/run.out"' 'cat "$T/run.out"'

run GGUF="$T/model.gguf" STUB_REJECT="-m"
check "llama-server never starts: Ollama takes over, as mantisclaw runs it" '[ $RC = 0 ] && grep -q "falling back to Ollama" "$T/run.out" && grep -q "LLM READY engine=ollama url=http://127.0.0.1:8757 .*tokens/s=87.0" "$T/run.out" && [ "$(cat "$T/url.txt")" = "http://127.0.0.1:8757" ]' 'cat "$T/run.out"'
run GGUF="$T/model.gguf" STUB_REJECT="-m" FALLBACK=0
check "with FALLBACK=0 it stops there and says so, and no address is left behind" '[ $RC = 1 ] && grep -q "FALLBACK=0" "$T/run.out" && [ ! -e "$T/url.txt" ]' 'cat "$T/run.out"'
pkill -f "$T/bin/ollama serve"; sleep 0.5
run ENGINE=ollama
check "ENGINE=ollama: started with mantisclaw's settings" '[ $RC = 0 ] && grep "ollama_env" "$T/stub.log" | grep -q "\"OLLAMA_KEEP_ALIVE\": \"-1\"" && grep "ollama_env" "$T/stub.log" | grep "\"OLLAMA_NUM_PARALLEL\": \"1\"" | grep "\"OLLAMA_FLASH_ATTENTION\": \"1\"" | grep -q "\"OLLAMA_CONTEXT_LENGTH\": \"8192\""' 'cat "$T/stub.log"; cat "$T/run.out"'
check "ENGINE=ollama: the requests switch thinking off and keep the model loaded" 'grep "ollama_chat" "$T/stub.log" | tail -1 | grep "\"think\": false" | grep "\"keep_alive\": -1" | grep -q "\"num_predict\": 200"' 'cat "$T/stub.log"'
run GGUF="$T/model.gguf" ENGINE=sd
check "ENGINE=sd (the picture engine's setting, left in the shell) is not taken as ours" '[ $RC = 0 ] && grep -q "engine=llamacpp" "$T/run.out"' 'cat "$T/run.out"'
pkill -f "$T/bin/ollama serve"; sleep 0.5
run ENGINE=sd LLM_ENGINE=ollama
check "LLM_ENGINE wins over ENGINE" '[ $RC = 0 ] && grep -q "engine=ollama" "$T/run.out"' 'cat "$T/run.out"'
run ENGINE=vllm
check "an engine it does not know: refused in words" '[ $RC = 2 ] && grep -q "ENGINE must be llamacpp or ollama" "$T/run.out"'
run LLM_MODEL='x;rm -rf /'
check "a model name with shell characters: refused" '[ $RC = 2 ]'
echo; [ $FAILS = 0 ] && echo "all passed" || echo "FAILED: $FAILS"; exit $FAILS
