"""The language-model door of the stream server (cosmos_stream/llm.py), end to end, without a GPU or a real model.

    python tests/test_llm.py [--model <folder with assets/>] [--taehv <folder>]

Starts, on this computer only: two pretend language-model servers (one speaks OpenAI on port 8786, one speaks Ollama
on 8787), and the stream server with the mock engine four times (8784 forwarding to the OpenAI one, 8785 the same with
a token, 8788 forwarding to the Ollama one, 8789 with a tiny random model loaded in-process). Everything it starts it
stops. With the mock engine --model and --taehv are not read, so the defaults work anywhere.

What this does not cover: a real Ollama, a real Nemotron model, a GPU, bitsandbytes (--llm-4bit).
"""
import argparse, asyncio, json, os, subprocess, sys, tempfile, time
from pathlib import Path

import aiohttp
from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cosmos_stream import llm as L

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=str(ROOT)); ap.add_argument("--taehv", default=str(ROOT))
ARGS = ap.parse_args()

FAILS = []
TOKEN, KEY = "test-token-3f9a", "upstream-key-77c1"
PAGE = "https://grassyhilltop.github.io"
SEEN = {"openai": [], "ollama": [], "running": 0, "most": 0}


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"   {detail}" if detail and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


# ---- the pretend upstreams
async def up_openai(request):
    body = await request.json()
    SEEN["openai"].append({"body": body, "auth": request.headers.get("Authorization")})
    words = body["messages"][-1]["content"]
    if "hang" in words:         # not counted below: this pretend server keeps sleeping after the caller has given up
        await asyncio.sleep(60)
    SEEN["running"] += 1; SEEN["most"] = max(SEEN["most"], SEEN["running"])
    try:
        if "slow" in words:
            await asyncio.sleep(3)
        if "garbage" in words:
            return web.Response(text="<html>502 Bad Gateway</html>", content_type="text/html")
        if "wrongshape" in words:
            return web.json_response({"hello": "there"})
        if "fail500" in words:
            return web.json_response({"error": {"message": "model not found"}}, status=500)
        return web.json_response({"choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "<think>let me see</think>\n{\"name\":\"beach\",\"objects\":[]}"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 9, "total_tokens": 21}})
    finally:
        SEEN["running"] -= 1


async def up_ollama_version(request):
    return web.json_response({"version": "0.40.23"})


async def up_ollama_chat(request):
    body = await request.json()
    SEEN["ollama"].append(body)
    if "think" in body and body["model"] == "plain-model":      # an Ollama model without thinking refuses the field
        return web.json_response({"error": '"plain-model" does not support thinking'}, status=400)
    return web.json_response({"model": body["model"], "message": {"role": "assistant", "content": "{\"name\":\"city\",\"objects\":[]}"},
                              "done": True, "done_reason": "stop", "prompt_eval_count": 40, "eval_count": 20,
                              "prompt_eval_duration": 50_000_000, "eval_duration": 250_000_000, "load_duration": 5_000_000})


async def start_upstreams():
    runners = []
    a = web.Application(); a.router.add_post("/v1/chat/completions", up_openai)
    b = web.Application(); b.router.add_get("/api/version", up_ollama_version); b.router.add_post("/api/chat", up_ollama_chat)
    for app, port in ((a, 8786), (b, 8787)):
        r = web.AppRunner(app); await r.setup(); await web.TCPSite(r, "127.0.0.1", port).start(); runners.append(r)
    return runners


# ---- the stream servers
def start_server(port, tmp, *extra):
    log = open(Path(tmp) / f"server{port}.log", "w")
    cmd = [sys.executable, "-m", "cosmos_stream.server", "--engine", "mock", "--model", ARGS.model, "--taehv", ARGS.taehv,
           "--port", str(port), "--no-llm-warm", *extra]
    return subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log


async def wait_up(http, port, seconds=90):
    t0 = time.time()
    while time.time() - t0 < seconds:
        try:
            async with http.get(f"http://127.0.0.1:{port}/health") as r:
                if r.status == 200:
                    return await r.json()
        except aiohttp.ClientError:
            await asyncio.sleep(0.3)
    return None


def make_tiny_model(folder):
    """A random two-layer GPT-2 with a word-level tokenizer and a chat template: enough to run the local code path."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    words = ["<unk>", "<eos>", "<think>", "</think>", "<|user|>", "<|assistant|>", "<|system|>"] + \
            "make this a city beach scene of the with box sphere red blue { } [ ] : , name objects".split()
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<eos>",
                                  additional_special_tokens=["<think>", "</think>", "<|user|>", "<|assistant|>", "<|system|>"])
    tok.chat_template = "{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}<|assistant|> {% endif %}"
    tok.save_pretrained(folder)
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(words), n_positions=128, n_embd=32, n_layer=2, n_head=2, bos_token_id=1, eos_token_id=1)).save_pretrained(folder)


def chat_body(words, **kw):
    return {"model": "whatever-the-page-says", "messages": [{"role": "system", "content": "Answer with JSON only."},
                                                             {"role": "user", "content": words}], "temperature": 0.2, "max_tokens": 300,
            "stream": False, **kw}


async def post(http, port, body, headers=None, raw=None):
    kw = {"data": raw} if raw is not None else {"json": body}
    async with http.post(f"http://127.0.0.1:{port}/llm/v1/chat/completions", headers=headers or {}, **kw) as r:
        text = await r.text()
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        return r.status, data, dict(r.headers)


async def main(tmp):
    # ---- pure functions first
    check("strip_think removes think blocks", L.strip_think("<think>a\nb</think>\n{\"x\":1}") == "{\"x\":1}")
    check("strip_think removes a block that lost its opening tag", L.strip_think("so the answer</think>{\"x\":1}") == "{\"x\":1}")
    check("strip_think removes Gemma channel spans", L.strip_think("<|channel>thought\nhm<channel|>{\"x\":1}") == "{\"x\":1}")
    check("strip_think leaves plain text alone", L.strip_think(" {\"a\": \"<b>\"} ") == "{\"a\": \"<b>\"}")
    c = L.clean_request({"model": "m", "messages": [{"role": "user", "content": "hi", "name": "x"}], "temperature": 9, "max_tokens": 99999,
                         "stream": True, "tools": [1], "top_p": 0.5, "stop": "}", "response_format": {"type": "json_object"}, "n": 4}, 900)
    check("clean_request keeps only the agreed fields, clamped",
          c == {"messages": [{"role": "user", "content": "hi"}], "model": "m", "temperature": 2.0, "top_p": 0.5, "max_tokens": 900, "stop": ["}"],
                "response_format": {"type": "json_object"}, "stream": True}, str(c))
    c = L.clean_request({"messages": [{"role": "user", "content": "hi"}], "stream": "yes", "top_k": 1, "grammar": "root ::= \"a\"", "seed": 3}, 900)
    check("clean_request: top_k and a grammar are kept, stream only when it is true", c == {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 900,
          "top_k": 1, "grammar": "root ::= \"a\""}, str(c))
    for bad in ({}, {"messages": []}, {"messages": [{"role": "tool", "content": "x"}]}, {"messages": [{"role": "user", "content": [1]}]}, [1]):
        try:
            L.clean_request(bad, 900); ok = False
        except L.LLMError as e:
            ok = e.status == 400
        check(f"clean_request refuses {json.dumps(bad)[:40]}", ok)

    c = L.clean_request({"messages": [{"role": "user", "content": "hi"}], "max_tokens": float("inf")}, 900)
    check("clean_request: an infinite max_tokens becomes the cap", c["max_tokens"] == 900, str(c))
    px = L.ProxyLLM("https://user:secret@llm.example:8443/v1?key=abc", "m")
    check("proxy: the address that is printed has no password and no query", px.shown == "https://llm.example:8443/v1", px.shown)

    Path(tmp, "token").write_text(TOKEN + "\n"); Path(tmp, "key").write_text(KEY + "\n")
    tiny = Path(tmp, "tiny_lm"); make_tiny_model(tiny)
    ups = await start_upstreams()
    procs = [start_server(8784, tmp, "--llm-url", "http://127.0.0.1:8786/v1", "--llm-model", "test-model", "--llm-key-file", str(Path(tmp, "key")),
                          "--llm-timeout", "5", "--llm-max-tokens", "200"),
             start_server(8785, tmp, "--llm-url", "http://127.0.0.1:8786/v1", "--llm-model", "test-model", "--token-file", str(Path(tmp, "token"))),
             start_server(8788, tmp, "--llm-url", "http://127.0.0.1:8787", "--llm-extra", '{"keep_alive": 60}'),
             start_server(8789, tmp, "--llm-model", str(tiny), "--llm-max-tokens", "24"),
             start_server(8783, tmp)]
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as http:
            healths = [await wait_up(http, p) for p in (8784, 8785, 8788, 8789, 8783)]
            check("all five servers started", all(healths), str(healths))
            if not all(healths):
                return

            # ---- hello info and /health
            check("/health reports the proxy model", healths[0].get("llm") == {"model": "test-model", "kind": "proxy", "state": "ready", "max_tokens": 200},
                  str(healths[0]))
            check("/health: llm is null without the options", "llm" in healths[4] and healths[4]["llm"] is None, str(healths[4]))
            check("/health: default Ollama tag when --llm-model is left out", healths[2]["llm"]["model"] == L.DEFAULTS["ollama_model"], str(healths[2]))
            check("/health: local model starts idle (lazy load)", healths[3]["llm"]["kind"] == "local" and healths[3]["llm"]["state"] == "idle", str(healths[3]))
            async with http.ws_connect("http://127.0.0.1:8784/ws") as ws:
                await ws.send_json({"type": "hello"})
                hello = json.loads((await ws.receive()).data)
            check("hello info carries llm", hello.get("info", {}).get("llm", {}).get("kind") == "proxy", str(hello)[:300])
            await asyncio.sleep(0.5)
            s, d, _ = await post(http, 8783, chat_body("hi"))
            check("no model: the route says so with 404", s == 404 and d["error"]["code"] == "no_llm", f"{s} {d}")

            # ---- happy path, OpenAI dialect
            s, d, h = await post(http, 8784, chat_body("make this a beach", top_p=0.9, tools=[{"x": 1}], top_k=5, grammar="root ::= \"a\"", user="me"))
            sent = SEEN["openai"][-1] if SEEN["openai"] else {}
            check("happy path: 200 and the answer without the think block",
                  s == 200 and d["choices"][0]["message"]["content"] == "{\"name\":\"beach\",\"objects\":[]}", f"{s} {d}")
            check("happy path: usage and timing", s == 200 and d["usage"] == {"prompt_tokens": 12, "completion_tokens": 9, "total_tokens": 21} and
                  d["timing"]["model"] == "test-model" and d["timing"]["total_ms"] > 0 and d["timing"]["output_tokens"] == 9, str(d))
            b = sent.get("body", {})
            check("upstream got only the agreed fields, the server's model, stream false (top_k and grammar are not for a plain OpenAI server)",
                  set(b) == {"model", "messages", "temperature", "max_tokens", "top_p", "stream"} and b["model"] == "test-model" and b["stream"] is False, str(b))
            check("max_tokens is capped by --llm-max-tokens", b.get("max_tokens") == 200, str(b.get("max_tokens")))
            check("upstream got the key as a Bearer header", sent.get("auth") == f"Bearer {KEY}")
            async with http.get("http://127.0.0.1:8784/llm/v1/models") as r:
                m = await r.json()
            check("GET /llm/v1/models lists the model", r.status == 200 and m["data"][0]["id"] == "test-model", str(m))

            # ---- the origin rule
            s, d, h = await post(http, 8784, chat_body("hi"), {"Origin": PAGE})
            check("allowed origin: 200 with CORS headers", s == 200 and h.get("Access-Control-Allow-Origin") == PAGE, f"{s} {h}")
            s, d, h = await post(http, 8784, chat_body("hi"), {"Origin": "http://127.0.0.1:8784"})
            check("the server's own page: 200", s == 200, f"{s} {d}")
            n = len(SEEN["openai"])
            s, d, h = await post(http, 8784, chat_body("hi"), {"Origin": "https://evil.example"})
            check("foreign origin: 403, no CORS header, nothing forwarded",
                  s == 403 and "Access-Control-Allow-Origin" not in h and len(SEEN["openai"]) == n, f"{s} {h}")
            s, d, h = await post(http, 8784, chat_body("hi"), {"Origin": "http://evil.example:8784", "Host": "evil.example:8784"})
            check("DNS rebinding (Origin and Host both the attacker's name, no token): 403", s == 403 and len(SEEN["openai"]) == n, f"{s} {d}")
            async with http.get("http://127.0.0.1:8784/llm/v1/models", headers={"Origin": "https://evil.example"}) as r:
                check("foreign origin on /models: 403", r.status == 403, str(r.status))
            async with http.options("http://127.0.0.1:8784/llm/v1/chat/completions", headers={
                    "Origin": PAGE, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization,content-type",
                    "Access-Control-Request-Private-Network": "true"}) as r:
                allow = r.headers.get("Access-Control-Allow-Headers", "").lower()
                check("preflight from the public page: allowed, with Authorization and Content-Type",
                      r.status == 200 and r.headers.get("Access-Control-Allow-Origin") == PAGE and "authorization" in allow and "content-type" in allow
                      and "POST" in r.headers.get("Access-Control-Allow-Methods", "") and r.headers.get("Access-Control-Allow-Private-Network") == "true",
                      str(dict(r.headers)))
            async with http.options("http://127.0.0.1:8784/llm/v1/chat/completions", headers={
                    "Origin": "https://evil.example", "Access-Control-Request-Method": "POST"}) as r:
                check("preflight from a foreign page: no CORS headers", "Access-Control-Allow-Origin" not in r.headers, str(dict(r.headers)))

            # ---- the token (server on 8785 has one)
            n = len(SEEN["openai"])
            s, d, h = await post(http, 8785, chat_body("hi"))
            check("token server, no header: 401", s == 401 and d["error"]["code"] == "token", f"{s} {d}")
            s, d, h = await post(http, 8785, chat_body("hi"), {"Authorization": "Bearer wrong-token"})
            check("token server, wrong token: 401", s == 401, f"{s} {d}")
            s, d, h = await post(http, 8785, chat_body("hi"), {"Authorization": "Bearer " + TOKEN[:-1]})
            check("token server, token cut short: 401", s == 401, f"{s} {d}")
            s, d, h = await post(http, 8785, chat_body("hi"), {"Authorization": TOKEN})
            check("token server, token without 'Bearer': 401", s == 401, f"{s} {d}")
            async with http.post(f"http://127.0.0.1:8785/llm/v1/chat/completions?token={TOKEN}", json=chat_body("hi")) as r:
                check("token server, token in the address: 401", r.status == 401, str(r.status))
            s, d, h = await post(http, 8785, chat_body("hi"), {"Origin": PAGE})
            check("token server, wrong token from the page: 401 that the page can read (CORS)",
                  s == 401 and h.get("Access-Control-Allow-Origin") == PAGE, f"{s} {h}")
            check("nothing was forwarded without the token", len(SEEN["openai"]) == n)
            async with http.get("http://127.0.0.1:8785/llm/v1/models") as r:
                check("token server, /models without the token: 401", r.status == 401, str(r.status))
            s, d, h = await post(http, 8785, chat_body("hi"), {"Authorization": "Bearer " + TOKEN, "Origin": PAGE})
            check("token server, right token: 200", s == 200 and d["choices"][0]["message"]["content"].startswith("{"), f"{s} {d}")
            check("the upstream never sees the server's token", SEEN["openai"][-1]["auth"] is None and TOKEN not in json.dumps(SEEN["openai"][-1]["body"]))
            s, d, h = await post(http, 8785, chat_body("hi"), {"Authorization": "Bearer " + TOKEN, "Origin": "https://evil.example"})
            check("token server, right token but foreign origin: 403", s == 403, f"{s} {d}")

            # ---- the body cap and bad bodies
            n = len(SEEN["openai"])
            s, d, h = await post(http, 8784, chat_body("x" * 70_000))
            check("body over 64 KB: 413, nothing forwarded", s == 413 and len(SEEN["openai"]) == n, f"{s} {d}")

            async def drip():           # no Content-Length: chunked
                for _ in range(70):
                    yield b"y" * 1024
            s, d, h = await post(http, 8784, None, raw=drip())
            check("chunked body over 64 KB: 413", s == 413, f"{s} {d}")
            s, d, h = await post(http, 8784, chat_body("x" * 60_000))
            check("body just under 64 KB: 200", s == 200, f"{s} {d}")
            s, d, h = await post(http, 8784, None, raw=b"not json")
            check("body that is not JSON: 400", s == 400, f"{s} {d}")
            s, d, h = await post(http, 8784, {"messages": "hi"})
            check("body without messages: 400", s == 400, f"{s} {d}")

            # ---- upstream trouble
            s, d, h = await post(http, 8784, chat_body("garbage"))
            check("upstream returns non-JSON: 502 in plain words", s == 502 and d["error"]["code"] == "upstream_bad_answer", f"{s} {d}")
            s, d, h = await post(http, 8784, chat_body("wrongshape"))
            check("upstream returns other JSON: 502", s == 502 and d["error"]["code"] == "upstream_bad_answer", f"{s} {d}")
            s, d, h = await post(http, 8784, chat_body("fail500"))
            check("upstream HTTP 500: 502 with its reason", s == 502 and "model not found" in d["error"]["message"], f"{s} {d}")
            t0 = time.time()
            s, d, h = await post(http, 8784, chat_body("hang"))
            took = time.time() - t0
            check("upstream hangs: 504 after the timeout (5 s in this test)", s == 504 and 4.5 < took < 9, f"{s} {d} {took:.1f}s")
            s, d, h = await post(http, 8784, chat_body("hi"))
            check("after a timeout the next request works", s == 200, f"{s} {d}")

            # ---- one at a time
            SEEN["most"] = 0
            first = asyncio.create_task(post(http, 8784, chat_body("slow one")))
            await asyncio.sleep(0.6)
            s2, d2, h2 = await post(http, 8784, chat_body("second"), {"Origin": PAGE})
            s1, d1, _ = await first
            check("a second request while one runs: 429 in plain words, readable by the page",
                  s2 == 429 and d2["error"]["code"] == "busy" and "busy" in d2["error"]["message"] and h2.get("Access-Control-Allow-Origin") == PAGE, f"{s2} {d2}")
            check("the first request still finishes", s1 == 200, f"{s1} {d1}")
            check("the upstream never had two at once", SEEN["most"] == 1, str(SEEN["most"]))
            s, d, h = await post(http, 8784, chat_body("hi"))
            check("after it the door is open again", s == 200, f"{s}")

            # ---- a request the page gave up on is stopped, and the next one is not told "busy"
            gone = asyncio.create_task(post(http, 8784, chat_body("slow and then dropped")))
            await asyncio.sleep(0.8)
            gone.cancel()
            await asyncio.gather(gone, return_exceptions=True)
            await asyncio.sleep(0.8)
            s, d, h = await post(http, 8784, chat_body("the next one"))
            check("a dropped request frees the door within a second", s == 200, f"{s} {d}")
            s, d, h = await post(http, 8784, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1e999}, raw=b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":1e999}')
            check("max_tokens 1e999: 200, not a server error", s == 200, f"{s} {d}")

            # ---- the stream keeps running while a slow request is in flight
            clip = ROOT / "bench" / "clips" / "webcam_person.mp4"
            if clip.exists():
                slow = asyncio.create_task(post(http, 8784, chat_body("slow please")))
                await asyncio.sleep(0.2)
                t0 = time.time()
                p = await asyncio.create_subprocess_exec(sys.executable, str(ROOT / "bench" / "ws_client.py"), "--url", "ws://127.0.0.1:8784/ws",
                                                         "--video", str(clip), "--frames", "25", stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=ROOT)
                # While both run, /health must answer quickly: the event loop is not held by either.
                lat = []
                while not slow.done():
                    t = time.time()
                    async with http.get("http://127.0.0.1:8784/health") as r:
                        await r.read()
                    lat.append(time.time() - t); await asyncio.sleep(0.1)
                out, err = await p.communicate()
                ws_took = time.time() - t0
                ss, sd, _ = await slow
                try:
                    r = json.loads(out.decode().strip().splitlines()[-1])
                except (ValueError, IndexError):
                    r = {"errors": [err.decode()[-400:]]}
                check("stream during a slow LLM request: frames came back, no errors",
                      r.get("frames_back", 0) >= 20 and not r.get("errors"), str(r))
                check("the slow LLM request finished too", ss == 200, f"{ss} {sd}")
                check("the event loop stayed free (worst /health under 0.5 s)", bool(lat) and max(lat) < 0.5, f"{max(lat) if lat else None}")
                print(f"     stream: {r.get('frames_back')} frames, {r.get('fps_end_to_end')} fps end to end in {ws_took:.1f}s; "
                      f"/health asked {len(lat)} times, worst {max(lat) * 1000:.0f} ms")
            else:
                check("stream during a slow LLM request (bench/clips/webcam_person.mp4 is missing)", False)

            # ---- Ollama dialect (8788 -> 8787)
            s, d, h = await post(http, 8788, chat_body("make this a city", response_format={"type": "json_object"}, stop=["\n\n"]))
            b = SEEN["ollama"][-1] if SEEN["ollama"] else {}
            check("ollama: answer in the OpenAI shape", s == 200 and d["choices"][0]["message"]["content"] == "{\"name\":\"city\",\"objects\":[]}" and
                  d["usage"] == {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60}, f"{s} {d}")
            check("ollama: timing split and tokens per second", s == 200 and d["timing"]["prompt_ms"] == 50.0 and d["timing"]["output_ms"] == 250.0 and
                  d["timing"]["load_ms"] == 5.0 and d["timing"]["tokens_per_s"] == 80.0, str(d.get("timing") if d else d))
            check("ollama: native request with thinking off, the owner's settings",
                  b.get("think") is False and b.get("stream") is False and b.get("model") == L.DEFAULTS["ollama_model"] and b.get("format") == "json" and
                  b.get("options") == {"num_ctx": 8192, "temperature": 0.2, "num_predict": 300, "stop": ["\n\n"]}, str(b))
            check("ollama: --llm-extra is merged in", b.get("keep_alive") == 60, str(b.get("keep_alive")))

            # ---- local mode with a tiny random model (8789)
            t0 = time.time()
            s, d, h = await post(http, 8789, chat_body("make this a city", temperature=0))
            check("local: the first request starts the load and is told so at once (503 loading)",
                  s == 503 and d["error"]["code"] == "loading" and time.time() - t0 < 2, f"{s} {d} {time.time() - t0:.1f}s")
            while s == 503 and d["error"]["code"] == "loading" and time.time() - t0 < 90:
                await asyncio.sleep(0.5)
                s, d, h = await post(http, 8789, chat_body("make this a city", temperature=0))
            check("local: once loaded the model and answers", s == 200 and isinstance(d["choices"][0]["message"]["content"], str), f"{s} {d}")
            if s == 200:
                tm, text = d["timing"], d["choices"][0]["message"]["content"]
                check("local: usage and timing", d["usage"]["prompt_tokens"] > 5 and 1 <= d["usage"]["completion_tokens"] <= 24 and tm["load_ms"] > 0 and
                      tm["output_ms"] > 0 and tm["tokens_per_s"] and d["model"] == str(tiny), str(d))
                check("local: no special tokens or think tags in the answer", not any(t in text for t in ("<eos>", "<think>", "</think>", "<|assistant|>")), text)
                print(f"     local tiny model: {d['usage']} in {time.time() - t0:.1f}s, answer {text[:60]!r}")
            s, d2, h = await post(http, 8789, chat_body("make this a city", temperature=0))
            check("local: same request, same answer at temperature 0", s == 200 and d and d2["choices"][0]["message"]["content"] == d["choices"][0]["message"]["content"])
            s, d3, h = await post(http, 8789, chat_body("make this a beach scene", temperature=0.8, max_tokens=5))
            check("local: sampling and a short max_tokens", s == 200 and d3["usage"]["completion_tokens"] <= 5, f"{s} {d3}")
            s, d4, h = await post(http, 8789, chat_body("make this a city", temperature=0, stop=["zzz"]) | {"messages": [{"role": "user", "content": "box sphere"}]})
            print(f"     local answers: {[x['choices'][0]['message']['content'] for x in (d3, d4) if x and 'choices' in x]}")
            # the same answer, streamed: transformers hands out the text while the model writes
            async with http.post("http://127.0.0.1:8789/llm/v1/chat/completions", json=chat_body("make this a city", temperature=0, stream=True)) as r:
                ctype, body = r.headers.get("Content-Type", ""), (await r.read()).decode()
            ev = [json.loads(l[5:]) for l in body.splitlines() if l.startswith("data:") and l[5:].strip() != "[DONE]"]
            streamed = "".join(e["choices"][0]["delta"].get("content", "") for e in ev if e.get("choices"))
            check("local, streamed: server-sent events whose pieces add up to the same answer",
                  "event-stream" in ctype and d and streamed == d["choices"][0]["message"]["content"] and body.rstrip().endswith("data: [DONE]") and
                  ev[-1].get("usage", {}).get("completion_tokens", 0) >= 1 and ev[-1]["timing"]["output_tokens"] >= 1, f"{ctype} {streamed!r} {body[-300:]}")
            a, b2 = await asyncio.gather(post(http, 8789, chat_body("a city")), post(http, 8789, chat_body("a beach")))
            check("local: two at once, one answers and one gets 429", sorted((a[0], b2[0])) == [200, 429], f"{a[0]} {b2[0]}")
            async with http.get("http://127.0.0.1:8789/health") as r:
                check("local: /health says ready after the first use", (await r.json())["llm"]["state"] == "ready")
    finally:
        for p, log in procs:
            p.terminate()
        for p, log in procs:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait()
            log.close()
        for r in ups:
            await r.cleanup()
        logs = "".join(Path(tmp, f"server{port}.log").read_text() for port in (8784, 8785, 8788, 8789, 8783))
        check("the logs hold neither the token nor the upstream key", TOKEN not in logs and KEY not in logs)
        check("the logs hold one line per request", "llm test-model: HTTP 200" in logs and "HTTP 504" in logs and "HTTP 499" in logs, logs[-600:])
        if FAILS:
            print("---- server logs (tail)\n" + logs[-3000:])

    # ---- the canned model, in process
    fake = L.FakeLLM()
    r = await fake.chat(L.clean_request({"messages": [{"role": "user", "content": "Scene now: {\"name\":\"city\"}\n\nRequest: make it a beach"}]}, 900))
    spec = json.loads(r["choices"][0]["message"]["content"])
    check("fake model: picks the scene by the request, not by the old scene", spec["name"] == "beach" and isinstance(spec["objects"], list), str(spec)[:200])


with tempfile.TemporaryDirectory() as tmp:
    asyncio.run(main(tmp))
print(f"\n{'FAILED: ' + str(len(FAILS)) if FAILS else 'all passed'}")
sys.exit(1 if FAILS else 0)
