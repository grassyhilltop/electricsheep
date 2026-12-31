"""A pretend language-model server that streams, for tests. No model: it answers from a few keywords, one small piece
of text at a time at a set rate, the way a real server's tokens arrive.

    python tests/fake_llm_upstream.py --port 8756 --dialect llamacpp --rate 50 [--first-ms 150] [--log seen.jsonl]

--dialect openai     POST /v1/chat/completions; with "stream": true it sends server-sent events
          llamacpp   the same, plus GET /props and a "timings" object in the answer, as llama.cpp's llama-server
          ollama     GET /api/version and POST /api/chat; with "stream": true it sends one JSON object a line
--rate     pieces of text a second (a piece is about one token: 4 letters)
--first-ms the wait before the first piece (reading the prompt)
--log      one JSON line per request: what was sent, and how it ended ("done", "dropped": the caller went away)

What it answers: for the scene agent's edit prompt, a few edit lines picked by words in the request; otherwise one
small JSON scene. Words in the request that change its behaviour, for tests:
  think      a reasoning block comes first        breakmid   the connection is cut after a few pieces
  fail500    HTTP 500 before anything             nostream   one JSON body although a stream was asked for
  slowly     two pieces a second                  errmid     an error object in the middle of the stream
It listens on 127.0.0.1 only and prints nothing but its address.
"""
import argparse, asyncio, json, time

from aiohttp import web

EDITS = (("night", "set sky night"), ("sunset", "set sky sunset"), ("fog", "set fog 0.4"), ("palm", "add palm x3 near box.1"), ("tree", "add tree x5"),
         ("house", "add house name cabin near box.1"), ("tower", "add tower at 6 0 -4"), ("bigger", "scale all 1.3"), ("smaller", "scale all 0.7"),
         ("remove", "remove sphere.1"), ("red", "recolor all red"), ("closer", "cam orbit r=12 h=4"), ("spin", "anim box.1 spin 1"), ("nonsense", "explode everything now"))
SCENE = {"name": "blocks", "caption": "two shapes on a plain floor", "sky": "#30344f", "ground": {"color": "#808a80", "kind": "flat"},
         "objects": [{"shape": "box", "color": "#d05050", "pos": [-2, 0, 0], "size": 2}, {"shape": "sphere", "color": "#5080d0", "pos": [2, 0, 0], "size": 2}]}


def answer_for(messages) -> str:
    system = next((m["content"] for m in messages if m.get("role") == "system"), "")
    user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    ask = user.lower().rsplit("request:", 1)[-1]
    if system.startswith("You change a small 3D scene with short edit lines"):
        lines = [line for word, line in EDITS if word in ask] or ["set fog 0.2"]
        text = "\n".join(lines + ["caption " + " ".join(ask.split())[:80]])
    elif system.startswith("You write a small 3D scene as JavaScript"):
        text = "// a red box on grass\nK.sky('day'); K.ground('grass');\nconst crate = K.box({size: 2, color: 'red'});\nK.scatter(5, 'tree', {area: 30, clear: 6});\nK.cam.orbit({r: 16, h: 5});"
    else:
        text = json.dumps(SCENE, separators=(",", ":"))
    return ("<think>the user wants a change\nlet me write it</think>\n" if "think" in ask else "") + text


def pieces_of(text: str):
    return [text[i:i + 4] for i in range(0, len(text), 4)]


def build(args):
    seen = []

    def log(entry):
        seen.append(entry)
        if args.log:
            with open(args.log, "a") as f:
                f.write(json.dumps(entry) + "\n")

    def timings(n_prompt, n_out, t_first, t_all, cached):
        out_ms = max(1e-3, (t_all - t_first) * 1000)
        return {"cache_n": cached, "prompt_n": n_prompt - cached, "prompt_ms": round(t_first * 1000, 2), "predicted_n": n_out,
                "predicted_ms": round(out_ms, 2), "predicted_per_second": round(n_out / (out_ms / 1000), 2)}

    state = {"last_system": None}

    async def chat(request):
        body = await request.json()
        ollama = args.dialect == "ollama"
        msgs = body.get("messages") or []
        ask = (msgs[-1].get("content") if msgs else "").lower().rsplit("request:", 1)[-1]
        entry = {"path": request.path, "body": body, "auth": request.headers.get("Authorization"), "end": "open", "t": time.time()}
        log(entry)
        if "think" in body and ollama and body.get("model") == "plain-model":
            entry["end"] = "refused"
            return web.json_response({"error": '"plain-model" does not support thinking'}, status=400)
        if "fail500" in ask:
            entry["end"] = "500"
            return web.json_response({"error": {"message": "model not found"}}, status=500)
        text = answer_for(msgs)
        parts = pieces_of(text)
        rate = 2.0 if "slowly" in ask else args.rate
        system = next((m["content"] for m in msgs if m.get("role") == "system"), "")
        n_prompt = sum(len(m.get("content", "")) for m in msgs) // 4
        cached = len(system) // 4 if system and system == state["last_system"] and body.get("cache_prompt", True) else 0     # as a prefix cache would
        state["last_system"] = system
        t0 = time.perf_counter()
        stream = bool(body.get("stream")) and "nostream" not in ask
        if not stream:
            await asyncio.sleep(args.first_ms / 1000 + len(parts) / rate)
            entry["end"] = "done"
            if ollama:
                return web.json_response({"model": body.get("model"), "message": {"role": "assistant", "content": text}, "done": True, "done_reason": "stop",
                                          "prompt_eval_count": n_prompt, "eval_count": len(parts), "prompt_eval_duration": int(args.first_ms * 1e6),
                                          "eval_duration": int(len(parts) / rate * 1e9), "load_duration": 5_000_000})
            out = {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                   "usage": {"prompt_tokens": n_prompt, "completion_tokens": len(parts), "total_tokens": n_prompt + len(parts)}}
            if args.dialect == "llamacpp":
                out["timings"] = timings(n_prompt, len(parts), args.first_ms / 1000, time.perf_counter() - t0, cached)
            return web.json_response(out)
        resp = web.StreamResponse(headers={"Content-Type": "application/x-ndjson" if ollama else "text/event-stream", "Access-Control-Allow-Origin": "*"})
        await resp.prepare(request)

        async def put(obj):
            await resp.write((json.dumps(obj) + "\n").encode() if ollama else b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n")

        try:
            await asyncio.sleep(args.first_ms / 1000)
            t_first = time.perf_counter() - t0
            for i, p in enumerate(parts):
                if "breakmid" in ask and i == 6:
                    entry["end"] = "cut"
                    request.transport.abort()               # the connection dies in the middle of the answer
                    return resp
                if "errmid" in ask and i == 6:
                    await put({"error": {"message": "the context is full"}})
                    entry["end"] = "error"
                    return resp
                await asyncio.sleep(1 / rate)
                await put({"model": body.get("model"), "message": {"role": "assistant", "content": p}, "done": False} if ollama else
                          {"choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]})
            t_all = time.perf_counter() - t0
            if ollama:
                await put({"model": body.get("model"), "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
                           "prompt_eval_count": n_prompt, "eval_count": len(parts), "prompt_eval_duration": int(t_first * 1e9),
                           "eval_duration": int((t_all - t_first) * 1e9), "load_duration": 5_000_000})
            else:
                last = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                if args.dialect == "llamacpp":
                    last["timings"] = timings(n_prompt, len(parts), t_first, t_all, cached)
                await put(last)
                if (body.get("stream_options") or {}).get("include_usage"):
                    await put({"choices": [], "usage": {"prompt_tokens": n_prompt, "completion_tokens": len(parts), "total_tokens": n_prompt + len(parts)}})
                await put(b"[DONE]")
            entry["end"] = "done"
        except (ConnectionResetError, ConnectionError, asyncio.CancelledError):
            entry["end"] = "dropped"                        # the caller went away: a real server stops writing here
            if args.log:
                with open(args.log, "a") as f:
                    f.write(json.dumps({"dropped": True, "t": time.time()}) + "\n")
            raise
        return resp

    async def version(request):
        return web.json_response({"version": "0.40.23"})

    async def props(request):
        return web.json_response({"default_generation_settings": {"n_ctx": 8192}, "total_slots": 1, "build_info": "b12110-fake"})

    async def models(request):
        return web.json_response({"object": "list", "data": [{"id": "fake-stream", "object": "model"}]})

    async def seen_route(request):
        return web.json_response([{k: v for k, v in e.items()} for e in seen])

    app = web.Application()
    app["seen"] = seen
    if args.dialect == "ollama":
        app.router.add_get("/api/version", version); app.router.add_post("/api/chat", chat)
    else:
        app.router.add_post("/v1/chat/completions", chat); app.router.add_get("/v1/models", models)
        if args.dialect == "llamacpp":
            app.router.add_get("/props", props)
    app.router.add_get("/_seen", seen_route)

    @web.middleware
    async def cors(request, handler):           # so a page can talk to it directly in a test
        if request.method == "OPTIONS":
            resp = web.Response()
        else:
            resp = await handler(request)
        if not resp.prepared:
            resp.headers["Access-Control-Allow-Origin"] = "*"; resp.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
        return resp
    app.middlewares.append(cors)
    return app


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8756)
    ap.add_argument("--dialect", default="llamacpp", choices=("openai", "llamacpp", "ollama"))
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--first-ms", type=float, default=100.0)
    ap.add_argument("--log", default="")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse()
    print(f"pretend language model ({a.dialect}, {a.rate:g} pieces a second) at http://127.0.0.1:{a.port}", flush=True)
    web.run_app(build(a), host="127.0.0.1", port=a.port, print=None, handler_cancellation=True)
