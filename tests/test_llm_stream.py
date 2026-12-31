"""Streamed answers through the language-model door (cosmos_stream/llm.py), without a GPU or a real model.

    python tests/test_llm_stream.py

Starts, on this computer only: two pretend model servers that send their answer piece by piece at a set rate
(tests/fake_llm_upstream.py: one like llama.cpp's llama-server on port 8756, one like Ollama on 8757), and the stream
server with the mock engine twice (8755 forwarding to the first, with a token and a 6 s limit; 8758 forwarding to the
second, with the warm-up request left on). Everything it starts it stops.

What it checks: pieces are passed on as they come and not held back, the token and origin rules, one request at a
time, the time limit, a page that goes away, errors before and in the middle of an answer, reasoning blocks cut out of
a stream, what each kind of server is sent (prompt cache, slot, thinking off, top_k, grammar), and the timing that
comes back. Not covered: a real llama-server, a real Ollama, a tunnel between the page and the server.
"""
import asyncio, json, subprocess, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cosmos_stream import llm as L

FAILS = []
TOKEN = "stream-token-51c2"
PAGE = "https://grassyhilltop.github.io"
EDIT_SYSTEM = "You change a small 3D scene with short edit lines. Answer with edit lines only."


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"   {detail}" if detail and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def spawn(tmp, name, *cmd):
    log = open(Path(tmp) / f"{name}.log", "w")
    return subprocess.Popen([sys.executable, *cmd], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log


async def wait_up(http, url, seconds=90):
    t0 = time.time()
    while time.time() - t0 < seconds:
        try:
            async with http.get(url) as r:
                if r.status == 200:
                    return await r.json()
        except aiohttp.ClientError:
            await asyncio.sleep(0.3)
    return None


def body_for(words, system=EDIT_SYSTEM, **kw):
    return {"model": "page-says", "messages": [{"role": "system", "content": system}, {"role": "user", "content": "Scene:\nbox.1 box at 0 0 0\nRequest: " + words}],
            "temperature": 0, "max_tokens": 200, "stream": True, **kw}


async def stream(http, port, body, headers=None, stop_after=None):
    """One streamed request. Returns (status, content type, events with their arrival times, other headers, raw JSON if not a stream)."""
    t0 = time.perf_counter()
    events, buf = [], b""
    async with http.post(f"http://127.0.0.1:{port}/llm/v1/chat/completions", json=body, headers=headers or {}) as r:
        ctype = r.headers.get("Content-Type", "")
        if "event-stream" not in ctype:
            text = await r.text()
            try:
                return r.status, ctype, [], dict(r.headers), json.loads(text)
            except ValueError:
                return r.status, ctype, [], dict(r.headers), None
        async for chunk in r.content.iter_any():
            buf += chunk
            while b"\n\n" in buf:
                one, buf = buf.split(b"\n\n", 1)
                data = one.decode()[5:].strip() if one.startswith(b"data:") else ""
                events.append((time.perf_counter() - t0, data if data == "[DONE]" else json.loads(data)))
                if stop_after and len(events) >= stop_after:
                    return r.status, ctype, events, dict(r.headers), None       # leaving the block closes the connection
        return r.status, ctype, events, dict(r.headers), None


def text_of(events):
    return "".join(e["choices"][0]["delta"].get("content", "") for _, e in events if isinstance(e, dict) and e.get("choices"))


async def seen(http, port):
    async with http.get(f"http://127.0.0.1:{port}/_seen") as r:
        return await r.json()


async def main(tmp):
    # ---- pure pieces
    f = L.ThinkFilter()
    out = [f.feed(x) for x in ["  <th", "ink>hm\nhm", "</think>\n set", " fog <", "0.3\n"]] + [f.feed("", last=True)]
    check("ThinkFilter: a reasoning block split over pieces never comes out, and a lone < does", out == ["", "", "set", " fog ", "<0.3\n", ""] and f.text == "set fog <0.3", str(out))
    f = L.ThinkFilter()
    check("ThinkFilter: plain text passes at once", [f.feed("set "), f.feed("sky")] == ["set ", "sky"])

    loc = L.LocalLLM("stub", "cpu"); loc.tok = SimpleNamespace(all_special_tokens=["<pad>", "<eos>", "<think>"])

    async def stub_chat(req, on_text=None):
        for p in ["<think>plan", "</think>", "set <pad>fog ", "0.3\ncaption ", "mist<e", "os> junk after"]:
            on_text(p); await asyncio.sleep(0.01)
        return L.openai_answer("stub", "set fog 0.3\ncaption mist", "stop", 5, 9, L.make_timing("stub", 5, 9, 1.0, 50.0, 0.0, 51.0))
    loc.chat = stub_chat
    got = [x async for x in loc.chat_stream({"messages": [], "max_tokens": 20})]
    check("local model, streamed: no reasoning, no special tokens, nothing after the end mark, pieces add up",
          "".join(v for k, v in got if k == "delta") == "set fog 0.3\ncaption mist" and got[-1][0] == "end" and len(got) >= 4, str(got)[:300])

    fake = L.FakeLLM(rate=200)
    got = [x async for x in fake.chat_stream(L.clean_request(body_for("more trees at night"), 900))]
    check("canned model, streamed: edit lines for the edit prompt", "".join(v for k, v in got if k == "delta") == "set sky night\nadd tree x3\ncaption more trees at night"
          and got[-1][1]["timing"]["first_token_ms"] > 0, str(got)[-300:])

    Path(tmp, "token").write_text(TOKEN + "\n")
    ups = [spawn(tmp, "up8756", "tests/fake_llm_upstream.py", "--port", "8756", "--dialect", "llamacpp", "--rate", "40", "--first-ms", "120"),
           spawn(tmp, "up8757", "tests/fake_llm_upstream.py", "--port", "8757", "--dialect", "ollama", "--rate", "40", "--first-ms", "120")]
    base = ["-m", "cosmos_stream.server", "--engine", "mock", "--model", str(ROOT), "--taehv", str(ROOT)]
    procs = [spawn(tmp, "server8755", *base, "--port", "8755", "--llm-url", "http://127.0.0.1:8756/v1", "--llm-model", "test-model", "--token-file", str(Path(tmp, "token")),
                   "--llm-timeout", "6", "--no-llm-warm"),
             spawn(tmp, "server8758", *base, "--port", "8758", "--llm-url", "http://127.0.0.1:8757")]
    auth = {"Authorization": "Bearer " + TOKEN}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as http:
            ok = [await wait_up(http, f"http://127.0.0.1:{p}/_seen") is not None for p in (8756, 8757)] + [await wait_up(http, f"http://127.0.0.1:{p}/health") is not None for p in (8755, 8758)]
            check("two pretend model servers and two stream servers started", all(ok), str(ok))
            if not all(ok):
                return

            # ---- the door's rules are the same for a stream
            s, ct, ev, h, j = await stream(http, 8755, body_for("more fog"))
            check("no token: 401 as JSON, not a stream", s == 401 and j and j["error"]["code"] == "token" and not ev, f"{s} {ct} {j}")
            s, ct, ev, h, j = await stream(http, 8755, body_for("more fog"), auth | {"Origin": "https://evil.example"})
            check("foreign origin: 403", s == 403 and "Access-Control-Allow-Origin" not in h, f"{s} {h}")
            n0 = len(await seen(http, 8756))
            check("nothing was forwarded for either", n0 == 0, str(n0))

            # ---- a streamed answer, llama-server dialect
            s, ct, ev, h, j = await stream(http, 8755, body_for("add trees and more fog at night", top_k=1, grammar='root ::= "a"', stop=["\nRequest:"]), auth | {"Origin": PAGE})
            want = "set sky night\nset fog 0.4\nadd tree x5\ncaption add trees and more fog at night"
            times = [t for t, e in ev if isinstance(e, dict) and e.get("choices") and e["choices"][0]["delta"].get("content")]
            check("stream: 200, server-sent events, CORS headers for the page", s == 200 and "text/event-stream" in ct and h.get("Access-Control-Allow-Origin") == PAGE and h.get("Vary") == "Origin", f"{s} {ct} {h}")
            check("stream: the pieces add up to the answer and the stream ends with [DONE]", text_of(ev) == want and ev[-1][1] == "[DONE]", repr(text_of(ev)))
            check("stream: pieces come as they are written, not all at the end (first before 0.4 s, last after 0.5 s, more than 15 pieces)",
                  len(times) > 15 and times[0] < 0.4 and times[-1] > 0.5 and times[-1] - times[0] > 0.35, f"{len(times)} pieces, first {times[0]:.2f}s, last {times[-1]:.2f}s" if times else "none")
            last = ev[-2][1]
            tm = last.get("timing", {})
            check("stream: the last chunk carries finish, usage and timing (the server's own split, and time to first piece)",
                  last["choices"][0]["finish_reason"] == "stop" and last["usage"]["completion_tokens"] == len(times) and tm["output_tokens"] == len(times) and
                  30 < tm["tokens_per_s"] < 50 and 100 < tm["prompt_ms"] < 300 and 100 < tm["first_token_ms"] < 400 and tm["total_ms"] > 400 and "cached_tokens" in tm, str(last))
            sent = (await seen(http, 8756))[-1]
            b = sent["body"]
            check("llama-server gets: stream, the prompt cache, slot 0, thinking off, top_k, the grammar, the stop words, the server's model",
                  b.get("stream") is True and b.get("cache_prompt") is True and b.get("id_slot") == 0 and b.get("chat_template_kwargs") == {"enable_thinking": False}
                  and b.get("top_k") == 1 and b.get("grammar") == 'root ::= "a"' and b.get("stop") == ["\nRequest:"] and b.get("model") == "test-model"
                  and b.get("stream_options") == {"include_usage": True} and b.get("max_tokens") == 200, str({k: v for k, v in b.items() if k != "messages"}))
            check("the upstream never sees the server's token", sent["auth"] is None and TOKEN not in json.dumps(b))
            # the same system message again: the pretend server counts it as cached, as a prefix cache would
            s, ct, ev, h, j = await stream(http, 8755, body_for("more fog"), auth)
            check("stream: a second request with the same system message reports cached prompt tokens", ev[-2][1]["timing"]["cached_tokens"] > 5, str(ev[-2][1].get("timing")))

            # ---- reasoning in the stream
            s, ct, ev, h, j = await stream(http, 8755, body_for("think then more fog"), auth)
            check("stream: a reasoning block is cut out", s == 200 and text_of(ev) == "set fog 0.4\ncaption think then more fog" and "<think>" not in json.dumps([e for _, e in ev]), repr(text_of(ev)))

            # ---- not streamed still works, with the server's timing
            async with http.post("http://127.0.0.1:8755/llm/v1/chat/completions", json=body_for("more fog") | {"stream": False}, headers=auth) as r:
                d = await r.json()
            check("not streamed, llama-server: one JSON answer with the split timing", r.status == 200 and d["choices"][0]["message"]["content"].startswith("set fog 0.4") and
                  d["timing"]["output_ms"] > 0 and d["timing"]["tokens_per_s"] > 0 and "cached_tokens" in d["timing"] and (await seen(http, 8756))[-1]["body"]["stream"] is False, str(d))

            # ---- trouble
            s, ct, ev, h, j = await stream(http, 8755, body_for("fail500"), auth)
            check("upstream HTTP 500 before anything: 502 as JSON with its reason", s == 502 and j and "model not found" in j["error"]["message"], f"{s} {j}")
            s, ct, ev, h, j = await stream(http, 8755, body_for("nostream more fog"), auth)
            check("an upstream that ignores stream: the answer still comes as events", s == 200 and text_of(ev).startswith("set fog 0.4") and ev[-1][1] == "[DONE]", f"{s} {ev[-3:]}")
            s, ct, ev, h, j = await stream(http, 8755, body_for("breakmid add trees at night"), auth)
            errs = [e for _, e in ev if isinstance(e, dict) and e.get("error")]
            check("the upstream dies in the middle: the pieces so far were passed on, then one error event",
                  s == 200 and len(text_of(ev)) >= 12 and len(errs) == 1 and errs[0]["error"]["code"] == "upstream_error" and ev[-1][1] == "[DONE]", f"{text_of(ev)!r} {errs}")
            s, ct, ev, h, j = await stream(http, 8755, body_for("errmid add trees at night"), auth)
            errs = [e for _, e in ev if isinstance(e, dict) and e.get("error")]
            check("the upstream reports an error in the middle: passed on in words", len(errs) == 1 and "context is full" in errs[0]["error"]["message"], str(errs))
            t0 = time.time()
            s, ct, ev, h, j = await stream(http, 8755, body_for("slowly add trees and a house and a tower and more fog at night"), auth)
            errs = [e for _, e in ev if isinstance(e, dict) and e.get("error")]
            check("the time limit ends a stream (6 s in this test) with an error event, after some pieces", 5.5 < time.time() - t0 < 9 and len(errs) == 1 and errs[0]["error"]["code"] == "timeout"
                  and len(text_of(ev)) > 10, f"{time.time() - t0:.1f}s {errs} {text_of(ev)!r}")
            s, ct, ev, h, j = await stream(http, 8755, body_for("more fog"), auth)
            check("after a timeout the next request works", s == 200 and text_of(ev).startswith("set fog"), f"{s}")

            # ---- one at a time
            first = asyncio.create_task(stream(http, 8755, body_for("add trees and a house and a tower and more fog at night, bigger"), auth))
            await asyncio.sleep(0.5)
            s2, ct2, ev2, h2, j2 = await stream(http, 8755, body_for("more fog"), auth | {"Origin": PAGE})
            s1, _, ev1, _, _ = await first
            check("a second request while one streams: 429 that the page can read", s2 == 429 and j2["error"]["code"] == "busy" and h2.get("Access-Control-Allow-Origin") == PAGE, f"{s2} {j2}")
            check("the first stream still finishes", s1 == 200 and ev1[-1][1] == "[DONE]")

            # ---- the page goes away in the middle
            n = len(await seen(http, 8756))
            s, ct, ev, h, j = await stream(http, 8755, body_for("slowly add trees and a house and more fog at night"), auth, stop_after=3)
            await asyncio.sleep(1.2)
            log = await seen(http, 8756)
            check("a page that goes away: the upstream request is closed within about a second", len(log) == n + 1 and log[-1]["end"] == "dropped", str(log[-1]["end"]))
            s, ct, ev, h, j = await stream(http, 8755, body_for("more fog"), auth)
            check("and the next request is not told busy", s == 200, f"{s} {j}")

            # ---- Ollama dialect, with the warm-up left on
            log = await seen(http, 8757)
            warm = log[0]["body"] if log else {}
            check("warm-up: one tiny request went out when the server started", len(log) >= 1 and warm.get("options", {}).get("num_predict") == 1 and warm.get("stream") is False
                  and warm.get("keep_alive") == -1, str(warm)[:300])
            s, ct, ev, h, j = await stream(http, 8758, body_for("add trees at night", top_k=1, response_format={"type": "json_object"}))
            times = [t for t, e in ev if isinstance(e, dict) and e.get("choices") and e["choices"][0]["delta"].get("content")]
            tm = ev[-2][1].get("timing", {}) if len(ev) > 1 else {}
            check("ollama, streamed: its lines become OpenAI events, spread over time", s == 200 and text_of(ev) == "set sky night\nadd tree x5\ncaption add trees at night"
                  and len(times) > 8 and times[-1] - times[0] > 0.2 and ev[-1][1] == "[DONE]", f"{s} {text_of(ev)!r}")
            check("ollama, streamed: timing from its own counters", tm.get("output_tokens") == len(times) and 30 < (tm.get("tokens_per_s") or 0) < 50 and tm.get("load_ms") == 5.0
                  and 100 < tm.get("prompt_ms", 0) < 300 and tm.get("first_token_ms", 0) > 100, str(tm))
            b = (await seen(http, 8757))[-1]["body"]
            check("ollama gets: stream, thinking off, kept loaded, the context, top_k, JSON format",
                  b.get("stream") is True and b.get("think") is False and b.get("keep_alive") == -1 and b.get("format") == "json" and
                  b.get("options") == {"num_ctx": 8192, "temperature": 0.0, "num_predict": 200, "top_k": 1}, str({k: v for k, v in b.items() if k != "messages"}))
            s, ct, ev, h, j = await stream(http, 8758, body_for("think then more fog"))
            check("ollama, streamed: a reasoning block is cut out", text_of(ev) == "set fog 0.4\ncaption think then more fog", repr(text_of(ev)))
            s, ct, ev, h, j = await stream(http, 8758, body_for("breakmid add trees at night"))
            errs = [e for _, e in ev if isinstance(e, dict) and e.get("error")]
            check("ollama, streamed: a cut connection is an error event after the pieces so far", len(text_of(ev)) >= 12 and len(errs) == 1, f"{text_of(ev)!r} {errs}")
    finally:
        for p, log in procs + ups:
            p.terminate()
        for p, log in procs + ups:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait()
            log.close()
        logs = "".join(Path(tmp, f"{n}.log").read_text() for n in ("server8755", "server8758"))
        check("the logs: one line per stream with its cost, the warm-up, and never the token",
              "streamed" in logs and "first piece after" in logs and "warm in" in logs and "speaks llamacpp" in logs and "HTTP 499" in logs and TOKEN not in logs, logs[-900:])
        if FAILS:
            print("---- server logs (tail)\n" + logs[-3000:])


with tempfile.TemporaryDirectory() as tmp:
    asyncio.run(main(tmp))
print(f"\n{'FAILED: ' + str(len(FAILS)) if FAILS else 'all passed'}")
sys.exit(1 if FAILS else 0)
