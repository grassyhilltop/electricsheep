"""A small language-model door on the stream server, for the studio's "talk to the 3D scene" feature.

The page sends an OpenAI chat-completions request and gets one back:

    GET  /llm/v1/models
    POST /llm/v1/chat/completions   {"model", "messages", "temperature", "max_tokens", "stream": false | true}

With "stream": true the answer comes as server-sent events in the OpenAI shape ("data: {chunk}" lines, then
"data: [DONE]"), each piece passed on the moment the model server sends it: nothing is held back, so the page can
apply the first line of an answer while the rest is still being written. The last chunk before [DONE] carries "usage"
and "timing". An error before the first piece is an ordinary JSON error with its HTTP status; an error after it is one
more event, {"error": {...}}, and the stream ends.

Two ways to answer it:

  proxy   --llm-url <base>      forward to a language-model server that is already running (Ollama, llama.cpp's
                                llama-server, LM Studio, NVIDIA NIM). This is the default advice: it is the path that
                                was measured in the owner's other projects, and it is the same on a Mac and on Colab.
  local   --llm-model <hf id>   no --llm-url: load the model here with transformers and run it on its own thread.
                                It shares the GPU with the diffusion engine, so both get slower while it writes.

Rules the door keeps, the same as the WebSocket: the Origin allow-list, and the server's token (sent as
"Authorization: Bearer <token>", compared in constant time; a server without a token, as on a Mac, needs no header).
The request body is at most 64 KB, one request runs at a time (a second one gets HTTP 429), a request ends after 120 s
or when the page drops it (a streamed answer too: the upstream request is closed, which stops the model), a local
model that is still loading answers HTTP 503 "loading" at once, and only these fields are passed on: model, messages,
temperature, max_tokens, top_p, stop, response_format, stream; top_k and grammar only to servers known to take them
(Ollama: top_k; llama-server: both). Neither the token nor the upstream key is ever printed.

For llama.cpp's llama-server (found by its /props, or --llm-api llamacpp) every request also says cache_prompt: true
and id_slot (--llm-slot, 0 by default), so the unchanging start of the prompt is read once and then reused, and
thinking is switched off through chat_template_kwargs. See docs/LLM_FAST.md.

Errors come back as JSON in the OpenAI shape, {"error": {"message": "<plain words>", "code": "<short word>"}}.

Not tested on a GPU or with real model weights: see tests/test_llm.py for what is covered.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

# ---- defaults, in one place -------------------------------------------------------------------------------------------
# Where they come from: the owner's mantisclaw / fast-eyes projects, which run NVIDIA Nemotron 3.5 Bolt E2B through
# Ollama (mantisclaw/server/mantis_server.py: "think": False in every request, temperature 0.2, num_ctx 8192,
# keep_alive -1; measured on a T4 at about 87 tokens/s and 1.9 GB of GPU memory), and NVIDIA's model card and
# generation_config.json for nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 (top_p 0.95, top_k 64; its chat template takes
# enable_thinking, off by default; NVIDIA's handler.py loads it with AutoModelForImageTextToText in bfloat16).
# The BF16 checkpoint is 10.2 GB of weights. Beside a diffusion engine on a 15 GB T4 it will most likely not fit:
# use --llm-url with Ollama there (a 4-bit file, 1.9 GB), or try --llm-4bit (untested).
DEFAULTS = {
    "ollama_model": "nemotron-3.5-bolt:e2b",                        # the tag sent when --llm-url is given without --llm-model
    "local_model": "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",       # what "--llm-model default" loads
    "temperature": 0.2,         # the owner's measured runs; NVIDIA's card says 1.0, which is too loose for strict JSON
    "top_p": 0.95, "top_k": 64,
    "max_tokens": 2000,         # the built-in scenes come to 600 to 1300 tokens when written out whole (counted with a GPT-2
                                # tokenizer); at 87 tokens/s on a T4 that is 7 to 15 s
    "num_ctx": 8192,            # Ollama: the context to ask for (the tag's own default is 65536 and costs memory).
                                # Local model: the longest prompt taken, in tokens.
    "load_retry": 60.0,         # local model: seconds after a failed load before another request may start a new one
    "keep_alive": -1,           # Ollama only: keep the model loaded
    "timeout": 120.0,
    "slot": 0,                  # llama-server only: the slot every request goes to, so its prompt cache stays ours
    "fake_rate": 50.0,          # --llm-model fake: pieces of text a second when it streams (about what an L4 gave beside SD-Turbo)
}
BODY_LIMIT = 64 * 1024
ANSWER_LIMIT = 2 * 2**20        # what we are willing to read back from the upstream
FORWARD = ("model", "messages", "temperature", "max_tokens", "top_p", "stop", "response_format")
GRAMMAR_LIMIT = 4096            # a GBNF grammar from the page (llama-server only)
SSE_HEADERS = {"Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}
THINK_STARTS = ("<think>", "<thinking>", "<|channel>")
ROLES = ("system", "user", "assistant")

# Text a model may wrap its private reasoning in. It is cut out of the answer.
THINK_SPANS = [re.compile(r"<think>.*?</think>", re.S | re.I), re.compile(r"<thinking>.*?</thinking>", re.S | re.I),
               re.compile(r"<\|channel>.*?<channel\|>", re.S)]
THINK_OPEN = re.compile(r"^.*?(</think>|</thinking>|<channel\|>)", re.S | re.I)      # a closing mark with no opening one
END_MARKS = ("<turn|>", "<end_of_turn>", "<eos>", "<|im_end|>", "<|eot_id|>", "<|end|>", "<|endoftext|>", "</s>")


class LLMError(Exception):
    """Something to tell the page, with the HTTP status to use."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def strip_think(text: str) -> str:
    """The answer without reasoning blocks."""
    if not isinstance(text, str):
        return ""
    for rx in THINK_SPANS:
        text = rx.sub("", text)
    if re.search(r"</think>|</thinking>|<channel\|>", text, re.I):
        text = THINK_OPEN.sub("", text, count=1)
    return text.strip()


class ThinkFilter:
    """strip_think for text that arrives in pieces. feed() returns the new text that is safe to pass on: nothing from
    inside a reasoning block, nothing that could be the start of one, no white space before the first word.
    One difference from strip_think: a closing mark with no opening one cannot be undone once text has gone out."""

    def __init__(self):
        self.raw, self.sent = "", 0

    def _clean(self, last: bool) -> str:
        t = self.raw
        for rx in THINK_SPANS:
            t = rx.sub("", t)
        low = t.lower()
        cut = min((i for i in (low.find(m) for m in THINK_STARTS) if i >= 0), default=-1)
        if cut >= 0:                    # a block that is still open: everything from its mark on waits
            t = t[:cut]
        elif not last:                  # the tail may be the first letters of a mark
            for n in range(min(len(t), max(len(m) for m in THINK_STARTS) - 1), 0, -1):
                if any(m.startswith(low[-n:]) for m in THINK_STARTS):
                    t = t[:-n]
                    break
        return t.lstrip()

    def feed(self, piece: str, last: bool = False) -> str:
        self.raw += piece or ""
        t = self._clean(last)
        if last:
            t = t.rstrip()
        new, self.sent = t[self.sent:], max(self.sent, len(t))
        return new

    @property
    def text(self) -> str:
        return strip_think(self.raw)


def clean_request(body, max_tokens_cap: int) -> dict:
    """The fields we pass on, checked. Raises LLMError(400) when the request cannot be used."""
    if not isinstance(body, dict):
        raise LLMError(400, "bad_request", "The request must be a JSON object.")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs or len(msgs) > 40:
        raise LLMError(400, "bad_request", "\"messages\" must be a list of 1 to 40 messages.")
    out_msgs = []
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
            raise LLMError(400, "bad_request", "Each message needs a role (system, user or assistant) and text content.")
        out_msgs.append({"role": m["role"], "content": m["content"]})
    out = {"messages": out_msgs}
    if isinstance(body.get("model"), str):
        out["model"] = body["model"][:200]
    for k, lo, hi in (("temperature", 0.0, 2.0), ("top_p", 0.0, 1.0)):
        v = body.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v:
            out[k] = min(max(float(v), lo), hi)
    v = body.get("max_tokens")
    # min() before int(): an infinite number (JSON 1e999) cannot be turned into an int
    n = int(min(v, max_tokens_cap)) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and v >= 1 else max_tokens_cap
    out["max_tokens"] = max(1, min(n, max_tokens_cap))
    stop = body.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    if isinstance(stop, list) and stop and all(isinstance(s, str) and s for s in stop):
        out["stop"] = [s[:64] for s in stop[:4]]
    rf = body.get("response_format")
    if isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema", "text"):
        out["response_format"] = rf
    if body.get("stream") is True:
        out["stream"] = True
    v = body.get("top_k")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and 1 <= v <= 1000:
        out["top_k"] = int(v)
    g = body.get("grammar")
    if isinstance(g, str) and g.strip() and len(g) <= GRAMMAR_LIMIT:
        out["grammar"] = g
    return out


def openai_answer(model: str, content: str, finish: str, prompt_tokens: int, output_tokens: int, timing: dict) -> dict:
    return {"id": f"chatcmpl-{int(time.time() * 1000)}", "object": "chat.completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": output_tokens, "total_tokens": prompt_tokens + output_tokens},
            "timing": timing}


def make_timing(model, prompt_tokens, output_tokens, prompt_ms, output_ms, load_ms, total_ms, **more) -> dict:
    """The same keys mantisclaw reports, so each spoken scene change can be timed on the page. more: first_token_ms
    (streamed answers: from the request reaching this server to the first piece of text) and cached_tokens (llama-server:
    how much of the prompt came out of its cache)."""
    tps = round(output_tokens / (output_ms / 1000.0), 1) if output_tokens and output_ms and output_ms > 0 else None
    r = lambda v: None if v is None else round(v, 1)
    return {"model": model, "prompt_tokens": prompt_tokens, "output_tokens": output_tokens, "prompt_ms": r(prompt_ms),
            "output_ms": r(output_ms), "load_ms": r(load_ms), "tokens_per_s": tps, "total_ms": r(total_ms)} | {
            k: (r(v) if isinstance(v, float) else v) for k, v in more.items() if v is not None}


def stream_chunk(model: str, sid: str, delta: dict, finish=None, **more) -> dict:
    return {"id": sid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]} | more


def _num(v) -> int:
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v else 0


# ---- proxy -------------------------------------------------------------------------------------------------------------
class ProxyLLM:
    """Forwards to a language-model server. Two dialects:

    openai   POST <base>/chat/completions, as LM Studio, vLLM and NIM speak it.
    llamacpp the same address on llama.cpp's llama-server, plus what only it knows: cache_prompt and id_slot (the prompt
             cache), chat_template_kwargs (thinking off), top_k, a GBNF grammar, and its "timings" in the answer.
    ollama   POST <root>/api/chat, Ollama's own API. It is used for Ollama because that is where "think": false is
             certain to work: the Nemotron tag thinks by default, and with thinking on a request took about 12 times
             longer in the owner's measurements.
    With --llm-api auto (the default) the server asks <root>/api/version once (an Ollama answers it), then
    <root>/props (a llama-server answers that).
    """
    kind = "proxy"

    def __init__(self, url: str, model: str, key: str = "", api: str = "auto", extra: dict | None = None,
                 num_ctx: int = DEFAULTS["num_ctx"], slot: int = DEFAULTS["slot"]):
        u = urlsplit(url)
        if u.scheme not in ("http", "https") or not u.netloc:
            raise SystemExit("--llm-url must be an http or https address, for example http://127.0.0.1:11434")
        self.base = url.rstrip("/")
        self.root = self.base[:-3].rstrip("/") if self.base.endswith("/v1") else self.base
        # The address as it is printed and told to the page: no user name, password or query, which may hold a secret.
        host = f"[{u.hostname}]" if ":" in (u.hostname or "") else (u.hostname or "")
        self.shown = f"{u.scheme}://{host}{':' + str(u.port) if u.port else ''}{u.path.rstrip('/')}"
        self.model, self.key, self.api, self.extra, self.num_ctx = model, key, api, dict(extra or {}), num_ctx
        self.slot = slot
        self.think_field = True         # an Ollama model that cannot think refuses the field; then it is left out
        self.session: aiohttp.ClientSession | None = None
        # The environment's web proxy is for the outside world; a language model on this computer is reached directly.
        self.local_host = (u.hostname or "") in ("127.0.0.1", "localhost", "::1")

    @property
    def state(self) -> str:
        return "ready"

    async def start(self):
        self.session = aiohttp.ClientSession(trust_env=not self.local_host)

    async def close(self):
        if self.session:
            await self.session.close()

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.key}"} if self.key else {}

    async def _dialect(self) -> str:
        if self.api != "auto":
            return self.api
        try:
            async with self.session.get(self.root + "/api/version", headers=self._headers(), allow_redirects=False,
                                        timeout=aiohttp.ClientTimeout(total=4)) as r:
                ok = r.status == 200 and "version" in (await r.json(content_type=None) or {})
        except (aiohttp.ClientError, asyncio.TimeoutError):     # nothing answered: do not decide yet, the request below says why
            return "openai" if self.base.endswith("/v1") else "ollama"
        except (ValueError, TypeError, AttributeError):          # something answered, and it is not an Ollama
            ok = False
        self.api = "ollama" if ok else "openai"
        if not ok:
            try:        # llama.cpp's own server describes itself at /props
                async with self.session.get(self.root + "/props", headers=self._headers(), allow_redirects=False,
                                            timeout=aiohttp.ClientTimeout(total=4)) as r:
                    props = await r.json(content_type=None) if r.status == 200 else None
                if isinstance(props, dict) and ("default_generation_settings" in props or "build_info" in props):
                    self.api = "llamacpp"
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, TypeError):
                pass
        print(f"language model: {self.shown} speaks {self.api}", flush=True)
        return self.api

    async def _post(self, url: str, body: dict):
        try:
            async with self.session.post(url, json=body, headers=self._headers(), allow_redirects=False) as r:
                raw = await r.content.read(ANSWER_LIMIT + 1)
                while len(raw) <= ANSWER_LIMIT and not r.content.at_eof():
                    more = await r.content.read(ANSWER_LIMIT + 1 - len(raw))
                    if not more:
                        break
                    raw += more
                status = r.status
        except aiohttp.ClientConnectorError:
            raise LLMError(502, "upstream_down", f"The language model at {self.shown} did not answer. Is it running?")
        except aiohttp.ClientError as e:
            raise LLMError(502, "upstream_error", f"The connection to the language model failed ({type(e).__name__}).")
        if len(raw) > ANSWER_LIMIT:
            raise LLMError(502, "upstream_error", "The language model's answer was too large.")
        try:
            data = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            data = None
        return status, data

    @staticmethod
    def _why(data) -> str:
        e = data.get("error") if isinstance(data, dict) else None
        if isinstance(e, dict):
            e = e.get("message")
        return str(e)[:300] if e else ""

    # -- what is sent
    def _body_openai(self, req: dict, dialect: str, stream: bool) -> dict:
        body = {**self.extra, **{k: req[k] for k in FORWARD if k in req}, "model": self.model, "stream": stream}
        if stream:
            body.setdefault("stream_options", {"include_usage": True})
        if dialect == "llamacpp":
            # --llm-extra wins over these defaults, never over the request's own settings.
            ours = {"cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
            if self.slot >= 0:
                ours["id_slot"] = self.slot
            body = {**ours, **body}
            for k in ("top_k", "grammar"):
                if k in req:
                    body[k] = req[k]
        return body

    def _body_ollama(self, req: dict, stream: bool) -> dict:
        options = {"num_ctx": self.num_ctx, "temperature": req.get("temperature", DEFAULTS["temperature"]), "num_predict": req["max_tokens"]}
        for k in ("top_p", "top_k", "stop"):
            if k in req:
                options[k] = req[k]
        extra_options = self.extra.get("options") if isinstance(self.extra.get("options"), dict) else {}
        # --llm-extra wins over the defaults (keep_alive, think), never over the model, the messages or the request's own settings.
        body = {"keep_alive": DEFAULTS["keep_alive"], **self.extra, "model": self.model, "stream": stream, "messages": req["messages"],
                "options": {**extra_options, **options}}
        rf = req.get("response_format") or {}
        if rf.get("type") == "json_object":
            body["format"] = "json"
        elif rf.get("type") == "json_schema":
            schema = (rf.get("json_schema") or {}).get("schema") if isinstance(rf.get("json_schema"), dict) else None
            body["format"] = schema if isinstance(schema, dict) else "json"
        if self.think_field and "think" not in body:
            body["think"] = False
        return body

    def _openai_timing(self, data: dict, pt: int, ot: int, total: float, **more) -> dict:
        """An OpenAI-style server does not say how the time was split; llama-server does, in "timings"."""
        tm = data.get("timings") if isinstance(data.get("timings"), dict) else {}
        f = lambda k: float(tm[k]) if isinstance(tm.get(k), (int, float)) and not isinstance(tm.get(k), bool) else None
        if tm:
            cached = _num(tm.get("cache_n"))
            t = make_timing(self.model, pt or _num(tm.get("prompt_n")) + cached, ot or _num(tm.get("predicted_n")), f("prompt_ms"), f("predicted_ms"), None, total,
                            cached_tokens=cached if "cache_n" in tm else None, **more)
            return t
        return make_timing(self.model, pt, ot, None, None, None, total, **more) | ({"tokens_per_s": round(ot / (total / 1000), 1)} if ot and total > 0 else {})

    def _ollama_answer(self, data: dict, content: str, t0: float, **more) -> dict:
        ms = lambda k: data[k] / 1e6 if isinstance(data.get(k), (int, float)) else None
        pt, ot = _num(data.get("prompt_eval_count")), _num(data.get("eval_count"))
        finish = "length" if data.get("done_reason") == "length" else "stop"
        return openai_answer(self.model, content, finish, pt, ot,
                             make_timing(self.model, pt, ot, ms("prompt_eval_duration"), ms("eval_duration"), ms("load_duration"),
                                         (time.perf_counter() - t0) * 1000, **more))

    # -- one answer, whole
    async def chat(self, req: dict) -> dict:
        t0 = time.perf_counter()
        dialect = await self._dialect()
        if dialect == "ollama":
            return await self._chat_ollama(req, t0)
        status, data = await self._post(self.base + "/chat/completions", self._body_openai(req, dialect, False))
        if status != 200:
            raise LLMError(502, "upstream_error", f"The language model answered with HTTP {status}. {self._why(data)}".strip())
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (TypeError, KeyError, IndexError):
            raise LLMError(502, "upstream_bad_answer", "The language model's answer was not a chat completion.")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        pt, ot = _num(usage.get("prompt_tokens")), _num(usage.get("completion_tokens"))
        total = (time.perf_counter() - t0) * 1000
        return openai_answer(self.model, strip_think(content if isinstance(content, str) else ""), choice.get("finish_reason") or "stop", pt, ot,
                             self._openai_timing(data, pt, ot, total))

    async def _chat_ollama(self, req: dict, t0: float) -> dict:
        body = self._body_ollama(req, False)
        status, data = await self._post(self.root + "/api/chat", body)
        if status == 400 and body.get("think") is False and "think" in self._why(data).lower():
            self.think_field = False; del body["think"]
            status, data = await self._post(self.root + "/api/chat", body)
        if status != 200:
            raise LLMError(502, "upstream_error", f"The language model answered with HTTP {status}. {self._why(data)}".strip())
        try:
            content = data["message"]["content"]
        except (TypeError, KeyError):
            raise LLMError(502, "upstream_bad_answer", "The language model's answer was not a chat reply.")
        return self._ollama_answer(data, strip_think(content if isinstance(content, str) else ""), t0)

    # -- one answer, piece by piece
    async def chat_stream(self, req: dict):
        """Yields ("delta", text) for each piece as the upstream sends it, then ("end", answer) once: the whole answer
        in the same shape chat() returns. Raises LLMError like chat(). Closing this generator closes the upstream
        request, and the model server stops writing."""
        t0 = time.perf_counter()
        dialect = await self._dialect()
        ollama = dialect == "ollama"
        url = self.root + "/api/chat" if ollama else self.base + "/chat/completions"
        body = self._body_ollama(req, True) if ollama else self._body_openai(req, dialect, True)
        for attempt in (1, 2):
            try:
                async with self.session.post(url, json=body, headers=self._headers(), allow_redirects=False) as r:
                    if r.status != 200:
                        raw = await r.content.read(64 * 1024)
                        try:
                            data = json.loads(raw.decode("utf-8", "replace"))
                        except ValueError:
                            data = None
                        if ollama and attempt == 1 and r.status == 400 and body.get("think") is False and "think" in self._why(data).lower():
                            self.think_field = False; del body["think"]
                            continue
                        raise LLMError(502, "upstream_error", f"The language model answered with HTTP {r.status}. {self._why(data)}".strip())
                    async for item in self._read_stream(r, ollama, t0):
                        yield item
                    return
            except aiohttp.ClientConnectorError:
                raise LLMError(502, "upstream_down", f"The language model at {self.shown} did not answer. Is it running?")
            except aiohttp.ClientError as e:
                raise LLMError(502, "upstream_error", f"The connection to the language model failed ({type(e).__name__}).")

    async def _read_stream(self, r, ollama: bool, t0: float):
        flt, size, first_ms = ThinkFilter(), 0, None
        last, finish, usage, got_any = {}, "stop", {}, False
        ctype = r.headers.get("Content-Type", "")
        if not ollama and "event-stream" not in ctype:      # a server that ignored "stream": one JSON body, passed on as one piece
            raw = await r.content.read(ANSWER_LIMIT + 1)
            while len(raw) <= ANSWER_LIMIT and not r.content.at_eof():
                more = await r.content.read(ANSWER_LIMIT + 1 - len(raw))
                if not more:
                    break
                raw += more
            try:
                data = json.loads(raw.decode("utf-8", "replace"))
                choice = data["choices"][0]
                content = choice["message"]["content"]
            except (ValueError, TypeError, KeyError, IndexError):
                raise LLMError(502, "upstream_bad_answer", "The language model's answer was not a chat completion.")
            text = strip_think(content if isinstance(content, str) else "")
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            pt, ot = _num(usage.get("prompt_tokens")), _num(usage.get("completion_tokens"))
            total = (time.perf_counter() - t0) * 1000
            if text:
                yield "delta", text
            yield "end", openai_answer(self.model, text, choice.get("finish_reason") or "stop", pt, ot, self._openai_timing(data, pt, ot, total))
            return
        try:
            async for line in r.content:                    # one line at a time, as it arrives
                size += len(line)
                if size > ANSWER_LIMIT:
                    raise LLMError(502, "upstream_error", "The language model's answer was too large.")
                line = line.strip()
                if not line:
                    continue
                if not ollama:
                    if not line.startswith(b"data:"):
                        continue
                    line = line[5:].strip()
                    if line == b"[DONE]":
                        break
                try:
                    data = json.loads(line.decode("utf-8", "replace"))
                except ValueError:
                    continue
                if not isinstance(data, dict):
                    continue
                if data.get("error"):
                    raise LLMError(502, "upstream_error", f"The language model stopped with an error. {self._why(data)}".strip())
                got_any = True
                if ollama:
                    msg = data.get("message") if isinstance(data.get("message"), dict) else {}
                    piece = msg.get("content") if isinstance(msg.get("content"), str) else ""
                    if data.get("done"):
                        last = data
                else:
                    ch = data["choices"][0] if isinstance(data.get("choices"), list) and data["choices"] and isinstance(data["choices"][0], dict) else {}
                    delta = ch.get("delta") if isinstance(ch.get("delta"), dict) else {}
                    piece = delta.get("content") if isinstance(delta.get("content"), str) else ""
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                    if isinstance(data.get("usage"), dict):
                        usage = data["usage"]
                    if isinstance(data.get("timings"), dict):
                        last = data
                out = flt.feed(piece) if piece else ""
                if out:
                    if first_ms is None:
                        first_ms = (time.perf_counter() - t0) * 1000
                    yield "delta", out
                if ollama and data.get("done"):
                    break
        except ValueError:          # aiohttp: a line longer than its buffer
            raise LLMError(502, "upstream_error", "The language model sent a line that was too long.")
        except aiohttp.ClientError as e:
            raise LLMError(502, "upstream_error", f"The connection to the language model broke in the middle of the answer ({type(e).__name__}).")
        if not got_any:
            raise LLMError(502, "upstream_bad_answer", "The language model's answer was not a chat reply.")
        tail = flt.feed("", last=True)
        if tail:
            if first_ms is None:
                first_ms = (time.perf_counter() - t0) * 1000
            yield "delta", tail
        text = flt.text
        if ollama:
            yield "end", self._ollama_answer(last, text, t0, first_token_ms=first_ms)
        else:
            pt, ot = _num(usage.get("prompt_tokens")), _num(usage.get("completion_tokens"))
            yield "end", openai_answer(self.model, text, finish, pt, ot, self._openai_timing(last, pt, ot, (time.perf_counter() - t0) * 1000, first_token_ms=first_ms))


# ---- local -------------------------------------------------------------------------------------------------------------
class LocalLLM:
    """Loads a Hugging Face model with transformers and answers on its own thread.

    The diffusion worker is another thread and both use the same GPU: while this model writes, the stream slows down,
    and the model writes more slowly than it would alone. Nothing here holds the event loop or the frame worker's lock.
    """
    kind = "local"

    def __init__(self, model_id: str, device: str, dtype: str | None = None, four_bit: bool = False,
                 max_prompt: int = DEFAULTS["num_ctx"]):
        self.model = model_id
        self.max_prompt = max(16, max_prompt)
        self._failed_at = 0.0
        self.device, self.dtype_name, self.four_bit = device, dtype, four_bit
        self.lock = threading.Lock()                    # one generation at a time, whatever calls it
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="llm")
        self.tok = self.net = None
        self.state = "idle"                             # idle -> loading -> ready | error
        self.load_error = ""
        self.load_ms = 0.0
        self._load_future = None

    async def start(self):
        pass

    async def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)

    # -- loading
    def begin_load(self, loop):
        """Start loading if nothing has yet. Returns a future that is done when the model is in memory.
        A load that failed is not started again by the next request: it would fill the GPU again beside the running
        stream. Only a request that comes a minute or more after the failure starts a new one."""
        again = (self.state == "error" and self._load_future is not None and self._load_future.done()
                 and time.monotonic() - self._failed_at >= DEFAULTS["load_retry"])
        if self._load_future is None or again:
            self.state = "loading"
            self._load_future = loop.run_in_executor(self.pool, self._load)
        return self._load_future

    def _load(self):
        t0 = time.perf_counter()
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            dev = self.device
            half = {"cuda": torch.bfloat16, "mps": torch.float16}.get(dev.split(":")[0], torch.float32)
            dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, None: half}[self.dtype_name]
            kw = {"dtype": dtype}
            if self.four_bit:           # untested: needs the bitsandbytes package and a CUDA GPU
                from transformers import BitsAndBytesConfig
                kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16),
                      "device_map": {"": dev}}
            tok = AutoTokenizer.from_pretrained(self.model)
            try:        # Nemotron Bolt is a Gemma 4 model with a vision tower; NVIDIA's handler loads it through this class
                from transformers import AutoModelForImageTextToText
                net = AutoModelForImageTextToText.from_pretrained(self.model, **kw)
            except (ValueError, ImportError, KeyError):     # a plain text model
                net = AutoModelForCausalLM.from_pretrained(self.model, **kw)
            if not self.four_bit:
                net = net.to(dev)
            self.tok, self.net = tok, net.eval()
            self.load_ms = (time.perf_counter() - t0) * 1000
            self.state = "ready"
            print(f"language model {self.model} ready on {dev} ({str(dtype).replace('torch.', '')}) in {self.load_ms / 1000:.1f}s", flush=True)
        except BaseException as e:
            self.state, self.load_error, self._failed_at = "error", f"{type(e).__name__}: {e}"[:300], time.monotonic()
            print(f"language model {self.model} did not load: {self.load_error}", flush=True)
            raise

    # -- answering
    def _prompt_ids(self, messages):
        tok = self.tok
        if getattr(tok, "chat_template", None):
            try:            # thinking off where the template knows the switch (Nemotron, Qwen); others ignore it
                enc = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                              return_tensors="pt", enable_thinking=False)
            except TypeError:
                enc = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
            return enc
        text = "".join(f"{m['role']}: {m['content']}\n" for m in messages) + "assistant:"
        return tok(text, return_tensors="pt")

    def _generate(self, req: dict, cancel: threading.Event, on_text=None) -> dict:
        """on_text: called on this thread with each new piece of text while the model writes (for a streamed answer).
        The pieces are raw: reasoning marks and end marks are still in them, and the caller cuts them out."""
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        class Cancelled(StoppingCriteria):          # lets a timed-out or abandoned request stop after the current token
            def __call__(self, input_ids, scores, **kw):
                return cancel.is_set()

        with self.lock:
            t0 = time.perf_counter()
            enc = self._prompt_ids(req["messages"])
            enc = {k: v.to(self.net.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            n_in = enc["input_ids"].shape[1]
            if n_in > self.max_prompt:      # a long prompt takes memory from the GPU the diffusion engine is using
                raise LLMError(413, "too_large", f"The scene and request are too long for this model: {n_in} tokens, "
                                                 f"and the most is {self.max_prompt} (--llm-ctx).")
            temp = req.get("temperature", DEFAULTS["temperature"])
            kw = {"max_new_tokens": req["max_tokens"], "stopping_criteria": StoppingCriteriaList([Cancelled()])}
            if temp > 0:
                kw |= {"do_sample": True, "temperature": temp, "top_p": req.get("top_p", DEFAULTS["top_p"]), "top_k": DEFAULTS["top_k"]}
            else:
                kw |= {"do_sample": False}
            if self.tok.pad_token_id is None and self.tok.eos_token_id is not None:
                kw["pad_token_id"] = self.tok.eos_token_id
            if on_text is not None:
                try:        # transformers' own way of handing out text while it is written; without it the answer comes whole
                    from transformers import TextStreamer

                    class Pieces(TextStreamer):
                        def on_finalized_text(self, text, stream_end=False):
                            if text:
                                on_text(text)

                    kw["streamer"] = Pieces(self.tok, skip_prompt=True, skip_special_tokens=False)
                except Exception:
                    pass
            t1 = time.perf_counter()
            with torch.inference_mode():
                out = self.net.generate(**enc, **kw)
            t2 = time.perf_counter()
            new = out[0, n_in:]
            n_out = int(new.shape[0])
            # Special tokens are kept while cutting, because the reasoning marks of some models are special tokens.
            text = self.tok.decode(new, skip_special_tokens=False)
        ends = [m for m in (*END_MARKS, self.tok.eos_token) if m]
        cut = min((text.find(m) for m in ends if m in text), default=-1)
        finish = "stop" if cut >= 0 else ("length" if n_out >= req["max_tokens"] else "stop")
        if cut >= 0:
            text = text[:cut]
        text = strip_think(text)
        for sp in getattr(self.tok, "all_special_tokens", []):
            text = text.replace(sp, "")
        for s in req.get("stop", []):
            if s in text:
                text, finish = text[:text.find(s)], "stop"
        # prompt_ms is the time to build the prompt; reading it and writing are one call here, counted in output_ms.
        return openai_answer(self.model, text.strip(), finish, n_in, n_out,
                             make_timing(self.model, n_in, n_out, (t1 - t0) * 1000, (t2 - t1) * 1000, self.load_ms, (t2 - t0) * 1000))

    async def chat_stream(self, req: dict):
        """Yields ("delta", text) while the model writes, then ("end", answer). The text is cut the same way as in
        chat(): no reasoning blocks, nothing after an end mark or a stop word."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        task = asyncio.ensure_future(self.chat(req, on_text=lambda t: loop.call_soon_threadsafe(q.put_nowait, t)))
        task.add_done_callback(lambda f: q.put_nowait(None))
        ends = [m for m in (*END_MARKS, *req.get("stop", [])) if m]
        flt, raw, sent, closed, specials = ThinkFilter(), "", 0, False, None
        marks = {"<think>", "</think>", "<thinking>", "</thinking>", "<|channel>", "<channel|>"}
        try:
            while True:
                piece = await q.get()
                if piece is None:
                    break
                if closed:
                    continue
                if specials is None:        # the model is loaded by now. Reasoning marks stay in: the filter needs to see them
                    specials = [t for t in getattr(self.tok, "all_special_tokens", []) if t and t.lower() not in marks and t not in ends]
                for sp in specials:         # a special token has no space in it, so it always arrives in one piece
                    piece = piece.replace(sp, "")
                raw += piece
                cut = min((raw.find(m) for m in ends if m in raw), default=-1)
                if cut >= 0:
                    closed = True
                # hold back what could be the first letters of an end mark or a stop word
                keep = len(raw) if cut < 0 else cut
                if cut < 0:
                    for n in range(min(len(raw), max(len(m) for m in ends) - 1), 0, -1):
                        if any(m.startswith(raw[-n:]) for m in ends):
                            keep = len(raw) - n
                            break
                out = flt.feed(raw[sent:keep]) if keep > sent else ""
                sent = max(sent, keep)
                if out:
                    yield "delta", out
            answer = task.result()
            # what the pieces did not carry (a held-back tail), so that the pieces add up to the answer
            whole = answer["choices"][0]["message"]["content"]
            got = flt.feed("", last=True)
            if got:
                yield "delta", got
            done = len(flt.text) if whole.startswith(flt.text) else None
            if done is not None and whole[done:]:
                yield "delta", whole[done:]
            yield "end", answer
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass

    async def chat(self, req: dict, on_text=None) -> dict:
        loop = asyncio.get_running_loop()
        try:        # loading may take minutes (a download); the request gives up, the loading goes on
            await asyncio.shield(self.begin_load(loop))
        except asyncio.CancelledError:
            raise
        except Exception:
            raise LLMError(503, "load_failed", f"The language model did not load. {self.load_error}")
        cancel = threading.Event()
        fut = loop.run_in_executor(self.pool, self._generate, req, cancel, on_text)
        try:
            return await asyncio.shield(fut)
        except asyncio.CancelledError:      # timed out or the page went away: stop writing, and wait until it has
            cancel.set()
            try:
                await asyncio.wait_for(asyncio.shield(fut), timeout=30)
            except BaseException:
                pass
            raise
        except LLMError:
            raise
        except Exception as e:
            import traceback; traceback.print_exc()
            raise LLMError(500, "generation_failed", f"The language model failed: {type(e).__name__}: {e}"[:300])


class FakeLLM:
    """--llm-model fake: no model at all. Answers with a small scene picked by a word in the request, so the page's
    scene editor can be tried with the mock engine. It is a test aid, not a language model."""
    kind, state = "local", "ready"
    SCENES = {
        "city": {"name": "city", "caption": "a city street at dusk, tall buildings, lit windows", "sky": "#30344f",
                 "ground": {"color": "#3a3a40", "kind": "flat"},
                 "objects": [{"shape": "box", "color": "#8890a0", "pos": [0, 4, -8], "size": [3, 8, 3],
                              "repeat": {"count": 12, "layout": "grid", "spacing": 6, "jitter": 0.4, "seed": 3}}]},
        "beach": {"name": "beach", "caption": "a tropical beach at sunset, palm trees, gentle waves", "sky": "#f6b26b",
                  "ground": {"color": "#e8d29a", "kind": "flat"},
                  "objects": [{"shape": "plane", "color": "#2f7fb0", "pos": [0, 0.05, -14], "size": [40, 1, 16]},
                              {"shape": "cylinder", "color": "#7a5a3a", "pos": [-4, 2, -2], "size": [0.3, 4, 0.3],
                               "group": [{"shape": "cone", "color": "#2f8f4f", "pos": [0, 2.4, 0], "size": [2.4, 1.2, 2.4]}],
                               "repeat": {"count": 5, "layout": "scatter", "radius": 9, "seed": 7}}]},
    }
    DEFAULT = {"name": "blocks", "caption": "simple coloured shapes on a plain floor", "sky": "#9fc4e8", "ground": {"color": "#808a80", "kind": "flat"},
               "objects": [{"shape": "box", "color": "#d05050", "pos": [-2, 1, 0], "size": 2},
                           {"shape": "sphere", "color": "#5080d0", "pos": [2, 1, 0], "size": 2, "anim": {"kind": "bob", "speed": 1, "amount": 0.5}}]}

    # When the page asks for edits (its system message starts like this), the answer is a few edit lines by keyword.
    EDITS = (("night", "set sky night"), ("sunset", "set sky sunset"), ("fog", "set fog 0.4"), ("tree", "add tree x3"), ("house", "add house"),
             ("tower", "add tower"), ("bigger", "scale all 1.3"), ("smaller", "scale all 0.7"), ("remove", "remove box.1"), ("red", "recolor all red"),
             ("closer", "cam orbit r=12 h=4"))

    def __init__(self, rate: float = DEFAULTS["fake_rate"]):
        self.model, self.rate = "fake", max(1.0, rate)

    async def start(self): pass
    async def close(self): pass

    def _text(self, req: dict) -> str:
        words = next((m["content"] for m in reversed(req["messages"]) if m["role"] == "user"), "").lower()
        ask = words.rsplit("request:", 1)[-1]           # the page sends "Scene now: ... Request: ..."; pick by the request
        system = next((m["content"] for m in req["messages"] if m["role"] == "system"), "")
        if system.startswith("You change a small 3D scene with short edit lines"):
            lines = [line for word, line in self.EDITS if word in ask] or ["set fog 0.2"]
            return "\n".join(lines + ["caption " + ask.strip()[:80]])
        spec = next((s for k, s in self.SCENES.items() if k in ask), self.DEFAULT)
        return json.dumps(spec, separators=(",", ":"))

    def _answer(self, req: dict, text: str, t0: float, **more) -> dict:
        n_in, n_out = sum(len(m["content"]) for m in req["messages"]) // 4, max(1, len(text) // 4)
        ms = (time.perf_counter() - t0) * 1000
        return openai_answer("fake", text, "stop", n_in, n_out, make_timing("fake", n_in, n_out, 0.0, ms, 0.0, ms, **more))

    async def chat(self, req: dict) -> dict:
        t0 = time.perf_counter()
        text = self._text(req)
        await asyncio.sleep(0.2)
        return self._answer(req, text, t0)

    async def chat_stream(self, req: dict):
        """The same answer in pieces of four letters, self.rate pieces a second: about how a real model's tokens arrive."""
        t0 = time.perf_counter()
        text = self._text(req)
        first = None
        for i in range(0, len(text), 4):
            await asyncio.sleep(1.0 / self.rate)
            first = first if first is not None else (time.perf_counter() - t0) * 1000
            yield "delta", text[i:i + 4]
        yield "end", self._answer(req, text, t0, first_token_ms=first)


# ---- the routes --------------------------------------------------------------------------------------------------------
def llm_info(app) -> dict | None:
    """What the page is told in the hello info and in /health: null when there is no language model."""
    llm = app.get("llm")
    if llm is None:
        return None
    out = {"model": llm.model, "kind": llm.kind, "state": llm.state, "max_tokens": app["llm_max_tokens"]}
    if llm.state == "error":
        out["message"] = getattr(llm, "load_error", "")
    return out


def _error(status: int, code: str, message: str):
    return web.json_response({"error": {"message": message, "code": code, "type": "electric_sheep_llm"}}, status=status)


def _gate(request):
    """Origin and token, the same two checks the WebSocket makes. Returns a response to send back, or None to go on."""
    app = request.app
    if app.get("llm") is None:
        return _error(404, "no_llm", "This server has no language model. Start it with --llm-url or --llm-model.")
    if not app["llm_origin_allowed"](request):
        return _error(403, "origin", "This page may not use this server. Start the server with --origins <the page's origin>.")
    tok = app["token"]
    if tok:
        auth = request.headers.get("Authorization", "")
        given = auth[7:].strip() if auth[:7].lower() == "bearer " else ""
        if not hmac.compare_digest(given.encode(), tok.encode()):
            return _error(401, "token", "The server did not accept the token.")
    return None


async def models(request):
    bad = _gate(request)
    if bad is not None:
        return bad
    llm = request.app["llm"]
    return web.json_response({"object": "list", "data": [{"id": llm.model, "object": "model", "owned_by": llm.kind}],
                              "llm": llm_info(request.app)})


async def chat_completions(request):
    bad = _gate(request)
    if bad is not None:
        return bad
    app = request.app
    too_big = _error(413, "too_large", f"The request is larger than {BODY_LIMIT // 1024} KB.")
    if (request.content_length or 0) > BODY_LIMIT:
        return too_big
    raw = b""
    async for chunk in request.content.iter_any():      # a sender that gives no length is cut off here
        raw += chunk
        if len(raw) > BODY_LIMIT:
            return too_big
    try:
        req = clean_request(json.loads(raw.decode("utf-8")), app["llm_max_tokens"])
    except (ValueError, UnicodeDecodeError):
        return _error(400, "bad_request", "The request is not JSON.")
    except LLMError as e:
        return _error(e.status, e.code, e.message)
    llm = app["llm"]
    if isinstance(llm, LocalLLM) and llm.state != "ready":
        # Loading can take minutes. The request is not held for it: it starts the load and is told to come back.
        llm.begin_load(asyncio.get_running_loop())
        if llm.state == "error":
            return _error(503, "load_failed", f"The language model did not load. {llm.load_error}".strip())
        if llm.state != "ready":
            return _error(503, "loading", "The language model is still loading. Try again in a minute.")
    gate = app["llm_gate"]
    if gate["busy"] and gate.get("warm"):
        # The start-up warm-up holds the gate while the model loads (a minute on a T4). A real request waits for it,
        # as it waited for the load before there was a warm-up; it is not told "busy".
        warm, tw = app.get("llm_warm_task"), time.perf_counter()
        while warm is not None and not warm.done() and gate.get("warm") and time.perf_counter() - tw < app["llm_timeout"]:
            await asyncio.wait({warm}, timeout=0.25)
            if request.transport is None or request.transport.is_closing():
                return web.Response(status=499)
        if gate.get("warm"):
            return _error(503, "loading", "The language model is still loading. Try again in a minute.")
    if gate["busy"]:           # no await between this test and the line that sets it, so two requests cannot both pass
        return _error(429, "busy", "The language model is busy with another request. Try again when it has answered.")
    gate["busy"] = True
    t0 = time.perf_counter()
    status, note = 200, ""
    if req.pop("stream", False) and hasattr(llm, "chat_stream"):
        try:
            resp, status, note = await _serve_stream(request, llm, req, t0)
            return resp
        finally:
            gate["busy"] = False
            print(f"llm {llm.model}: HTTP {status} in {(time.perf_counter() - t0) * 1000:.0f} ms streamed {note}".rstrip(), flush=True)
    task = asyncio.ensure_future(llm.chat(req))
    try:
        try:
            # The server does not end a handler when the page goes away, so this looks for it: a request nobody waits
            # for is stopped, and the next one does not find the model busy.
            while not (await asyncio.wait({task}, timeout=0.25))[0]:
                gone = request.transport is None or request.transport.is_closing()
                if gone or time.perf_counter() - t0 > app["llm_timeout"]:
                    task.cancel()
                    await asyncio.wait({task})          # a local model stops after the token it is writing
                    if gone:
                        status, note = 499, "the page went away"
                        return web.Response(status=499)
                    raise asyncio.TimeoutError
            answer = task.result()
        except asyncio.CancelledError:      # the server is stopping
            task.cancel()
            raise
        except asyncio.TimeoutError:
            status = 503 if llm.state == "loading" else 504
            if status == 503:
                return _error(503, "loading", "The language model is still loading. Try again in a minute.")
            return _error(504, "timeout", f"The language model did not answer in {app['llm_timeout']:.0f} seconds.")
        except LLMError as e:
            status, note = e.status, e.code
            return _error(e.status, e.code, e.message)
        tm = answer.get("timing", {})
        note = f"{tm.get('prompt_tokens')} in, {tm.get('output_tokens')} out, {tm.get('tokens_per_s')} tokens/s"
        return web.json_response(answer)
    finally:
        gate["busy"] = False
        # One line per request: what it cost. Never the words, the token or the key.
        print(f"llm {llm.model}: HTTP {status} in {(time.perf_counter() - t0) * 1000:.0f} ms {note}".rstrip(), flush=True)


class _Gone(Exception):
    """The page closed the connection."""


async def _serve_stream(request, llm, req: dict, t0: float):
    """A streamed answer: each piece goes to the page the moment it comes. Returns (response, status, note for the log).
    The same watch as for a whole answer runs between pieces: the page going away or the time limit ends it, and ending
    it closes the generator, which closes the upstream request (or stops the local model after its current token)."""
    app = request.app
    deadline = t0 + app["llm_timeout"]
    sid = f"chatcmpl-{int(time.time() * 1000)}"
    agen = llm.chat_stream(req)
    resp, pieces, first_ms = None, 0, None
    gone = lambda: request.transport is None or request.transport.is_closing()

    async def nxt():
        task = asyncio.ensure_future(agen.__anext__())
        try:
            while not (await asyncio.wait({task}, timeout=0.25))[0]:
                if gone() or time.perf_counter() > deadline:
                    task.cancel()
                    await asyncio.wait({task})
                    raise _Gone() if gone() else asyncio.TimeoutError()
        except asyncio.CancelledError:      # the server is stopping
            task.cancel()
            raise
        return task.result()

    async def send(obj):
        await resp.write(b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj, separators=(",", ":")).encode()) + b"\n\n")

    async def begin():
        # The cors middleware adds its headers when a handler returns; a stream has sent its headers long before
        # that, so they are set here. The origin was checked by _gate.
        headers = dict(SSE_HEADERS)
        origin = request.headers.get("Origin")
        if origin:
            headers |= {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}
        r = web.StreamResponse(status=200, headers=headers)
        await r.prepare(request)
        return r

    try:
        try:
            while True:
                try:
                    kind, val = await nxt()
                except StopAsyncIteration:
                    break
                if resp is None:
                    resp = await begin()
                    await send(stream_chunk(llm.model, sid, {"role": "assistant", "content": ""}))
                if kind == "delta":
                    pieces += 1
                    if first_ms is None:
                        first_ms = (time.perf_counter() - t0) * 1000
                    await send(stream_chunk(llm.model, sid, {"content": val}))
                else:
                    tm = dict(val.get("timing") or {})
                    tm.setdefault("first_token_ms", None if first_ms is None else round(first_ms, 1))
                    tm["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    await send(stream_chunk(llm.model, sid, {}, val["choices"][0].get("finish_reason") or "stop", usage=val.get("usage"), timing=tm))
                    note = (f"{tm.get('prompt_tokens')} in, {tm.get('output_tokens')} out, {tm.get('tokens_per_s')} tokens/s, "
                            f"first piece after {tm.get('first_token_ms')} ms")
                    await send(b"[DONE]")
                    await resp.write_eof()
                    return resp, 200, note
            raise LLMError(502, "upstream_bad_answer", "The language model's answer ended without a last piece.")
        except _Gone:
            return (resp or web.Response(status=499)), 499, "the page went away"
        except (ConnectionResetError, ConnectionError):
            return (resp or web.Response(status=499)), 499, "the page went away"
        except asyncio.TimeoutError:
            if resp is None:
                if llm.state == "loading":
                    return _error(503, "loading", "The language model is still loading. Try again in a minute."), 503, "loading"
                return _error(504, "timeout", f"The language model did not answer in {app['llm_timeout']:.0f} seconds."), 504, "timeout"
            e = LLMError(504, "timeout", f"The language model did not finish in {app['llm_timeout']:.0f} seconds.")
        except LLMError as err:
            if resp is None:
                return _error(err.status, err.code, err.message), err.status, err.code
            e = err
        # an error after the first piece: say it in the stream, so the page can keep what it has and report
        try:
            await send({"error": {"message": e.message, "code": e.code, "type": "electric_sheep_llm"}})
            await send(b"[DONE]")
            await resp.write_eof()
        except (ConnectionResetError, ConnectionError, RuntimeError):
            pass
        return resp, e.status, f"{e.code} after {pieces} pieces"
    finally:
        try:
            await agen.aclose()
        except BaseException:
            pass


async def _warm(app, llm):
    """One tiny request when the server starts, so the first real one does not wait for the model to load (3.5 s on
    an L4, 57 s on a T4 in the owner's measurements). It holds the one-at-a-time gate while it runs; a request that
    comes in meanwhile waits for it (gate["warm"]) and is not turned away as busy."""
    gate = app["llm_gate"]
    if gate["busy"]:
        return
    gate["busy"] = gate["warm"] = True
    t0 = time.perf_counter()
    try:
        a = await asyncio.wait_for(llm.chat({"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 1, "temperature": 0.0}), timeout=300)
        tm = a.get("timing", {})
        print(f"llm {llm.model}: warm in {(time.perf_counter() - t0) * 1000:.0f} ms (load {tm.get('load_ms')} ms)", flush=True)
    except (LLMError, asyncio.TimeoutError) as e:
        print(f"llm {llm.model}: the warm-up request did not work ({getattr(e, 'message', None) or type(e).__name__}). The first request will say more.", flush=True)
    finally:
        gate["busy"] = gate["warm"] = False


def add_arguments(ap):
    g = ap.add_argument_group("language model (for talking to the 3D scene)",
                              "Served at /llm/v1 in the OpenAI chat-completions shape, behind the same token and origin rule as the stream.")
    g.add_argument("--llm-url", default=None,
                   help="forward to a language-model server that is already running: Ollama (http://127.0.0.1:11434), or any "
                        "OpenAI-compatible base (llama-server, LM Studio, NIM: http://127.0.0.1:8080/v1)")
    g.add_argument("--llm-key-file", default=None, help="file holding the key for --llm-url, sent as Authorization: Bearer")
    g.add_argument("--llm-model", default=None,
                   help=f"with --llm-url: the model name to send (default {DEFAULTS['ollama_model']}). Without --llm-url: a Hugging Face "
                        f"id or folder that this server loads itself with transformers ('default' = {DEFAULTS['local_model']}, "
                        "10 GB of weights; 'fake' = canned answers for testing). A model loaded here shares the GPU with the "
                        "diffusion engine: both slow down while it writes, and both must fit in its memory")
    g.add_argument("--llm-max-tokens", type=int, default=DEFAULTS["max_tokens"], help="the longest answer a request may ask for")
    g.add_argument("--llm-preload", action="store_true", help="local model: load it when the server starts, not at the first request")
    g.add_argument("--llm-api", default="auto", choices=("auto", "openai", "ollama", "llamacpp"),
                   help="how to speak to --llm-url. auto asks the address whether it is an Ollama (then Ollama's own API is used, "
                        "where the model's thinking can be switched off for certain) or llama.cpp's llama-server (then its prompt "
                        "cache, slot and thinking switch are used)")
    g.add_argument("--llm-slot", type=int, default=DEFAULTS["slot"],
                   help="llama-server: the slot every request is sent to, so its cached prompt stays in place (-1: let the server choose)")
    g.add_argument("--no-llm-warm", dest="llm_warm", action="store_false",
                   help="with --llm-url: do not send one tiny request at start. By default one is sent, so the model is loaded "
                        "before the first real request")
    g.add_argument("--llm-extra", default=None,
                   help="JSON object added to every upstream request, for example '{\"chat_template_kwargs\": {\"enable_thinking\": false}}' "
                        "for llama-server")
    g.add_argument("--llm-ctx", type=int, default=DEFAULTS["num_ctx"], help="Ollama: context length in tokens. Local model: the longest prompt taken, in tokens")
    g.add_argument("--llm-dtype", default=None, choices=("bf16", "fp16", "fp32"),
                   help="local model: number format (default bf16 on CUDA, fp16 on MPS, fp32 on the CPU)")
    g.add_argument("--llm-4bit", action="store_true", help="local model: load in 4 bits with bitsandbytes (CUDA only, untested)")
    g.add_argument("--llm-timeout", type=float, default=DEFAULTS["timeout"], help="seconds before a request is given up")


def build(args, engine_device: str):
    """The language model the options ask for, or None."""
    if args.llm_url:
        key = Path(args.llm_key_file).read_text().strip() if args.llm_key_file else ""
        try:
            extra = json.loads(args.llm_extra) if args.llm_extra else {}
        except ValueError:
            raise SystemExit("--llm-extra must be a JSON object.")
        if not isinstance(extra, dict):
            raise SystemExit("--llm-extra must be a JSON object.")
        return ProxyLLM(args.llm_url, args.llm_model or DEFAULTS["ollama_model"], key, args.llm_api, extra, args.llm_ctx,
                        getattr(args, "llm_slot", DEFAULTS["slot"]))
    if not args.llm_model:
        return None
    if args.llm_model == "fake":
        return FakeLLM()
    dev = str(engine_device)
    if dev in ("mock", "mlx") or dev.startswith("mlx"):     # engines that are not a torch device: pick the best one there is
        import torch
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = DEFAULTS["local_model"] if args.llm_model == "default" else args.llm_model
    return LocalLLM(model, dev, args.llm_dtype, args.llm_4bit, args.llm_ctx)


def setup(app, args, origin_allowed, engine_device: str):
    """Add the language-model routes to the server's app. They exist even with no model, and then answer 404 in words."""
    llm = build(args, engine_device)
    app["llm"], app["llm_gate"], app["llm_origin_allowed"] = llm, {"busy": False}, origin_allowed
    app["llm_timeout"], app["llm_max_tokens"] = max(0.05, args.llm_timeout), max(1, args.llm_max_tokens)
    app.router.add_get("/llm/v1/models", models)
    app.router.add_post("/llm/v1/chat/completions", chat_completions)
    if llm is None:
        return

    async def on_start(app):
        await llm.start()
        if isinstance(llm, LocalLLM) and args.llm_preload:
            llm.begin_load(asyncio.get_running_loop()).add_done_callback(lambda f: f.cancelled() or f.exception())  # already printed
        if isinstance(llm, ProxyLLM) and getattr(args, "llm_warm", True):
            app["llm_warm_task"] = asyncio.ensure_future(_warm(app, llm))

    async def on_stop(app):
        t = app.get("llm_warm_task")
        if t is not None and not t.done():
            t.cancel()
        await llm.close()

    app.on_startup.append(on_start); app.on_cleanup.append(on_stop)
    where = f"forwarding to {llm.shown}" if isinstance(llm, ProxyLLM) else ("canned answers" if isinstance(llm, FakeLLM) else f"loaded here on {llm.device}")
    print(f"language model: {llm.model} ({where}) at /llm/v1", flush=True)
