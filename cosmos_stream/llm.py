"""A small language-model door on the stream server, for the studio's "talk to the 3D scene" feature.

The page sends an OpenAI chat-completions request and gets one back:

    GET  /llm/v1/models
    POST /llm/v1/chat/completions   {"model", "messages", "temperature", "max_tokens", "stream": false}

Two ways to answer it:

  proxy   --llm-url <base>      forward to a language-model server that is already running (Ollama, llama.cpp's
                                llama-server, LM Studio, NVIDIA NIM). This is the default advice: it is the path that
                                was measured in the owner's other projects, and it is the same on a Mac and on Colab.
  local   --llm-model <hf id>   no --llm-url: load the model here with transformers and run it on its own thread.
                                It shares the GPU with the diffusion engine, so both get slower while it writes.

Rules the door keeps, the same as the WebSocket: the Origin allow-list, and the server's token (sent as
"Authorization: Bearer <token>", compared in constant time; a server without a token, as on a Mac, needs no header).
The request body is at most 64 KB, one request runs at a time (a second one gets HTTP 429), a request ends after 120 s
or when the page drops it, a local model that is still loading answers HTTP 503 "loading" at once, and only these fields are passed on: model, messages, temperature, max_tokens, top_p, stop, response_format; stream is
always false. Neither the token nor the upstream key is ever printed.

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
}
BODY_LIMIT = 64 * 1024
ANSWER_LIMIT = 2 * 2**20        # what we are willing to read back from the upstream
FORWARD = ("model", "messages", "temperature", "max_tokens", "top_p", "stop", "response_format")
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
    return out


def openai_answer(model: str, content: str, finish: str, prompt_tokens: int, output_tokens: int, timing: dict) -> dict:
    return {"id": f"chatcmpl-{int(time.time() * 1000)}", "object": "chat.completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": output_tokens, "total_tokens": prompt_tokens + output_tokens},
            "timing": timing}


def make_timing(model, prompt_tokens, output_tokens, prompt_ms, output_ms, load_ms, total_ms) -> dict:
    """The same keys mantisclaw reports, so each spoken scene change can be timed on the page."""
    tps = round(output_tokens / (output_ms / 1000.0), 1) if output_tokens and output_ms and output_ms > 0 else None
    r = lambda v: None if v is None else round(v, 1)
    return {"model": model, "prompt_tokens": prompt_tokens, "output_tokens": output_tokens, "prompt_ms": r(prompt_ms),
            "output_ms": r(output_ms), "load_ms": r(load_ms), "tokens_per_s": tps, "total_ms": r(total_ms)}


# ---- proxy -------------------------------------------------------------------------------------------------------------
class ProxyLLM:
    """Forwards to a language-model server. Two dialects:

    openai   POST <base>/chat/completions, as llama-server, LM Studio, vLLM and NIM speak it.
    ollama   POST <root>/api/chat, Ollama's own API. It is used for Ollama because that is where "think": false is
             certain to work: the Nemotron tag thinks by default, and with thinking on a request took about 12 times
             longer in the owner's measurements.
    With --llm-api auto (the default) the server asks <root>/api/version once; an Ollama answers it.
    """
    kind = "proxy"

    def __init__(self, url: str, model: str, key: str = "", api: str = "auto", extra: dict | None = None,
                 num_ctx: int = DEFAULTS["num_ctx"]):
        u = urlsplit(url)
        if u.scheme not in ("http", "https") or not u.netloc:
            raise SystemExit("--llm-url must be an http or https address, for example http://127.0.0.1:11434")
        self.base = url.rstrip("/")
        self.root = self.base[:-3].rstrip("/") if self.base.endswith("/v1") else self.base
        # The address as it is printed and told to the page: no user name, password or query, which may hold a secret.
        host = f"[{u.hostname}]" if ":" in (u.hostname or "") else (u.hostname or "")
        self.shown = f"{u.scheme}://{host}{':' + str(u.port) if u.port else ''}{u.path.rstrip('/')}"
        self.model, self.key, self.api, self.extra, self.num_ctx = model, key, api, dict(extra or {}), num_ctx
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

    async def chat(self, req: dict) -> dict:
        t0 = time.perf_counter()
        dialect = await self._dialect()
        if dialect == "ollama":
            return await self._chat_ollama(req, t0)
        body = {**self.extra, **{k: req[k] for k in FORWARD if k in req}, "model": self.model, "stream": False}
        status, data = await self._post(self.base + "/chat/completions", body)
        if status != 200:
            raise LLMError(502, "upstream_error", f"The language model answered with HTTP {status}. {self._why(data)}".strip())
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (TypeError, KeyError, IndexError):
            raise LLMError(502, "upstream_bad_answer", "The language model's answer was not a chat completion.")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        num = lambda v: int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0
        pt, ot = num(usage.get("prompt_tokens")), num(usage.get("completion_tokens"))
        total = (time.perf_counter() - t0) * 1000
        # An OpenAI-style server does not say how the time was split, so only the total is known here.
        return openai_answer(self.model, strip_think(content if isinstance(content, str) else ""), choice.get("finish_reason") or "stop", pt, ot,
                             make_timing(self.model, pt, ot, None, None, None, total)
                             | ({"tokens_per_s": round(ot / (total / 1000), 1)} if ot and total > 0 else {}))

    async def _chat_ollama(self, req: dict, t0: float) -> dict:
        options = {"num_ctx": self.num_ctx, "temperature": req.get("temperature", DEFAULTS["temperature"]), "num_predict": req["max_tokens"]}
        if "top_p" in req:
            options["top_p"] = req["top_p"]
        if "stop" in req:
            options["stop"] = req["stop"]
        extra_options = self.extra.get("options") if isinstance(self.extra.get("options"), dict) else {}
        # --llm-extra wins over the defaults (keep_alive, think), never over the model, the messages or the request's own settings.
        body = {"keep_alive": DEFAULTS["keep_alive"], **self.extra, "model": self.model, "stream": False, "messages": req["messages"],
                "options": {**extra_options, **options}}
        rf = req.get("response_format") or {}
        if rf.get("type") == "json_object":
            body["format"] = "json"
        elif rf.get("type") == "json_schema":
            schema = (rf.get("json_schema") or {}).get("schema") if isinstance(rf.get("json_schema"), dict) else None
            body["format"] = schema if isinstance(schema, dict) else "json"
        if self.think_field and "think" not in body:
            body["think"] = False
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
        ms = lambda k: data[k] / 1e6 if isinstance(data.get(k), (int, float)) else None
        num = lambda k: int(data[k]) if isinstance(data.get(k), (int, float)) else 0
        pt, ot = num("prompt_eval_count"), num("eval_count")
        finish = "length" if data.get("done_reason") == "length" else "stop"
        return openai_answer(self.model, strip_think(content if isinstance(content, str) else ""), finish, pt, ot,
                             make_timing(self.model, pt, ot, ms("prompt_eval_duration"), ms("eval_duration"), ms("load_duration"),
                                         (time.perf_counter() - t0) * 1000))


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

    def _generate(self, req: dict, cancel: threading.Event) -> dict:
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

    async def chat(self, req: dict) -> dict:
        loop = asyncio.get_running_loop()
        try:        # loading may take minutes (a download); the request gives up, the loading goes on
            await asyncio.shield(self.begin_load(loop))
        except asyncio.CancelledError:
            raise
        except Exception:
            raise LLMError(503, "load_failed", f"The language model did not load. {self.load_error}")
        cancel = threading.Event()
        fut = loop.run_in_executor(self.pool, self._generate, req, cancel)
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

    def __init__(self):
        self.model = "fake"

    async def start(self): pass
    async def close(self): pass

    async def chat(self, req: dict) -> dict:
        t0 = time.perf_counter()
        words = next((m["content"] for m in reversed(req["messages"]) if m["role"] == "user"), "").lower()
        ask = words.rsplit("request:", 1)[-1]           # the page sends "Scene now: ... Request: ..."; pick by the request
        spec = next((s for k, s in self.SCENES.items() if k in ask), self.DEFAULT)
        text = json.dumps(spec, separators=(",", ":"))
        await asyncio.sleep(0.2)
        n_in, n_out = sum(len(m["content"]) for m in req["messages"]) // 4, len(text) // 4
        ms = (time.perf_counter() - t0) * 1000
        return openai_answer("fake", text, "stop", n_in, n_out, make_timing("fake", n_in, n_out, 0.0, ms, 0.0, ms))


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
    if gate["busy"]:           # no await between this test and the line that sets it, so two requests cannot both pass
        return _error(429, "busy", "The language model is busy with another request. Try again when it has answered.")
    gate["busy"] = True
    t0 = time.perf_counter()
    status, note = 200, ""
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
    g.add_argument("--llm-api", default="auto", choices=("auto", "openai", "ollama"),
                   help="how to speak to --llm-url. auto asks the address whether it is an Ollama and then uses Ollama's own API, "
                        "where the model's thinking can be switched off for certain")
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
        return ProxyLLM(args.llm_url, args.llm_model or DEFAULTS["ollama_model"], key, args.llm_api, extra, args.llm_ctx)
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

    async def on_stop(app):
        await llm.close()

    app.on_startup.append(on_start); app.on_cleanup.append(on_stop)
    where = f"forwarding to {llm.shown}" if isinstance(llm, ProxyLLM) else ("canned answers" if isinstance(llm, FakeLLM) else f"loaded here on {llm.device}")
    print(f"language model: {llm.model} ({where}) at /llm/v1", flush=True)
