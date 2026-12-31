"""Dial out to a relay (see relay/README.md) and serve the pages that join the same room there.

A cloud VM accepts no inbound connections, so the server opens one WebSocket to wss://<relay>/room/<id>?role=server
and keeps it. The relay forwards every message between that socket and the page in the room, unchanged. It adds four
small text messages of its own, marked by a first character U+0001 that no page message can start with:

  relay -> server   \\x01{"event":"open","id":n,"origin":"https://...","hello":"..."}   a page wants in; hello is its
                                                                                       first message, as text
                    \\x01{"event":"close","id":n}                          that page left
  server -> relay   \\x01{"event":"accept","id":n}                         let that page in (the one before it goes)
                    \\x01{"event":"kick","id":n,"text":"..."}              send that page the text, then close it

The token and the origin are checked here on "open", before "accept": until then the page that is streaming stays, so
someone who knows the room but not the token cannot push it out. An accepted page becomes a PageSocket, which looks
enough like an accepted aiohttp WebSocket for server.serve_socket: the hello (handed over again), the token check, the
takeover and the stream are the same code as for a direct connection.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import secrets

import aiohttp
from aiohttp import WSMessage, WSMsgType

MARK = "\x01"
RETRY_S = (1, 2, 4, 8, 15)


class PageSocket:
    def __init__(self, link, pid: int):
        self.link, self.pid = link, pid
        self.q: asyncio.Queue = asyncio.Queue(maxsize=256)
        self.closed = False

    # -- what the relay loop calls
    def feed(self, msg: WSMessage):
        if self.closed:
            return
        if self.q.full():           # the server is not keeping up: camera frames may go, text may not
            if msg.type == WSMsgType.BINARY:
                return
            try:
                self.q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self.q.put_nowait(msg)

    def end(self):
        if not self.closed:
            self.closed = True
            try:
                self.q.put_nowait(WSMessage(WSMsgType.CLOSE, None, None))
            except asyncio.QueueFull:
                pass

    # -- what serve_socket calls
    async def receive(self, timeout=None) -> WSMessage:
        if self.closed and self.q.empty():
            return WSMessage(WSMsgType.CLOSED, None, None)
        return await asyncio.wait_for(self.q.get(), timeout)

    def __aiter__(self):
        return self

    async def __anext__(self) -> WSMessage:
        msg = await self.receive()
        if msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.CLOSING):
            raise StopAsyncIteration
        return msg

    def _mine(self) -> bool:
        return not self.closed and self.link.page is self and self.link.ws is not None and not self.link.ws.closed

    async def send_str(self, text: str):
        if self._mine():
            await self.link.ws.send_str(text)

    async def send_bytes(self, data: bytes):
        if self._mine():
            await self.link.ws.send_bytes(data)

    async def send_json(self, obj):
        await self.send_str(json.dumps(obj))

    async def close(self):
        if self._mine():
            try:
                await self.link.ws.send_str(MARK + json.dumps({"event": "kick", "id": self.pid}))
            except Exception:
                pass
        self.end()


class RelayLink:
    def __init__(self, app, url: str, room: str, secret: str = "", hint: str = ""):
        self.app, self.room, self.secret, self.hint = app, room, secret, hint
        self.base = url.rstrip("/")
        # This server's hold on the room. Made from the stream token, so the same server restarted with the same token
        # and room gets its room back, and nobody without the token can take the room over.
        tok = app["token"] if app is not None else ""
        self.key = hashlib.sha256(f"room-key:{tok}:{room}".encode()).hexdigest() if tok else secrets.token_urlsafe(24)
        self.ws = None
        self.page: PageSocket | None = None
        self.state = "starting"
        self.tasks: set = set()

    @property
    def url(self) -> str:
        return f"{self.base}/room/{self.room}?role=server" + (f"&hint={self.hint}" if self.hint else "")

    async def run(self, serve_socket):
        tries = 0
        headers = {"X-Room-Key": self.key}
        if self.secret:
            headers["Authorization"] = "Bearer " + self.secret
        async with aiohttp.ClientSession() as http:
            while True:
                try:
                    self.ws = await http.ws_connect(self.url, headers=headers, heartbeat=20, max_msg_size=4_500_000)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    code = getattr(e, "status", None)
                    self.state = f"cannot reach the relay ({code or type(e).__name__})"
                    if code in (401, 403):
                        print(f"relay: refused ({code}). Check the relay secret and the room.", flush=True)
                    elif code == 429:
                        print("relay: the room reached the relay's time or data limit. It opens again after a pause; trying again.", flush=True)
                    await asyncio.sleep(RETRY_S[min(tries, len(RETRY_S) - 1)]); tries += 1
                    continue
                tries = 0; self.state = "in the room"
                print(f"relay: in room {self.room[:6]}… at {self.base}", flush=True)
                try:
                    async for msg in self.ws:
                        if msg.type == WSMsgType.TEXT and msg.data.startswith(MARK):
                            self._control(msg.data[1:], serve_socket)
                        elif msg.type in (WSMsgType.TEXT, WSMsgType.BINARY):
                            if self.page:
                                self.page.feed(msg)
                        elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                            break
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    print(f"relay: connection lost ({type(e).__name__}: {e})", flush=True)
                finally:
                    if self.page:
                        self.page.end(); self.page = None
                self.state = "reconnecting"
                await asyncio.sleep(1)

    def _later(self, coro):
        t = asyncio.create_task(coro)
        self.tasks.add(t); t.add_done_callback(self.tasks.discard)

    async def _say(self, text: str):
        try:
            if self.ws is not None and not self.ws.closed:
                await self.ws.send_str(text)
        except Exception:
            pass

    def _refuse(self, origin, hello):
        """Why this page may not come in (the error message it is sent), or None. The same two checks as
        server.serve_socket makes, made here first so that a refused page never displaces the one that is streaming."""
        if origin is not None and origin.rstrip("/") not in self.app["origins"]:
            return {"type": "error", "code": "origin", "message": f"This page may not use this server. Start the server with --origins {origin}"}
        try:
            h = json.loads(hello) if isinstance(hello, str) else None
        except ValueError:
            h = None
        tok = self.app["token"]
        if not isinstance(h, dict) or h.get("type") != "hello" or \
                (tok and not hmac.compare_digest(str(h.get("token", "")).encode(), tok.encode())):
            return {"type": "error", "code": "token", "message": "The server did not accept the token."}
        return None

    def _control(self, text: str, serve_socket):
        try:
            m = json.loads(text)
        except ValueError:
            return
        if m.get("event") == "open":
            pid, origin, hello = int(m.get("id", 0)), m.get("origin") or None, m.get("hello")
            why = self._refuse(origin, hello)
            if why:             # the page that is streaming is not touched
                self._later(self._say(MARK + json.dumps({"event": "kick", "id": pid, "text": json.dumps(why)})))
                return
            if self.page:
                self.page.end()
            page = self.page = PageSocket(self, pid)
            page.feed(WSMessage(WSMsgType.TEXT, hello, None))      # serve_socket reads the hello as from any socket

            async def serve():
                await self._say(MARK + json.dumps({"event": "accept", "id": pid}))      # before anything is sent to the page
                await serve_socket(self.app, page, origin=origin, via="relay")
            self._later(serve())
        elif m.get("event") == "close":
            if self.page and self.page.pid == m.get("id"):
                self.page.end(); self.page = None
