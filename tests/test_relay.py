"""The relay's room rules, spoken to directly (no model server, no browser).

    python tests/test_relay.py ws://127.0.0.1:8778 [ws://127.0.0.1:8779 <secret>]

The first address is a relay without a secret (cd relay && npx wrangler dev --local --port 8778). The optional second
one is a relay started with a secret and a tiny data cap:
    npx wrangler dev --local --port 8779 --var RELAY_SECRET:<secret> --var MAX_ROOM_GB:0.00001
Both were run against the Worker in wrangler's local runtime, not against Cloudflare's network.
"""
import asyncio, json, secrets, sys

import aiohttp

FAILS = []
MARK = "\x01"


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


async def status(http, url, **kw):
    try:
        ws = await http.ws_connect(url, **kw)
        return 101, ws
    except aiohttp.WSServerHandshakeError as e:
        return e.status, None


async def nxt(ws, t=3):
    return await asyncio.wait_for(ws.receive(), t)


async def main():
    base = sys.argv[1].rstrip("/")
    http_base = base.replace("ws", "http", 1)
    key = {"X-Room-Key": secrets.token_urlsafe(24)}
    async with aiohttp.ClientSession() as http:
        room = secrets.token_urlsafe(18)
        r = await (await http.get(f"{http_base}/health")).json()
        check("relay answers /health", r.get("name") == "electric-sheep-relay")
        check("a room name that is too short is not found", (await http.get(f"{http_base}/room/short/health")).status == 404)
        h = await (await http.get(f"{http_base}/room/{room}/health")).json()
        check("a room without a server says so", h == h | {"name": "electric-sheep", "relay": True, "server": False, "token_required": True})
        code, _ = await status(http, f"{base}/room/{room}/ws")
        check("a page cannot open a room", code == 404, str(code))
        code, _ = await status(http, f"{base}/room/{room}?role=server")
        check("the server side has to bring a room key", code == 400, str(code))
        code, _ = await status(http, f"{base}/room/{room}?role=server", headers=key | {"Origin": "https://grassyhilltop.github.io"})
        check("a web page cannot be the server side", code == 403, str(code))
        code, srv = await status(http, f"{base}/room/{room}?role=server", headers=key)
        check("the server opens the room", code == 101, str(code))
        h = await http.get(f"{http_base}/room/{room}/health", headers={"Origin": "https://grassyhilltop.github.io"})
        check("the room now shows its server, readable from the studio page's origin",
              (await h.json())["server"] is True and h.headers.get("Access-Control-Allow-Origin") == "https://grassyhilltop.github.io")
        code, _ = await status(http, f"{base}/room/{room}/ws", headers={"Origin": "https://evil.example"})
        check("a page from an origin that is not on the list is refused", code == 403, str(code))
        code, _ = await status(http, f"{base}/room/{room}?role=server", headers={"X-Room-Key": secrets.token_urlsafe(24)})
        check("another server cannot take the room", code == 403, str(code))

        HELLO = '{"type":"hello","token":"t"}'
        accept = lambda i: MARK + json.dumps({"event": "accept", "id": i})

        async def quiet(ws, t=0.4):          # nothing arrives on ws for a moment
            try:
                return str(await nxt(ws, t))
            except asyncio.TimeoutError:
                return ""

        code, page = await status(http, f"{base}/room/{room}/ws", headers={"Origin": "https://grassyhilltop.github.io"})
        got = await quiet(srv)
        check("a page that joins and says nothing is not announced to the server", code == 101 and got == "", got)
        await page.send_str(HELLO)
        m = await nxt(srv)
        opened = json.loads(m.data[1:]) if m.data.startswith(MARK) else {}
        check("its first message reaches the server inside 'open', with the page's origin",
              opened.get("event") == "open" and opened.get("origin") == "https://grassyhilltop.github.io" and opened.get("hello") == HELLO, str(m))
        await page.send_str("too early"); got = await quiet(srv)
        check("until the server accepts it, nothing else the page says is passed on", got == "", got)
        await srv.send_str(accept(opened["id"]))
        await srv.send_bytes(b"out" * 30000); await srv.send_str("hi")
        a, b = await nxt(page), await nxt(page)
        check("after 'accept': text and binary reach the page unchanged, in order", a.data == b"out" * 30000 and b.data == "hi")
        await page.send_str("text"); await page.send_bytes(b"\x00\x01frame" * 5000)
        a, b = await nxt(srv), await nxt(srv)
        check("text and binary reach the server unchanged, in order", a.data == "text" and b.data == b"\x00\x01frame" * 5000)
        await page.send_str(MARK + '{"event":"close","id":1}'); await page.send_str("after")
        a = await nxt(srv)
        check("a page cannot fake the relay's own messages", a.data == "after", str(a))
        h = await (await http.get(f"{http_base}/room/{room}/health")).json()
        check("the room shows that a page is in it", h["busy"] is True)

        # Someone who knows the room but not the token: the page that is streaming must stay.
        code, bad = await status(http, f"{base}/room/{room}?role=page")
        await bad.send_str('{"type":"hello","token":"wrong"}')
        m = await nxt(srv); ev = json.loads(m.data[1:])
        got = await quiet(page)
        check("a second page that only joined and said hello does not push the first one out", ev.get("event") == "open" and got == "", f"{ev} {got}")
        await srv.send_str(MARK + json.dumps({"event": "kick", "id": ev["id"], "text": "no"}))
        a = await nxt(bad); c = await nxt(bad)
        closed = (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED)
        check("the server refuses it: it gets the server's text and is closed", a.data == "no" and c.type in closed, f"{a} {c}")
        a = await nxt(srv)
        check("and the server is told that it is gone", json.loads(a.data[1:]) == {"event": "close", "id": ev["id"]}, str(a))
        await srv.send_str("still one"); await page.send_str("still here")
        a, b = await nxt(page), await nxt(srv)
        check("the first page is still the one in the room, both ways", a.data == "still one" and b.data == "still here", f"{a} {b}")
        code, silent = await status(http, f"{base}/room/{room}?role=page")
        await silent.send_bytes(b"not a hello"); a = await nxt(silent)
        check("a first message that is not text closes the page", a.type in closed, str(a))

        code, page2 = await status(http, f"{base}/room/{room}?role=page")
        await page2.send_str(HELLO)
        m = await nxt(srv); ev2 = json.loads(m.data[1:])
        await srv.send_str(accept(ev2["id"]))
        a = await nxt(page); c = await nxt(page)
        check("a second page the server accepts takes over: the first is told why and closed",
              ev2.get("event") == "open" and ev2["id"] != opened["id"] and json.loads(a.data).get("code") == "replaced" and c.type in closed, f"{ev2} {a} {c}")
        await srv.send_str("to two"); a = await nxt(page2)
        check("the server's messages now go to the second page", a.data == "to two")
        await srv.send_str(MARK + json.dumps({"event": "kick", "id": ev2["id"]}))
        a = await nxt(page2)
        check("the server can close a page", a.type in closed, str(a))
        a = await nxt(srv)
        check("and is told that the page is gone", json.loads(a.data[1:]) == {"event": "close", "id": ev2["id"]}, str(a))

        code, page3 = await status(http, f"{base}/room/{room}/ws"); await page3.send_str(HELLO)
        m = await nxt(srv); await srv.send_str(accept(json.loads(m.data[1:])["id"])); await asyncio.sleep(0.2)
        code, srv2 = await status(http, f"{base}/room/{room}?role=server", headers=key)
        a = await nxt(srv); b = await nxt(page3)
        check("the same server reconnecting takes its room back; the old socket and its page are closed", code == 101 and a.type in closed and b.type in closed, f"{code} {a} {b}")
        code, page4 = await status(http, f"{base}/room/{room}/ws"); await page4.send_str(HELLO)
        m = await nxt(srv2); await srv2.send_str(accept(json.loads(m.data[1:])["id"])); await asyncio.sleep(0.2)
        await srv2.close(); a = await nxt(page4)
        check("when the server leaves, the page is closed", a.type in closed, str(a))
        await asyncio.sleep(0.3)
        h = await (await http.get(f"{http_base}/room/{room}/health")).json()
        check("and the room shows no server", h["server"] is False)

        if len(sys.argv) > 3:
            sbase, secret = sys.argv[2].rstrip("/"), sys.argv[3]
            room = secrets.token_urlsafe(18)
            code, _ = await status(http, f"{sbase}/room/{room}?role=server", headers=key)
            check("with a secret set: no secret, no room", code == 401, str(code))
            code, _ = await status(http, f"{sbase}/room/{room}?role=server", headers=key | {"Authorization": "Bearer wrong"})
            check("with a secret set: a wrong secret is refused", code == 401, str(code))
            code, srv = await status(http, f"{sbase}/room/{room}?role=server", headers=key | {"Authorization": "Bearer " + secret})
            check("with a secret set: the right secret opens the room", code == 101, str(code))
            code, page = await status(http, f"{sbase}/room/{room}/ws"); await page.send_str(HELLO)
            m = await nxt(srv); await srv.send_str(accept(json.loads(m.data[1:])["id"])); await asyncio.sleep(0.2)
            check("a page needs no secret, only the room's name", code == 101, str(code))
            for _ in range(4):
                await page.send_bytes(b"x" * 4000)
            got = []
            for _ in range(8):
                m = await nxt(srv); got.append(m)
                if m.type in closed:
                    break
            a = await nxt(page)
            check("the data cap closes the room on both sides", got[-1].type in closed and got[-1].data == 4008 and a.type in closed, f"{got[-1]} {a}")
            auth = {"Authorization": "Bearer " + secret}
            code, _ = await status(http, f"{sbase}/room/{room}?role=server", headers=key | auth)
            check("after a cap the room rests: its own server cannot open it again at once", code == 429, str(code))
            code, _ = await status(http, f"{sbase}/room/{room}?role=server", headers=auth | {"X-Room-Key": secrets.token_urlsafe(24)})
            check("and another server cannot take the resting room", code == 403, str(code))
    print("\nall passed" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    return 1 if FAILS else 0


sys.exit(asyncio.run(main()))
