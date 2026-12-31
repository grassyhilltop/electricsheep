"""The direct path: a WebRTC peer connection between the studio page and this server, so frames travel over UDP
from the browser to the machine and back without a tunnel in between.

The WebSocket stays: the page says hello on it (with the token), and only then may it send an offer. The page opens
two data channels:

  "frames"  unordered, no retransmits. Carries the same binary messages as the WebSocket, cut into pieces:
            uint32 message number, uint16 piece index, uint16 piece count (little endian), then at most CHUNK bytes.
            A message with a missing piece is dropped: the next frame replaces it anyway.
  "ctl"     ordered and reliable. Carries the same text messages as the WebSocket.

Needs aiortc (pip install aiortc). Without it the server runs as before and tells the page that it has no direct path.
"""
from __future__ import annotations

import asyncio
import json
import struct
import time

CHUNK = 16000                       # bytes of payload per piece: under every browser's data channel message limit
HEAD = struct.Struct("<IHH")
DEFAULT_ICE = [{"urls": ["stun:stun.l.google.com:19302", "stun:stun.cloudflare.com:3478"]}]
MAX_BUFFERED = 1_000_000            # bytes waiting in the frames channel before new frames are dropped instead of queued

try:
    import aiortc                   # noqa: F401
    AVAILABLE, WHY_NOT = True, ""
except Exception as e:              # not installed, or one of its native parts is missing
    AVAILABLE, WHY_NOT = False, f"aiortc is not installed ({type(e).__name__}: {e}). Install it with: pip install aiortc"


GATHER_S = 2.0                      # how long the server waits for its STUN and TURN servers before it answers


def _quick_gather():
    """aioice waits 5 s for STUN servers that do not answer, and aiortc answers only after that: on a network that
    blocks them the page's 5 s of patience would be used up by waiting. Two seconds is plenty for a server that is
    there. Done once; left alone if aioice's code no longer looks like this."""
    try:
        import inspect
        from aioice import ice
        f = ice.Connection.get_component_candidates
        if getattr(f, "_es_quick", False) or inspect.signature(f).parameters["timeout"].default != 5:
            return

        async def quick(self, component, addresses, timeout=GATHER_S):
            return await f(self, component, addresses, timeout)

        quick._es_quick = True
        ice.Connection.get_component_candidates = quick
    except Exception:
        pass


def parse_ice_servers(text: str | None) -> list:
    """--ice-servers: a JSON list like the browser's iceServers, e.g.
    [{"urls":"stun:stun.l.google.com:19302"},{"urls":"turn:turn.example.com:3478","username":"u","credential":"p"}].
    None gives the public STUN servers; [] gives none (only addresses the two machines already have)."""
    if text is None:
        return [dict(s) for s in DEFAULT_ICE]
    try:
        v = json.loads(text)
    except ValueError as e:
        raise SystemExit(f"--ice-servers is not JSON: {e}")
    if not isinstance(v, list) or not all(isinstance(s, dict) and s.get("urls") for s in v):
        raise SystemExit('--ice-servers has to be a JSON list of {"urls": ...} objects')
    out = []
    for s in v:
        d = {"urls": s["urls"] if isinstance(s["urls"], list) else [s["urls"]]}
        for k in ("username", "credential"):
            if s.get(k):
                d[k] = str(s[k])
        out.append(d)
    return out


def split(msg_id: int, data: bytes) -> list[bytes]:
    """One binary message as data channel pieces."""
    n = max(1, -(-len(data) // CHUNK))
    return [HEAD.pack(msg_id & 0xFFFFFFFF, i, n) + data[i * CHUNK:(i + 1) * CHUNK] for i in range(n)]


class Joiner:
    """Puts pieces back together. Keeps at most `keep` unfinished messages; older ones are counted as lost."""

    def __init__(self, keep: int = 4, max_bytes: int = 4_500_000):
        self.parts: dict[int, list] = {}
        self.keep, self.max_bytes, self.lost, self.done = keep, max_bytes, 0, 0

    def add(self, piece: bytes) -> bytes | None:
        if len(piece) < HEAD.size:
            return None
        mid, i, n = HEAD.unpack_from(piece)
        if n == 0 or i >= n or n * CHUNK > self.max_bytes + CHUNK:
            return None
        if n == 1:
            self.done += 1
            return piece[HEAD.size:]
        slot = self.parts.get(mid)
        if slot is None:
            slot = self.parts[mid] = [[None] * n, 0]
            while len(self.parts) > self.keep:           # the oldest unfinished message will not be finished
                self.parts.pop(next(iter(self.parts))); self.lost += 1
        if len(slot[0]) != n or slot[0][i] is not None:
            return None
        slot[0][i] = piece[HEAD.size:]; slot[1] += 1
        if slot[1] < n:
            return None
        del self.parts[mid]; self.done += 1
        return b"".join(slot[0])


class Direct:
    """One peer connection for one authenticated page. All methods run on the event loop."""

    def __init__(self, ice_servers: list, on_binary, on_text, block: bool = False):
        from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection
        _quick_gather()
        cfg = RTCConfiguration(iceServers=[RTCIceServer(urls=s["urls"], username=s.get("username"), credential=s.get("credential"))
                                           for s in ice_servers])
        self.pc = RTCPeerConnection(cfg)
        self.on_binary, self.on_text, self.block = on_binary, on_text, block
        self.frames = self.ctl = None
        self.join = Joiner()
        self.next_id = 0
        self.sent = {"frames": 0, "text": 0, "dropped": 0}
        self.got = {"frames": 0, "text": 0}
        self.born = time.time()

        @self.pc.on("datachannel")
        def _channel(ch):
            if ch.label == "frames":
                self.frames = ch

                @ch.on("message")
                def _piece(data):
                    if isinstance(data, (bytes, bytearray)):
                        whole = self.join.add(bytes(data))
                        if whole is not None:
                            self.got["frames"] += 1; self.on_binary(whole)
            elif ch.label == "ctl":
                self.ctl = ch

                @ch.on("message")
                def _text(data):
                    if isinstance(data, str):
                        self.got["text"] += 1; self.on_text(data)

    @property
    def open(self) -> bool:
        return bool(self.frames and self.ctl and self.frames.readyState == "open" and self.ctl.readyState == "open"
                    and self.pc.connectionState == "connected")

    async def answer(self, offer: dict) -> dict:
        """Take the page's offer, return the answer. aiortc gathers its addresses before it answers (no trickle)."""
        from aiortc import RTCSessionDescription
        sdp = str(offer.get("sdp", ""))
        if self.block:              # test switch: behave like a network that lets no UDP through
            sdp = _without_candidates(sdp)
        await self.pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="offer"))
        await self.pc.setLocalDescription(await self.pc.createAnswer())
        local = self.pc.localDescription
        return {"type": local.type, "sdp": _without_candidates(local.sdp) if self.block else local.sdp}

    async def add_candidate(self, cand: dict):
        """One address the page found after it sent its offer."""
        from aiortc.sdp import candidate_from_sdp
        line = str((cand or {}).get("candidate") or "")
        if self.block or not line:
            return
        try:
            c = candidate_from_sdp(line.split(":", 1)[1] if line.startswith("candidate:") else line)
        except Exception:
            return
        c.sdpMid, c.sdpMLineIndex = cand.get("sdpMid"), cand.get("sdpMLineIndex")
        try:
            await self.pc.addIceCandidate(c)
        except Exception:
            pass

    def send_binary(self, data: bytes) -> bool:
        """False when the message was not sent (channel not open, or too much already waiting): the caller decides."""
        if not self.open:
            return False
        if self.frames.bufferedAmount > MAX_BUFFERED:
            self.sent["dropped"] += 1
            return True             # a frame that would only queue up is better lost
        self.next_id += 1
        for piece in split(self.next_id, data):
            self.frames.send(piece)
        self.sent["frames"] += 1
        return True

    def send_text(self, text: str) -> bool:
        if not self.open:
            return False
        self.ctl.send(text); self.sent["text"] += 1
        return True

    async def close(self):
        try:
            await self.pc.close()
        except Exception:
            pass


def _without_candidates(sdp: str) -> str:
    return "".join(line for line in sdp.splitlines(keepends=True) if not line.startswith(("a=candidate", "a=end-of-candidates")))
