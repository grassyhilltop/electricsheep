"""The small parts of the network paths, without a browser or a network.

    python tests/test_net_units.py

Covers: cutting a binary message into data channel pieces and joining them again with pieces lost, out of order and
repeated (cosmos_stream/rtc.py); the --ice-servers option; the delay proxy; and cloud/nat_probe.py against two
stand-in STUN servers on this machine (UDP 8778 and 8779), one honest and one that reports a different port.
"""
import asyncio, importlib.util, os, random, socket, struct, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cosmos_stream import rtc

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


# ---- pieces
big = os.urandom(70_001)
pieces = rtc.split(7, big)
check("split: 16 kB pieces with an 8 byte header", len(pieces) == 5 and all(len(p) <= rtc.CHUNK + 8 for p in pieces))
j = rtc.Joiner()
out = [j.add(p) for p in pieces]
check("join: whole again, only after the last piece", out[:-1] == [None] * 4 and out[-1] == big)
j = rtc.Joiner(); mixed = pieces[:]; random.Random(1).shuffle(mixed)
check("join: pieces in any order", [x for x in (j.add(p) for p in mixed) if x] == [big])
j = rtc.Joiner()
check("join: a repeated piece changes nothing", [j.add(p) for p in [pieces[0], pieces[0], *pieces[1:]]][-1] == big)
j = rtc.Joiner(); small = rtc.split(8, b"tiny")
check("join: a one-piece message passes straight through", j.add(small[0]) == b"tiny")
j = rtc.Joiner(keep=4)
for mid in range(10, 16):                    # six messages that each lose their last piece
    for p in rtc.split(mid, big)[:-1]:
        j.add(p)
check("join: an unfinished message is dropped, at most 4 are kept", len(j.parts) == 4 and j.lost == 2)
whole = [j.add(p) for p in rtc.split(99, big)][-1]
check("join: the next whole message still arrives", whole == big)
check("join: nonsense is ignored", j.add(b"abc") is None and j.add(struct.pack("<IHH", 1, 5, 2) + b"x") is None and j.add(struct.pack("<IHH", 1, 0, 0)) is None)
check("join: a message that claims to be huge is refused", j.add(struct.pack("<IHH", 5, 0, 60000) + b"x") is None)

# ---- --ice-servers
d = rtc.parse_ice_servers(None)
check("ice servers: two public STUN servers by default", "stun:stun.l.google.com:19302" in d[0]["urls"] and "stun:stun.cloudflare.com:3478" in d[0]["urls"])
t = rtc.parse_ice_servers('[{"urls":"turn:t.example:3478","username":"u","credential":"p"}]')
check("ice servers: a TURN server with its name and password", t == [{"urls": ["turn:t.example:3478"], "username": "u", "credential": "p"}])
check("ice servers: an empty list means none", rtc.parse_ice_servers("[]") == [])
try:
    rtc.parse_ice_servers("{oops"); bad = False
except SystemExit:
    bad = True
check("ice servers: text that is not JSON stops the server with a message", bad)

# ---- NAT probe against stand-in STUN servers
spec = importlib.util.spec_from_file_location("nat_probe", ROOT / "cloud" / "nat_probe.py"); nat = importlib.util.module_from_spec(spec); spec.loader.exec_module(nat)


def fake_stun(port, shift, stop, old_style=False):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", port)); s.settimeout(0.2)
    while not stop.is_set():
        try:
            data, frm = s.recvfrom(2048)
        except socket.timeout:
            continue
        tid, p = data[8:20], frm[1] + shift
        ip = socket.inet_aton(frm[0])
        if old_style:
            attr = struct.pack("!HHBBH", 0x0001, 8, 0, 1, p) + ip
        else:
            attr = struct.pack("!HHBBH", 0x0020, 8, 0, 1, p ^ (nat.MAGIC >> 16)) + bytes(a ^ b for a, b in zip(ip, struct.pack("!I", nat.MAGIC)))
        s.sendto(struct.pack("!HHI", 0x0101, len(attr), nat.MAGIC) + tid + attr, frm)
    s.close()


stop = threading.Event()
for port, shift, old in ((8778, 0, False), (8779, 0, True)):
    threading.Thread(target=fake_stun, args=(port, shift, stop, old), daemon=True).start()
time.sleep(0.3)
res, local = nat.probe(["127.0.0.1:8778", "127.0.0.1:8779"], timeout=1, bind=("127.0.0.1", 0))
code, text = nat.verdict(res)
check("nat probe: reads both kinds of STUN answer and sees its own port", [r[1] for r in res] == [("127.0.0.1", local[1])] * 2, str(res))
check("nat probe: same mapping from both servers is reported as good for direct", code == 0 and "endpoint-independent" in text)
stop.set(); time.sleep(0.5); stop = threading.Event()
for port, shift in ((8778, 0), (8779, 7)):
    threading.Thread(target=fake_stun, args=(port, shift, stop), daemon=True).start()
time.sleep(0.3)
res, local = nat.probe(["127.0.0.1:8778", "127.0.0.1:8779"], timeout=1, bind=("127.0.0.1", 0))
code, text = nat.verdict(res)
check("nat probe: different ports are reported as a symmetric NAT", code == 1 and "symmetric" in text, text)
stop.set(); time.sleep(0.5)
res, _ = nat.probe(["127.0.0.1:8778", "127.0.0.1:8779"], timeout=0.3, tries=1, bind=("127.0.0.1", 0))
check("nat probe: no answers are reported as no UDP", nat.verdict(res)[0] == 2)


# ---- the delay proxy: bytes arrive whole, in order, and late by the asked time each way
async def proxy_test():
    async def echo(r, w):
        while data := await r.read(65536):
            w.write(data); await w.drain()
        w.close()
    srv = await asyncio.start_server(echo, "127.0.0.1", 8776)
    proxy = subprocess.Popen([sys.executable, str(ROOT / "tests" / "delay_proxy.py"), "--listen", "8777", "--to", "8776", "--ms", "60"], stdout=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                r, w = await asyncio.open_connection("127.0.0.1", 8777); break
            except OSError:
                await asyncio.sleep(0.1)
        blob = os.urandom(300_000); t0 = time.perf_counter()
        w.write(b"ping"); await w.drain(); first = await r.readexactly(4); rtt = (time.perf_counter() - t0) * 1000
        w.write(blob); await w.drain(); back = await r.readexactly(len(blob))
        w.close()
        return first == b"ping" and back == blob, rtt
    finally:
        proxy.terminate(); srv.close()

ok, rtt = asyncio.run(proxy_test())
check("delay proxy: bytes come back whole and in order", ok)
check("delay proxy: 60 ms each way is about 120 ms there and back", 115 <= rtt <= 220, f"{rtt:.0f} ms")

print("\nall passed" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
