"""What kind of NAT is this machine behind? One command, no installs:

    python3 cloud/nat_probe.py

It sends STUN binding requests from ONE local UDP port to several public STUN servers and prints the public
address and port each of them saw. The direct path (WebRTC, see cosmos_stream/rtc.py) can only work without a TURN
server if those answers agree:

  same address and port from every server   the NAT gives this port one public mapping whoever it talks to
                                             ("endpoint-independent"). A browser can reach it after both sides
                                             have sent a packet. Direct should work with STUN alone.
  different ports (or addresses)             the NAT makes a new mapping per destination ("symmetric"). The port a
                                             STUN server sees is not the port a browser would have to send to.
                                             Direct then works only when the browser's own network is an easy one;
                                             otherwise it needs a TURN server (--ice-servers) or the relay.
  no answers                                 UDP does not get out at all. Direct cannot work; use the tunnel or relay.

It cannot tell how the NAT filters incoming packets; WebRTC's own checks deal with that. Exit code: 0 same mapping,
1 different mappings, 2 no answers.
"""
import argparse
import os
import socket
import struct
import sys
import time

SERVERS = ["stun.l.google.com:19302", "stun1.l.google.com:19302", "stun.cloudflare.com:3478", "stun.cloudflare.com:53"]
MAGIC = 0x2112A442


def request() -> tuple[bytes, bytes]:
    tid = os.urandom(12)
    return struct.pack("!HHI", 0x0001, 0, MAGIC) + tid, tid          # binding request, no attributes


def mapped(data: bytes, tid: bytes):
    """The address in a binding success response: XOR-MAPPED-ADDRESS, or the old MAPPED-ADDRESS. IPv4 only."""
    if len(data) < 20:
        return None
    kind, length, magic = struct.unpack("!HHI", data[:8])
    if kind != 0x0101 or data[8:20] != tid:
        return None
    at, end, plain = 20, min(len(data), 20 + length), None
    while at + 4 <= end:
        a, n = struct.unpack("!HH", data[at:at + 4]); v = data[at + 4:at + 4 + n]
        if a in (0x0020, 0x0001) and len(v) >= 8 and v[1] == 1:
            port, raw = struct.unpack("!H", v[2:4])[0], v[4:8]
            if a == 0x0020:
                port ^= MAGIC >> 16; raw = bytes(x ^ y for x, y in zip(raw, struct.pack("!I", MAGIC)))
                return socket.inet_ntoa(raw), port
            plain = (socket.inet_ntoa(raw), port)
        at += 4 + n + (-n % 4)
    return plain


def probe(servers, timeout=2.0, tries=2, bind=("0.0.0.0", 0)):
    """[(server, (ip, port) or None, ms or None, note)] with every request sent from the same local port."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(bind)
    out = []
    for name in servers:
        host, _, port = name.rpartition(":")
        try:
            addr = socket.getaddrinfo(host, int(port), socket.AF_INET, socket.SOCK_DGRAM)[0][4]
        except OSError as e:
            out.append((name, None, None, f"name not found ({e})")); continue
        got, ms = None, None
        for _ in range(tries):
            req, tid = request(); t0 = time.perf_counter()
            try:
                s.sendto(req, addr)
            except OSError as e:
                out.append((name, None, None, f"could not send ({e})")); break
            s.settimeout(timeout)
            try:
                while got is None:
                    data, frm = s.recvfrom(2048)
                    got = mapped(data, tid)
            except (socket.timeout, OSError):
                continue
            ms = (time.perf_counter() - t0) * 1000
            break
        else:
            out.append((name, None, None, "no answer")); continue
        if got is not None:
            out.append((name, got, ms, ""))
    local = s.getsockname(); s.close()
    return out, local


def verdict(results) -> tuple[int, str]:
    seen = {r[1] for r in results if r[1]}
    if not seen:
        return 2, "No STUN server answered: UDP does not get out of this machine. The direct path cannot work here. Use the tunnel or the relay."
    if len([r for r in results if r[1]]) < 2:
        return 2, "Only one server answered, so the mappings cannot be compared. Run it again."
    if len(seen) == 1:
        ip, port = next(iter(seen))
        return 0, (f"Same public address and port from every server ({ip}:{port}): an endpoint-independent mapping. "
                   "The direct path should work with STUN alone, unless the browser's own network is a symmetric NAT or blocks UDP.")
    if len({ip for ip, _ in seen}) > 1:
        return 1, "The servers saw different public ADDRESSES: a symmetric NAT with several exits. The direct path needs a TURN server (--ice-servers) here, or use the relay."
    return 1, ("The servers saw the same address but different PORTS: a symmetric NAT (a new mapping for every destination). "
               "The direct path works only if the browser's side has an easy NAT; to be sure, add a TURN server (--ice-servers) or use the relay.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("servers", nargs="*", default=SERVERS, help="host:port of STUN servers (default: Google and Cloudflare)")
    ap.add_argument("--timeout", type=float, default=2.0)
    a = ap.parse_args()
    results, local = probe(a.servers, a.timeout)
    print(f"local UDP port {local[1]}")
    for name, got, ms, note in results:
        print(f"  {name:28s} " + (f"saw {got[0]}:{got[1]}   ({ms:.0f} ms)" if got else note))
    code, text = verdict(results)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
