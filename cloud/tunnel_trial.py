"""Measure how long each way of exposing a local port takes to answer from outside, on this VM.

    python3 cloud/tunnel_trial.py --trials 3 --methods cf_quic,cf_http2,gradio --out trial.json

For every trial it starts a tiny local server, opens the tunnel, and records seconds until: the address is printed,
cloudflared reports a registered connection, the name resolves through DNS-over-HTTPS at 1.1.1.1, the name resolves
through this machine's own resolver, a request pointed at the DoH answer succeeds, and a plain request succeeds.
The gap between the last two is this machine's resolver remembering "no such name".
"""
import argparse, json, re, socket, subprocess, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=3); ap.add_argument("--methods", default="cf_quic,cf_http2,gradio")
ap.add_argument("--limit", type=int, default=150); ap.add_argument("--out", default="tunnel_trial.json"); ap.add_argument("--port", type=int, default=8991)
ap.add_argument("--early-probe", type=int, default=1, help="1: query the name through the system resolver from the first second (as the notebook did)")
a = ap.parse_args()


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b'{"name":"electric-sheep"}')
    def log_message(self, *x): pass


threading.Thread(target=HTTPServer(("127.0.0.1", a.port), H).serve_forever, daemon=True).start()
sh = lambda c, t=12: subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)


def doh(host):
    try:
        req = urllib.request.Request(f"https://1.1.1.1/dns-query?name={host}&type=A", headers={"accept": "application/dns-json"})
        ans = json.load(urllib.request.urlopen(req, timeout=5)).get("Answer", [])
        return next((x["data"] for x in ans if x.get("type") == 1), None)
    except Exception:
        return None


def sysdns(host):
    try:
        return socket.gethostbyname(host)
    except Exception:
        return None


def ok(cmd):
    try:
        return "electric-sheep" in sh(cmd).stdout
    except Exception:
        return False


def trial(method, early):
    r = {"method": method, "early_probe": bool(early)}; t0 = time.time(); el = lambda: round(time.time() - t0, 1); proc = None; url = None; log = f"/tmp/tunnel_{method}.log"
    open(log, "w").close()
    if method.startswith("cf"):
        proto = "--protocol http2 " if method == "cf_http2" else ""
        proc = subprocess.Popen(f"cloudflared tunnel --no-autoupdate {proto}--url http://127.0.0.1:{a.port} > {log} 2>&1", shell=True)
    else:
        try:
            import secrets, gradio
            from gradio import networking
            r["gradio"] = gradio.__version__
            url = networking.setup_tunnel("127.0.0.1", a.port, secrets.token_urlsafe(32), None, None)
            r["url_s"] = el()
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {e}"[:300]; return r
    while el() < a.limit:
        if proc and not url:
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log, errors="replace").read())
            if m: url = m.group(0); r["url_s"] = el()
        if proc and "registered_s" not in r and "Registered tunnel connection" in open(log, errors="replace").read(): r["registered_s"] = el()
        if url:
            host = url.split("//")[1].rstrip("/")
            ip = doh(host)
            if ip and "doh_s" not in r: r["doh_s"] = el()
            if (early or "doh_ok_s" in r) and "sysdns_s" not in r and sysdns(host): r["sysdns_s"] = el()
            if ip and "doh_ok_s" not in r and ok(f"curl -fsS --max-time 8 --resolve {host}:443:{ip} {url}/health"): r["doh_ok_s"] = el()
            if (early or "doh_ok_s" in r) and "plain_ok_s" not in r and ok(f"curl -fsS --max-time 8 {url}/health"): r["plain_ok_s"] = el()
            if "plain_ok_s" in r and ("doh_ok_s" in r or not ip): break
        time.sleep(2)
    r["host"] = re.sub(r"^[a-z0-9-]+", "…", url.split("//")[1]) if url else None
    if proc:
        r["protocol_line"] = next((l.split("protocol=")[-1].strip()[:20] for l in open(log, errors="replace") if "protocol=" in l), None)
        subprocess.run("pkill -f 'cloudflared tunnel'", shell=True)
    else:
        try:
            from gradio import networking; [t.kill() for t in list(getattr(networking, "CURRENT_TUNNELS", []))]
        except Exception: pass
    return r


res = []
for i in range(a.trials):
    for m in a.methods.split(","):
        r = trial(m, a.early_probe); r["trial"] = i; res.append(r); print(json.dumps(r), flush=True)
        json.dump(res, open(a.out, "w"), indent=1); time.sleep(3)
print("TRIAL_DONE")
