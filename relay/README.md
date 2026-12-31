# A relay on your own domain

A Colab VM has no public address and accepts no incoming connections. So the studio page cannot connect to it.
Something both sides can reach has to sit in the middle. Until now that was a Gradio share tunnel or a Cloudflare
quick tunnel: someone else's server, in a place neither side chooses. This folder is the same idea under your
control: a Cloudflare Worker with one Durable Object per room.

- The VM dials **out** to `wss://<relay>/room/<room id>?role=server`.
- The page connects to `wss://<relay>/room/<room id>/ws`.
- The room hands every message from one to the other, unchanged. The token check stays where it was, on the model
  server: the relay only carries bytes.

It is the second choice. The first is the direct path (WebRTC, `cosmos_stream/rtc.py`), which uses no relay at all
when the two networks allow it. The page tries direct first and uses the relay when direct does not open. The relay
also carries the few small messages that set the direct path up.

## Deploy

You need a Cloudflare account (the Free plan is enough) and Node.

```
cd relay
npm install
npx wrangler login
npx wrangler deploy
```

That prints an address like `https://electric-sheep-relay.<your-subdomain>.workers.dev`. Check it:

```
curl https://electric-sheep-relay.<your-subdomain>.workers.dev/health
```

Set a shared secret, so that only your servers can open rooms (recommended; without it anyone who finds the address
can use the relay as a pipe):

```
npx wrangler secret put RELAY_SECRET        # type a long random string when asked
```

### Your own domain

The domain has to be an active zone in the same Cloudflare account, and the name must not already have a CNAME
record. In `wrangler.toml`, take the `#` off the `routes` line and put your name in:

```
routes = [{ pattern = "relay.example.com", custom_domain = true }]
```

then `npx wrangler deploy` again. Cloudflare makes the DNS record and the certificate itself. The dashboard does the
same: Workers & Pages, the Worker, Settings, Domains & Routes, Add, Custom Domain.
(https://developers.cloudflare.com/workers/configuration/routing/custom-domains/)

### Other people's pages

`ALLOWED_ORIGINS` in `wrangler.toml` lists the web origins whose pages may join rooms. It starts with the public
studio page. A fork hosted elsewhere adds its own origin there. Pages on `localhost` and `127.0.0.1` always may.
Someone with their own relay changes nothing in the code: they give their server `RELAY_URL` and the link carries
the relay's address.

## Use

On Colab, before `cloud/serve_up.sh` runs:

```
export RELAY_URL=wss://relay.example.com
export RELAY_SECRET=...            # only if you set one on the relay
bash cloud/serve_up.sh
```

The link it writes looks like `…/studio.html#relay=wss://relay.example.com&room=<id>&token=<token>`. If the relay
does not show the server within 30 seconds, the script goes on to the tunnels as before.

By hand, on any machine:

```
python -m cosmos_stream.server --engine sd --token-file token.txt --relay wss://relay.example.com --relay-secret-file relay_secret.txt
```

The server prints the link without the token. `--relay-room` fixes the room's name; without it a new random one is
made on every start. `--relay-hint weur` asks for a region (see below).

A room's address also works as a plain server address in the page: `https://relay.example.com/room/<id>`.
`https://relay.example.com/room/<id>/health` shows whether the server is in the room, the Cloudflare data centre the
room was opened from (`room_colo`) and the one you entered at (`your_colo`).

The language model's requests (`/llm/v1`, the scene agent) do not go through the relay. It carries the stream only.

## What it costs in delay: the plain truth

None of the numbers below were measured on Cloudflare's network. The Worker was run only in wrangler's local
runtime on one machine. The numbers are what the design implies; measure before you rely on them (the page shows
the round trip of the path in use, and key S shows where the delay goes).

**The path.** Browser → the Cloudflare data centre nearest the browser → Cloudflare's own network → the data centre
that holds the room → the data centre nearest the VM → the VM. Both ends enter at their nearest data centre by
themselves (the address is the same everywhere; the network picks). No user is sent through a far-away fixed
server, which is what happens with one relay machine in one city.

**Where the room lives.** A Durable Object is created near the first request that reaches it, and it does not move
afterwards. The first request is always the model server's, because the page only learns the room's name from it.
So by default the room sits near the VM, which is the right place: the stretch from the room to the VM is then a
few milliseconds, and the long stretch (your browser to the VM's region) is crossed once, on Cloudflare's network.
`--relay-hint` (or `RELAY_HINT`) overrides this with one of `wnam enam weur eeur apac apac-ne apac-se oc`; hints are
best effort, and `sam`, `afr` and `me` currently open the room in another region.
(https://developers.cloudflare.com/durable-objects/reference/data-location/)

**Smart Placement is not switched on, on purpose.** It moves where the Worker's own `fetch` code runs. This Worker
only checks the request and hands the socket to the room; where the room is, is decided as above.
(https://developers.cloudflare.com/workers/configuration/smart-placement/)

**What it adds.** Compared with a straight line between browser and VM: two extra stops (entering and leaving
Cloudflare) and one forwarding step in the room. Expect a few milliseconds to a few tens of milliseconds on top of
the distance itself. What it cannot change is the distance: a browser in Europe and a VM in the United States are
about 100 to 150 ms apart there and back, by any path. Colab does not let you choose the VM's region.

**Against the Gradio tunnel** (measured by the owner: 239 ms round trip): the Gradio share server is in one place
that neither side chooses, so both legs can be long. The relay should be clearly lower whenever browser and VM are
on the same continent. How much lower is not known until it is run.

**Against the direct path:** direct is one hop over UDP, with no relay. It should be the lowest of all. The relay
is WebSocket over TCP on both legs: when a packet is lost, everything behind it waits for the resend (about one
round trip). Over UDP a lost packet costs one frame and nothing waits.

Order to expect, lowest delay first: direct (WebRTC) < this relay < Gradio tunnel < Cloudflare quick tunnel. Only
the Gradio number is measured.

**A TURN server is the other fallback.** If `cloud/nat_probe.py` says the VM is behind a symmetric NAT, direct can
still work through a TURN server (`--ice-servers` / `ICE_SERVERS`). TURN is also a relay, but over UDP. Not tested
here.

## Free plan limits

From Cloudflare's pages, read on 2026-12-31. Check them again before you depend on them.

- Durable Objects on the Free plan: SQLite-backed objects only (this Worker uses them). 100,000 requests a day and
  13,000 GB-s of duration a day. Incoming WebSocket messages count 20 to 1 (100 messages are 5 requests); outgoing
  messages are free. Duration is counted as 128 MB for as long as the object is awake.
  (https://developers.cloudflare.com/durable-objects/platform/pricing/)
- What that means for a stream: about 24 camera frames a second up and 12 pictures a second down, with pings, is
  around 40 messages a second into the room, so 2 requests a second, 7,200 an hour. 100,000 a day is about
  **13 hours of streaming a day**. Duration: 0.128 GB-s per second awake, so 13,000 GB-s is about 28 hours; the
  request count is reached first. With the direct path in use the frames do not pass the room at all and it costs
  almost nothing.
- Past a daily limit, operations on the objects may fail with an error until 00:00 UTC. The page then falls back
  the way it does for any dropped connection (it retries for about two minutes).
- Workers on the Free plan: 100,000 requests a day, 10 ms of CPU per request. Opening a socket is one request.
  (https://developers.cloudflare.com/workers/platform/limits/)
- One WebSocket message may be up to 32 MiB; a frame is 20 to 150 kB.
  (https://developers.cloudflare.com/durable-objects/platform/limits/)
- The room uses the WebSocket Hibernation API, so a room with nothing flowing is not billed for duration. A
  connected page pings every 5 seconds, which keeps the room awake while a page is open.
  (https://developers.cloudflare.com/durable-objects/best-practices/websockets/)
- During Cloudflare's own updates a connection can be closed. The server dials again and the page reconnects.

Cloudflare does not charge for the data itself.

## What stops strangers

- **The secret** (`RELAY_SECRET`): with it set, only a server that shows it can open a room. A browser page can
  never open one. Without a secret, anyone who knows the address can open rooms: the default is open so that a first
  test needs nothing, and you should set one.
- **The room's name** is 24 random characters made by the server on each start. A page needs it to join.
- **The room key**: the server that opened a room is the only one that can come back to it. The key is made from
  the stream token and the room's name.
- **The token**: the model server still checks it in the first message. The relay cannot let anyone past that.
  A page that joins waits aside until the server has accepted its token; only then is the page before it sent away.
  So someone who knows the room's name but not the token cannot push out the page that is streaming.
- **Origins**: pages from origins that are not in `ALLOWED_ORIGINS` are refused. The model server checks the page's
  origin again against its own `--origins`.
- **Caps per room** (`wrangler.toml`): closed after `MAX_ROOM_MINUTES` (240) and after `MAX_ROOM_GB` (20) in both
  directions together; one message at most `MAX_MESSAGE_KB`. A room that hits a cap then rests for
  `ROOM_REST_MINUTES` (10): the server cannot open it again until then, and nobody else can take it. After the rest
  it starts again with a full allowance, so the caps slow a runaway stream down; the hard limit on a session is the
  model server's own `--max-minutes`. One page per room; a new page with the right token takes over from the old.
- The relay and the model server have to be from the same version of this repository: the way a page is let in
  changed (the relay now waits for the server's "accept"). Deploy the relay again after updating the server.
- What this does not stop: without a secret, someone can open many rooms. The caps are per room.

## Test it on your machine

```
cd relay && npm install && npx wrangler dev --local --port 8778
# and, for the secret and the data cap:
npx wrangler dev --local --port 8779 --persist-to /tmp/relay2 --inspector-port 9339 --var RELAY_SECRET:test-secret --var MAX_ROOM_GB:0.00001

python tests/test_relay.py ws://127.0.0.1:8778 ws://127.0.0.1:8779 test-secret     # the room rules
PYTHON=python node tests/net_test.js ws://127.0.0.1:8778                           # server, relay and page together
```

Tested this way, in wrangler's local runtime (workerd) with the mock engine and headless Chromium: opening and
joining rooms, both directions, takeover by a second page, the server leaving and coming back, the secret, origins,
the data cap and the rest after it, a wrong token through the relay (the streaming page stays), and setting up the
direct path through the relay.

Not tested: a deployment on Cloudflare itself, a custom domain, location hints, the time limit (the alarm),
hibernation over a long idle time, and the real limits of the Free plan.
