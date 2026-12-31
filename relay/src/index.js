// Electric Sheep relay. A model server that cannot accept connections (a Colab VM) dials OUT to
//   wss://<relay>/room/<room id>?role=server      header "Authorization: Bearer <secret>" if the relay has one,
//                                                 header "X-Room-Key: <random>" (its hold on the room)
// and the studio page connects to
//   wss://<relay>/room/<room id>/ws               (the same as /room/<room id>?role=page)
// The room is a Durable Object. It hands every message from one side to the other, unchanged, text or binary.
// It adds four small text messages of its own on the server's socket, marked by a first character U+0001:
//   to the server:    \x01{"event":"open","id":n,"origin":"https://…","hello":"<the page's first message>"}
//                     \x01{"event":"close","id":n}                        that page left
//   from the server:  \x01{"event":"accept","id":n}                       let that page in (the one before it is sent away)
//                     \x01{"event":"kick","id":n,"text":"…"}              close that page (after sending it the text, if any)
// A page's text that starts with U+0001 is dropped, so a page cannot fake them.
// A page that joins waits aside. Its first message (the hello, with the token) goes to the server inside "open", and
// only the server's "accept" puts it in the room. So someone who knows the room but not the token cannot push out
// the page that is streaming.
//   GET /room/<room id>/health  ->  {"ok":true,"name":"electric-sheep","relay":true,"server":true|false,...}
// The relay never sees the stream's token as anything but bytes: the model server checks it, as always.
import { DurableObject } from 'cloudflare:workers';

const MARK = '\u0001';
const ROOM = /^\/room\/([A-Za-z0-9_-]{16,64})(?:\/(ws|health))?\/?$/;
const HINTS = ['wnam', 'enam', 'sam', 'weur', 'eeur', 'apac', 'apac-ne', 'apac-se', 'oc', 'afr', 'me'];
const json = (obj, status = 200, headers = {}) => new Response(JSON.stringify(obj), { status, headers: { 'content-type': 'application/json', 'cache-control': 'no-store', ...headers } });
const num = (v, d) => { const n = Number(v); return Number.isFinite(n) && n > 0 ? n : d; };

function originAllowed(origin, env) {
  if (!origin) return true;                          // not a browser page: a script, the model server, curl
  let u; try { u = new URL(origin); } catch (e) { return false; }
  if (u.hostname === 'localhost' || u.hostname === '127.0.0.1' || u.hostname === '[::1]') return true;
  return String(env.ALLOWED_ORIGINS || '').split(',').map(s => s.trim().replace(/\/+$/, '')).filter(Boolean).includes(origin.replace(/\/+$/, ''));
}
function sameText(a, b) {                            // compares every character, so the time taken says nothing about where they differ
  const x = new TextEncoder().encode(a), y = new TextEncoder().encode(b);
  let d = x.length ^ y.length;
  for (let i = 0; i < Math.max(x.length, y.length); i++) d |= (x[i % (x.length || 1)] || 0) ^ (y[i % (y.length || 1)] || 0);
  return d === 0;
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url), origin = request.headers.get('Origin');
    const cors = origin && originAllowed(origin, env) ? { 'access-control-allow-origin': origin, 'vary': 'Origin' } : {};
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: { ...cors, 'access-control-allow-methods': 'GET, OPTIONS', 'access-control-max-age': '600' } });
    if (url.pathname === '/' || url.pathname === '/health') return json({ ok: true, name: 'electric-sheep-relay', secret_required: !!env.RELAY_SECRET }, 200, cors);
    const m = ROOM.exec(url.pathname);
    if (!m || request.method !== 'GET') return json({ ok: false, error: 'not found' }, 404, cors);
    const role = m[2] ? 'page' : url.searchParams.get('role');
    if (role !== 'server' && role !== 'page') return json({ ok: false, error: 'role has to be server or page' }, 400, cors);
    if (!originAllowed(origin, env)) return json({ ok: false, error: 'this page may not use this relay' }, 403);
    if (role === 'server') {
      // Only the server side opens rooms. With a secret set, it has to show it; a browser page never can (it sends an Origin).
      if (origin) return json({ ok: false, error: 'a web page cannot be the server side' }, 403);
      if (env.RELAY_SECRET) {
        const got = (request.headers.get('Authorization') || '').replace(/^Bearer\s+/i, '');
        if (!sameText(got, String(env.RELAY_SECRET))) return json({ ok: false, error: 'the relay secret is missing or wrong' }, 401);
      }
    }
    const id = env.ROOMS.idFromName(m[1]);
    // Where the room lives is settled by the first request that reaches it. That is the model server's (pages get the
    // room's name from it), so by default the room is placed near the VM. ?hint=weur and the like override that.
    const hint = url.searchParams.get('hint');
    const stub = env.ROOMS.get(id, role === 'server' && HINTS.includes(hint) ? { locationHint: hint } : undefined);
    const headers = new Headers(request.headers);
    headers.set('X-Relay-Role', role); headers.set('X-Relay-What', m[2] === 'health' ? 'health' : 'ws');
    headers.set('X-Relay-Colo', (request.cf && request.cf.colo) || '');
    const res = await stub.fetch(new Request(request, { headers }));
    if (res.status === 101 || !origin) return res;
    const out = new Response(res.body, res); for (const k in cors) out.headers.set(k, cors[k]);
    return out;
  },
};

export class Room extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.bytes = 0; this.saved = 0; this.meta = null;
    ctx.blockConcurrencyWhile(async () => {
      this.meta = (await ctx.storage.get('meta')) || null;       // { key, born, n, cur, colo }: n counts pages, cur is the one let in
      this.closed = (await ctx.storage.get('closed')) || null;   // { key, until }: the room ran into a limit and rests
      this.bytes = this.saved = (await ctx.storage.get('bytes')) || 0;
    });
  }

  server() {                                         // the newest socket of the server; one that was taken over is on its way out
    for (const s of this.ctx.getWebSockets('server')) { if (!(s.deserializeAttachment() || {}).gone) return s; }
    return null;
  }
  pages() { return this.ctx.getWebSockets('page'); }
  // The one page that is in the room now: the last one the server accepted, unless it was already sent away.
  page() {
    for (const p of this.pages()) { const a = p.deserializeAttachment() || {}; if (this.meta && a.id === this.meta.cur && !a.wait && !a.gone) return p; }
    return null;
  }
  // Close a page's socket. Its close event then tells the server nothing: whoever sent it away has done that.
  dismiss(p, code, why, text) {
    const a = p.deserializeAttachment() || {};
    if (a.gone) return null;
    p.serializeAttachment({ ...a, gone: true });
    try { if (text) p.send(text); p.close(code, why); } catch (e) {}
    return a;
  }
  limits() {
    return { ms: num(this.env.MAX_ROOM_MINUTES, 240) * 60000, bytes: num(this.env.MAX_ROOM_GB, 20) * 2 ** 30, msg: num(this.env.MAX_MESSAGE_KB, 4500) * 1000,
      rest: num(this.env.ROOM_REST_MINUTES, 10) * 60000 };
  }

  async fetch(request) {
    const role = request.headers.get('X-Relay-Role'), what = request.headers.get('X-Relay-What');
    const server = this.server();
    if (what === 'health') {
      // Shaped like the model server's own /health, so the page treats a room like a server address.
      return json({ ok: true, name: 'electric-sheep', relay: true, server: !!server, busy: !!this.page(), token_required: true,
        room_colo: this.meta ? this.meta.colo : null, your_colo: request.headers.get('X-Relay-Colo') || null });
    }
    if ((request.headers.get('Upgrade') || '').toLowerCase() !== 'websocket') return json({ ok: false, error: 'this address is for WebSockets' }, 426);
    const lim = this.limits();

    if (role === 'server') {
      const key = request.headers.get('X-Room-Key') || '';
      if (key.length < 16) return json({ ok: false, error: 'X-Room-Key is missing' }, 400);
      if (this.closed) {            // the room ran into its time or data limit: it stays shut for a while, and stays this server's
        if (!sameText(this.closed.key, key)) return json({ ok: false, error: 'this room belongs to another server' }, 403);
        if (Date.now() < this.closed.until) return json({ ok: false, error: 'this room reached its limit and is resting', retry_after_s: Math.ceil((this.closed.until - Date.now()) / 1000) }, 429);
        this.closed = null; await this.ctx.storage.delete('closed');
      }
      if (this.meta && Date.now() - this.meta.born > lim.ms) { await this.wipe(); }       // an old room nobody closed
      if (this.meta && !sameText(this.meta.key, key)) return json({ ok: false, error: 'this room belongs to another server' }, 403);
      if (!this.meta) {
        this.meta = { key, born: Date.now(), n: 0, cur: 0, colo: request.headers.get('X-Relay-Colo') || '' };
        this.bytes = this.saved = 0;
        await this.ctx.storage.put({ meta: this.meta, bytes: 0 });
        await this.ctx.storage.setAlarm(this.meta.born + lim.ms);
      }
      // The same server again (its connection dropped): the old socket and the page that was on it go.
      if (server) { server.serializeAttachment({ role: 'server', gone: true }); try { server.close(4002, 'a newer connection of this server took over'); } catch (e) {} }
      for (const p of this.pages()) this.dismiss(p, 4003, 'the server reconnected');
      const pair = new WebSocketPair();
      this.ctx.acceptWebSocket(pair[1], ['server']);
      pair[1].serializeAttachment({ role: 'server' });
      return new Response(null, { status: 101, webSocket: pair[0] });
    }

    // A page. There has to be a server in the room: a page cannot open one.
    if (!server) return json({ ok: false, error: 'no server in this room' }, 404);
    if (this.bytes > lim.bytes) return json({ ok: false, error: 'this room has used up its data' }, 429);
    // The page waits aside until the server accepts its hello (see webSocketMessage). The page that is streaming stays
    // until then. At most 4 wait at a time; the oldest goes when a fifth comes.
    const waiting = this.pages().map(p => [p, p.deserializeAttachment() || {}]).filter(x => x[1].wait && !x[1].gone).sort((x, y) => x[1].id - y[1].id);
    while (waiting.length >= 4) this.dismiss(waiting.shift()[0], 4006, 'too many pages are waiting');
    const pid = ++this.meta.n; await this.ctx.storage.put('meta', this.meta);
    const pair = new WebSocketPair();
    this.ctx.acceptWebSocket(pair[1], ['page']);
    pair[1].serializeAttachment({ role: 'page', id: pid, wait: true, origin: (request.headers.get('Origin') || '').slice(0, 300) });
    return new Response(null, { status: 101, webSocket: pair[0] });
  }

  async webSocketMessage(ws, message) {
    const a = ws.deserializeAttachment() || {}, text = typeof message === 'string';
    const size = text ? message.length : message.byteLength, lim = this.limits();
    if (size > lim.msg) { try { ws.close(1009, 'message too large'); } catch (e) {} return; }
    this.bytes += size;
    if (this.bytes - this.saved > 64 * 2 ** 20) { this.saved = this.bytes; this.ctx.storage.put('bytes', this.bytes); }   // kept through a sleep, at little cost
    if (this.bytes > lim.bytes) { await this.end(4008, 'this room has used up its data'); return; }
    if (a.role === 'server') {
      if (text && message.startsWith(MARK)) {
        let m; try { m = JSON.parse(message.slice(1)); } catch (e) { return; }
        if (m.event === 'kick') for (const p of this.pages()) {
          if ((p.deserializeAttachment() || {}).id === m.id && this.dismiss(p, 4004, 'closed by the server', typeof m.text === 'string' ? m.text : '')) { try { ws.send(MARK + JSON.stringify({ event: 'close', id: m.id })); } catch (e) {} }
        }
        if (m.event === 'accept') {
          // The server has checked this page's hello: it is the page in the room now, and the one before it is told why and closed.
          const all = this.pages().map(p => [p, p.deserializeAttachment() || {}]);
          const got = all.find(x => x[1].id === m.id && x[1].wait && x[1].asked && !x[1].gone);
          if (got && this.meta) {
            for (const [p, b] of all) { if (!b.wait) this.dismiss(p, 4001, 'replaced', JSON.stringify({ type: 'error', code: 'replaced', message: 'Another tab took over this server.' })); }
            got[0].serializeAttachment({ role: 'page', id: m.id });
            this.meta.cur = m.id; await this.ctx.storage.put('meta', this.meta);
          }
        }
        return;
      }
      const p = this.page();
      if (p) { try { p.send(message); } catch (e) {} }
    } else {
      if (text && message.startsWith(MARK)) return;
      if (a.gone || !this.meta) return;                            // a page that was sent away says nothing more
      const s = this.server();
      if (!s) { try { ws.close(4005, 'the server left the room'); } catch (e) {} return; }
      if (a.wait) {
        // A waiting page: its first message goes to the server to be checked. Anything else it says is dropped.
        if (a.asked) return;
        if (!text || size > 4096) { this.dismiss(ws, 4007, 'the first message has to be the hello'); return; }
        ws.serializeAttachment({ ...a, asked: true });
        try { s.send(MARK + JSON.stringify({ event: 'open', id: a.id, origin: a.origin || '', hello: message })); } catch (e) {}
        return;
      }
      if (a.id !== this.meta.cur) return;
      try { s.send(message); } catch (e) {}
    }
  }

  async webSocketClose(ws, code, reason, wasClean) {
    const a = ws.deserializeAttachment() || {};
    try { ws.close(code === 1005 || code === 1006 ? 1000 : code, reason); } catch (e) {}
    if (a.role === 'server') {
      // Only when no newer socket of the server is there: a takeover closes the old one and must not close the pages again.
      if (!a.gone) for (const p of this.pages()) this.dismiss(p, 4005, 'the server left the room');
    } else if (!a.gone && (!a.wait || a.asked)) {                  // a page the server never heard of needs no goodbye
      const s = this.server();
      if (s) { try { s.send(MARK + JSON.stringify({ event: 'close', id: a.id })); } catch (e) {} }
    }
    if (this.bytes !== this.saved) { this.saved = this.bytes; this.ctx.storage.put('bytes', this.bytes); }
  }
  async webSocketError(ws) { await this.webSocketClose(ws, 1011, 'error', false); }

  // A limit was reached: everyone is closed, and the room rests for ROOM_REST_MINUTES. Until then the server cannot
  // open it again (so a limit is more than a one-second interruption), and nobody else can take the room meanwhile.
  async end(code, why) {
    const key = this.meta && this.meta.key, until = Date.now() + this.limits().rest;
    for (const s of this.ctx.getWebSockets()) { try { s.close(code, why); } catch (e) {} }
    await this.wipe();
    if (key) { this.closed = { key, until }; await this.ctx.storage.put('closed', this.closed); await this.ctx.storage.setAlarm(until); }
  }
  async wipe() { this.meta = null; this.closed = null; this.bytes = this.saved = 0; await this.ctx.storage.deleteAlarm(); await this.ctx.storage.deleteAll(); }
  async alarm() {                                    // set when the room was opened, and again when it started to rest
    if (!this.meta) { await this.wipe(); return; }   // the rest is over: nothing of the room is kept
    await this.end(4008, 'this room has reached its time limit');
  }
}
