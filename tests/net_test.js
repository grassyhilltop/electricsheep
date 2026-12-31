// Browser test of the network paths, with the mock engine on this machine: the direct path (WebRTC data channel),
// the fall back to the WebSocket when no direct path opens, reconnecting, and a relay room.
//   node tests/net_test.js [relay ws address, e.g. ws://127.0.0.1:8778]
// Starts its own servers on 8775, 8776 and 8777. PYTHON names the interpreter (default python3); it needs aiohttp,
// torch and aiortc. The relay part runs only when an address is given (cd relay && npx wrangler dev --local --port 8778).
// Everything here is one machine: it shows that the plumbing works, not that a real network lets UDP through.
const { chromium } = require('playwright');
const { spawn, execSync } = require('child_process');
const path = require('path'), fs = require('fs'), os = require('os');
const ROOT = path.resolve(__dirname, '..'), PY = process.env.PYTHON || 'python3', RELAY = process.argv[2] || '';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const res = {}, fails = [];
const check = (name, ok, detail) => { res[name] = ok ? 'ok' : `FAIL ${detail === undefined ? '' : JSON.stringify(detail)}`; if (!ok) fails.push(name); };
const start = (port, extra = []) => spawn(PY, ['-m', 'cosmos_stream.server', '--engine', 'mock', '--mock-per', '1', '--mock-ms', '60', '--model', 'none', '--taehv', 'none',
  '--port', String(port), '--ice-servers', '[]', ...extra], { cwd: ROOT, stdio: ['ignore', 'ignore', 'ignore'] });
const get = port => { try { return JSON.parse(execSync(`curl -s -m 3 http://127.0.0.1:${port}/health`).toString()); } catch (e) { return null; } };
const up = async port => { for (let i = 0; i < 80; i++) { if (get(port)) return; await sleep(500); } throw new Error(`server ${port} did not start`); };
const procs = [];

(async () => {
  const browser = await chromium.launch({ args: ['--autoplay-policy=no-user-gesture-required'] });
  const ctx = await browser.newContext({ viewport: { width: 1380, height: 900 } });
  const errs = [];
  const open = async (url, conn) => {
    const page = await ctx.newPage(); page.on('pageerror', e => errs.push(e.message));
    await page.goto(url.replace(/#.*/, '')); await page.evaluate(c => { localStorage.setItem('esheep_conn', c); localStorage.setItem('esheep_rtc_local', '1'); }, conn || 'auto');      // on one machine Auto would not try direct
    await page.goto('about:blank'); await page.goto(url); await sleep(600);
    if (await page.isVisible('#linkAsk')) await page.click('#btnLinkYes');
    return page;
  };
  const ready = page => page.waitForFunction(() => !document.getElementById('btnStart').disabled, null, { timeout: 30000 });
  const run = async page => { await page.selectOption('#source', 'clip'); await page.click('#btnStart'); };
  const snap = page => page.evaluate(() => ({ count: JSON.parse(JSON.stringify(S.count)), path: S.path, state: R.state, live: directLive(), hint: document.getElementById('connHint').textContent,
    stats: document.getElementById('stats').textContent, shown: S.shown.length, last: S.lastShown, now: performance.now(), err: document.getElementById('error').textContent }));
  const fresh = s => s.now - s.last < 1000;

  // ---- 1. Auto: the direct path opens and carries the frames both ways
  let a = start(8775); procs.push(a); await up(8775);
  let page = await open('http://127.0.0.1:8775/', 'auto'); await ready(page);
  await page.waitForFunction(() => directLive(), null, { timeout: 10000 }).catch(() => {});
  let s0 = await snap(page); check('auto: the direct path opens', s0.live && s0.path === 'direct', s0);
  await run(page); await sleep(5000);
  let s1 = await snap(page), h = get(8775);
  check('auto: frames travel over the data channel, both ways', s1.count.direct.out > 30 && s1.count.direct.in > 30 && fresh(s1), s1.count);
  check('auto: no frame travels over the WebSocket meanwhile', s1.count.ws.out === 0 && s1.count.ws.in === 0, s1.count);
  check('auto: the server counts the same', h.counts.direct_in > 30 && h.counts.direct_out > 30, h.counts);
  check('auto: the page says which path is in use, with its round trip', /In use: direct/.test(s1.hint) && /· direct \d+ ms/.test(s1.stats), [s1.hint, s1.stats]);
  // frames are cut into pieces: a 640 x 352 frame is larger than one piece
  await page.selectOption('#size', '832x480').catch(() => {}); await sleep(3000);
  let s2 = await snap(page);
  check('a larger picture still arrives (cut into pieces and joined)', s2.count.direct.in > s1.count.direct.in + 10 && fresh(s2), [s1.count, s2.count]);
  const size = await page.evaluate(() => S.lastSendKB);
  res.note_frame_kB_up = size;

  // ---- 2. Tunnel only: the same stream moves to the WebSocket; then back
  await page.selectOption('#conn', 'tunnel'); await sleep(3000);
  let s3 = await snap(page); const d3 = s3.count.direct.in;
  await sleep(2000); let s4 = await snap(page);
  check('tunnel only: frames move to the WebSocket', s4.count.ws.in > s3.count.ws.in + 5 && s4.count.direct.in === d3 && s4.path === 'tunnel' && fresh(s4), [s3.count, s4.count]);
  await page.selectOption('#conn', 'auto'); await page.waitForFunction(() => directLive(), null, { timeout: 10000 }).catch(() => {}); await sleep(2500);
  let s5 = await snap(page);
  check('back to auto: frames move to the data channel again', s5.live && s5.count.direct.in > s4.count.direct.in + 5 && fresh(s5), s5.count);

  // ---- 3. The server dies and comes back: the page reconnects and the direct path opens again
  a.kill('SIGKILL'); await sleep(2500);
  let s6 = await snap(page); check('server gone: the page notices and is on no direct path', !s6.live && s6.path === 'tunnel', s6);
  a = start(8775); procs.push(a); await up(8775);
  await page.waitForFunction(() => document.getElementById('chip').className.includes('on') && directLive(), null, { timeout: 45000 }).catch(() => {});
  await sleep(4000); let s7 = await snap(page);
  check('server back: stream resumes over the direct path without a click', s7.live && fresh(s7) && get(8775).counts.direct_in > 10, [s7.count, get(8775)]);
  await page.close(); a.kill('SIGKILL');

  // ---- 4. No direct path opens (the server exchanges no addresses, like a network that blocks UDP)
  let b = start(8776, ['--rtc-test-block']); procs.push(b); await up(8776);
  page = await open('http://127.0.0.1:8776/', 'auto'); await ready(page); await run(page); const t0 = Date.now();
  await sleep(2500); let b1 = await snap(page);
  check('blocked: frames flow over the WebSocket while direct is being tried', b1.state === 'trying' && b1.count.ws.in > 5 && fresh(b1), b1);
  await page.waitForFunction(() => R.state === 'failed', null, { timeout: 8000 }).catch(() => {}); const took = Date.now() - t0;
  await sleep(2000); let b2 = await snap(page);
  check('blocked: after about 5 s the page settles on the tunnel and says so', b2.state === 'failed' && took > 3500 && took < 7500 && /No direct path/.test(b2.hint) && b2.count.direct.in === 0 && b2.count.ws.in > b1.count.ws.in && fresh(b2), [took, b2]);
  check('blocked: no error box, the stream never stopped', !b2.err, b2.err);
  await page.selectOption('#conn', 'direct'); await sleep(6500); let b3 = await snap(page); await sleep(1500); let b4 = await snap(page);
  check('direct only, blocked: nothing is sent, and the page says why', b4.count.ws.out === b3.count.ws.out && b4.count.direct.out === 0 && /Nothing is sent/.test(b4.hint), [b3.count, b4.count, b4.hint]);
  await page.selectOption('#conn', 'auto'); await sleep(1500); let b5 = await snap(page);
  check('back to auto: the tunnel carries frames again at once', b5.count.ws.out > b4.count.ws.out, [b4.count, b5.count]);
  await page.close(); b.kill('SIGKILL');

  // ---- 5. A server without aiortc (or with --no-rtc) says so and the tunnel is used
  let c = start(8777, ['--no-rtc']); procs.push(c); await up(8777);
  page = await open('http://127.0.0.1:8777/', 'auto'); await ready(page); await run(page); await sleep(2500); let c1 = await snap(page);
  check('no direct path on the server: the page says so and streams over the WebSocket', /no direct path/i.test(c1.hint) && c1.count.ws.in > 5 && fresh(c1), c1);
  await page.close(); c.kill('SIGKILL'); await sleep(500);

  // ---- 6. A relay room
  if (RELAY) {
    const tokFile = path.join(os.tmpdir(), `esheep_tok_${process.pid}`); fs.writeFileSync(tokFile, 'relay-test-token\n');
    const room = 'room' + Math.random().toString(36).slice(2).padEnd(12, 'x') + Date.now().toString(36);
    const relayArgs = ['--token-file', tokFile, '--relay', RELAY, '--relay-room', room, '--origins', 'http://127.0.0.1:8777'];
    let d = start(8777, relayArgs); procs.push(d); await up(8777);
    for (let i = 0; i < 20 && (get(8777) || {}).relay !== 'in the room'; i++) await sleep(300);
    check('relay: the server dials out and joins its room', get(8777).relay === 'in the room', get(8777));
    page = await open(`http://127.0.0.1:8777/#relay=${RELAY}&room=${room}&token=wrong-token`, 'tunnel'); await sleep(2500);
    check('relay: a wrong token is refused by the model server, through the relay', /did not accept the token/.test(await page.textContent('#error')), await page.textContent('#error'));
    await page.close();
    page = await open(`http://127.0.0.1:8777/#relay=${RELAY}&room=${room}&token=relay-test-token`, 'tunnel'); await ready(page);
    check('relay: the link is taken out of the address bar', !(await page.evaluate(() => location.hash)));
    await run(page); await sleep(4000); let r1 = await snap(page); const hc = get(8777).counts;
    check('relay: frames flow through the room, both ways', r1.count.ws.in > 20 && r1.count.ws.out > 20 && hc.ws_in > 20 && fresh(r1) && /· relay \d+ ms/.test(r1.stats), [r1.count, hc, r1.stats]);
    const bad = await open(`http://127.0.0.1:8777/#relay=${RELAY}&room=${room}&token=wrong-token`, 'tunnel'); await sleep(2500);
    const r1b = await snap(page);
    check('relay: a page with a wrong token is refused and the streaming page stays', /did not accept the token/.test(await bad.textContent('#error')) && !r1b.err && r1b.count.ws.in > r1.count.ws.in + 10 && fresh(r1b), [await bad.textContent('#error'), r1b.err, r1.count, r1b.count]);
    await bad.close();
    await page.selectOption('#conn', 'auto'); await page.waitForFunction(() => directLive(), null, { timeout: 10000 }).catch(() => {}); await sleep(2500);
    let r2 = await snap(page);
    check('relay: the direct path can be set up through the room, and then carries the frames', r2.live && r2.count.direct.in > 10 && fresh(r2), r2);
    await page.selectOption('#conn', 'tunnel'); await sleep(1000);
    const p2 = await open(`http://127.0.0.1:8777/#relay=${RELAY}&room=${room}&token=relay-test-token`, 'tunnel'); await ready(p2); await sleep(1500);
    check('relay: a second tab takes over and the first is told', /Another tab took over/.test(await page.textContent('#error')) && (await p2.textContent('#chip')).includes('mock'), [await page.textContent('#error'), await p2.textContent('#chip')]);
    await page.close(); await run(p2); await sleep(2500);
    d.kill('SIGKILL'); await sleep(3000); let r3 = await snap(p2);
    check('relay: the server leaves and the page notices', !(await p2.evaluate(() => S.connected)), r3.stats);
    d = start(8777, relayArgs); procs.push(d); await up(8777);
    await p2.waitForFunction(() => document.getElementById('chip').className.includes('on'), null, { timeout: 45000 }).catch(() => {}); await sleep(4000);
    let r4 = await snap(p2);
    check('relay: the same server restarted gets its room back and the stream resumes', fresh(r4) && get(8777).counts.ws_in > 10, [r4.stats, get(8777)]);
    await p2.close(); d.kill('SIGKILL'); fs.unlinkSync(tokFile);
  } else res.relay = 'not run: no relay address given';

  res.page_errors = errs; check('no page errors', errs.length === 0, errs);
  console.log(JSON.stringify(res, null, 1)); console.log(fails.length ? `${fails.length} FAILED` : 'all passed');
  await browser.close(); procs.forEach(p => { try { p.kill('SIGKILL'); } catch (e) {} }); process.exit(fails.length ? 1 : 0);
})().catch(e => { console.log(JSON.stringify(res, null, 1)); console.log('TEST ERROR', e.message); procs.forEach(p => { try { p.kill('SIGKILL'); } catch (e2) {} }); process.exit(1); });
