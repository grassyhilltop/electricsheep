// Measures the studio page's camera-to-screen delay in headless Chromium, against a running server.
//   node tests/latency_bench.js <page url> [seconds=14] [connection=auto|tunnel|direct] [source=clip|camera]
// The page url is the server itself or a delay proxy in front of it (tests/delay_proxy.py). Prints one JSON object:
// the stats line, the median camera-to-screen time and, with a page that has it, the per-stage breakdown and the
// message counts per path. Needs Playwright (NODE_PATH or a local install).
const { chromium } = require('playwright');
const [url, secs = '14', conn = '', source = 'clip'] = process.argv.slice(2);
const sleep = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  const browser = await chromium.launch({ args: ['--autoplay-policy=no-user-gesture-required', '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'] });
  const ctx = await browser.newContext({ viewport: { width: 1380, height: 900 }, permissions: source === 'camera' ? ['camera'] : [] });
  const page = await ctx.newPage(); const errs = []; page.on('pageerror', e => errs.push(e.message));
  if (conn) await page.addInitScript(c => { try { localStorage.setItem('esheep_conn', c); localStorage.setItem('esheep_rtc_local', '1'); } catch (e) {} }, conn);
  await page.goto(url); await sleep(700);
  if (await page.isVisible('#linkAsk')) await page.click('#btnLinkYes');       // a link asks before it connects
  await page.waitForFunction(() => !document.getElementById('btnStart').disabled, null, { timeout: 30000 });
  await page.selectOption('#source', source); await page.click('#btnStart');
  await sleep(Number(secs) * 1000);
  const out = await page.evaluate(() => {
    const med = a => a.length ? a.slice().sort((x, y) => x - y)[a.length >> 1] : null;
    const r = { stats: document.getElementById('stats').textContent, camera_to_screen_ms: med(S.lat), frames_timed: S.lat.length };
    if (typeof breakdown === 'function') r.breakdown = breakdown();
    if (S.count) r.counts = S.count;
    if (S.path) r.path = S.path;
    r.detail = (document.getElementById('detail') || {}).textContent || undefined;
    return r;
  });
  out.page_errors = errs;
  console.log(JSON.stringify(out, null, 1));
  await browser.close();
})().catch(e => { console.log('BENCH ERROR', e.message); process.exit(1); });
