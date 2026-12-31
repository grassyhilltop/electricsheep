// The page's side of the scene sandbox. Scene code from a language model never runs in the page: this file puts it in
// <iframe sandbox="allow-scripts" src="scene_sandbox.html"> (an origin of its own, no network, see that file), sends
// it one tick per picture and gets back colour and depth as one ImageBitmap, side by side.
//   const host = createCodeHost({ width, height, onEvent });
//   const r = await host.run(code, parts);      // { ok, error, notes, info, defs, used, keys, pointer }; never throws for bad code
//   host.tick(seconds, audio, input);           // asks for the next picture, unless the last one is still being made
//   host.latest                                 // { bitmap, seq, near, far, t } or null; in mode "two": { colour, depth, ... }
// A watchdog ends a sandbox that has not answered a tick for 2 seconds (scene code that never returns) by removing the
// frame, and tells onEvent({ type: 'hung' }). The next run() starts a new sandbox. The first tick after a run gets
// longer (firstTickMs): it is the first real draw, and compiling the shaders can take seconds on some machines.
// The scene code runs in a worker inside the frame, so the page stays responsive while a loop spins. With
// worker: false (tests only) it runs on the frame's thread, which can be the page's: no watchdog can fire then.
// Limits: shapes, triangles, timers and loop time are bounded by the kit. Memory is not: a hostile answer can still
// fill memory until the browser ends the tab. No data can leave either way.
// Everything that comes back from the sandbox is treated as untrusted: types are checked, texts are cut short, and
// nothing from it is ever run or put into the page as HTML.
const here = new URL('.', import.meta.url);
let sources = null;
const text = async name => { const r = await fetch(new URL(name, here), { credentials: 'omit' }); if (!r.ok) throw new Error(`${name} did not load (HTTP ${r.status})`); return r.text(); };
const loadSources = () => sources || (sources = Promise.all([text('vendor/three.module.min.js'), text('scene_kit.js')]).catch(e => { sources = null; throw e; }));
const short = (v, n = 300) => String(v == null ? '' : v).slice(0, n);
const isBitmap = b => typeof ImageBitmap !== 'undefined' && b instanceof ImageBitmap;

export const PART_LIMITS = { count: 60, chars: 4000 };
/* Parts (named components) as they come back from the sandbox or out of storage: a plain map of name to source text. */
export function cleanParts(v) {
  const out = {}; let n = 0;
  if (v && typeof v === 'object' && !Array.isArray(v)) for (const k of Object.keys(v)) {
    if (n >= PART_LIMITS.count) break;
    if (/^[A-Za-z_]\w{0,30}$/.test(k) && typeof v[k] === 'string' && v[k].length <= PART_LIMITS.chars && v[k].trim()) { out[k] = v[k]; n++; }
  }
  return out;
}

export function createCodeHost({ width = 640, height = 384, mode = 'sbs', worker = true, antialias = false, watchdogMs = 2000, firstTickMs = 8000, runMs = 4000, bootMs = 20000, onEvent = () => {} } = {}) {
  let frame = null, port = null, ready = null, onWin = null, nextId = 1, seq = 0, loads = 0;
  let waiting = null;                       // the tick that is out: { id, at, timer }
  let firstTick = true;                     // the next tick is the first draw of new code: it may compile shaders
  const runs = new Map();                   // id -> { resolve, timer }
  const stats = { frames: 0, update: 0, draw: 0, grab: 0, roundTrip: 0, fps: 0, since: 0, info: null };
  const host = { latest: null, stats, alive: false, info: null };
  const closePics = f => { if (!f) return; for (const k of ['bitmap', 'colour', 'depth']) if (f[k] && f[k].close) { try { f[k].close(); } catch (e) { /* gone already */ } } };

  function kill(why) {
    if (frame) { frame.remove(); frame = null; }
    if (port) { port.onmessage = null; try { port.close(); } catch (e) { /* closed */ } port = null; }
    if (onWin) { removeEventListener('message', onWin); onWin = null; }
    if (waiting) { clearTimeout(waiting.timer); waiting = null; }
    ready = null; host.alive = false; firstTick = true;
    for (const [, r] of runs) { clearTimeout(r.timer); r.resolve({ ok: false, hung: true, error: why }); }
    runs.clear();
  }
  function boot() {
    if (ready) return ready;
    ready = new Promise((resolve, reject) => {
      const timer = setTimeout(() => { kill('The sandbox did not start.'); reject(new Error('The scene sandbox did not start within ' + bootMs / 1000 + ' seconds.')); }, bootMs);
      const fail = e => { clearTimeout(timer); kill('The sandbox did not start.'); reject(e instanceof Error ? e : new Error(String(e))); };
      loadSources().then(([three, kit]) => {
        const f = frame = document.createElement('iframe'), ch = new MessageChannel();
        f.setAttribute('sandbox', 'allow-scripts'); f.setAttribute('allow', "camera 'none'; microphone 'none'; geolocation 'none'; display-capture 'none'; midi 'none'; usb 'none'"); f.setAttribute('aria-hidden', 'true'); f.tabIndex = -1; f.title = 'scene sandbox';
        f.style.cssText = 'position:absolute;width:0;height:0;border:0;visibility:hidden';
        loads = 0;
        /* A frame can still send itself to another address. That would be its second load: it is removed at once. */
        f.addEventListener('load', () => { if (frame === f && ++loads > 1) { kill('The scene code tried to leave the sandbox. It was stopped.'); onEvent({ type: 'hung', text: 'The scene code tried to leave the sandbox. It was stopped.' }); } });
        onWin = e => {
          if (!frame || e.source !== frame.contentWindow || !e.data || e.data.type !== 'sandbox-loaded' || port) return;
          port = ch.port1; port.onmessage = m => onMessage(m.data, resolve, timer, fail);
          frame.contentWindow.postMessage({ type: 'boot', three, kit, opts: { width, height, mode, worker, antialias } }, '*', [ch.port2]);
        };
        addEventListener('message', onWin);
        f.src = new URL('scene_sandbox.html', here).href;
        (document.body || document.documentElement).appendChild(f);
      }, fail);
    });
    ready.catch(() => {});
    return ready;
  }
  function onMessage(m, resolve, timer, fail) {
    if (!m || typeof m !== 'object') return;
    if (m.type === 'ready') { clearTimeout(timer); host.alive = true; host.info = { mode: m.mode === 'two' ? 'two' : 'sbs', worker: !!m.worker, gl: short(m.gl, 120) }; stats.info = host.info; resolve(host.info); }
    else if (m.type === 'dead') fail(new Error(short(m.text)));
    else if (m.type === 'ran') {
      const r = runs.get(m.id); if (!r) return; runs.delete(m.id); clearTimeout(r.timer);
      const info = m.info && typeof m.info === 'object' ? { shapes: Number(m.info.shapes) || 0, triangles: Number(m.info.triangles) || 0, ms: Number(m.info.ms) || 0 } : { shapes: 0, triangles: 0, ms: 0 };
      if (m.ok === true) firstTick = true;
      r.resolve(m.ok === true ? { ok: true, notes: (Array.isArray(m.notes) ? m.notes : []).slice(0, 8).map(n => short(n, 160)), info, defs: cleanParts(m.defs), used: (Array.isArray(m.used) ? m.used : []).filter(n => typeof n === 'string').slice(0, 60).map(n => short(n, 31)), keys: !!m.keys, pointer: !!m.pointer }
        : { ok: false, error: short(m.error || 'The code did not run.') });
    } else if (m.type === 'frame') {
      if (waiting && m.id === waiting.id) { stats.roundTrip += performance.now() - waiting.at; clearTimeout(waiting.timer); waiting = null; } else if (!m.skipped) { closePics(m); return; }
      if (m.skipped) return;
      const sbs = isBitmap(m.bitmap), pair = isBitmap(m.colour) && isBitmap(m.depth);
      if (!(sbs ? m.bitmap.width === 2 * width && m.bitmap.height === height : pair && m.colour.width === width && m.colour.height === height && m.depth.width === width && m.depth.height === height)) { closePics(m); return; }
      closePics(host.latest);
      host.latest = { seq: ++seq, t: Number(m.t) || 0, near: Number(m.near) || 0, far: Number(m.far) || 0, shapes: Number(m.shapes) || 0, ...(sbs ? { bitmap: m.bitmap } : { colour: m.colour, depth: m.depth }) };
      const ms = m.ms || {}; stats.frames++; stats.update += Number(ms.update) || 0; stats.draw += Number(ms.draw) || 0; stats.grab += Number(ms.grab) || 0;
    } else if (m.type === 'error' || m.type === 'say') onEvent({ type: m.type, text: short(m.text) });
  }
  function hung() {
    const text = 'The scene code stopped answering (a loop that never ends?). It was stopped.';
    kill(text); onEvent({ type: 'hung', text });
  }

  /* Run scene code. parts: named components the code may call, name -> source. Resolves, never rejects for bad code;
     rejects only when the sandbox itself cannot start (no network to this folder, a browser without the pieces). */
  host.run = async (code, parts = {}) => {
    await boot();
    if (!port) return { ok: false, hung: true, error: 'The sandbox closed.' };
    const id = nextId++;
    return new Promise(resolve => {
      const timer = setTimeout(() => { if (!runs.has(id)) return; const text = `The scene code did not finish in ${runMs / 1000} seconds (a loop that never ends?). It was stopped.`; kill(text); }, runMs);
      runs.set(id, { resolve, timer });
      port.postMessage({ type: 'run', id, code: String(code), lib: cleanParts(parts) });
    });
  };
  /* Ask for the next picture. Returns true when the tick went out (so the caller can clear the key presses it sent). */
  host.tick = (t, audio, input) => {
    if (!port || !host.alive || waiting || runs.size) return false;
    const id = nextId++, at = performance.now();
    const arm = ms => setTimeout(() => {
      if (!waiting || waiting.id !== id) return;
      /* A machine that slept, or a tab the browser put to rest, is not a hung scene: wait once more. */
      if (document.hidden || performance.now() - waiting.armed > ms + 1500) { waiting.armed = performance.now(); waiting.timer = arm(watchdogMs); return; }
      hung();
    }, ms);
    waiting = { id, at, armed: at, timer: arm(firstTick ? Math.max(watchdogMs, firstTickMs) : watchdogMs) }; firstTick = false;
    const a = audio || {};
    port.postMessage({ type: 'tick', id, t, audio: { level: a.level || 0, bass: a.bass || 0, mid: a.mid || 0, treble: a.treble || 0, beat: a.beat || 0, hue: a.hue || 0, beatCount: a.beatCount || 0, spectrum: a.spectrum ? Array.from(a.spectrum).slice(0, 64) : null }, input });
    return true;
  };
  host.start = boot;
  host.dispose = () => { kill('Closed.'); closePics(host.latest); host.latest = null; };
  /* Averages since the last call: pictures a second and milliseconds for each part of a picture. */
  host.measure = () => {
    const now = performance.now(), n = stats.frames || 1, out = { fps: stats.since ? stats.frames * 1000 / (now - stats.since) : 0, update_ms: stats.update / n, draw_ms: stats.draw / n, grab_ms: stats.grab / n, round_trip_ms: stats.roundTrip / n, frames: stats.frames };
    stats.frames = 0; stats.update = stats.draw = stats.grab = stats.roundTrip = 0; stats.since = now; return out;
  };
  return host;
}
