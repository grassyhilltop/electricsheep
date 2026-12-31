// Starts the scene kit inside the sandbox (scene_sandbox.html). A plain script on purpose: a page with an origin of
// its own cannot import modules from the site unless the server allows it, so the page sends the text of three.js and
// of scene_kit.js and they are loaded here from blob: addresses.
// The kit runs in a worker: scene code that never ends then cannot freeze the page, and the page's watchdog can end
// it by removing this frame. A browser that cannot draw 3D in a worker gets a plain message and no scene code at all
// (scenes from a description still work). Running on this frame's own thread is only for tests (opts.worker false):
// this frame can share the page's thread, and there a loop that never ends would freeze the page with no watchdog.
(() => {
  'use strict';
  /* Only inside a real sandbox: with the sandbox attribute on, the origin is opaque ("null"). Any other site can put
     this file in a plain frame, and there it would run that site's script text with this site's origin. */
  if (self.origin !== 'null' || parent === self) return;
  /* Nothing here needs these, and the policy has no rule for the first kind. */
  for (const k of ['RTCPeerConnection', 'webkitRTCPeerConnection', 'RTCDataChannel']) { try { delete self[k]; Object.defineProperty(self, k, { value: undefined }); } catch (e) { /* stays */ } }
  let started = false;
  const blob = text => URL.createObjectURL(new Blob([text], { type: 'text/javascript' }));
  addEventListener('message', async e => {
    const d = e.data;
    if (e.source !== parent || !d || d.type !== 'boot' || started || !e.ports[0]) return;
    started = true;
    const port = e.ports[0], opts = d.opts || {};
    try {
      const three = blob(String(d.three));
      const kit = blob(String(d.kit).replace(/from\s*['"]\.\/vendor\/three\.module\.min\.js['"]/, `from '${three}'`));
      const onThread = async () => { const m = await import(kit); m.startKit(port, opts); };
      const unsafe = why => port.postMessage({ type: 'dead', text: 'This browser cannot run scene code safely (' + why + '). Scenes from a description still work.' });
      if (opts.worker === false) return await onThread();
      if (typeof Worker === 'undefined' || typeof OffscreenCanvas === 'undefined') return unsafe('no 3D in a worker');
      /* The worker says first whether it can draw. Only then does it get the port: a port cannot be taken back. */
      const w = new Worker(blob(`let kit; onmessage = async e => { if (e.data.probe) { try { kit = await import(e.data.kit); const c = new OffscreenCanvas(8, 8); if (!(c.getContext('webgl2') || c.getContext('webgl'))) throw new Error('no 3D in a worker'); if (!c.transferToImageBitmap) throw new Error('no pictures from a worker'); self.Worker = self.SharedWorker = undefined; postMessage({ ok: true }); } catch (err) { postMessage({ ok: false, why: String(err && err.message || err) }); } } else { try { kit.startKit(e.data.port, e.data.opts); } catch (err) { e.data.port.postMessage({ type: 'dead', text: 'The scene kit did not start: ' + String(err && err.message || err).slice(0, 200) }); } } };`));
      const ok = await new Promise(res => { const t = setTimeout(() => res('it did not start in 15 seconds'), 15000); w.onmessage = m => { clearTimeout(t); res(m.data && m.data.ok ? '' : String(m.data && m.data.why || 'no 3D in a worker').slice(0, 120)); }; w.onerror = () => { clearTimeout(t); res('the worker did not load'); }; w.postMessage({ probe: true, kit }); });
      if (!ok) w.postMessage({ port, opts }, [port]); else { w.terminate(); unsafe(ok); }
    } catch (err) { port.postMessage({ type: 'dead', text: 'The sandbox did not start: ' + String(err && err.message || err).slice(0, 200) }); }
  });
  parent.postMessage({ type: 'sandbox-loaded' }, '*');
})();
