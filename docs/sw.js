// Service worker for the studio as a home-screen app. It does one thing: keep a copy of the page's own static files,
// so the app opens (and says "not connected") when the server or the network is away.
//
// It never answers for the model server. Left alone, straight to the network, with no cache:
//   * anything not GET, anything on another origin (a Colab tunnel, a relay, a Mac on the LAN)
//   * /health, /ws and every path that is not a plain static file of the page (see STATIC)
//   * requests for part of a file (video seeking)
// WebSocket and WebRTC traffic never reaches a service worker at all.
//
// Static files are fetched from the network first, so a new version of the page always wins; the copy is only used
// when the network fails. Copies are stored without the query string: a link's ?token= is never written to disk.
const CACHE = 'esheep-shell-v1';
const STATIC = /\.(?:html|css|js|mjs|webmanifest|png|svg|ico|woff2)$/;
const NEVER = /^\/(?:health|ws)(?:\/|$)/;
const SHELL = ['studio.html', 'site.css', 'world.js', 'scenes.js', 'audio.js', 'scene_agent.js', 'scene_kit.js', 'scene_host.js',
  'scene_sandbox.html', 'scene_sandbox.js', 'scene_code_examples.js', 'vendor/three.module.min.js',
  'manifest.webmanifest', 'icons/icon-192.png', 'icons/apple-touch-icon.png'];

const bare = url => { const u = new URL(url); u.search = ''; u.hash = ''; return u.href; };
const keep = async (url, res) => { if (res && res.status === 200 && res.type === 'basic') await (await caches.open(CACHE)).put(bare(url), res); };

self.addEventListener('install', e => {
  // One file at a time: a file that is missing on this host must not stop the rest.
  e.waitUntil(Promise.all(SHELL.map(f => { const url = new URL(f, self.registration.scope).href;
    return fetch(url, { cache: 'no-cache' }).then(r => keep(url, r)).catch(() => {}); })).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k.startsWith('esheep-shell-') && k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener('fetch', e => {
  const req = e.request, url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== self.location.origin || req.headers.has('range')) return;
  const scope = new URL(self.registration.scope).pathname, path = url.pathname;
  if (!path.startsWith(scope)) return;
  const rel = '/' + path.slice(scope.length);
  if (NEVER.test(rel)) return;
  const page = req.mode === 'navigate' && (rel === '/' || rel.endsWith('.html'));
  if (!page && !STATIC.test(rel)) return;
  e.respondWith((async () => {
    try {
      const res = await fetch(req);
      if (rel !== '/') e.waitUntil(keep(req.url, res.clone()).catch(() => {}));   // "/" is the studio on our server but the write-up on a static host: not stored
      return res;
    } catch (err) {
      const c = await caches.open(CACHE);
      const hit = await c.match(bare(req.url)) || (rel === '/' ? await c.match(new URL('studio.html', self.registration.scope).href) : null);
      if (hit) return hit;
      throw err;
    }
  })());
});
