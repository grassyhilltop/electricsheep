// Scenes written as code, and parts for them. Everything here is text: it is only ever run inside the scene sandbox
// (scene_sandbox.html), by the kit in scene_kit.js. Nothing in this file is run by the page.
//   BUILTIN_CODE[name] = { name, caption, code }      four example scenes, also bookmarks
//   STARTER_PARTS[name] = source                      a dozen named parts ("components") a scene can call as K.name(...)
//   DEMO_CODE                                         what the demo (no model) answers in code mode, by keyword
// Tested in headless Chromium with software WebGL only.

export const BUILTIN_CODE = {
  catch: { name: 'catch game', caption: 'a wooden basket catching red apples that fall from the sky over a green meadow with trees',
    code: `// a wooden basket catches red apples falling over a green meadow
K.sky('day'); K.ground('grass');
K.scatter(7, 'tree', {area: 60, clear: 16});
const basket = K.box({size: [3, 1, 2], color: 'wood'});
let apples = [], n = 0;
K.score(0);
K.every(0.8, () => apples.push(K.sphere({size: 1, color: 'red', at: [K.rand(-9, 9), 13, 0]})));
K.cam.still({at: [0, 7, 21], look: [0, 5, 0]});
return (t, dt) => {
  basket.x = K.clamp(basket.x + K.keys.x * 14 * dt, -10, 10);
  if (K.pointer.down) basket.x = K.pointer.x * 10;
  for (const a of apples) {
    a.y -= 6 * dt;
    if (K.hit(a, basket)) { a.remove(); K.score(++n); K.cam.shake(0.15); }
    else if (a.y < 0) a.remove();
  }
  apples = apples.filter(a => !a.gone);
};` },
  village: { name: 'village day and night', caption: 'a small village of cottages around a stone tower in green hills, the sun and the moon crossing the sky',
    code: `// a village in green hills, through day and night
K.ground('hills');
K.ring(7, i => K.house({color: K.pick(['cream', '#d9a066', '#c9d6e8']), lit: 1}), {r: 11, face: 'out'});
K.scatter(16, i => K.tree({h: K.rand(3, 6)}), {area: 64, clear: 17});
K.tower({h: 9, w: 2.6, round: true, color: 'stone'});
const lamps = K.ring(6, 'lamp', {r: 6});
const sun = K.sphere({size: 5, color: 'sun', glow: 1}), moon = K.sphere({size: 3.5, color: 'moon', glow: 0.8});
K.cam.orbit({r: 27, h: 8});
return t => {
  const a = t * 0.2 + 0.6, day = K.clamp(Math.sin(a) * 2 + 0.5);
  sun.at(Math.cos(a) * 45, Math.sin(a) * 32, -25); moon.at(-Math.cos(a) * 45, -Math.sin(a) * 32, -25);
  K.sky(K.mix('night', day < 0.5 ? 'sunset' : 'day', day));
  lamps.glow(day < 0.4 ? 1.5 : 0);
};` },
  aquarium: { name: 'aquarium', caption: 'a blue aquarium with colourful fish over sand, rocks and swaying green weed',
    code: `// an aquarium: colourful fish swim away from the pointer
K.sky('#0e4a6e'); K.ground('sand'); K.fog(0.3);
K.scatter(8, 'rock', {area: 26});
K.scatter(12, i => K.cone({size: [0.5, K.rand(2, 5), 0.5], color: 'leaf'}), {area: 24}).sway(8);
const fish = K.scatter(22, i => K.fish({color: K.hsl(K.rand(360)), size: K.rand(0.6, 1.3)}), {area: 16});
fish.forEach(f => { f.y = K.rand(1.5, 8); f.vx = K.rand(1, 2) * (K.rand() < 0.5 ? -1 : 1); });
K.cam.still({at: [0, 5, 20], look: [0, 4.5, 0]});
return (t, dt) => {
  const p = K.pointer.point([0, 4.5, 0]);
  for (const f of fish) {
    const dx = f.x - p.x, dy = f.y - p.y, d = Math.hypot(dx, dy) + 0.01;
    if (d < 5) { f.vx += dx / d * 30 * dt; f.y += dy / d * 5 * dt; }
    f.vx = K.clamp(f.vx - (f.vx - Math.sign(f.vx || 1) * 1.5) * dt, -7, 7);
    f.x += f.vx * dt; f.y = K.clamp(f.y + Math.sin(t + f.z) * 0.2 * dt, 1, 9);
    if (Math.abs(f.x) > 13) f.vx = -Math.sign(f.x) * Math.abs(f.vx);
    f.face(f.x + f.vx, f.y, f.z);
  }
};` },
  soundcity: { name: 'sound city', caption: 'a city of tall towers at night under the moon, towers lit and stretching with the music',
    code: `// a city at night: the towers jump and light up on the beat
K.sky('night'); K.ground('#22252b'); K.fog(0.2);
const towers = K.grid(6, 6, i => K.tower({h: K.rand(5, 17), w: 2.6, color: K.hsl(215 + K.rand(50), 0.25, 0.45)}), {gap: 5, jitter: 0.3});
towers.forEach(b => { b.kick = 0; b.lit = false; });
K.sphere({size: 4, color: 'moon', glow: 1, at: [-14, 22, -40]});
K.cam.fly({points: [[0, 15, 32], [32, 11, 0], [0, 17, -32], [-32, 11, 0]], look: [0, 6, 0]});
let n = 0;
return (t, dt, a) => {
  const quiet = !a.level && !a.bass;                 // no sound: a slow wave goes through the city instead
  if (a.beatNow || (quiet && Math.floor(t * 1.5) !== Math.floor((t - dt) * 1.5))) { n++; towers.forEach((b, i) => { if ((i + n) % 3 === 0) b.kick = 1; }); }
  towers.forEach(b => {
    b.kick *= Math.exp(-4 * dt);
    b.scale.y = 1 + 0.3 * b.kick + 0.25 * a.bass;
    const lit = b.kick > 0.35; if (lit !== b.lit) { b.lit = lit; b.glow(lit ? 0.7 : 0); }
  });
};` },
};
export const BUILTIN_CODE_ORDER = ['catch', 'village', 'aquarium', 'soundcity'];

/* Parts: each is the source of a function of one options object that builds a thing with K and returns it.
   A scene calls one as K.fish({ color: 'red' }). "at", "size" and "rot" work on every part. The prompt lists parts by
   name and options only, so the model reuses them instead of writing them again. Kept short on purpose. */
export const STARTER_PARTS = {
  fish: `o => { const c = o.color || 'orange', s = o.size || 1; return K.group(K.sphere({size: [1.6 * s, 0.8 * s, 0.5 * s], color: c}), K.cone({size: [0.7 * s, 0.7 * s, 0.2 * s], color: c, at: [-1.1 * s, 0.05 * s, 0], rot: [0, 0, -90]})); }`,
  bird: `o => { const c = o.color || '#333344', w = () => K.box({size: [0.5, 0.05, 1], color: c, at: [0, 0.25, 0]}); return K.group(K.sphere({size: [1.1, 0.4, 0.4], color: c}), w().sway(35, 5, 'x', 0), w().sway(-35, 5, 'x', 0), K.cone({size: [0.15, 0.3, 0.15], color: 'gold', at: [0.5, 0.2, 0], rot: [0, 0, -90]})); }`,
  flower: `o => { const c = o.color || 'pink', h = o.h || 1, g = K.group(K.cylinder({size: [0.06, h, 0.06], color: 'leaf'}), K.sphere({size: 0.25, color: 'yellow', at: [0, h, 0]})); for (let i = 0; i < 6; i++) g.add(K.sphere({size: [0.3, 0.1, 0.3], color: c, at: [Math.cos(i * 1.05) * 0.3, h + 0.05, Math.sin(i * 1.05) * 0.3]})); return g; }`,
  cactus: `o => { const h = o.h || 3, c = o.color || '#4f8a4a'; return K.group(K.capsule({size: [0.7, h, 0.7], color: c}), K.capsule({size: [0.4, h * 0.45, 0.4], color: c, at: [0.7, h * 0.35, 0]}), K.capsule({size: [0.4, h * 0.35, 0.4], color: c, at: [-0.7, h * 0.5, 0]})); }`,
  mushroom: `o => { const h = o.h || 1, c = o.color || 'red'; return K.group(K.cylinder({size: [0.3 * h, 0.7 * h, 0.3 * h], color: 'cream'}), K.sphere({size: [1.1 * h, 0.5 * h, 1.1 * h], color: c, at: [0, 0.6 * h, 0]})); }`,
  snowman: `o => { const h = o.h || 2; return K.group(K.sphere({size: 0.5 * h, color: 'snow'}), K.sphere({size: 0.36 * h, color: 'snow', at: [0, 0.42 * h, 0]}), K.sphere({size: 0.25 * h, color: 'snow', at: [0, 0.7 * h, 0]}), K.cone({size: [0.06 * h, 0.2 * h, 0.06 * h], color: 'orange', at: [0.1 * h, 0.82 * h, 0], rot: [0, 0, -90]})); }`,
  rocket: `o => { const h = o.h || 5, c = o.color || 'white', g = K.group(K.cylinder({size: [0.2 * h, 0.7 * h, 0.2 * h], color: c, at: [0, 0.1 * h, 0]}), K.cone({size: [0.2 * h, 0.25 * h, 0.2 * h], color: 'red', at: [0, 0.8 * h, 0]}), K.cone({size: [0.14 * h, 0.2 * h, 0.14 * h], color: 'orange', glow: 1.5, at: [0, 0.1 * h, 0], rot: [180, 0, 0]})); for (let i = 0; i < 3; i++) g.add(K.box({size: [0.22 * h, 0.2 * h, 0.03 * h], color: 'red', at: [0, 0.1 * h, 0], rot: [0, i * 120, 0]})); return g; }`,
  ufo: `o => { const s = o.size || 1, c = o.color || 'metal'; return K.group(K.sphere({size: [4 * s, 0.8 * s, 4 * s], color: c}), K.sphere({size: [1.6 * s, 1.2 * s, 1.6 * s], color: 'glass', at: [0, 0.4 * s, 0]}), K.torus({size: 3.4 * s, tube: 0.1 * s, color: 'lime', glow: 1.5, flat: true, at: [0, 0.25 * s, 0]})); }`,
  windmill: `o => { const h = o.h || 7, c = o.color || 'cream', blades = K.group(); for (let i = 0; i < 4; i++) blades.add(K.box({size: [0.1, h * 0.5, 0.5], color: 'wood', rot: [i * 90, 0, 0]})); blades.at(h * 0.2, h * 0.9, 0).spin(1.5, 'x'); return K.group(K.cone({size: [h * 0.45, h * 1.2, h * 0.45], color: c}), K.cone({size: [h * 0.34, h * 0.22, h * 0.34], color: 'roof', at: [0, h * 0.86, 0]}), blades); }`,
  lighthouse: `o => { const h = o.h || 10, c = o.color || 'white'; return K.group(K.cylinder({size: [0.2 * h, 0.5 * h, 0.2 * h], color: c}), K.cylinder({size: [0.17 * h, 0.35 * h, 0.17 * h], color: 'red', at: [0, 0.5 * h, 0]}), K.sphere({size: 0.14 * h, color: 'sun', glow: 2, at: [0, 0.85 * h, 0]}), K.cone({size: [0.2 * h, 0.1 * h, 0.2 * h], color: '#33363c', at: [0, 0.97 * h, 0]})); }`,
  tent: `o => { const h = o.h || 2.2, c = o.color || 'orange'; return K.group(K.pyramid({size: [h * 1.4, h, h * 1.4], color: c}), K.box({size: [0.05, h * 0.5, h * 0.4], color: '#2b2b2b', at: [h * 0.47, 0, 0], rot: [0, 0, 28]})); }`,
  crate: `o => { const s = o.size || 1, c = o.color || 'wood'; return K.group(K.box({size: s, color: c}), K.box({size: [s * 1.04, s * 0.12, s * 1.04], color: 'trunk', at: [0, s * 0.44, 0]}), K.box({size: [s * 1.04, s * 0.12, s * 1.04], color: 'trunk', at: [0, 0.02, 0]})); }`,
};

/* The demo's code answers: [words in the request, what it answers]. An answer is a built-in scene by name, or lines
   that are added to the code on screen. For trying the whole path with no model. */
export const DEMO_CODE = {
  scenes: [[/\b(game|catch|play|score|apples?|basket)\b/, 'catch'], [/\b(village|day and night|day-night|sunrise|cycle)\b/, 'village'],
    [/\b(aquarium|fish|fishes|pointer|mouse)\b/, 'aquarium'], [/\b(music|beat|beats|sound|dance|dancing|city|towers?)\b/, 'soundcity']],
  adds: [[/\bfaster\b/, 'K.speed(1.8);'], [/\bslower\b/, 'K.speed(0.5);'], [/\b(night|dark)\b/, "K.sky('night');"], [/\b(sunset|dusk)\b/, "K.sky('sunset');"], [/\b(fog|foggy|mist|misty)\b/, 'K.fog(0.5);'],
    [/\b(trees|forest)\b/, "K.scatter(10, 'tree', {area: 44, clear: 12});"], [/\bbirds?\b/, "K.scatter(6, 'bird', {area: 30}).at(undefined, 9).orbit(6, 0.8);"],
    [/\b(ufo|saucer)\b/, 'K.ufo({at: [0, 9, 0]}).bob(1.5).spin(0.5);'], [/\b(spin|spinning|rotate|rotating)\b/, "K.torus({size: 6, color: 'gold', glow: 0.6, at: [0, 4, 0]}).spin(1.5);"],
    [/\bclouds?\b/, "K.scatter(6, 'cloud', {area: 60}).orbit(4, 0.2);"], [/\b(rocket|launch)\b/, "const rocket = K.rocket({at: [6, 0, -4]}); K.every(4, () => { rocket.y = 0; K.tween(rocket, {y: 30}, 3, 'in'); });"]],
  words: 'game, village, aquarium, music or city; then faster, slower, night, sunset, fog, trees, birds, clouds, ufo, rocket, spin',
};
