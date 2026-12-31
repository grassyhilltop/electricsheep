// Small, stable 3D worlds of primitives to drive the diffusion model instead of a camera.
// The engine keeps objects and geometry consistent; the model only has to restyle what it is shown.
//   const world = createWorld(canvas);  world.render(seconds);  world.depth = true|false (depth view instead of colour)
//   world.scenes (names);  world.setScene(name);  world.audio = { level, bass, mid, treble, beat, beatCount, hue, pitchConfidence }
//   world.setSpec(spec) builds the scene "custom" from a JSON scene spec (see normalizeSpec below) and shows it;
//   world.spec is the spec as the world understood it (clamped, defaults filled in), world.specInfo counts what was built.
// A scene can also be code: world.setCode(source) runs JavaScript that a language model or a person wrote, inside a
// sandbox (scene_host.js, scene_sandbox.html, scene_kit.js), never in this page. The sandbox draws colour and depth
// and world.render() paints them here, so everything after this file is the same for both kinds. See "scenes as code".
// "room" is a fixed room with a few moving things. The other scenes are abstract and follow world.audio; with no
// sound they still move slowly, so each works as a source by itself.
import * as THREE from './vendor/three.module.min.js';

const TAU = Math.PI * 2;
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
// Move part of the way to a target, by the same amount per second whatever the frame rate. Everything a sound drives
// goes through this, so a beat swells and fades instead of flashing.
const ease = (cur, to, rate, dt) => cur + (to - cur) * (1 - Math.exp(-rate * dt));

/* ---- scene specs: a scene written as data, so a language model (or a person) can describe a world without code ----
   {"name", "caption", "sky": "#rrggbb", "ground": {"color", "kind": "flat"|"hills"|"water"|"none"}, "fog": 0..1,
    "camera": {"path": "orbit"|"dolly"|"fly"|"still", "height", "distance", "speed", "arc": degrees, "look": [x,y,z]},
    "objects": [{"shape": "box"|"sphere"|"cylinder"|"cone"|"torus"|"plane"|"capsule", "color", "pos": [x,y,z],
                 "size": [width,height,depth] or one number, "rot": [x,y,z] in degrees,
                 "repeat": {"count", "layout": "row"|"grid"|"ring"|"scatter", "spacing", "radius", "jitter": 0..1, "seed", "axis": "x"|"z", "height"},
                 "anim": {"kind": "spin"|"bob"|"orbit"|"sway"|"pulse"|"drift", "speed", "amount", "audio": "level"|"bass"|"beat", "axis"},
                 "group": [objects placed relative to this one]}]}
   Metres, y is up, the ground is y = 0. "pos" is the middle of the underside of a shape, so y = 0 stands on the ground
   whatever the size or the rotation. A child in "group" is placed from its parent's underside and turns with it.
   Everything is optional. Whatever is missing, of the wrong type or out of range gets a default or is clamped; nothing
   in a spec is ever run as code. Limits: 60 object entries, 400 meshes after repeats. */
export const SPEC_LIMITS = { entries: 60, meshes: 400 };
const SHAPES = ['box', 'sphere', 'cylinder', 'cone', 'torus', 'plane', 'capsule'];
const ALIAS = {
  shape: { cube: 'box', block: 'box', cuboid: 'box', rectangle: 'box', rect: 'box', wall: 'box', ball: 'sphere', orb: 'sphere', dome: 'sphere', ellipsoid: 'sphere',
    tube: 'cylinder', pillar: 'cylinder', column: 'cylinder', disc: 'cylinder', disk: 'cylinder', pole: 'cylinder', pyramid: 'cone', spike: 'cone',
    ring: 'torus', donut: 'torus', doughnut: 'torus', hoop: 'torus', slab: 'plane', floor: 'plane', quad: 'plane', sheet: 'plane', pill: 'capsule' },
  layout: { line: 'row', rows: 'row', linear: 'row', circle: 'ring', circular: 'ring', random: 'scatter', scattered: 'scatter', cluster: 'scatter', matrix: 'grid' },
  anim: { rotate: 'spin', rotation: 'spin', turn: 'spin', float: 'bob', hover: 'bob', bounce: 'bob', wave: 'sway', swing: 'sway', wobble: 'sway',
    breathe: 'pulse', throb: 'pulse', scale: 'pulse', move: 'drift', slide: 'drift', fly: 'drift', swim: 'drift', revolve: 'orbit', circle: 'orbit' },
  path: { rotate: 'orbit', circle: 'orbit', zoom: 'dolly', push: 'dolly', static: 'still', fixed: 'still', flythrough: 'fly', flyover: 'fly' },
  ground: { plane: 'flat', plain: 'flat', hill: 'hills', hilly: 'hills', terrain: 'hills', sea: 'water', ocean: 'water', lake: 'water', empty: 'none', space: 'none', void: 'none' },
};
const pick = (v, list, alias, def) => { const k = String(v == null ? '' : v).trim().toLowerCase(); return list.includes(k) ? k : (Object.hasOwn(alias, k) ? alias[k] : def); };
const r2 = v => Math.round(v * 100) / 100;
function num(v, def, lo, hi) { const n = typeof v === 'string' && v.trim() !== '' ? Number(v) : v; return typeof n === 'number' && Number.isFinite(n) ? clamp(n, lo, hi) : def; }
function vec3(v, def, lo, hi) {
  if (v && typeof v === 'object' && !Array.isArray(v)) v = [v.x ?? v.w ?? v.width, v.y ?? v.h ?? v.height, v.z ?? v.d ?? v.depth];
  if (!Array.isArray(v)) { const n = num(v, null, lo, hi); return n == null ? def.slice() : [n, n, n]; }
  return [0, 1, 2].map(i => num(v[i], v.length === 1 ? num(v[0], def[i], lo, hi) : def[i], lo, hi));
}
const hex2 = v => Math.round(clamp(v, 0, 255)).toString(16).padStart(2, '0');
function colour(v, def) {
  if (typeof v === 'number' && Number.isFinite(v)) return '#' + Math.round(clamp(v, 0, 0xffffff)).toString(16).padStart(6, '0');
  if (Array.isArray(v) && v.length >= 3 && v.every(x => typeof x === 'number' && Number.isFinite(x))) { const k = v.every(x => x <= 1) ? 255 : 1; return '#' + hex2(v[0] * k) + hex2(v[1] * k) + hex2(v[2] * k); }
  if (typeof v !== 'string') return def;
  const s = v.trim().toLowerCase().replace(/^0x/, '#');
  let m = /^#?([0-9a-f]{6})$/.exec(s); if (m) return '#' + m[1];
  m = /^#?([0-9a-f])([0-9a-f])([0-9a-f])$/.exec(s); if (m) return '#' + m[1] + m[1] + m[2] + m[2] + m[3] + m[3];
  m = /^rgba?\(\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)/.exec(s); if (m) return '#' + hex2(+m[1]) + hex2(+m[2]) + hex2(+m[3]);
  const nm = s.replace(/[\s_-]/g, ''), named = Object.hasOwn(THREE.Color.NAMES, nm) ? THREE.Color.NAMES[nm] : null;
  return named == null ? def : '#' + named.toString(16).padStart(6, '0');
}
const DEFAULT_COLOURS = ['#c9b08a', '#8fa3b8', '#b5654a', '#6f9a5a', '#d9c26a', '#7f7fb8'];

/* Returns { spec, notes }: the spec in its plain, clamped form (what world.spec gives back and what is sent to a
   language model as "the scene now"), and a list of things that had to be cut, in plain words. Never throws. */
export function normalizeSpec(raw) {
  const notes = [];
  let src = raw;
  if (Array.isArray(src)) src = { objects: src };
  if (!src || typeof src !== 'object') src = {};
  const out = {};
  if (typeof src.name === 'string' && src.name.trim()) out.name = src.name.replace(/\s+/g, ' ').trim().slice(0, 40);
  const cap = src.caption ?? src.description ?? src.prompt;
  if (typeof cap === 'string' && cap.trim()) out.caption = cap.replace(/\s+/g, ' ').trim().slice(0, 400);
  out.sky = colour(src.sky ?? src.background, '#9ec7e8');
  let g = src.ground;
  if (g === false || g === null) g = { kind: 'none' };
  else if (typeof g === 'string') g = pick(g, ['flat', 'hills', 'water', 'none'], ALIAS.ground, null) ? { kind: g } : { color: g };
  else if (!g || typeof g !== 'object' || Array.isArray(g)) g = {};
  out.ground = { color: colour(g.color ?? g.colour, '#7d8f62'), kind: pick(g.kind ?? g.type, ['flat', 'hills', 'water', 'none'], ALIAS.ground, 'flat') };
  out.fog = r2(num(src.fog && typeof src.fog === 'object' ? src.fog.density ?? src.fog.amount : src.fog === true ? 0.4 : src.fog, 0, 0, 1));
  let c = src.camera; if (typeof c === 'string') c = { path: c }; else if (!c || typeof c !== 'object' || Array.isArray(c)) c = {};
  out.camera = { path: pick(c.path ?? c.kind ?? c.type, ['orbit', 'dolly', 'fly', 'still'], ALIAS.path, 'orbit'),
    height: r2(num(c.height, 5, 0.3, 40)), distance: r2(num(c.distance ?? c.radius, 18, 2, 60)), speed: r2(num(c.speed, 1, 0, 5)) };
  const arc = num(c.arc, 360, 5, 360); if (arc < 360) out.camera.arc = r2(arc);
  if (c.look != null || c.target != null) out.camera.look = vec3(c.look ?? c.target, [0, 1.5, 0], -30, 30).map(r2);

  let entries = 0, cutEntries = 0;
  const one = (o, depth, i) => {
    if (!o || typeof o !== 'object' || Array.isArray(o)) return null;
    if (entries >= SPEC_LIMITS.entries) { cutEntries++; return null; }
    entries++;
    const shape = pick(o.shape ?? o.type ?? o.kind ?? o.geometry, SHAPES, ALIAS.shape, 'box');
    const e = { shape, color: colour(o.color ?? o.colour, DEFAULT_COLOURS[i % DEFAULT_COLOURS.length]) };
    e.pos = vec3(o.pos ?? o.position ?? (o.x != null || o.y != null || o.z != null ? [o.x, o.y, o.z] : null), [0, 0, 0], -60, 60).map(r2);
    let sz = o.size ?? o.scale ?? o.dimensions ?? o.dims;
    if (sz == null && (o.w != null || o.h != null || o.d != null || o.width != null || o.height != null || o.depth != null)) sz = [o.w ?? o.width, o.h ?? o.height, o.d ?? o.depth];
    if (sz == null && o.radius != null) { const r = num(o.radius, 0.5, 0.01, 60) * 2; sz = [r, num(o.height, r, 0.02, 120), r]; }
    const scalar = !(Array.isArray(sz) && sz.length > 1) && !(sz && typeof sz === 'object' && !Array.isArray(sz));
    let s3 = vec3(sz, [1, 1, 1], 0.02, 120);
    if (scalar) {                                   // one number: a natural shape of that size
      if (shape === 'torus') s3[2] = Math.max(0.02, s3[0] * 0.2);
      else if (shape === 'plane') s3[1] = 0.05;
      else if (shape === 'capsule') { s3[0] *= 0.45; s3[2] *= 0.45; }
    }
    e.size = scalar && s3[0] === s3[1] && s3[1] === s3[2] ? r2(s3[0]) : s3.map(r2);
    const rot = vec3(o.rot ?? o.rotation, [0, 0, 0], -3600, 3600).map(v => r2(((v + 180) % 360 + 360) % 360 - 180));
    if (rot.some(v => v !== 0)) e.rot = rot;
    let rp = o.repeat ?? o.copies ?? o.count;
    if (typeof rp === 'number' || typeof rp === 'string') rp = { count: rp, layout: 'scatter' };
    if (rp && typeof rp === 'object' && !Array.isArray(rp)) {
      const count = Math.round(num(rp.count ?? rp.n, 1, 1, SPEC_LIMITS.meshes));
      if (count > 1) {
        const r = e.repeat = { count, layout: pick(rp.layout ?? rp.kind, ['row', 'grid', 'ring', 'scatter'], ALIAS.layout, 'row') };
        const sp = num(rp.spacing ?? rp.gap, null, 0.05, 60); if (sp != null && (r.layout === 'row' || r.layout === 'grid')) r.spacing = r2(sp);
        const rad = num(rp.radius, null, 0.2, 60); if (r.layout === 'ring' || r.layout === 'scatter') r.radius = r2(rad == null ? (r.layout === 'ring' ? 8 : 12) : rad);
        const j = num(rp.jitter, 0, 0, 1); if (j > 0) r.jitter = r2(j);
        const seed = Math.round(num(rp.seed, 1, 0, 99999)); if (seed !== 1) r.seed = seed;
        if (r.layout === 'row' && String(rp.axis).toLowerCase() === 'z') r.axis = 'z';
        const hgt = num(rp.height, 0, 0, 60); if (hgt > 0) r.height = r2(hgt);
      }
    }
    let an = o.anim ?? o.animation ?? o.animate; if (typeof an === 'string') an = { kind: an };
    if (an && typeof an === 'object' && !Array.isArray(an)) {
      const kind = pick(an.kind ?? an.type, ['spin', 'bob', 'orbit', 'sway', 'pulse', 'drift'], ALIAS.anim, null);
      if (kind) {
        const a = e.anim = { kind, speed: r2(num(an.speed, 1, -20, 20)) };
        const amt = num(an.amount ?? an.amplitude, null, 0, 60); if (amt != null) a.amount = r2(amt);
        const au = pick(an.audio, ['level', 'bass', 'beat', 'mid', 'treble'], { loud: 'level', loudness: 'level', volume: 'level', kick: 'beat', beats: 'beat', high: 'treble' }, null); if (au) a.audio = au;
        const ax = String(an.axis ?? '').toLowerCase(); if (['x', 'y', 'z'].includes(ax)) a.axis = ax;
      }
    }
    const kids = o.group ?? o.children ?? o.parts;
    if (Array.isArray(kids) && kids.length) {
      if (depth >= 2) cutEntries += kids.length;
      else { const k = kids.map((ch, j) => one(ch, depth + 1, i + j + 1)).filter(Boolean); if (k.length) e.group = k; }
    }
    return e;
  };
  let list = src.objects ?? src.items ?? src.shapes ?? src.meshes;
  if (!Array.isArray(list)) list = [];
  out.objects = list.map((o, i) => one(o, 0, i)).filter(Boolean);
  if (cutEntries) notes.push(`kept the first ${SPEC_LIMITS.entries} objects of ${entries + cutEntries}`);

  /* The mesh budget: each entry costs its repeat count times itself and its children. Entries are served in order;
     one that does not fit gets fewer copies, and one with no room at all is left out. */
  const cost = e => 1 + (e.group || []).reduce((n, ch) => n + (ch.repeat ? ch.repeat.count : 1) * cost(ch), 0);
  const fit = (arr, budget) => {              // budget: meshes this list may use in all
    let cut = false;
    for (let i = 0; i < arr.length; i++) {
      const e = arr[i];
      if (budget < 1) { arr.splice(i--, 1); cut = true; continue; }
      const kidsBudget = Math.max(0, budget - 1);
      if (e.group) { if (fit(e.group, kidsBudget)) cut = true; if (!e.group.length) delete e.group; }
      const per = cost(e), want = e.repeat ? e.repeat.count : 1, can = Math.max(1, Math.min(want, Math.floor(budget / per)));
      if (can < want) { cut = true; if (can > 1) e.repeat.count = can; else delete e.repeat; }
      budget -= can * per;
    }
    return cut;
  };
  if (fit(out.objects, SPEC_LIMITS.meshes)) notes.push(`cut down to ${SPEC_LIMITS.meshes} shapes in all`);
  return { spec: out, notes };
}
export function countMeshes(spec) {
  const cost = e => (e.repeat ? e.repeat.count : 1) * (1 + (e.group || []).reduce((n, ch) => n + cost(ch), 0));
  return (spec.objects || []).reduce((n, e) => n + cost(e), 0);
}
const DEFAULT_SPEC = { name: 'blocks', sky: '#9ec7e8', ground: { color: '#7d8f62', kind: 'flat' }, camera: { path: 'orbit', height: 5, distance: 16 },
  objects: [{ shape: 'box', color: '#c9b08a', size: [3, 3, 3] }, { shape: 'sphere', color: '#b5654a', pos: [4, 0, 1], size: 2 }, { shape: 'cone', color: '#6f9a5a', pos: [-4, 0, -1], size: [2, 4, 2] }] };
function mulberry32(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

export function createWorld(canvas, { width = 640, height = 352 } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setSize(width, height, false);
  renderer.shadowMap.enabled = true;
  const depthMat = new THREE.MeshDepthMaterial();
  const newCamera = () => new THREE.PerspectiveCamera(55, width / height, 0.1, 60);
  const tmpColor = new THREE.Color(), dummy = new THREE.Object3D();
  const hsl = (c, h, s, l) => c.setHSL((((h % 360) + 360) % 360) / 360, s, l);
  // No shadows in the abstract scenes: they cost a second pass per frame and the depth map does not see them.
  const lit = (scene, x = 3, y = 6, z = 5) => {
    scene.add(new THREE.HemisphereLight(0xffffff, 0x404050, 1.0));
    const d = new THREE.DirectionalLight(0xffffff, 1.5); d.position.set(x, y, z); scene.add(d);
  };
  const lambert = () => new THREE.MeshLambertMaterial({ color: 0xffffff });

  // ---- room: the original scene, unchanged ----
  function buildRoom() {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xbfd6ea);
    const camera = newCamera();
    scene.add(new THREE.HemisphereLight(0xffffff, 0x8a7a66, 0.9));
    const sun = new THREE.DirectionalLight(0xfff1d6, 1.6); sun.position.set(4, 7, 3); sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024); scene.add(sun);
    const mat = c => new THREE.MeshStandardMaterial({ color: c, roughness: 0.75 });
    const add = (geo, color, x, y, z) => { const m = new THREE.Mesh(geo, mat(color)); m.position.set(x, y, z); m.castShadow = m.receiveShadow = true; scene.add(m); return m; };
    add(new THREE.BoxGeometry(14, 0.2, 14), 0x8a6f4d, 0, -0.1, 0);                 // floor
    add(new THREE.BoxGeometry(14, 5, 0.2), 0xe6dccb, 0, 2.5, -5);                  // back wall
    add(new THREE.BoxGeometry(0.2, 5, 14), 0xd9cdb8, -6, 2.5, 0);                  // side wall
    add(new THREE.BoxGeometry(2.6, 0.12, 1.4), 0x6b4a2f, 0, 1.0, -1);              // table top
    for (const [x, z] of [[-1.15, -1.55], [1.15, -1.55], [-1.15, -0.45], [1.15, -0.45]]) add(new THREE.BoxGeometry(0.12, 1, 0.12), 0x5a3d26, x, 0.5, z);
    add(new THREE.BoxGeometry(2.2, 0.9, 0.9), 0x3f6ea8, -3.6, 0.45, -3.6);         // sofa seat
    add(new THREE.BoxGeometry(2.2, 0.9, 0.25), 0x365f92, -3.6, 1.2, -4.0);         // sofa back
    add(new THREE.CylinderGeometry(0.28, 0.2, 0.5, 20), 0xb5651d, 3.2, 0.25, -3.4); // pot
    add(new THREE.ConeGeometry(0.7, 1.6, 12), 0x2f8f4a, 3.2, 1.3, -3.4);           // plant
    add(new THREE.CylinderGeometry(0.16, 0.13, 0.3, 20), 0xf2f2f2, 0.7, 1.21, -0.8); // mug
    const ball = add(new THREE.SphereGeometry(0.28, 24, 16), 0xd23b3b, -0.5, 1.34, -1.1);
    const cube = add(new THREE.BoxGeometry(0.45, 0.45, 0.45), 0xf0b429, 2.2, 0.23, 0.6);
    // a figure made of primitives
    add(new THREE.CapsuleGeometry(0.3, 0.8, 6, 14), 0x7a3fa0, -1.9, 0.9, 0.4);
    const head = add(new THREE.SphereGeometry(0.24, 20, 14), 0xe8b890, -1.9, 1.75, 0.4);
    const arm = add(new THREE.CapsuleGeometry(0.08, 0.5, 4, 10), 0x7a3fa0, -1.5, 1.35, 0.4);
    return { scene, camera, near: 1.0, far: 22, bg: 0xbfd6ea,
      update(t) {
        const a = 0.35 * Math.sin(t * 0.5);                       // slow orbit
        camera.position.set(6.2 * Math.sin(a), 2.0 + 0.2 * Math.sin(t * 0.7), 6.2 * Math.cos(a));
        camera.lookAt(0, 1.0, -1.2);
        ball.position.y = 1.34 + Math.abs(Math.sin(t * 2.2)) * 0.9;  // bouncing ball
        cube.rotation.y = t * 0.8;
        arm.rotation.z = -0.9 + 0.7 * Math.sin(t * 3.0);          // waving arm
        arm.position.set(-1.5, 1.45 + 0.1 * Math.sin(t * 3.0), 0.4);
        head.rotation.y = 0.4 * Math.sin(t * 0.9);
      } };
  }

  // ---- orbs: spheres bouncing in a room. Bass sets how many and how big; each beat kicks them upward. ----
  function buildOrbs() {
    const scene = new THREE.Scene(), camera = newCamera(); lit(scene);
    const floor = new THREE.Mesh(new THREE.BoxGeometry(18, 0.2, 14), lambert()); floor.position.set(0, -0.1, -1); scene.add(floor);
    const wall = new THREE.Mesh(new THREE.BoxGeometry(18, 9, 0.2), lambert()); wall.position.set(0, 4.5, -6); scene.add(wall);
    const geo = new THREE.SphereGeometry(1, 20, 14), N = 20, orbs = [];
    for (let i = 0; i < N; i++) {
      const m = new THREE.Mesh(geo, lambert()); scene.add(m);
      const r = k => { const v = Math.sin(i * 12.9898 + k * 78.233) * 43758.5453; return v - Math.floor(v); };   // the same layout every time
      orbs.push({ m, x: -5.5 + 11 * r(1), y: 1 + 3 * r(2), z: -4.5 + 6 * r(3), vx: (r(4) - 0.5) * 2.4, vy: 0, vz: (r(5) - 0.5) * 1.2,
        r0: 0.38 + 0.45 * r(6), s: i < 6 ? 1 : 0, hue: -45 + 90 * r(7), lift: 0.7 + 0.6 * r(8) });
    }
    let count = 6, swell = 0, speed = 0.6;
    return { scene, camera, near: 4.5, far: 20, bg: new THREE.Color(),
      update(t, dt, a, st) {
        count = ease(count, 6 + 14 * clamp(0.7 * a.bass + 0.5 * a.level), 1.5, dt);
        swell = ease(swell, 0.4 * a.bass + 0.2 * a.beat, 10, dt);
        speed = ease(speed, 0.6 + 1.6 * a.level, 2, dt);
        orbs.forEach((o, i) => {
          o.s = ease(o.s, i < count ? 1 : 0, 3, dt);
          const size = Math.max(0.001, o.r0 * o.s * (1 + swell));
          if (st.kick) o.vy += st.kick * 4.5 * o.lift;
          o.vy -= 9 * dt; o.y += o.vy * dt;
          if (o.y < size) { o.y = size; o.vy = Math.max(Math.abs(o.vy) * 0.8, 2.2 + 2.5 * a.level); }   // never comes to rest
          if (o.y > 7) { o.y = 7; o.vy = -Math.abs(o.vy) * 0.5; }
          o.x += o.vx * speed * dt; o.z += o.vz * speed * dt;
          if (Math.abs(o.x) > 6.5) { o.x = Math.sign(o.x) * 6.5; o.vx = -o.vx; }
          if (o.z > 1.5 || o.z < -5) { o.z = clamp(o.z, -5, 1.5); o.vz = -o.vz; }
          o.m.position.set(o.x, o.y, o.z); o.m.scale.setScalar(size);
          hsl(o.m.material.color, st.hue + o.hue, 0.85, 0.55);
        });
        hsl(floor.material.color, st.hue + 180, 0.25, 0.3); hsl(wall.material.color, st.hue + 150, 0.3, 0.45);
        hsl(this.bg, st.hue + 150, 0.3, 0.2);
        const ang = 0.3 * Math.sin(t * 0.25);
        camera.position.set(11 * Math.sin(ang), 3.2 + 0.4 * Math.sin(t * 0.4), 11 * Math.cos(ang) - 1); camera.lookAt(0, 2.4, -1.5);
      } };
  }

  // ---- tunnel: rings flying past. Loudness is the speed, mids twist the tunnel, beats widen the rings. ----
  function buildTunnel() {
    const scene = new THREE.Scene(), camera = newCamera(); lit(scene, 0, 2, 6);
    const N = 24, GAP = 1.7, LEN = N * GAP;
    const rings = new THREE.InstancedMesh(new THREE.TorusGeometry(2.5, 0.24, 6, 8), lambert(), N);
    const boxes = new THREE.InstancedMesh(new THREE.BoxGeometry(0.7, 0.7, 0.7), lambert(), N * 2);
    rings.frustumCulled = boxes.frustumCulled = false; scene.add(rings, boxes);
    scene.fog = new THREE.Fog(0x000000, 10, LEN);
    let off = 0, speed = 3, twist = 0.1, spin = 0, pulse = 0, bend = 0;
    return { scene, camera, near: 0.8, far: 34, bg: new THREE.Color(),
      update(t, dt, a, st) {
        speed = ease(speed, 2.5 + 16 * a.level, 2, dt); off += speed * dt;
        twist = ease(twist, 0.06 + 0.4 * a.mid, 2, dt); spin += (0.15 + 0.8 * a.treble) * dt;
        pulse = ease(pulse, 0.3 * a.beat + 0.15 * a.bass, 10, dt); bend += 0.25 * dt;
        for (let i = 0; i < N; i++) {
          const d = (((i * GAP - off) % LEN) + LEN) % LEN;                      // distance ahead of the camera
          const cx = Math.sin(d * 0.13 + bend) * d * 0.07, cy = Math.cos(d * 0.1 + bend * 0.7) * d * 0.05;
          const ang = spin + d * twist, k = 1 + pulse * (0.5 + 0.5 * Math.sin(d * 0.6 - t * 3));
          dummy.position.set(cx, cy, -d); dummy.rotation.set(0, 0, ang); dummy.scale.setScalar(k); dummy.updateMatrix();
          rings.setMatrixAt(i, dummy.matrix); rings.setColorAt(i, hsl(tmpColor, st.hue + d * 5, 0.85, 0.55));
          for (let j = 0; j < 2; j++) {
            const b = ang * 1.5 + j * Math.PI + i;
            dummy.position.set(cx + Math.cos(b) * 1.6 * k, cy + Math.sin(b) * 1.6 * k, -d); dummy.rotation.set(b, b * 0.7, 0);
            dummy.scale.setScalar(0.7 + 1.2 * pulse); dummy.updateMatrix();
            boxes.setMatrixAt(i * 2 + j, dummy.matrix); boxes.setColorAt(i * 2 + j, hsl(tmpColor, st.hue + 150 + d * 5, 0.8, 0.6));
          }
        }
        rings.instanceMatrix.needsUpdate = boxes.instanceMatrix.needsUpdate = true;
        rings.instanceColor.needsUpdate = boxes.instanceColor.needsUpdate = true;
        hsl(this.bg, st.hue + 200, 0.4, 0.07); scene.fog.color.copy(this.bg);
        camera.position.set(0.3 * Math.sin(t * 0.5), 0.2 * Math.cos(t * 0.4), 0); camera.lookAt(0, 0, -10); camera.rotation.z = 0.15 * Math.sin(t * 0.2);
      } };
  }

  // ---- bars: a landscape of pillars. The front row is the spectrum now; each row behind follows the row in front. ----
  function buildBars() {
    const scene = new THREE.Scene(), camera = newCamera(); lit(scene, -4, 8, 6);
    const COLS = 16, ROWS = 10, h = new Float32Array(COLS * ROWS).fill(0.1);
    const bars = new THREE.InstancedMesh(new THREE.BoxGeometry(0.82, 1, 0.82), lambert(), COLS * ROWS);
    bars.frustumCulled = false; scene.add(bars);
    const floor = new THREE.Mesh(new THREE.BoxGeometry(40, 0.2, 30), lambert()); floor.position.set(0, -0.1, -5); scene.add(floor);
    return { scene, camera, near: 4.5, far: 22, bg: new THREE.Color(),
      update(t, dt, a, st) {
        const sp = a.spectrum && a.spectrum.length ? a.spectrum : null, quiet = !(a.level || a.bass || a.mid || a.treble);
        for (let c = 0; c < COLS; c++) {
          const f = c / (COLS - 1);
          let v;
          if (sp) v = sp[Math.min(sp.length - 1, Math.floor(f * sp.length))];
          else if (quiet) v = 0.3 + 0.22 * Math.sin(t * 1.3 + c * 0.7) + 0.1 * Math.sin(t * 0.7 - c * 1.3);
          else v = a.bass * (1 - f) ** 2 + a.mid * 4 * f * (1 - f) * 0.8 + a.treble * f * f;      // no spectrum given: spread the three bands
          v = clamp(v + 0.25 * a.beat * (1 - f));
          h[c] = ease(h[c], v, 14, dt);
          for (let r = 1; r < ROWS; r++) h[r * COLS + c] = ease(h[r * COLS + c], h[(r - 1) * COLS + c], 7, dt);
        }
        for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
          const i = r * COLS + c, y = 0.15 + 3.6 * h[i];
          dummy.position.set((c - (COLS - 1) / 2) * 1.0, y / 2, -r * 1.0); dummy.rotation.set(0, 0, 0); dummy.scale.set(1, y, 1); dummy.updateMatrix();
          bars.setMatrixAt(i, dummy.matrix); bars.setColorAt(i, hsl(tmpColor, st.hue + c * 5 - 40, 0.85, 0.3 + 0.4 * h[i]));
        }
        bars.instanceMatrix.needsUpdate = true; bars.instanceColor.needsUpdate = true;
        hsl(floor.material.color, st.hue + 180, 0.3, 0.16); hsl(this.bg, st.hue + 200, 0.35, 0.12);
        const ang = 0.35 * Math.sin(t * 0.22);
        camera.position.set(11 * Math.sin(ang), 5.2 + 0.5 * Math.sin(t * 0.3), 11 * Math.cos(ang) - 4); camera.lookAt(0, 1.2, -4);
      } };
  }

  // ---- ribbons: three chains of slabs on a knot-shaped path. Loudness moves them along, mids bend the path. ----
  function buildRibbons() {
    const scene = new THREE.Scene(), camera = newCamera(); lit(scene);
    const K = 3, N = 46, mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(1.1, 0.2, 0.4), lambert(), K * N);
    mesh.frustumCulled = false; scene.add(mesh);
    const core = new THREE.Mesh(new THREE.IcosahedronGeometry(1, 1), lambert()); scene.add(core);
    let phase = 0, bend = 0.3, fat = 1, len = 28, wob = 0;
    const p = new THREE.Vector3(), q = new THREE.Vector3();
    const path = (u, out) => { const r = 3.1 + (0.8 + 1.3 * bend) * Math.cos(3 * u); return out.set(r * Math.cos(2 * u), (0.9 + 1.5 * bend) * Math.sin(3 * u) + wob * Math.sin(7 * u), r * Math.sin(2 * u)); };
    // Loud sound brings the slabs to about 2.2 from the camera (bend and fat at their caps below). The depth pass must
    // start nearer than that, or the nearest parts are cut out of the depth picture while the colour picture shows them.
    return { scene, camera, near: 2.0, far: 15, bg: new THREE.Color(),
      update(t, dt, a, st) {
        phase += (0.12 + 0.7 * a.level) * dt;
        bend = ease(bend, Math.min(1, 0.15 + 0.85 * a.mid), 1.5, dt); wob = ease(wob, 0.5 * a.treble, 3, dt);
        fat = ease(fat, Math.min(2.4, 1 + 0.9 * a.bass + 0.5 * a.beat), 10, dt); len = ease(len, 22 + 24 * a.level, 2, dt);
        for (let k = 0; k < K; k++) for (let i = 0; i < N; i++) {
          const u = phase + k * TAU / K - i * 0.03, taper = i < len ? Math.sin(Math.PI * (i + 0.5) / Math.max(1, len)) : 0;
          path(u, p); path(u + 0.02, q);
          dummy.position.copy(p); dummy.up.set(0, 1, 0); dummy.lookAt(q); dummy.rotateZ(u * 2);
          dummy.scale.set(Math.max(0.001, taper * fat), Math.max(0.001, taper * fat), 1); dummy.updateMatrix();
          mesh.setMatrixAt(k * N + i, dummy.matrix); mesh.setColorAt(k * N + i, hsl(tmpColor, st.hue + k * 40 - 40 + i * 1.2, 0.9, 0.55));
        }
        mesh.instanceMatrix.needsUpdate = true; mesh.instanceColor.needsUpdate = true;
        core.scale.setScalar(0.8 + 0.25 * (fat - 1)); core.rotation.set(t * 0.3, t * 0.4, 0); hsl(core.material.color, st.hue + 180, 0.6, 0.5);
        hsl(this.bg, st.hue + 210, 0.35, 0.1);
        const ang = t * 0.12;
        camera.position.set(8.6 * Math.sin(ang), 2.6 + Math.sin(t * 0.3), 8.6 * Math.cos(ang)); camera.lookAt(0, 0, 0);
      } };
  }

  // ---- kaleido: the same few shapes repeated eight times round a centre, in tiers that turn against each other. ----
  function buildKaleido() {
    const scene = new THREE.Scene(), camera = newCamera(); lit(scene, 2, 3, 8);
    const FOLD = 8, TIERS = 5;
    const geos = [new THREE.OctahedronGeometry(0.42), new THREE.BoxGeometry(0.55, 0.55, 0.55), new THREE.ConeGeometry(0.34, 0.9, 6)];
    const tiers = [];
    for (let m = 0; m < TIERS; m++) {
      const mesh = new THREE.InstancedMesh(geos[m % 3], lambert(), FOLD); mesh.frustumCulled = false; scene.add(mesh);
      tiers.push({ mesh, rot: m * 0.4, dir: m % 2 ? -1 : 1, z: 0, rad: 1 + m * 0.85 });
    }
    const disc = new THREE.Mesh(new THREE.CylinderGeometry(6.5, 6.5, 0.2, 48), lambert()); disc.rotation.x = Math.PI / 2; disc.position.z = -2.2; scene.add(disc);
    const hub = new THREE.Mesh(new THREE.SphereGeometry(0.55, 20, 14), lambert()); scene.add(hub);
    let breathe = 0, pulse = 0, turn = 0.2, tumble = 0;
    return { scene, camera, near: 5.5, far: 13, bg: new THREE.Color(),
      update(t, dt, a, st) {
        turn = ease(turn, 0.15 + 1.1 * a.level, 2, dt); breathe = ease(breathe, a.bass, 5, dt);
        pulse = ease(pulse, 0.35 * a.beat, 10, dt); tumble += (0.4 + 2.5 * a.treble) * dt;
        tiers.forEach((T, m) => {
          T.rot += T.dir * turn * (1 - m * 0.12) * dt;
          T.z = ease(T.z, Math.sin(t * 0.6 + m * 1.2) * (0.5 + 1.1 * a.mid), 3, dt);
          const rad = T.rad * (1 + 0.22 * breathe * Math.sin(t * 0.8 + m)) + 0.5 * pulse;
          for (let j = 0; j < FOLD; j++) {
            const ang = T.rot + j * TAU / FOLD;
            dummy.position.set(rad * Math.cos(ang), rad * Math.sin(ang), T.z); dummy.rotation.set(tumble * 0.5, tumble * 0.3, ang);
            dummy.scale.setScalar((0.8 + m * 0.14) * (1 + pulse + 0.25 * breathe)); dummy.updateMatrix();
            T.mesh.setMatrixAt(j, dummy.matrix);
          }
          T.mesh.instanceMatrix.needsUpdate = true; hsl(T.mesh.material.color, st.hue + m * 28 - 56, 0.9, 0.56);
        });
        hub.scale.setScalar(1 + 1.2 * pulse + 0.4 * breathe); hsl(hub.material.color, st.hue + 180, 0.8, 0.6);
        hsl(disc.material.color, st.hue + 200, 0.4, 0.25); hsl(this.bg, st.hue + 200, 0.4, 0.08);
        camera.position.set(0.8 * Math.sin(t * 0.3), 0.6 * Math.cos(t * 0.23), 9); camera.lookAt(0, 0, 0);
      } };
  }

  // ---- custom: a scene built from a spec (normalizeSpec above). Every shape of one kind is one instanced mesh, so
  // 400 shapes are at most seven draw calls. The unit geometries are shared by every build and never thrown away;
  // what a build makes for itself (materials, instance buffers, the ground) is disposed of when the next one comes. ----
  const unit = {};
  /* Two versions of each: when a scene has more than 120 of one shape it gets the one with fewer faces, which is what
     keeps 400 spheres at 30 pictures a second on a machine that draws without a graphics card. */
  const unitGeo = (shape, many) => unit[shape + (many ? '-' : '')] || (unit[shape + (many ? '-' : '')] = ({
    box: () => new THREE.BoxGeometry(1, 1, 1), plane: () => new THREE.BoxGeometry(1, 1, 1),       // a plane is a thin slab: it has two sides and a depth
    sphere: () => new THREE.SphereGeometry(0.5, many ? 8 : 12, many ? 6 : 8), cylinder: () => new THREE.CylinderGeometry(0.5, 0.5, 1, many ? 8 : 12),
    cone: () => new THREE.ConeGeometry(0.5, 1, many ? 8 : 12), torus: () => new THREE.TorusGeometry(0.4, 0.1, many ? 5 : 6, many ? 12 : 18).scale(1, 1, 5),   // stands upright like a gate
    capsule: () => new THREE.CapsuleGeometry(0.25, 0.5, many ? 1 : 2, many ? 8 : 10).scale(2, 1, 2),
  })[shape]());
  /* The built scenes' own depth picture: the same inverse depth as the depth material above, but anything nearer
     than "near" stays white instead of being cut out of the picture. */
  const specDepth = new THREE.ShaderMaterial({ uniforms: { uNear: { value: 1 }, uFar: { value: 60 } },
    vertexShader: 'varying float vZ;\nvoid main() {\n#include <begin_vertex>\n#include <project_vertex>\nvZ = -mvPosition.z;\n}',
    fragmentShader: 'uniform float uNear; uniform float uFar; varying float vZ;\nvoid main() { float v = (1.0 / max(vZ, 0.001) - 1.0 / uFar) / (1.0 / uNear - 1.0 / uFar); gl_FragColor = vec4(vec3(clamp(v, 0.0, 1.0)), 1.0); }' });
  const hillAt = (x, z) => {
    const r = Math.hypot(x, z), k = 0.3 + 0.7 * clamp((r - 6) / 22);
    return 2.4 * k * (Math.sin(x * 0.13 + 1.3) * Math.cos(z * 0.11 + 0.7) + 0.5 * Math.sin(x * 0.31 + z * 0.27 + 2)) + 12 * clamp((r - 45) / 60) ** 2;
  };
  function buildCustom(spec) {
    const scene = new THREE.Scene(), camera = newCamera(), trash = [];
    const sky = new THREE.Color(spec.sky), lum = 0.3 * sky.r + 0.6 * sky.g + 0.1 * sky.b, night = lum < 0.12;
    const hemi = new THREE.HemisphereLight(night ? 0x8fa6d8 : 0xffffff, new THREE.Color(spec.ground.color).lerp(new THREE.Color(0xffffff), 0.35).multiplyScalar(0.75), night ? 0.75 : 1.0);
    const sun = new THREE.DirectionalLight(night ? 0xbfd0ff : 0xfff4e0, night ? 0.9 : 1.6); sun.position.set(6, 10, 4); scene.add(hemi, sun);
    if (spec.fog > 0) scene.fog = new THREE.Fog(sky, 30 * (1 - spec.fog) ** 2, 25 + 200 * (1 - spec.fog) ** 2);
    const kind = spec.ground.kind, groundAt = kind === 'hills' ? hillAt : () => 0;
    if (kind !== 'none') {
      const geo = new THREE.PlaneGeometry(260, 260, kind === 'hills' ? 44 : 1, kind === 'hills' ? 44 : 1).rotateX(-Math.PI / 2);
      if (kind === 'hills') { const p = geo.attributes.position; for (let i = 0; i < p.count; i++) p.setY(i, hillAt(p.getX(i), p.getZ(i))); geo.computeVertexNormals(); }
      const mat = kind === 'water' ? new THREE.MeshPhongMaterial({ color: spec.ground.color, shininess: 90, specular: 0x666666 }) : new THREE.MeshLambertMaterial({ color: spec.ground.color });
      const gm = new THREE.Mesh(geo, mat); gm.renderOrder = 1; scene.add(gm); trash.push(geo, mat);      // drawn last: what stands on it hides most of it
    }

    /* The spec becomes a flat list of nodes, parents before children. A node knows where it sits in its parent's
       frame; the frame of a node is the middle of its underside, turned the way the node is turned. */
    const nodes = [], per = {}, Y = new THREE.Vector3(0, 1, 0), AX = { x: new THREE.Vector3(1, 0, 0), y: Y, z: new THREE.Vector3(0, 0, 1) };
    const eul = new THREE.Euler(), m3 = new THREE.Matrix4(), D2R = Math.PI / 180;
    const emit = (o, parent, k, salt) => {
      const rp = o.repeat, n = rp ? rp.count : 1, lay = rp ? rp.layout : '', jit = rp && rp.jitter || 0;
      const rnd = mulberry32(((rp && rp.seed) || 1) * 7919 + salt * 104729 + 17);
      const base = typeof o.size === 'number' ? [o.size, o.size, o.size] : o.size;
      const gap = rp && rp.spacing || Math.max(base[0], base[2]) * 1.6, rad = rp && rp.radius || 8, cols = Math.ceil(Math.sqrt(n));
      for (let i = 0; i < n; i++) {
        let dx = 0, dy = 0, dz = 0, yaw = 0, kxz = 1, ky = 1;
        const r1 = rnd(), r2_ = rnd(), r3 = rnd(), r4 = rnd(), r5 = rnd(), r6 = rnd();      // always six, so a change of layout keeps the rest
        if (lay === 'row') { const d = (i - (n - 1) / 2) * gap; if (rp.axis === 'z') dz = d; else dx = d; }
        else if (lay === 'grid') { const rows = Math.ceil(n / cols); dx = (i % cols - (cols - 1) / 2) * gap; dz = (Math.floor(i / cols) - (rows - 1) / 2) * gap; }
        else if (lay === 'ring') { const a = i / n * TAU; dx = rad * Math.cos(a); dz = rad * Math.sin(a); yaw = -a; }      // the shape's own x points outward
        else if (lay === 'scatter') { const a = r1 * TAU, d = rad * Math.sqrt(r2_); dx = d * Math.cos(a); dz = d * Math.sin(a); if (jit) yaw = r5 * TAU; }
        if (jit && (lay === 'row' || lay === 'grid')) { dx += (r1 - 0.5) * gap * 0.3 * jit; dz += (r2_ - 0.5) * gap * 0.3 * jit; }
        if (jit) { kxz = 1 + (r3 - 0.5) * 0.5 * jit; ky = (lay === 'scatter' ? kxz : 1) * (1 + (r4 - 0.5) * (lay === 'scatter' ? 0.4 : 1.3) * jit); }
        if (rp && rp.height) dy = r6 * rp.height;
        const kk = [k[0] * kxz, k[1] * ky, k[2] * kxz];
        const size = new THREE.Vector3(base[0] * kk[0], base[1] * kk[1], base[2] * kk[2]);
        const p = new THREE.Vector3(o.pos[0] * k[0] + dx, o.pos[1] * k[1] + dy, o.pos[2] * k[2] + dz);
        if (parent < 0) p.y += groundAt(p.x, p.z);
        const qRot = new THREE.Quaternion();
        if (o.rot) qRot.setFromEuler(eul.set(o.rot[0] * D2R, o.rot[1] * D2R, o.rot[2] * D2R));
        const e = m3.makeRotationFromQuaternion(qRot).elements;            // how high the turned shape stands: half of that lifts its middle
        const hc = 0.5 * (Math.abs(e[1]) * size.x + Math.abs(e[5]) * size.y + Math.abs(e[9]) * size.z);
        const col = new THREE.Color(o.color); if (jit) col.offsetHSL(0, 0, (r5 - 0.5) * 0.16 * jit);
        const node = { parent, shape: o.shape, p, size, qRot, hc, yaw, anim: o.anim || null, phase: r6 * TAU, col, slot: per[o.shape] = (per[o.shape] || 0), F: null,
          kids: !!o.group, dyn: !!o.anim || (parent >= 0 && nodes[parent].dyn), done: false, c: new THREE.Vector3(), r: 0.5 * size.length(), e: new Float64Array(12), M: new THREE.Matrix4(), dv: 0 };
        per[o.shape]++; const idx = nodes.push(node) - 1;
        if (o.group) { node.F = new THREE.Matrix4(); o.group.forEach((ch, j) => emit(ch, idx, kk, salt * 31 + i * 7 + j + 1)); }
      }
    };
    spec.objects.forEach((o, j) => emit(o, -1, [1, 1, 1], j + 1));
    const inst = {};
    for (const shape in per) {
      const mat = lambert(), im = new THREE.InstancedMesh(unitGeo(shape, per[shape] > 120), mat, per[shape]);
      im.frustumCulled = false; scene.add(im); inst[shape] = im; trash.push(mat, im);
    }
    for (const n of nodes) inst[n.shape].setColorAt(n.slot, n.col);
    for (const shape in inst) if (inst[shape].instanceColor) inst[shape].instanceColor.needsUpdate = true;
    const byShape = {}; for (const n of nodes) (byShape[n.shape] = byShape[n.shape] || []).push(n);
    let calls = 0;

    const cam = spec.camera, look = new THREE.Vector3(...(cam.look || [0, Math.min(3, cam.height * 0.5), 0]));
    const qa = new THREE.Quaternion(), qb = new THREE.Quaternion(), q1 = new THREE.Quaternion(), v = new THREE.Vector3(), v2 = new THREE.Vector3();
    const L = new THREE.Matrix4(), C = new THREE.Matrix4(), ONE = new THREE.Vector3(1, 1, 1), sv = new THREE.Vector3();
    const fwd = new THREE.Vector3(), boost = { level: 0, bass: 0, beat: 0, mid: 0, treble: 0 }, heard = { level: 0, bass: 0, beat: 0, mid: 0, treble: 0 };
    const VFOV = 55 * D2R / 2, tanV = Math.tan(VFOV), tanH = tanV * width / height;
    let first = true; const dists = new Float32Array(Math.max(1, nodes.length));
    return { scene, camera, near: 1, far: 60, colourFar: 260, depthMat: specDepth, bg: sky, nodes: nodes.length,
      dispose() { trash.forEach(x => x.dispose()); },
      update(t, dt, a) {
        for (const k in boost) { heard[k] = ease(heard[k], clamp(a[k] || 0, 0, 1.5), 12, dt); boost[k] += 2 * heard[k] * dt; }
        const D = cam.distance, H = cam.height, tt = t * cam.speed;
        if (cam.path === 'orbit') {                  // round the middle; with "arc" it swings to and fro instead
          const ang = cam.arc ? 0.5 * cam.arc * D2R * Math.sin(tt * 0.25) : tt * 0.12;
          camera.position.set(D * Math.sin(ang), H * (1 + 0.04 * Math.sin(t * 0.3)), D * Math.cos(ang)); camera.lookAt(look);
        } else if (cam.path === 'dolly') {           // in and out along z, a little to the sides
          camera.position.set(0.12 * D * Math.sin(tt * 0.17), H, D * (0.775 + 0.225 * Math.cos(tt * 0.25))); camera.lookAt(look);
        } else if (cam.path === 'fly') {             // along a circle, looking ahead and a little inward
          const ang = tt * 0.1, R = D * 0.75;
          camera.position.set(R * Math.sin(ang), H, R * Math.cos(ang));
          camera.lookAt(v.set(0.55 * R * Math.sin(ang + 1.1) + look.x, look.y, 0.55 * R * Math.cos(ang + 1.1) + look.z));
        } else { camera.position.set(0, H, D); camera.lookAt(look); }
        const floorY = groundAt(camera.position.x, camera.position.z) + 0.5;
        if (kind !== 'none' && camera.position.y < floorY) camera.position.y = floorY;

        let any = false;
        for (const n of nodes) {
          if (n.done && !n.dyn) continue;
          let px = n.p.x, py = n.p.y, pz = n.p.z, yaw = n.yaw, sway = 0, spin = 0, pulse = 1;
          const an = n.anim;
          if (an) {
            const av = an.audio ? heard[an.audio] : 0, ph = an.speed * (t + (an.audio ? boost[an.audio] : 0)), gain = an.audio ? 0.3 + 1.4 * av : 1;
            if (an.kind === 'spin') spin = ph;
            else if (an.kind === 'bob') py += (an.amount ?? 0.5) * gain * (0.5 + 0.5 * Math.sin(ph * 1.5 + n.phase));      // never below where it stands
            else if (an.kind === 'sway') sway = (an.amount ?? 6) * D2R * gain * Math.sin(ph * 1.2 + n.phase);
            else if (an.kind === 'pulse') pulse = 1 + (an.amount ?? 0.25) * (an.audio ? av : 0.5 + 0.5 * Math.sin(ph * 2 + n.phase));
            else if (an.kind === 'orbit') {          // round its parent's upright axis, its own x pointing where it goes
              let r = Math.hypot(px, pz), a0 = Math.atan2(pz, px); if (r < 0.05) { r = an.amount ?? 3; a0 = n.phase; }
              const ang = a0 + ph * 0.5; px = r * Math.cos(ang); pz = r * Math.sin(ang); yaw += -ang - Math.PI / 2 + (an.speed < 0 ? Math.PI : 0);
            } else if (an.kind === 'drift') {        // straight on, coming back in on the other side
              const A = Math.max(0.5, an.amount ?? (an.axis === 'y' ? 10 : 22)), wrap = (x, lo, hi) => lo + ((((x - lo) % (hi - lo)) + (hi - lo)) % (hi - lo));
              if (an.axis === 'y') py = wrap(py + ph, 0, A); else if (an.axis === 'z') pz = wrap(pz + ph, -A, A); else px = wrap(px + ph, -A, A);
            }
          }
          qa.setFromAxisAngle(Y, yaw); if (sway) qa.multiply(q1.setFromAxisAngle(AX[an.axis === 'x' ? 'x' : 'z'], sway));
          qb.copy(n.qRot); if (spin) qb.premultiply(q1.setFromAxisAngle(AX[an.axis || 'y'], spin));
          qb.premultiply(qa);                        // the whole turn
          v.set(0, n.hc, 0).applyQuaternion(qa); v.x += px; v.y += py; v.z += pz;      // the middle of the shape
          L.compose(v, qb, ONE);
          if (n.parent >= 0) C.multiplyMatrices(nodes[n.parent].F, L); else C.copy(L);
          if (n.kids) { v2.set(0, -n.size.y / 2, 0).applyQuaternion(qb).add(v); L.compose(v2, qb, ONE); if (n.parent >= 0) n.F.multiplyMatrices(nodes[n.parent].F, L); else n.F.copy(L); }
          n.c.setFromMatrixPosition(C);
          for (let i = 0; i < 12; i++) n.e[i] = C.elements[i];          // the shape's three axes, for the depth range below
          n.M.copy(C).scale(sv.copy(n.size).multiplyScalar(pulse)); inst[n.shape].setMatrixAt(n.slot, n.M);
          n.done = true; any = true;
        }
        /* Now and then the shapes of each kind are put in order, nearest to the camera first. The picture is the same;
           the far ones are then hidden behind the near ones before they are painted, which is what costs the time
           where big shapes overlap (a canyon, a city) and the machine draws without a graphics card. */
        if (calls++ % 24 === 0) {
          const cp = camera.position;
          for (const shape in byShape) {
            const arr = byShape[shape], im = inst[shape];
            for (const n of arr) n.dv = n.c.distanceTo(cp) - n.r;
            arr.sort((x, y) => x.dv - y.dv);
            for (let i = 0; i < arr.length; i++) { const n = arr[i]; if (n.slot !== i) { n.slot = i; im.setMatrixAt(i, n.M); im.setColorAt(i, n.col); any = true; im.instanceColor.needsUpdate = true; } }
          }
        }
        if (any) for (const shape in inst) inst[shape].instanceMatrix.needsUpdate = true;

        /* The depth picture is inverse depth between two distances: "near" is white, "far" is black. Near is the
           one that matters. It is set just in front of the nearest thing in view, but never closer than a third of
           the typical distance: a tree trunk right in front of a flying camera then goes plain white instead of
           pushing the whole scene into the darkest tenth of the range. Near drops at once and rises slowly. */
        camera.updateMatrixWorld(); camera.getWorldDirection(fwd);
        const cp = camera.position; let zn = Infinity, zf = 0, seen = 0;
        const beta = Math.asin(clamp(-fwd.y, -1, 1)) + VFOV;               // how steeply the lower edge of the picture looks down
        const groundZ = h => h > 0.05 && beta > 0.03 ? h / Math.sin(beta) * Math.cos(VFOV) : Infinity;
        for (const n of nodes) {
          const dxv = n.c.x - cp.x, dyv = n.c.y - cp.y, dzv = n.c.z - cp.z, d = dxv * fwd.x + dyv * fwd.y + dzv * fwd.z, e = n.e;
          // half the shape's reach along the view direction (exact for a box, generous for the rest)
          const reach = 0.5 * (Math.abs(e[0] * fwd.x + e[1] * fwd.y + e[2] * fwd.z) * n.size.x + Math.abs(e[4] * fwd.x + e[5] * fwd.y + e[6] * fwd.z) * n.size.y + Math.abs(e[8] * fwd.x + e[9] * fwd.y + e[10] * fwd.z) * n.size.z);
          if (d + reach < 0.3) continue;                                   // behind the camera
          const side = Math.sqrt(Math.max(0, dxv * dxv + dyv * dyv + dzv * dzv - d * d));
          if (side - n.r > Math.max(d, 0.3) * tanH * 1.15 + 0.5) continue;          // well outside the picture
          if (d + reach > zf) zf = d + reach;
          // a wide flat thing (a sea, a floor) is met along the lower edge of the picture, like the ground
          const flat = n.size.y < 0.25 * Math.max(n.size.x, n.size.z) && n.r > 5 && Math.abs(e[5]) > 0.95;
          const zo = Math.max(0.1, flat ? groundZ(cp.y - (n.c.y + n.size.y / 2)) : d - reach);
          if (zo < zn) zn = zo;
          if (Number.isFinite(zo)) dists[seen++] = Math.max(zo, d);
        }
        if (kind !== 'none') zn = Math.min(zn, groundZ(cp.y - groundAt(cp.x, cp.z) - (kind === 'hills' ? 1.2 : 0)));
        if (!Number.isFinite(zn)) zn = 2;
        let typical = zn; if (seen) { const part = dists.subarray(0, seen); part.sort(); typical = part[seen >> 1]; }
        const nearTo = clamp(Math.max(zn * 0.9, typical * 0.3), 0.25, 80), farTo = clamp(Math.max(zf * 1.05, nearTo * 6, kind !== 'none' ? Math.min(70, D * 3) : 0), nearTo + 2, 250);
        if (first) { this.near = nearTo; this.far = farTo; first = false; }
        else { this.near = nearTo < this.near ? nearTo : ease(this.near, nearTo, 1.5, dt); this.far = farTo > this.far ? farTo : ease(this.far, farTo, 1.5, dt); }
        specDepth.uniforms.uNear.value = this.near; specDepth.uniforms.uFar.value = this.far;
      } };
  }

  let curSpec = normalizeSpec(DEFAULT_SPEC).spec;
  let specView = null;                              // the scene built from curSpec; kept while scene code is showing, to go back to
  const builders = { room: buildRoom, orbs: buildOrbs, tunnel: buildTunnel, bars: buildBars, ribbons: buildRibbons, kaleido: buildKaleido, custom: () => (specView = specView || buildCustom(curSpec)) };

  /* ---- scenes as code ----
     The "custom" scene is either built from a spec (above) or drawn by scene code in the sandbox. For code, this
     file only paints the pictures the sandbox sends: one bitmap, colour on the left and depth on the right. The
     sandbox gets one tick per colour picture asked for here, with the time, the sound's numbers and the input. */
  let host = null, hostP = null, codeNow = '', codeParts = {}, codeBefore = null, codeTurn = 0, shownSeq = -1;
  const pic = { tex: null, tex2: null, scene: null, cam: null, mat: null };
  const codeView = { isCode: true, dispose() {}, scene: null, camera: null };
  const input = { x: 0, y: 0, down: false, keys: {}, events: [] };
  function paintCode(depth) {
    const f = host && host.latest;
    if (!f) { renderer.setClearColor(0x000000, 1); renderer.clear(); return; }
    if (!pic.scene) {
      pic.scene = new THREE.Scene(); pic.cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
      const tex = () => { const t = new THREE.Texture(); t.generateMipmaps = false; t.minFilter = t.magFilter = THREE.LinearFilter; return t; };
      pic.tex = tex(); pic.tex2 = tex();
      /* The picture goes through as it is: no colour conversion, so the depth greys arrive unchanged. */
      pic.mat = new THREE.ShaderMaterial({ uniforms: { map: { value: pic.tex }, uOff: { value: 0 }, uScale: { value: 0.5 } }, depthTest: false, depthWrite: false,
        vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
        fragmentShader: 'uniform sampler2D map; uniform float uOff; uniform float uScale; varying vec2 vUv; void main() { gl_FragColor = vec4(texture2D(map, vec2(uOff + vUv.x * uScale, 1.0 - vUv.y)).rgb, 1.0); }' });
      const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), pic.mat); quad.frustumCulled = false; pic.scene.add(quad);
    }
    if (f.seq !== shownSeq) {
      shownSeq = f.seq;
      if (f.bitmap) { pic.tex.image = f.bitmap; pic.tex.needsUpdate = true; } else { pic.tex.image = f.colour; pic.tex.needsUpdate = true; pic.tex2.image = f.depth; pic.tex2.needsUpdate = true; }
    }
    const u = pic.mat.uniforms;
    if (f.bitmap) { u.map.value = pic.tex; u.uScale.value = 0.5; u.uOff.value = depth ? 0.5 : 0; } else { u.map.value = depth ? pic.tex2 : pic.tex; u.uScale.value = 1; u.uOff.value = 0; }
    renderer.render(pic.scene, pic.cam);
  }
  const say = ev => { if (typeof world.onCode === 'function') { try { world.onCode(ev); } catch (e) { /* the page's own business */ } } };
  /* The sandbox was ended by the watchdog while its scene was showing: go back to what was there before it. */
  const toSpec = () => { codeNow = ''; codeParts = {}; built.custom = specView || (specView = buildCustom(curSpec)); if (cur === codeView) world.setScene('custom'); };
  /* The browser took the 3D context away (out of graphics memory, a driver reset). three.js brings this canvas back
     by itself. Scene code that was running may be the cause, so it is stopped and the scene from a description shows. */
  canvas.addEventListener('webglcontextlost', () => {
    if (!host || !codeNow) return;
    codeTurn++; codeBefore = null; host.dispose(); toSpec();
    say({ type: 'hung', text: 'The browser dropped the 3D pictures (out of graphics memory?). The scene code was stopped. The last scene built from a description is back.', restored: 'spec' });
  });
  async function afterHang(ev) {
    const turn = ++codeTurn, back = codeBefore; codeBefore = null;
    let restored = 'spec';
    if (back && back.code) {
      const r = await host.run(back.code, back.parts).catch(() => ({ ok: false }));
      if (turn !== codeTurn) return;
      if (r.ok) { codeNow = back.code; codeParts = back.parts; world.codeInfo = { ...r, name: back.name, caption: back.caption }; restored = 'code'; } else toSpec();
    } else toSpec();
    say({ type: 'hung', text: ev.text + (restored === 'code' ? ' The scene before it is back.' : ' The last scene built from a description is back.'), restored });
  }
  function ensureHost() {
    return hostP || (hostP = import('./scene_host.js').then(m => (host = m.createCodeHost({ width, height, ...(world.codeOptions || {}),
      onEvent: ev => { if (ev.type === 'hung') afterHang(ev); else say(ev); } }))).catch(e => { hostP = null; throw e; }));
  }
  const built = {};
  const st = { hue: 200, kick: 0, beatSeen: 0, last: null };
  let cur = null;
  const black = new THREE.Color(0x000000), bg = new THREE.Color();
  const world = {
    depth: false, renderer, scene: null, camera: null, sceneName: '',
    scenes: Object.keys(builders),
    audio: { level: 0, bass: 0, mid: 0, treble: 0, beat: 0, beatCount: 0, hue: 0, pitchConfidence: 0 },
    setScene(name) {
      if (!builders[name]) return false;
      cur = built[name] || (built[name] = builders[name]());       // built when first shown, kept after that
      world.sceneName = name; world.scene = cur.scene; world.camera = cur.camera;
      return true;
    },
    /* Build the "custom" scene from a spec and show it. Whatever the spec holds, this does not throw: see
       normalizeSpec. Returns { spec, notes, entries, meshes }. */
    setSpec(spec) {
      const r = normalizeSpec(spec), old = specView;
      const b = buildCustom(r.spec);              // built first: if it fails, the scene and world.spec stay as they were
      curSpec = r.spec; built.custom = specView = b; codeNow = ''; codeParts = {}; codeBefore = null; codeTurn++;
      if (old) old.dispose();
      world.setScene('custom');
      const entries = list => list.reduce((n, e) => n + 1 + (e.group ? entries(e.group) : 0), 0);
      world.specInfo = { entries: entries(curSpec.objects), meshes: built.custom.nodes };
      return { spec: curSpec, notes: r.notes, ...world.specInfo };
    },
    get spec() { return curSpec; },
    specInfo: { entries: 0, meshes: 0 },
    /* Run scene code in the sandbox and show it as the "custom" scene. parts: named components the code may call,
       { name: source }. Resolves with { ok, error, notes, info: { shapes, triangles }, defs, used, keys, pointer };
       it does not throw for bad code. When the code fails, the scene that was showing stays (if the sandbox had to be
       ended, the scene before is started again and the result says restored: true). A newer setCode or setSpec
       makes an older setCode resolve with superseded: true and changes nothing. show: false puts the code in the
       "custom" place without switching to it (for an undo that goes back to another scene). */
    async setCode(source, { parts = {}, name = '', caption = '', show = true } = {}) {
      const turn = ++codeTurn, src = String(source == null ? '' : source);
      const before = { code: codeNow, parts: codeParts, name: world.codeInfo.name, caption: world.codeInfo.caption };
      if (!src.trim()) return { ok: false, error: 'There is no code.' };
      await ensureHost();
      let r = await host.run(src, parts);
      if (turn !== codeTurn) return { ok: false, superseded: true, error: 'A newer scene took its place.' };
      if (r.ok) {
        codeNow = src; codeParts = parts; codeBefore = before; built.custom = codeView;
        world.codeInfo = { ...r, name, caption };
        if (show || world.sceneName === 'custom') world.setScene('custom');
        return r;
      }
      if (r.hung && before.code) {                // the sandbox is gone, and with it the scene that was showing: start that one again
        const back = await host.run(before.code, before.parts).catch(() => ({ ok: false }));
        if (turn !== codeTurn) return r;
        if (back.ok) r = { ...r, restored: true }; else { codeNow = ''; built.custom = specView || (specView = buildCustom(curSpec)); if (cur === codeView) world.setScene('custom'); }
      }
      return r;
    },
    /* The code of the scene in the "custom" place, or '' when that scene is built from a spec. */
    get code() { return codeNow; },
    get kind() { return cur === codeView ? 'code' : world.sceneName === 'custom' ? 'spec' : 'builtin'; },
    codeInfo: { name: '', caption: '' },
    codeOptions: null,                            // { mode: 'sbs' | 'two', worker: false, watchdogMs } for tests; set before the first setCode
    onCode: null,                                 // called with { type: 'error' | 'hung' | 'say', text }: scene code failed later, was stopped, or said something (K.say)
    codeStats() { return host ? { ...host.measure(), ...(host.info || {}) } : null; },
    /* What a game needs: where the pointer is over the picture (x and y from -1 to 1, y up), whether it is pressed,
       and the arrow keys, W A S D, space and enter. Other keys are never sent to scene code.
       attachInput(element) listens on that element for the pointer and on the window for the keys, and returns a
       function that stops it. Keys are only taken while scene code that asked for them is showing and nobody types. */
    input,
    key(name, down) { const k = String(name); if (down && !input.keys[k] && input.events.length < 16) input.events.push({ type: 'key', name: k }); input.keys[k] = !!down; },
    pointer(x, y, down) { if (Number.isFinite(x)) input.x = clamp(x, -1, 1); if (Number.isFinite(y)) input.y = clamp(y, -1, 1); if (down !== undefined) { if (down && !input.down && input.events.length < 16) input.events.push({ type: 'click' }); input.down = !!down; } },
    attachInput(el, keyTarget = window) {
      const KEYS = { ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'up', ArrowDown: 'down', ' ': 'space', Spacebar: 'space', Enter: 'enter', w: 'w', a: 'a', s: 's', d: 'd', W: 'w', A: 'a', S: 's', D: 'd' };
      /* a field someone types in keeps every key; a button that has the focus keeps space and enter, which press it */
      const typing = (n, k) => !!n && (/^(INPUT|TEXTAREA|SELECT)$/.test(n.tagName || '') || n.isContentEditable || (n.tagName === 'BUTTON' && (k === 'space' || k === 'enter')));
      const move = e => { const r = el.getBoundingClientRect(); if (r.width > 0 && r.height > 0) world.pointer(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2); };
      const downEv = e => { move(e); world.pointer(undefined, undefined, true); }, upEv = () => world.pointer(undefined, undefined, false);
      const wants = () => cur === codeView && world.codeInfo.keys;
      const kd = e => { const k = KEYS[e.key]; if (!k || !wants() || e.ctrlKey || e.altKey || e.metaKey || typing(e.target, k) || typing(document.activeElement, k)) return; if (k !== 'enter') e.preventDefault(); if (!e.repeat) world.key(k, true); };
      const ku = e => { const k = KEYS[e.key]; if (k) world.key(k, false); };
      const blur = () => { for (const k in input.keys) input.keys[k] = false; input.down = false; };
      el.addEventListener('pointermove', move); el.addEventListener('pointerdown', downEv); addEventListener('pointerup', upEv);
      keyTarget.addEventListener('keydown', kd); keyTarget.addEventListener('keyup', ku); addEventListener('blur', blur);
      return () => { el.removeEventListener('pointermove', move); el.removeEventListener('pointerdown', downEv); removeEventListener('pointerup', upEv); keyTarget.removeEventListener('keydown', kd); keyTarget.removeEventListener('keyup', ku); removeEventListener('blur', blur); };
    },
    render(t) {
      if (cur === codeView) {
        /* One tick per colour picture. The depth picture that follows is the other half of the same bitmap, so the
           two always show the same instant. */
        if (!world.depth && host.tick(t, world.audio, { x: input.x, y: input.y, down: input.down, keys: { ...input.keys }, events: input.events })) input.events = [];
        paintCode(world.depth); return;
      }
      const a = world.audio;
      /* Things move by the time since the last call. The page renders colour and then depth at the same time: the
         second call has dt = 0, so both pictures show the same instant. A long gap (a hidden tab) is cut short. */
      const dt = st.last == null ? 0 : clamp(t - st.last, 0, 0.1); st.last = t;
      if (dt > 0) {
        if (!(a.level || a.bass || a.beat || a.pitchConfidence)) st.hue = (st.hue + 5 * dt) % 360;      // no sound: drift
        else st.hue = (st.hue + ((((a.hue - st.hue) % 360) + 540) % 360 - 180) * (1 - Math.exp(-4 * dt)) + 360) % 360;   // the short way round
        st.kick = a.beatCount !== st.beatSeen ? clamp(a.beat, 0, 1.5) : 0; st.beatSeen = a.beatCount;
      } else st.kick = 0;
      cur.update(t, dt, a, st);
      const camera = cur.camera, scene = cur.scene;
      // The depth material spans the camera's near..far range as inverse depth. With the colour camera's 0.1..60 the
      // whole scene would land in 2% of the brightness range, so the depth pass uses a range that hugs each scene.
      const own = cur.depthMat;                     // a scene with its own depth material keeps the colour camera's range
      camera.near = world.depth && !own ? cur.near : 0.1; camera.far = world.depth && !own ? cur.far : (cur.colourFar || 60); camera.updateProjectionMatrix();
      scene.overrideMaterial = world.depth ? (own || depthMat) : null;
      scene.background = world.depth ? black : (cur.bg.isColor ? cur.bg : bg.set(cur.bg));
      renderer.render(scene, camera);
    },
  };
  world.setScene('room');
  return world;
}
