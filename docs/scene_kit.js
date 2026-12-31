// The scene kit: what scene code written by a language model (or a person) calls to build a moving 3D scene.
// It runs only inside the sandbox (scene_sandbox.html), in a worker where the browser allows it, never in the page.
// The code is the body of a function that gets one object, K, and may return an update function (t, dt, a):
//   K.sky('sunset'); K.ground('sand'); const palms = K.scatter(12, i => K.palm({ h: 4 + K.rand() * 2 }), { area: 30 });
//   K.cam.orbit({ r: 22, h: 5 }); return (t, dt, a) => { palms.sway(); };
// Design: few verbs, forgiving arguments, sensible defaults, so a small model's answer is short and still runs.
//   - Metres, y is up, the ground is y 0. "at" is the bottom centre of a thing, as in the JSON scene specs.
//   - Sizes take a number, an array or an object. Colours take a name ("sand"), a hex string or a number.
//   - A name the kit does not know gets the nearest known one, or a plain blob with a note: it does not throw.
//   - Limits are kept here: shapes, triangles, timers, tweens, lights, and how long a loop may run.
//   - The kit's names also work without the "K." (sphere(...), rand()), and a name used without "let" still works.
//   - The whole list of what K has is the object "api" below; the short list a model is shown is CODE_PROMPT in scene_agent.js.
// Each tick from the page the kit updates once, then draws colour and depth and sends both back as one picture.
// The depth picture is inverse depth between a near and a far distance that follow the scene (see world.js).
import * as THREE from './vendor/three.module.min.js';

export const KIT_LIMITS = { meshes: 900, triangles: 250000, timers: 64, tweens: 200, lights: 4, perCall: 300, loopMs: 300, text: 24 };
const G = globalThis, TAU = Math.PI * 2, D2R = Math.PI / 180;
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const lerp = (a, b, k) => a + (b - a) * k;
const ease = (cur, to, rate, dt) => cur + (to - cur) * (1 - Math.exp(-rate * dt));
const isNum = v => typeof v === 'number' && Number.isFinite(v);
const num = (v, d) => { const n = typeof v === 'string' && v.trim() !== '' ? Number(v) : v; return isNum(n) ? n : d; };
function mulberry32(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

/* ---- colours ---- */
const NAMED = { sand: '#e6cf9a', grass: '#5f9a4a', wood: '#8a5a33', stone: '#8d8d86', skin: '#e8b890', water: '#3f7fb0', sea: '#2f6f9f', leaf: '#3f8f4a', night: '#0b1026',
  sunset: '#f6b26b', dusk: '#6b5a8a', dawn: '#f3c9a0', day: '#9ec7e8', sky: '#9ec7e8', snow: '#f2f5f7', brick: '#a5533a', metal: '#9aa3ad', glass: '#bfe3ee', dirt: '#7a5a3c',
  rust: '#a5532a', cream: '#f2e6c9', lava: '#ff5a1f', ice: '#cfeaf5', concrete: '#9c9c98', roof: '#a5432f', trunk: '#6b4a2f', moon: '#f5f3d7', sun: '#ffd27a', space: '#05060f' };
const PALETTE = ['#c9b08a', '#8fa3b8', '#b5654a', '#6f9a5a', '#d9c26a', '#7f7fb8'];
let paletteAt = 0;
const tmpC = new THREE.Color();
/* Any colour a model may write, as a number 0xrrggbb. Unknown words get the next colour of a small palette. */
function colour(v, def) {
  if (v && v.isColor) return v.getHex();
  if (isNum(v)) return clamp(Math.round(v), 0, 0xffffff);
  if (Array.isArray(v) && v.length >= 3 && v.every(isNum)) { const k = v.some(x => x > 1) ? 1 / 255 : 1; return tmpC.setRGB(clamp(v[0] * k), clamp(v[1] * k), clamp(v[2] * k), THREE.SRGBColorSpace).getHex(); }
  if (typeof v === 'string') {
    const s = v.trim().toLowerCase().replace(/[\s_-]+/g, '');
    if (NAMED[s]) return tmpC.set(NAMED[s]).getHex();
    if (/^#?[0-9a-f]{6}$/.test(s)) return parseInt(s.replace('#', ''), 16);
    if (/^#?[0-9a-f]{3}$/.test(s)) return tmpC.set('#' + s.replace('#', '')).getHex();
    if (/^0x[0-9a-f]{6}$/.test(s)) return parseInt(s.slice(2), 16);
    if (THREE.Color.NAMES[s] !== undefined) return THREE.Color.NAMES[s];
    if (/^(rgb|hsl)\(/.test(s)) { try { return tmpC.set(v.trim()).getHex(); } catch (e) { /* falls through */ } }
    for (const w of ['light', 'dark', 'bright', 'pale', 'deep']) if (s.startsWith(w) && s.length > w.length) {      // "dark red", "pale blue"
      const base = colour(s.slice(w.length), null); if (base != null) return tmpC.setHex(base).lerp(new THREE.Color(w === 'dark' || w === 'deep' ? 0x000000 : 0xffffff), w === 'bright' ? 0.15 : 0.4).getHex();
    }
  }
  if (def === null) return null;
  return def !== undefined ? colour(def, null) ?? 0x999999 : tmpC.set(PALETTE[paletteAt++ % PALETTE.length]).getHex();
}
/* ---- numbers in threes: 2, [2, 3], [2, 3, 4], { x, y, z }, a Vector3, an object in the scene ---- */
function v3(v, d = [0, 0, 0]) {
  if (v == null) return d.slice();
  if (isNum(v)) return [v, v, v];
  if (typeof v === 'string' && isNum(Number(v))) return [Number(v), Number(v), Number(v)];
  if (v.isObject3D) return [v.position.x, v.position.y, v.position.z];
  if (Array.isArray(v)) return [num(v[0], d[0]), num(v[1], v.length === 1 ? num(v[0], d[1]) : d[1]), num(v[2], v.length === 1 ? num(v[0], d[2]) : v.length === 2 ? num(v[0], d[2]) : d[2])];
  if (typeof v === 'object') return [num(v.x ?? v.w ?? v.width, d[0]), num(v.y ?? v.h ?? v.height, d[1]), num(v.z ?? v.d ?? v.depth, d[2])];
  return d.slice();
}
const pos3 = (v, d = [0, 0, 0]) => Array.isArray(v) ? [num(v[0], d[0]), num(v[1], d[1]), num(v[2], d[2])] : v3(v, d);     // [x, z] is not guessed: a missing number is 0

/* ---- 3 by 5 letters, for K.text and K.score ---- */
const FONT = { 0: '111101101101111', 1: '010110010010111', 2: '111001111100111', 3: '111001111001111', 4: '101101111001001', 5: '111100111001111', 6: '111100111101111', 7: '111001001001001',
  8: '111101111101111', 9: '111101111001111', A: '010101111101101', B: '110101110101110', C: '011100100100011', D: '110101101101110', E: '111100110100111', F: '111100110100100',
  G: '011100101101011', H: '101101111101101', I: '111010010010111', J: '001001001101010', K: '101101110101101', L: '100100100100111', M: '101111111101101', N: '110101101101101',
  O: '010101101101010', P: '110101110100100', Q: '010101101110011', R: '110101110101101', S: '011100010001110', T: '111010010010010', U: '101101101101111', V: '101101101101010',
  W: '101101111111101', X: '101101010101101', Y: '101101010010010', Z: '111001010100111', '-': '000000111000000', '!': '010010010000010', '?': '111001010000010', ':': '000010000010000',
  '.': '000000000000010', '+': '000010111010000', '/': '001001010100100' };

/* ---- making model code safe to run: a guard in every loop, so a loop that never ends stops with an error ----
   while (x) becomes while (__g() && (x)); for (a; b; c) becomes for (a; __g() && (b); c). for-of and for-in are left
   alone. Strings, comments and template text are skipped. If the changed code does not compile but the code as
   written does, the code as written is run (and a loop that never ends is then caught by the page's watchdog). */
function skipString(s, i) {
  const q = s[i]; i++;
  for (; i < s.length; i++) {
    const ch = s[i];
    if (ch === '\\') { i++; continue; }
    if (q === '`' && ch === '$' && s[i + 1] === '{') { i = skipBlock(s, i + 1); continue; }
    if (ch === q) return i;
    if (q !== '`' && ch === '\n') return i;
  }
  return s.length;
}
function skipBlock(s, i) {            // s[i] is an opening bracket: returns the index of its partner
  let depth = 0;
  for (; i < s.length; i++) {
    const ch = s[i];
    if (ch === '"' || ch === "'" || ch === '`') { i = skipString(s, i); continue; }
    if (ch === '/' && s[i + 1] === '/') { while (i < s.length && s[i] !== '\n') i++; continue; }
    if (ch === '/' && s[i + 1] === '*') { const e = s.indexOf('*/', i + 2); i = e < 0 ? s.length : e + 1; continue; }
    if (ch === '(' || ch === '[' || ch === '{') depth++;
    else if (ch === ')' || ch === ']' || ch === '}') { depth--; if (depth === 0) return i; }
  }
  return s.length;
}
export function guardLoops(src) {
  let out = '', i = 0, last = 0;
  const s = String(src);
  for (; i < s.length; i++) {
    const ch = s[i];
    if (ch === '"' || ch === "'" || ch === '`') { i = skipString(s, i); continue; }
    if (ch === '/' && s[i + 1] === '/') { while (i < s.length && s[i] !== '\n') i++; continue; }
    if (ch === '/' && s[i + 1] === '*') { const e = s.indexOf('*/', i + 2); i = e < 0 ? s.length : e + 1; continue; }
    if ((ch === 'w' || ch === 'f') && !/[\w$.]/.test(s[i - 1] || ' ')) {
      const m = /^(while|for)\s*\(/.exec(s.slice(i, i + 12));
      if (!m) continue;
      const open = i + m[0].length - 1, close = skipBlock(s, open);
      if (close >= s.length) break;
      const inner = s.slice(open + 1, close);
      let guarded = null;
      if (m[1] === 'while') guarded = '__g()&&(' + inner + ')';
      else {
        const semis = [];           // the two semicolons of a classic for, outside any bracket or string
        for (let j = 0; j < inner.length; j++) {
          const c = inner[j];
          if (c === '"' || c === "'" || c === '`') { j = skipString(inner, j); continue; }
          if (c === '(' || c === '[' || c === '{') { j = skipBlock(inner, j); continue; }
          if (c === ';') semis.push(j);
        }
        if (semis.length === 2) { const cond = inner.slice(semis[0] + 1, semis[1]); guarded = inner.slice(0, semis[0] + 1) + '__g()' + (cond.trim() ? '&&(' + cond + ')' : '') + inner.slice(semis[1]); }
      }
      if (guarded != null) { out += s.slice(last, open + 1) + guarded; last = close; }
      i = open;                     // go on inside the brackets: a loop can sit in an arrow function there
    }
  }
  return out + s.slice(last);
}
/* Model code is not run in strict mode, so a forgotten "let" still works. It runs inside with (__w), where __w answers
   for the kit's names: a small model that writes sphere(...) or rand() without the "K." still gets the kit.
   A function called update, tick, animate or loop that the code declares but does not return is taken as its update. */
const TAIL = '\n;if(typeof update==="function"&&update!==K.update)return update;if(typeof tick==="function")return tick;if(typeof animate==="function")return animate;if(typeof loop==="function")return loop;';
/* Compiles scene code. Returns { fn } or { error }. The code may be a body, or a whole function of K. */
function compile(code) {
  const body = String(code);
  const wrapped = /^\s*(?:export\s+default\s+)?(?:async\s+)?(?:function\s*[\w$]*\s*\(\s*K\s*(?:,\s*THREE\s*)?\)|\(?\s*K\s*(?:,\s*THREE\s*)?\)?\s*=>)\s*\{/.test(body) && /\}\s*\)?\s*;?\s*$/.test(body);
  const make = text => wrapped ? new Function('K', 'THREE', '__g', '__w', 'return (' + text.replace(/^\s*export\s+default\s+/, '').replace(/;\s*$/, '') + '\n)(K, THREE)')
    : new Function('K', 'THREE', '__g', '__w', 'with(__w){' + text + TAIL + '\n}');
  let fn = null;
  try { fn = make(guardLoops(body)); } catch (e) { /* tried again below, as written */ }
  if (!fn) { try { fn = make(body); } catch (e) { return { error: e }; } }
  return { fn };
}
/* The line of the model's code an error came from, as far as the browser tells. */
function whereIn(e, code) {
  const m = /<anonymous>:(\d+):(\d+)/.exec(String(e && e.stack || ''));
  if (!m) return '';
  const n = Number(m[1]) - 2, line = String(code).split('\n')[n - 1];
  return line == null ? '' : ` (line ${n}: ${line.trim().slice(0, 90)})`;
}
const errText = (e, code) => (e && e.name && e.name !== 'Error' ? e.name + ': ' : '') + String(e && e.message || e).slice(0, 200) + (code ? whereIn(e, code) : '');

/* ---- the kit ---- */
export function startKit(port, { width = 640, height = 384, mode = 'sbs', antialias = false } = {}) {
  const W = width, H = height, two = mode === 'two';
  const canvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(two ? W : 2 * W, H) : Object.assign(document.createElement('canvas'), { width: two ? W : 2 * W, height: H });
  const renderer = new THREE.WebGLRenderer({ canvas, antialias, powerPreference: 'high-performance' });
  renderer.setSize(two ? W : 2 * W, H, false);
  /* Scene code may draw on a 2D canvas (for a texture), but gets no 3D context of its own: this one is the only one. */
  if (typeof OffscreenCanvas !== 'undefined' && typeof document === 'undefined') { const gc = OffscreenCanvas.prototype.getContext; OffscreenCanvas.prototype.getContext = function (type, ...a) { return type === '2d' ? gc.call(this, type, ...a) : null; }; }
  const depthMat = new THREE.ShaderMaterial({ uniforms: { uNear: { value: 1 }, uFar: { value: 60 } },
    vertexShader: 'varying float vZ;\nvoid main() {\n#include <begin_vertex>\n#ifdef USE_INSTANCING\ntransformed = (instanceMatrix * vec4(transformed, 1.0)).xyz;\n#endif\nvec4 mv = modelViewMatrix * vec4(transformed, 1.0);\ngl_Position = projectionMatrix * mv;\nvZ = -mv.z;\n}',
    fragmentShader: 'uniform float uNear; uniform float uFar; varying float vZ;\nvoid main() { float v = (1.0 / max(vZ, 0.001) - 1.0 / uFar) / (1.0 / uNear - 1.0 / uFar); gl_FragColor = vec4(vec3(clamp(v, 0.0, 1.0)), 1.0); }' });
  const VFOV = 55 * D2R / 2, tanV = Math.tan(VFOV), tanH = tanV * W / H;
  const black = new THREE.Color(0);

  /* geometry shared by every shape of a kind: one unit shape standing on y 0, scaled per object */
  const unit = {}, tris = new WeakMap();
  const up = g => g.translate(0, 0.5, 0);
  const GEO = {
    box: () => up(new THREE.BoxGeometry(1, 1, 1)), plane: () => up(new THREE.BoxGeometry(1, 1, 1)),
    sphere: () => up(new THREE.SphereGeometry(0.5, 12, 8)), cylinder: () => up(new THREE.CylinderGeometry(0.5, 0.5, 1, 12)),
    cone: () => up(new THREE.ConeGeometry(0.5, 1, 12)), pyramid: () => up(new THREE.ConeGeometry(Math.SQRT1_2, 1, 4).rotateY(Math.PI / 4)),
    capsule: () => up(new THREE.CapsuleGeometry(0.25, 0.5, 2, 10).scale(2, 1, 2)), torus: () => up(new THREE.TorusGeometry(0.4, 0.1, 6, 18)),
    arc: () => new THREE.TorusGeometry(0.5, 0.08, 5, 10, Math.PI), rock: () => up(new THREE.IcosahedronGeometry(0.5, 0)), pixel: () => new THREE.BoxGeometry(1, 1, 1),
  };
  const geo = k => unit[k] || (unit[k] = GEO[k]());
  const triCount = g => { let n = tris.get(g); if (n == null) { n = (g.index ? g.index.count : g.attributes.position.count) / 3; tris.set(g, n); } return n; };
  const mats = new Map();
  function mat(hex, glow = 0, opacity = 1) {
    const key = hex + '|' + glow + '|' + opacity; let m = mats.get(key);
    if (!m) {
      if (mats.size > 600) { mats.forEach(x => x.dispose()); mats.clear(); }
      m = new THREE.MeshLambertMaterial({ color: hex }); if (glow > 0) { m.emissive.setHex(hex); m.emissiveIntensity = glow; }
      if (opacity < 1) { m.transparent = true; m.opacity = opacity; }
      m.userData = { hex, glow, opacity }; mats.set(key, m);
    }
    return m;
  }

  /* ---- what one scene holds: thrown away whole when new code is run ---- */
  let S = null, K = null, WITH = null, kitNames = null;
  let lib = {}, compiled = {}, runCode = '', callStart = 0, guardN = 0;
  const guard = () => { if ((++guardN & 1023) === 0 && performance.now() - callStart > KIT_LIMITS.loopMs) throw new Error('a loop ran for too long and was stopped'); return true; };
  const note = text => { if (S.notes.length < 8 && !S.notes.includes(text)) S.notes.push(text); };
  const input = { px: 0, py: 0, down: false, clicked: false, keys: {} };
  const audio = { level: 0, bass: 0, mid: 0, treble: 0, beat: 0, hue: 0, beatNow: false, beatCount: 0, spectrum: null };

  function fresh(seed = 1) {
    const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(55, W / H, 0.1, 400);
    scene.add(camera);
    const sky = new THREE.Color(0x9ec7e8);
    const hemi = new THREE.HemisphereLight(0xffffff, 0x808080, 1), sun = new THREE.DirectionalLight(0xfff4e0, 1.6); sun.position.set(6, 10, 4); scene.add(hemi, sun);
    return { scene, camera, sky, hemi, sun, fogAmount: 0, ground: null, groundKind: 'none', groundAt: () => 0, groundColour: 0x7d8f62,
      meshes: 0, triangles: 0, lights: 0, own: [], anims: new Set(), timers: [], tweens: [], frames: [], keyFns: {}, clickFns: [], raf: [],
      rig: null, look: new THREE.Vector3(0, 2, 0), lookDist: 18, shake: 0, shakeLeft: 0, shakeFor: 0.4, rand: mulberry32(seed), nth: 0, notes: [], errors: [], near: 1, far: 60, first: true,
      t: 0, usesKeys: false, usesPointer: false, score: null, used: new Set(), defs: {}, scope: null, state: {}, waves: [], full: false, shadow: {}, clock: 0, timeScale: 1 };
  }
  function relight() {                   // the lights follow the sky: a dark sky means night
    const lum = 0.3 * S.sky.r + 0.6 * S.sky.g + 0.1 * S.sky.b, k = clamp((lum - 0.04) / 0.22); const s = k * k * (3 - 2 * k);
    S.hemi.intensity = lerp(0.75, 1.0, s); S.hemi.color.setHex(0x8fa6d8).lerp(tmpC.setHex(0xffffff), s);
    S.hemi.groundColor.setHex(S.groundColour).lerp(tmpC.setHex(0xffffff), 0.35).multiplyScalar(0.75);
    S.sun.intensity = lerp(0.9, 1.6, s) * (S.sunPower ?? 1); if (!S.sunColour) S.sun.color.setHex(0xbfd0ff).lerp(tmpC.setHex(0xfff4e0), s);
    if (S.scene.fog) S.scene.fog.color.copy(S.fogColour || S.sky);
  }

  /* ---- shapes ---- */
  const BLANK = () => { const o = new THREE.Object3D(); o.userData.blank = true; return o; };
  function room(n, t) {
    if (S.meshes + n > KIT_LIMITS.meshes || S.triangles + t > KIT_LIMITS.triangles) { if (!S.full) note(`the scene is full (${KIT_LIMITS.meshes} shapes or ${KIT_LIMITS.triangles} triangles): the rest was left out`); S.full = true; return false; }
    S.meshes += n; S.triangles += t; return true;
  }
  /* One mesh. size scales a unit shape; g is its own geometry when the shape is not a unit one. */
  function mesh(kind, size, hex, p, parent, glow = 0, opacity = 1, g = null) {
    const ge = g || geo(kind);
    if (!room(1, triCount(ge))) { if (g) g.dispose(); const b = BLANK(); (parent || S.scene).add(b); return b; }
    const m = new THREE.Mesh(ge, mat(hex, glow, opacity));
    if (g) S.own.push(g);
    m.scale.set(clamp(Math.abs(size[0]), 1e-3, 2000), clamp(Math.abs(size[1]), 1e-3, 2000), clamp(Math.abs(size[2]), 1e-3, 2000));
    m.position.set(p[0], p[1], p[2]); m.userData.kind = kind;
    (parent || S.scene).add(m); if (!parent && S.scope) S.scope.push(m);
    return m;
  }
  const group = parent => { const g = new THREE.Group(); (parent || S.scene).add(g); if (!parent && S.scope) S.scope.push(g); return g; };
  /* The arguments of a shape, however they were written: K.box(2, 3, 2, 'red'), K.box([2, 3, 2], 'red'), K.box({ size: [2, 3, 2], color: 'red', at: [0, 0, 5] }). */
  function args(list, def, names = ['w', 'h', 'd']) {
    const o = {}; const nums = [];
    for (const a of list) {
      if (a == null) continue;
      if (isNum(a)) nums.push(a);
      else if (typeof a === 'string') { if (isNum(Number(a)) && a.trim() !== '') nums.push(Number(a)); else o.color = a; }
      else if (Array.isArray(a)) { if (!o.size && !nums.length) o.size = a; else if (!o.at) o.at = a; }
      else if (a.isColor) o.color = a;
      else if (a.isVector3) o.at = a;
      else if (typeof a === 'object' && !a.isObject3D) Object.assign(o, a);
    }
    const size = o.size ?? o.s ?? o.scale, r = num(o.r ?? o.radius, null);
    let s = nums.length ? [num(nums[0], def[0]), num(nums[1], nums.length === 1 ? nums[0] : def[1]), num(nums[2], nums.length === 1 ? nums[0] : nums.length === 2 ? nums[0] : def[2])] : size != null ? v3(size, def) : def.slice();
    if (size == null && !nums.length) {
      if (r != null) { s[0] = s[2] = 2 * r; if (names[1] === 'r') s[1] = 2 * r; }
      const w = num(o.w ?? o.width, null), h = num(o.h ?? o.height, null), d = num(o.d ?? o.depth ?? o.length, null);
      if (w != null) s[0] = w; if (h != null) s[1] = h; if (d != null) s[2] = d; else if (w != null && r == null && names[2] === 'w') s[2] = w;
    }
    return { o, size: s, hex: colour(o.color ?? o.colour ?? o.c ?? o.col ?? o.fill, def.colour), at: place(o), glow: num(o.glow ?? o.emissive, 0) === true ? 1 : clamp(num(o.glow === true ? 1 : o.glow ?? o.emissive, 0), 0, 3), opacity: clamp(num(o.opacity ?? o.alpha, 1), 0.05, 1) };
  }
  const place = o => { const p = pos3(o.at ?? o.pos ?? o.position ?? o.p, [0, 0, 0]); if (isNum(o.x)) p[0] = o.x; if (isNum(o.y)) p[1] = o.y; if (isNum(o.z)) p[2] = o.z; return p; };
  function finish(m, o) {                 // the things every maker takes: rot (degrees), name, and the declared motions
    const r = o.rot ?? o.rotation ?? o.rotate; if (r != null) { const d = isNum(r) ? [0, r, 0] : v3(r); m.rotation.set(d[0] * D2R, d[1] * D2R, d[2] * D2R); }
    if (o.name) m.name = String(o.name).slice(0, 40);
    if (o.spin) m.spin(o.spin === true ? 1 : o.spin); if (o.bob) m.bob(o.bob === true ? undefined : o.bob); if (o.sway) m.sway(o.sway === true ? undefined : o.sway); if (o.pulse) m.pulse(o.pulse === true ? undefined : o.pulse);
    if (o.hide || o.visible === false) m.visible = false;
    return m;
  }
  const prim = (kind, def, names) => (...list) => { const a = args(list, def, names); return finish(mesh(kind, a.size, a.hex, a.at, null, a.glow, a.opacity), a.o); };

  /* ---- what every object can do. The motions (spin, bob, sway, pulse, orbit) are declared once and then kept up by
     the kit; they add to whatever else moves the object, so code may still set its position. Called again inside the
     update function they do nothing new, so "tree.sway()" every frame is harmless. ---- */
  const P = THREE.Object3D.prototype, removeChild = P.remove;
  const motion = (kind, read) => function (...a) {
    if (!S || this.userData.blank) return this;
    const an = this.userData.anim || (this.userData.anim = {});
    if (S.inUpdate && an[kind]) return this;
    const timeLike = S.inUpdate && isNum(a[0]) && (Math.abs(a[0] - S.t) < 1e-6 || Math.abs(a[0] - S.dt) < 1e-9);      // p.sway(t, i): t is not an amount
    const made = read(timeLike ? [] : a);
    an[kind] = { ...made, last: 0, ph: isNum(made.phase) ? made.phase : timeLike && isNum(a[1]) ? a[1] * 1.7 : (this.userData.ph ?? (this.userData.ph = S.rand() * TAU)) };
    S.anims.add(this); return this;
  };
  const axisOf = (v, d) => v === 'x' || v === 'y' || v === 'z' ? v : d;
  Object.assign(P, {
    at(x, y, z) {                           // at(1, 0, 2), at([1, 0, 2]), at(other); a number left out keeps what it was
      const c = this.position;
      if (x != null && typeof x === 'object') { const p = pos3(x, [c.x, c.y, c.z]); c.set(p[0], p[1], p[2]); } else c.set(num(x, c.x), num(y, c.y), num(z, c.z));
      return this; },
    move(x, y, z) { const p = pos3(isNum(x) ? [x, y, z] : x); this.position.x += p[0]; this.position.y += p[1]; this.position.z += p[2]; return this; },
    size(x, y, z) { const s = v3(isNum(y) ? [x, y, z ?? x] : x, [1, 1, 1]); if (this.isMesh && this.userData.kind) this.scale.set(s[0], s[1], s[2]); else this.scale.set(s[0], s[1], s[2]); return this; },
    grow(k) { this.scale.multiplyScalar(num(k, 1.1)); return this; },
    turn(deg) { this.rotation.y = num(deg, 0) * D2R; return this; },
    rot(x, y, z) { const d = isNum(x) && y === undefined ? [0, x, 0] : v3(isNum(x) ? [x, y, z] : x); this.rotation.set(d[0] * D2R, d[1] * D2R, d[2] * D2R); return this; },
    face(x, y, z) { const p = pos3(isNum(x) ? [x, y ?? 0, z ?? 0] : x); this.rotation.y = Math.atan2(-(p[2] - this.position.z), p[0] - this.position.x); return this; },     // its +x points there
    forward(d) { const a = this.rotation.y; this.position.x += Math.cos(a) * num(d, 0); this.position.z -= Math.sin(a) * num(d, 0); return this; },
    color(c, glow) {
      const hex = colour(c, 0x999999);
      this.traverse(m => { if (m.isMesh && m.material && m.material.userData && m.material.userData.hex != null) { const u = m.material.userData; m.material = mat(m === this || !this.isGroup || m.userData.main ? hex : u.hex, glow ?? u.glow, u.opacity); } });
      return this;
    },
    glow(k = 1) { const g = clamp(k === true ? 1 : num(k, 1), 0, 3); this.traverse(m => { if (m.isMesh && m.material.userData && m.material.userData.hex != null) { const u = m.material.userData; m.material = mat(u.hex, g, u.opacity); } }); return this; },
    hide() { this.visible = false; return this; }, show() { this.visible = true; return this; },
    remove(...kids) {
      if (kids.length) return removeChild.apply(this, kids);
      if (S) { this.traverse(m => { if (m.isMesh && !m.userData.gone) { m.userData.gone = true; S.meshes--; S.triangles -= triCount(m.geometry) * (m.isInstancedMesh ? m.count : 1); } S.anims.delete(m); }); }
      this.removeFromParent(); this.userData.removed = true; return this;
    },
    spin: motion('spin', a => ({ speed: num(typeof a[0] === 'object' && a[0] ? a[0].speed : a[0], 1), axis: axisOf(a[1] ?? (a[0] && a[0].axis), 'y') })),
    bob: motion('bob', a => ({ amount: num(a[0], 0.5), speed: num(a[1], 1) })),
    sway: motion('sway', a => ({ amount: num(a[0], 6), speed: num(a[1], 1), axis: axisOf(a[2], 'z'), phase: isNum(a[3]) ? a[3] : null })),
    pulse: motion('pulse', a => ({ amount: num(a[0], 0.25), speed: num(a[1], 1), lastK: 1 })),
    orbit: motion('orbit', a => ({ r: num(a[0], 3), speed: num(a[1], 1), lx: 0, lz: 0 })),
    still() { delete this.userData.anim; if (S) S.anims.delete(this); return this; },
    hit(other, pad) { return K.hit(this, other, pad); }, dist(other) { return K.dist(this, other); },
  });
  Object.defineProperty(P, 'gone', { get() { return !!this.userData.removed; }, configurable: true });      // true once .remove() was called
  for (const k of ['x', 'y', 'z']) Object.defineProperty(P, k, { get() { return this.position[k]; }, set(v) { if (isNum(v)) this.position[k] = v; }, configurable: true });
  Object.assign(P, { setColor: P.color, setPosition: P.at, moveTo: P.at, pos: P.at, moveBy: P.move, destroy(...a) { return a.length ? this : this.remove(); }, rotate: P.rot, setScale: P.size });
  /* A list of objects (what the layout helpers return) takes the same calls and passes them on. */
  class Many extends Array {
    static get [Symbol.species]() { return Array; }
  }
  for (const k of ['at', 'move', 'size', 'grow', 'turn', 'rot', 'face', 'forward', 'color', 'glow', 'hide', 'show', 'spin', 'bob', 'sway', 'pulse', 'orbit', 'still', 'setColor'])
    Many.prototype[k] = function (...a) { for (const o of this) if (o && o[k]) o[k](...a); return this; };
  Many.prototype.remove = function () { for (const o of this) if (o && o.remove) o.remove(); this.length = 0; return this; };
  const many = list => Many.from(list);

  function runAnims(t, dt) {
    for (const o of S.anims) {
      const an = o.userData.anim; if (!an || o.userData.removed) { S.anims.delete(o); continue; }
      let a;
      if ((a = an.spin)) o.rotation[a.axis] += a.speed * dt;
      if ((a = an.bob)) { const v = a.amount * (0.5 + 0.5 * Math.sin(t * a.speed * 1.5 + a.ph)); o.position.y += v - a.last; a.last = v; }
      if ((a = an.sway)) { const v = a.amount * D2R * Math.sin(t * a.speed * 1.2 + a.ph); o.rotation[a.axis] += v - a.last; a.last = v; }
      if ((a = an.pulse)) { const k = 1 + a.amount * (0.5 + 0.5 * Math.sin(t * a.speed * 2 + a.ph)); o.scale.multiplyScalar(k / a.lastK); a.lastK = k; }
      if ((a = an.orbit)) { const ang = t * a.speed * 0.5 + a.ph, x = a.r * Math.cos(ang), z = a.r * Math.sin(ang); o.position.x += x - a.lx; o.position.z += z - a.lz; a.lx = x; a.lz = z; }
    }
  }

  /* ---- composites: things made of a few shapes that read well in a depth picture. All face +x and stand on y 0. ---- */
  function comp(list, def, build) {
    const o = {}; let nums = [];
    for (const a of list) { if (a == null) continue; if (isNum(a)) nums.push(a); else if (typeof a === 'string') o.color = a; else if (Array.isArray(a)) o.at = a; else if (typeof a === 'object' && !a.isObject3D) Object.assign(o, a); }
    const g = group(), hex = c => colour(c, 0x999999), part = (kind, size, c, p, glow = 0) => mesh(kind, size, typeof c === 'number' ? c : hex(c), p, g, glow);
    const main = colour(o.color ?? o.colour ?? o.c, def.color);
    build({ g, o, part, main, h: num(o.h ?? o.height ?? nums[0], def.h), w: num(o.w ?? o.width ?? nums[1], def.w), d: num(o.d ?? o.depth ?? o.length ?? nums[2], def.d) });
    const p = place(o); g.position.set(p[0], p[1], p[2]);
    const s = o.size ?? o.s ?? o.scale; if (s != null) { const k = v3(s, [1, 1, 1]); g.scale.set(k[0], k[1], k[2]); }
    return finish(g, o);
  }
  const tag = m => { m.userData.main = true; return m; };       // .color() on the composite repaints these parts
  const COMP = {
    tree: (...a) => comp(a, { h: 5, color: 'leaf' }, ({ o, part, main, h }) => {
      if (o.kind === 'pine' || o.pine) { part('cylinder', [0.08 * h, 0.3 * h, 0.08 * h], o.trunk ?? 'trunk', [0, 0, 0]); for (let i = 0; i < 3; i++) tag(part('cone', [0.5 * h * (1 - i * 0.25), 0.4 * h, 0.5 * h * (1 - i * 0.25)], main, [0, h * (0.2 + i * 0.22), 0])); }
      else { part('cylinder', [0.1 * h, 0.55 * h, 0.1 * h], o.trunk ?? 'trunk', [0, 0, 0]); tag(part('sphere', [0.7 * h, 0.6 * h, 0.7 * h], main, [0, 0.4 * h, 0])); }
    }),
    pine: (...a) => COMP.tree(...a, { kind: 'pine' }),
    palm: (...a) => comp(a, { h: 5, color: '#4f9a4a' }, ({ g, o, part, main, h }) => {
      let x = 0, y = 0; const seg = h / 4;
      for (let i = 0; i < 4; i++) { const lean = (i + 1) * 5 * D2R, m = part('cylinder', [0.07 * h * (1 - i * 0.12), seg * 1.05, 0.07 * h * (1 - i * 0.12)], o.trunk ?? '#8a6a45', [x, y, 0]); m.rotation.z = -lean; x += Math.sin(lean) * seg; y += Math.cos(lean) * seg; }
      for (let i = 0; i < 6; i++) { const m = tag(part('sphere', [0.5 * h, 0.05 * h, 0.14 * h], main, [x, y - 0.02 * h, 0])); m.geometry = geo('leafBlade'); m.rotation.set(0, i * TAU / 6, -0.45, 'YXZ'); }
      part('sphere', [0.12 * h, 0.1 * h, 0.12 * h], '#6b4a2f', [x, y - 0.06 * h, 0]);
    }),
    house: (...a) => comp(a, { h: 3, w: 5, d: 4, color: 'cream' }, ({ o, part, main, h, w, d }) => {
      tag(part('box', [w, h, d], main, [0, 0, 0])); part('pyramid', [w * 1.15, h * 0.6, d * 1.15], o.roof ?? 'roof', [0, h, 0]);
      part('box', [0.1, Math.min(1.9, h * 0.7), 0.9], o.door ?? 'wood', [w / 2 + 0.03, 0, 0]);
      const win = o.lit ? num(o.lit === true ? 1 : o.lit, 1) : 0;
      for (const z of [-d * 0.3, d * 0.3]) part('box', [0.1, 0.8, 0.8], o.window ?? '#bfe3ee', [w / 2 + 0.03, h * 0.45, z], win).userData.window = true;
      for (const z of [-d / 2 - 0.03, d / 2 + 0.03]) part('box', [0.9, 0.8, 0.1], o.window ?? '#bfe3ee', [0, h * 0.45, z], win).userData.window = true;
    }),
    tower: (...a) => comp(a, { h: 12, w: 3, d: 0, color: 'concrete' }, ({ o, part, main, h, w, d }) => {
      const dd = d || w;
      if (o.round) { tag(part('cylinder', [w, h, w], main, [0, 0, 0])); part('cone', [w * 1.3, w, w * 1.3], o.roof ?? 'roof', [0, h, 0]); }
      else { tag(part('box', [w, h * 0.8, dd], main, [0, 0, 0])); tag(part('box', [w * 0.7, h * 0.2, dd * 0.7], main, [0, h * 0.8, 0])); if (o.spire !== false && h > 9) part('cylinder', [0.15, h * 0.15, 0.15], 'metal', [0, h, 0]); }
    }),
    bridge: (...a) => comp(a, { h: 3, w: 3, d: 16, color: 'stone' }, ({ part, main, h, w, d }) => {
      tag(part('box', [d, 0.4, w], main, [0, h, 0]));
      for (const x of [-d * 0.3, d * 0.3]) tag(part('box', [0.9, h, w * 0.9], main, [x, 0, 0]));
      for (const z of [-w / 2, w / 2]) part('box', [d, 0.12, 0.12], main, [0, h + 1, z]);
      for (let i = 0; i <= 6; i++) for (const z of [-w / 2, w / 2]) part('box', [0.12, 0.7, 0.12], main, [-d / 2 + i * d / 6, h + 0.4, z]);
    }),
    car: (...a) => comp(a, { h: 1.4, w: 1.8, d: 4, color: '#d23b3b' }, ({ part, main, h, w, d }) => {
      tag(part('box', [d, h * 0.45, w], main, [0, h * 0.2, 0])); part('box', [d * 0.5, h * 0.4, w * 0.9], '#bfe3ee', [-d * 0.05, h * 0.62, 0]);
      for (const x of [-d * 0.3, d * 0.3]) for (const z of [-w / 2, w / 2]) { const m = part('cylinder', [h * 0.45, 0.25, h * 0.45], '#222222', [x, h * 0.22, z - 0.12]); m.rotation.x = Math.PI / 2; }
    }),
    boat: (...a) => comp(a, { h: 4, w: 1.8, d: 5, color: 'wood' }, ({ o, part, main, h, w, d }) => {
      tag(part('box', [d * 0.7, 0.8, w], main, [-d * 0.1, 0, 0])); const bow = tag(part('pyramid', [w, d * 0.3, 0.8], main, [d * 0.25, 0.4, 0])); bow.rotation.z = -Math.PI / 2;
      if (o.sail !== false) { part('cylinder', [0.12, h, 0.12], 'trunk', [0, 0.8, 0]); const s = part('pyramid', [d * 0.5, h * 0.8, 0.08], o.sail ?? '#f2f2f2', [0.1 + d * 0.25, 1.2, 0]); s.userData.sail = true; }
    }),
    person: (...a) => comp(a, { h: 1.8, color: '#7a3fa0' }, ({ o, part, main, h }) => {
      for (const z of [-0.09 * h, 0.09 * h]) part('cylinder', [0.09 * h, 0.45 * h, 0.09 * h], o.legs ?? '#3a3f55', [0, 0, z]);
      tag(part('capsule', [0.3 * h, 0.4 * h, 0.22 * h], main, [0, 0.43 * h, 0])); part('sphere', [0.17 * h, 0.17 * h, 0.17 * h], o.skin ?? 'skin', [0, 0.83 * h, 0]);
      for (const z of [-0.19 * h, 0.19 * h]) tag(part('capsule', [0.07 * h, 0.36 * h, 0.07 * h], main, [0, 0.45 * h, z]));
    }),
    animal: (...a) => comp(a, { h: 1.2, color: '#b08a5a' }, ({ o, part, main, h }) => {
      const L = h * 1.3, body = tag(part('capsule', [0.55 * h, L, 0.5 * h], main, [L / 2, 0.45 * h + 0.275 * h, 0])); body.rotation.z = Math.PI / 2;
      tag(part('sphere', [0.42 * h, 0.4 * h, 0.4 * h], main, [L * 0.55, 0.75 * h, 0])); part('cone', [0.1 * h, 0.4 * h, 0.1 * h], main, [-L * 0.55, 0.7 * h, 0]).rotation.z = 1;
      if (o.legs !== 0) for (const x of [-L * 0.3, L * 0.3]) for (const z of [-0.15 * h, 0.15 * h]) part('cylinder', [0.1 * h, 0.5 * h, 0.1 * h], main, [x, 0, z]);
    }),
    rock: (...a) => comp(a, { h: 1.5, color: 'stone' }, ({ part, main, h }) => { const m = tag(part('rock', [h * (1.1 + S.rand() * 0.5), h, h * (1 + S.rand() * 0.5)], main, [0, -0.1 * h, 0])); m.rotation.y = S.rand() * TAU; }),
    cloud: (...a) => comp(a, { h: 2, color: '#ffffff' }, ({ g, o, part, main, h }) => {
      for (let i = 0; i < 4; i++) tag(part('sphere', [h * (1.6 - 0.2 * i), h * (1 - 0.15 * i), h * 1.3], main, [(i - 1.5) * h * 0.9, (i % 2) * h * 0.25, (i % 2 ? 0.2 : -0.2) * h]));
      if (o.at == null && o.pos == null && o.y == null) g.userData.lift = 12;
    }),
    mountain: (...a) => comp(a, { h: 20, w: 0, color: '#77736b' }, ({ o, part, main, h, w }) => {
      const r = w || h * 1.4; tag(part('cone', [r, h, r], main, [0, 0, 0])); if (o.snow !== false) part('cone', [r * 0.33, h * 0.33, r * 0.33], o.snow && o.snow !== true ? o.snow : 'snow', [0, h * 0.675, 0]);
    }),
    arch: (...a) => comp(a, { h: 5, w: 4, d: 1, color: 'stone' }, ({ part, main, h, w, d }) => {
      for (const x of [-w / 2, w / 2]) tag(part('box', [d, h - w / 2, d], main, [x, 0, 0])); const t = tag(part('arc', [w, w, d * 6], main, [0, h - w / 2, 0]));
    }),
    fence: (...a) => comp(a, { h: 1.1, d: 10, color: 'wood' }, ({ part, main, h, d }) => {
      const n = clamp(Math.round(d / 2), 1, 20); for (let i = 0; i <= n; i++) tag(part('box', [0.14, h, 0.14], main, [-d / 2 + i * d / n, 0, 0]));
      for (const y of [0.4 * h, 0.8 * h]) tag(part('box', [d, 0.1, 0.08], main, [0, y, 0]));
    }),
    lamp: (...a) => comp(a, { h: 4, color: '#ffe9a8' }, ({ o, part, main, h }) => { part('cylinder', [0.14, h, 0.14], o.pole ?? '#33363c', [0, 0, 0]); tag(part('sphere', [0.55, 0.55, 0.55], main, [0, h - 0.1, 0], num(o.glow, 1.2))); }),
    table: (...a) => comp(a, { h: 1, w: 2.4, d: 1.3, color: 'wood' }, ({ part, main, h, w, d }) => {
      tag(part('box', [w, 0.12, d], main, [0, h - 0.12, 0])); for (const x of [-w / 2 + 0.1, w / 2 - 0.1]) for (const z of [-d / 2 + 0.1, d / 2 - 0.1]) part('box', [0.12, h - 0.12, 0.12], main, [x, 0, z]);
    }),
    chair: (...a) => comp(a, { h: 1, w: 0.6, color: 'wood' }, ({ part, main, h, w }) => {
      tag(part('box', [w, 0.08, w], main, [0, h * 0.5, 0])); tag(part('box', [0.08, h * 0.55, w], main, [-w / 2 + 0.04, h * 0.5, 0]));
      for (const x of [-w / 2 + 0.05, w / 2 - 0.05]) for (const z of [-w / 2 + 0.05, w / 2 - 0.05]) part('box', [0.07, h * 0.5, 0.07], main, [x, 0, z]);
    }),
    blob: (...a) => comp(a, { h: 1.5, color: undefined }, ({ part, main, h }) => { tag(part('capsule', [h * 0.8, h, h * 0.8], main, [0, 0, 0])); }),
  };
  GEO.leafBlade = () => new THREE.SphereGeometry(0.5, 6, 4).translate(0.5, 0, 0);       // a palm leaf: grows out from one end

  /* ---- ground, sky, light ---- */
  const hillAt = (x, z) => { const r = Math.hypot(x, z), k = 0.3 + 0.7 * clamp((r - 6) / 22); return 2.4 * k * (Math.sin(x * 0.13 + 1.3) * Math.cos(z * 0.11 + 0.7) + 0.5 * Math.sin(x * 0.31 + z * 0.27 + 2)) + 12 * clamp((r - 45) / 60) ** 2; };
  function setGround(kind, hex, fn, size = 400, res = 1) {
    if (S.ground) { S.ground.geometry.dispose(); S.scene.remove(S.ground); S.ground = null; }
    S.groundKind = kind; S.groundAt = fn || (() => 0); S.groundColour = hex; relight();
    if (kind === 'none') return null;
    const g = new THREE.PlaneGeometry(size, size, res, res).rotateX(-Math.PI / 2);
    if (fn) { const p = g.attributes.position; for (let i = 0; i < p.count; i++) { let y = 0; try { y = num(fn(p.getX(i), p.getZ(i)), 0); } catch (e) { y = 0; } p.setY(i, clamp(y, -200, 200)); } g.computeVertexNormals(); }
    const m = new THREE.Mesh(g, mat(hex)); m.userData.ground = true; m.userData.noRange = true; S.scene.add(m); S.ground = m; S.triangles += res * res * 2;
    return m;
  }
  const GROUND_WORDS = { flat: 'flat', hills: 'hills', hill: 'hills', hilly: 'hills', water: 'water', sea: 'water', ocean: 'water', lake: 'water', none: 'none', no: 'none', off: 'none', space: 'none' };
  const GROUND_DEF = { flat: 0x7d8f62, hills: 0x5f9a4a, water: 0x2f6f9f };

  /* ---- camera rigs: each is a function (t, dt) that puts the camera somewhere and says what it looks at ---- */
  const camOpts = (list, names) => { const o = {}; let i = 0; for (const a of list) { if (isNum(a)) o[names[i++]] = a; else if (Array.isArray(a) || (a && a.isObject3D) || (a && a.isVector3)) o[names[i++]] = a; else if (a && typeof a === 'object') Object.assign(o, a); } return o; };
  const lookOf = (o, d) => { const l = o.look ?? o.target ?? o.lookAt; return l && l.isObject3D ? l : new THREE.Vector3(...pos3(l, d)); };
  const lookPos = l => l.isObject3D ? l.getWorldPosition(new THREE.Vector3()) : l;
  const vA = new THREE.Vector3(), vB = new THREE.Vector3(), vC = new THREE.Vector3(), fwd = new THREE.Vector3(), sph = new THREE.Sphere();
  const cam = {
    orbit(...a) { const o = camOpts(a, ['r', 'h', 'speed']), r = num(o.r ?? o.distance ?? o.radius, 18), h = num(o.h ?? o.height, 5), sp = num(o.speed, 1), arc = num(o.arc, 0), look = lookOf(o, [0, Math.min(3, h * 0.5), 0]);
      S.rig = t => { const c = lookPos(look), ang = arc ? 0.5 * arc * D2R * Math.sin(t * sp * 0.25) : t * sp * 0.12; S.camera.position.set(c.x + r * Math.sin(ang), h * (1 + 0.04 * Math.sin(t * 0.3)), c.z + r * Math.cos(ang)); S.look.copy(c); }; return cam; },
    dolly(...a) { const o = camOpts(a, ['r', 'h', 'speed']), r = num(o.r ?? o.distance, 18), h = num(o.h ?? o.height, 4), sp = num(o.speed, 1), look = lookOf(o, [0, Math.min(3, h * 0.5), 0]);
      S.rig = t => { S.camera.position.set(0.12 * r * Math.sin(t * sp * 0.17), h, r * (0.775 + 0.225 * Math.cos(t * sp * 0.25))); S.look.copy(lookPos(look)); }; return cam; },
    still(...a) { const o = camOpts(a, ['at', 'look']), at = pos3(o.at ?? o.pos ?? o.position, [0, num(o.h, 5), num(o.r, 18)]), look = lookOf(o, [0, 2, 0]);
      S.rig = () => { S.camera.position.set(at[0], at[1], at[2]); S.look.copy(lookPos(look)); }; return cam; },
    top(...a) { const o = camOpts(a, ['h']), h = num(o.h ?? o.height, 24); S.rig = () => { S.camera.position.set(0, h, h * 0.35); S.look.set(0, 0, 0); }; return cam; },
    fly(...a) {                              // through points, in a loop, looking ahead and half way in towards the middle of the path
      const o = camOpts(a, ['points', 'speed']), raw = Array.isArray(o.points) && o.points.length >= 2 ? o.points.slice(0, 40) : [[0, 5, 18], [18, 6, 0], [0, 7, -18], [-18, 6, 0]];
      const pts = raw.map(p => new THREE.Vector3(...pos3(p, [0, 5, 0]))), curve = new THREE.CatmullRomCurve3(pts, o.loop !== false), sp = num(o.speed, 1), len = Math.max(1, curve.getLength()), look = o.look != null ? lookOf(o) : null;
      const mid = pts.reduce((m, p) => m.add(p), new THREE.Vector3()).multiplyScalar(1 / pts.length); mid.y = Math.min(mid.y, 3);
      S.rig = t => { const u = ((t * sp * 3 / len) % 1 + 1) % 1; curve.getPointAt(u, S.camera.position); if (look) S.look.copy(lookPos(look)); else { curve.getPointAt((u + Math.min(0.2, 6 / len)) % 1, S.look); S.look.lerp(mid, 0.5); } }; return cam; },
    follow(...a) { const o = camOpts(a, ['target', 'back', 'up']), target = o.target && o.target.isObject3D ? o.target : null, back = num(o.back ?? o.r ?? o.distance, 8), upBy = num(o.up ?? o.h ?? o.height, 4), lag = clamp(num(o.lag, 3), 0.2, 30); let first = true;
      if (!target) return cam.orbit(o);
      S.rig = (t, dt) => { target.getWorldPosition(vA); const ang = target.rotation.y; vB.set(vA.x - Math.cos(ang) * back, vA.y + upBy, vA.z + Math.sin(ang) * back);
        if (first) { S.camera.position.copy(vB); first = false; } else S.camera.position.lerp(vB, 1 - Math.exp(-lag * dt)); S.look.copy(vA).y += 1; }; return cam; },
    shake(amount = 0.5, seconds = 0.4) { S.shake = clamp(num(amount, 0.5), 0, 5); S.shakeFor = S.shakeLeft = clamp(num(seconds, 0.4), 0.05, 5); return cam; },
    look(x, y, z) { const l = x && x.isObject3D ? x : new THREE.Vector3(...pos3(isNum(x) ? [x, y, z] : x)); const prev = S.rig; S.lookSet = true; S.rig = (t, dt) => { if (prev) prev(t, dt); S.look.copy(lookPos(l)); }; return cam; },
    at(x, y, z) { const p = pos3(isNum(x) ? [x, y, z] : x, [0, 5, 18]); return cam.still({ at: p, look: [S.look.x, S.look.y, S.look.z] }); },
    /* For code that moves the camera by hand: K.cam.position.set(0, 5, 10); K.cam.look(0, 1, 0). Touching the position
       before any rig was chosen means no rig is added. K.cam.object is the three.js camera. */
    get position() { if (!S.rig) S.manual = true; return S.camera.position; }, get rotation() { if (!S.rig) S.manual = true; return S.camera.rotation; }, get object() { return S.camera; },
  };
  Object.assign(cam, { circle: cam.orbit, around: cam.orbit, fixed: cam.still, static: cam.still, path: cam.fly, track: cam.follow, lookAt: cam.look });

  /* ---- noise: smooth, repeatable, -1 to 1 ---- */
  const hash = (x, y) => { let h = Math.imul(x, 374761393) + Math.imul(y, 668265263) | 0; h = Math.imul(h ^ h >>> 13, 1274126177); return ((h ^ h >>> 16) >>> 0) / 4294967295; };
  const noise = (x = 0, y = 0) => { x = num(x, 0); y = num(y, 0); const xi = Math.floor(x), yi = Math.floor(y), fx = x - xi, fy = y - yi, sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    return 2 * lerp(lerp(hash(xi, yi), hash(xi + 1, yi), sx), lerp(hash(xi, yi + 1), hash(xi + 1, yi + 1), sx), sy) - 1; };
  const EASE = { linear: k => k, in: k => k * k, out: k => 1 - (1 - k) * (1 - k), inout: k => k * k * (3 - 2 * k), back: k => { const c = 1.70158; return 1 + (c + 1) * (k - 1) ** 3 + c * (k - 1) ** 2; },
    bounce: k => { const n = 7.5625, d = 2.75; return k < 1 / d ? n * k * k : k < 2 / d ? n * (k -= 1.5 / d) * k + 0.75 : k < 2.5 / d ? n * (k -= 2.25 / d) * k + 0.9375 : n * (k -= 2.625 / d) * k + 0.984375; } };

  /* ---- layouts: put n things in a row, a grid, a ring, at random, or along a path. "what" is a function of the
     index, an object to copy, or the name of something the kit makes ("tree"). ---- */
  function each(n, what, where) {
    n = clamp(Math.round(num(n, 1)), 0, KIT_LIMITS.perCall);
    const out = [], saved = S.scope; S.scope = null;
    for (let i = 0; i < n; i++) {
      let o = null;
      try { o = typeof what === 'function' ? what(i, n) : typeof what === 'string' ? K[what]() : what && what.isObject3D ? (i === 0 ? what : cloneOf(what)) : K.box(); }
      finally { S.scope = null; }
      if (Array.isArray(o)) { const g = group(); for (const c of o) if (c && c.isObject3D) g.add(c); o = g; }
      if (!o || !o.isObject3D) continue;
      const p = where(i, n, o); o.position.x += p[0]; o.position.z += p[2];
      o.position.y += p[1] + (o.parent === S.scene ? num(S.groundAt(o.position.x, o.position.z), 0) : 0) + (o.userData.lift || 0); o.userData.lift = 0;
      if (p[3] != null) o.rotation.y = p[3];
      o.userData.ph = i * 1.7; out.push(o);
    }
    S.scope = saved; if (saved) out.forEach(o => saved.push(o));
    return many(out);
  }
  function cloneOf(o) {
    let n = 0, t = 0; o.traverse(m => { if (m.isMesh) { n++; t += triCount(m.geometry); } });
    if (!room(n, t)) return null;
    const c = o.clone(); c.traverse(m => { delete m.userData.anim; }); S.scene.add(c); return c;
  }
  const layoutArgs = (a, b, c) => typeof b === 'object' && b && !b.isObject3D && typeof b !== 'function' && c === undefined ? [a, undefined, b] : [a, b, c || {}];

  /* ---- K ---- */
  const api = {
    THREE, limits: KIT_LIMITS,
    get scene() { return S.scene; }, get camera() { return cam; }, get t() { return S.t; }, get time() { return S.t; }, get state() { return S.state; }, set state(v) { if (v && typeof v === 'object') S.state = v; },
    get audio() { return audio; }, get sound() { return audio; }, cam,
    box: prim('box', [1, 1, 1]), sphere: prim('sphere', [1, 1, 1], ['w', 'r', 'w']), cylinder: prim('cylinder', [1, 2, 1], ['w', 'h', 'w']), cone: prim('cone', [1, 2, 1], ['w', 'h', 'w']),
    pyramid: prim('pyramid', [2, 2, 2], ['w', 'h', 'w']), capsule: prim('capsule', [0.6, 1.8, 0.6], ['w', 'h', 'w']),
    plane(...list) { const a = args(list, [10, 0.05, 10], ['w', 'x', 'd']); if (a.size[1] > 0.5 && a.o.h == null && a.o.height == null) { a.size[2] = a.size[1]; a.size[1] = 0.05; } return finish(mesh('plane', a.size, a.hex, a.at, null, a.glow, a.opacity), a.o); },
    torus(...list) {                         // a ring standing upright like a gate; { flat: true } lays it down
      const a = args(list, [3, 3, 0.5], ['w', 'r', 'd']), tube = num(a.o.tube ?? a.o.thickness, null);
      const m = mesh('torus', [a.size[0], a.size[0], tube != null ? tube * 5 : Math.max(a.size[2], a.size[0] * 0.5)], a.hex, a.at, null, a.glow, a.opacity);
      finish(m, a.o); if (a.o.flat) { m.rotation.x = Math.PI / 2; m.position.y += a.size[0] * 0.1; } return m;
    },
    tube(points, opts = {}) {                // a pipe through points
      if (!Array.isArray(points) || points.length < 2) return K.cylinder(opts);
      const pts = points.slice(0, 60).map(p => new THREE.Vector3(...pos3(p))), r = clamp(num(opts.r ?? opts.radius, 0.3), 0.01, 50);
      const g = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts, !!opts.closed), clamp(pts.length * 6, 8, 200), r, 6, !!opts.closed);
      return finish(mesh('tube', [1, 1, 1], colour(opts.color ?? opts.colour, undefined), place(opts), null, num(opts.glow, 0), 1, g), opts);
    },
    extrude(outline, opts = {}) {            // a 2D outline [[x, z], ...] as a floor plan pulled up by h; { upright: true } stands the outline up instead
      if (!Array.isArray(outline) || outline.length < 3) return K.box(opts);
      const sh = new THREE.Shape(outline.slice(0, 120).map(p => new THREE.Vector2(num(p[0] ?? p.x, 0), num(p[1] ?? p.y ?? p.z, 0)))), h = clamp(num(opts.h ?? opts.height ?? opts.depth, 1), 0.01, 500);
      const g = new THREE.ExtrudeGeometry(sh, { depth: h, bevelEnabled: false, curveSegments: 4 }); if (!opts.upright) g.rotateX(-Math.PI / 2).scale(1, 1, -1); else g.translate(0, 0, -h / 2);
      return finish(mesh('extrude', [1, 1, 1], colour(opts.color ?? opts.colour, undefined), place(opts), null, num(opts.glow, 0), 1, g), opts);
    },
    text(str, opts = {}) {                   // blocky letters, one shape per dot
      const o = typeof opts === 'object' && opts ? opts : {}, px = clamp(num(o.size ?? o.s ?? o.h, 1), 0.02, 50) / 5, max = KIT_LIMITS.text * 15;
      if (!room(1, max * 12)) return BLANK();
      const m = new THREE.InstancedMesh(geo('pixel'), mat(colour(o.color ?? o.colour, '#ffffff'), clamp(num(o.glow, 0), 0, 3)), max), M = new THREE.Matrix4();
      m.userData.kind = 'text'; m.frustumCulled = false;
      m.set = s => {
        const chars = String(s ?? '').toUpperCase().slice(0, KIT_LIMITS.text), wide = chars.length * 4 - 1; let n = 0;
        for (let c = 0; c < chars.length; c++) { const gph = FONT[chars[c]]; if (!gph) continue; for (let i = 0; i < 15; i++) if (gph[i] === '1') { M.makeScale(px, px, px * 0.6).setPosition((c * 4 + i % 3 - wide / 2 + 0.5) * px, (4 - Math.floor(i / 3) + 0.5) * px, 0); m.setMatrixAt(n++, M); } }
        m.count = n; m.instanceMatrix.needsUpdate = true; m.userData.text = chars; m.userData.r = Math.hypot(wide * px / 2, 2.5 * px); return m;
      };
      m.set(str); const p = place(o); m.position.set(p[0], p[1], p[2]); S.scene.add(m); if (S.scope) S.scope.push(m);
      if (o.billboard || o.face === 'camera') m.userData.billboard = true;
      return finish(m, o);
    },
    /* The score: blocky digits that stay at the top of the picture. K.score(3) shows 3; K.score() reads it; K.score('+1') adds. */
    score(v, opts = {}) {
      if (v === undefined) return S.scoreValue ?? 0;
      if (typeof v === 'string' && /^[+-]\d+$/.test(v)) v = (S.scoreValue ?? 0) + Number(v);
      S.scoreValue = isNum(v) ? v : v;
      const shown = isNum(v) ? String(Math.round(v)) : String(v);
      if (!S.score) {
        S.score = K.text(shown, { size: num(opts.size, 0.9), color: opts.color ?? '#ffffff', glow: 0.6 });
        if (opts.at) { const p = pos3(opts.at); S.score.position.set(p[0], p[1], p[2]); S.score.userData.billboard = true; }
        else { S.camera.add(S.score); S.score.position.set(0, 3.1, -10); S.score.userData.noRange = true; }
      } else if (S.score.userData.text !== shown.toUpperCase().slice(0, KIT_LIMITS.text)) S.score.set(shown);
      return S.scoreValue;
    },
    group(...kids) { const saved = S.scope; S.scope = null; const g = group(); S.scope = saved; if (saved) saved.push(g); for (const k of kids.flat()) if (k && k.isObject3D) { if (saved) { const i = saved.indexOf(k); if (i >= 0) saved.splice(i, 1); } g.add(k); } return g; },
    add(o) { if (o && o.isObject3D) { S.scene.add(o); if (S.scope) S.scope.push(o); } return o; },
    /* each composite remembers what it is ("tree"), so K.find can pick it out later */
    ...Object.fromEntries(Object.entries(COMP).map(([k, f]) => [k, (...a) => { const o = f(...a); if (o && o.userData && !o.userData.made) o.userData.made = k; return o; }])),
    /* Things by name, for edit lines that are added after the scene was written (scene_agent.js, "edits"):
       K.find('tree.2') is the second tree the code made, K.find('trees') all of them, K.find('all') everything, and a
       name given with {name: 'cabin'} is found as 'cabin'. Only what stands in the scene itself is counted, in the
       order it was made. Nothing by that name gives an empty list and a note, never an error. */
    find(name) {
      const w = String(name ?? '').trim().toLowerCase();
      const top = S.scene.children.filter(o => (o.isMesh || o.isGroup) && !o.userData.ground && !o.userData.blank && !o.userData.removed && o !== S.score && o !== S.ground);
      const named = top.filter(o => o.name && o.name.toLowerCase() === w); if (named.length) return named.length === 1 ? named[0] : many(named);
      if (w === 'all' || w === 'everything') return many(top);
      const m = /^(.*?[a-z])[.#_ -]?(\d+)$/.exec(w), word = m ? m[1] : w, n = m ? Number(m[2]) : 0;
      const kindOf = o => String(o.userData.made || o.userData.kind || '').toLowerCase();
      let hits = [];
      for (const k of [word, word.replace(/s$/, ''), word.replace(/es$/, ''), ALIAS[word], ALIAS[word.replace(/s$/, '')]]) { if (!k) continue; hits = top.filter(o => kindOf(o) === k); if (hits.length) break; }
      if (n) hits = hits[n - 1] ? [hits[n - 1]] : [];
      if (!hits.length) { note(`K.find: there is no "${w.slice(0, 30)}" in the scene`); return many([]); }
      return n ? hits[0] : many(hits);
    },
    /* Where something is, as [x, y, z]: an object, a list (its middle), or a name for K.find. */
    where(x) {
      const o = typeof x === 'string' ? K.find(x) : x, list = Array.isArray(o) ? o.filter(v => v && v.isObject3D) : o && o.isObject3D ? [o] : [];
      if (!list.length) return Array.isArray(x) && x.length && x.every(v => typeof v === 'number') ? pos3(x) : [0, 0, 0];
      const c = [0, 0, 0]; for (const v of list) { c[0] += v.position.x / list.length; c[1] += v.position.y / list.length; c[2] += v.position.z / list.length; }
      return c;
    },

    sky(c) { if (c !== undefined) { S.sky.setHex(colour(c, 0x9ec7e8)); relight(); } return api; },
    ground(...a) {
      let kind = null, hex = null, o = {};
      for (const v of a) { if (typeof v === 'string' && GROUND_WORDS[v.toLowerCase()]) kind = GROUND_WORDS[v.toLowerCase()]; else if (v && typeof v === 'object' && !Array.isArray(v) && !v.isColor) o = v; else if (v === false) kind = 'none'; else if (v != null) hex = colour(v, null); }
      if (o.kind && GROUND_WORDS[String(o.kind).toLowerCase()]) kind = GROUND_WORDS[String(o.kind).toLowerCase()];
      if (o.color ?? o.colour) hex = colour(o.color ?? o.colour, null);
      kind = kind || (a.length && typeof a[0] === 'string' && /water|sea|ocean/.test(a[0]) ? 'water' : 'flat');
      return setGround(kind, hex ?? GROUND_DEF[kind] ?? 0x7d8f62, kind === 'hills' ? hillAt : null, kind === 'hills' ? 260 : 400, kind === 'hills' ? 44 : 1);
    },
    terrain(fn, opts = {}) {                 // the ground from a height function (x, z) => y
      const f = typeof fn === 'function' ? fn : (x, z) => 3 * noise(x * 0.08, z * 0.08), o = typeof fn === 'object' && fn ? fn : opts;
      return setGround('terrain', colour(o.color ?? o.colour, 0x6f8f55), (x, z) => num(f(x, z), 0), clamp(num(o.size, 160), 10, 400), clamp(Math.round(num(o.res ?? o.detail, 48)), 4, 96));
    },
    groundY(x, z) { return num(S.groundAt(num(x, 0), num(z, 0)), 0); },
    waves(opts = {}) {                       // a sheet of moving water
      const size = clamp(num(opts.size, 80), 4, 400), res = clamp(Math.round(num(opts.res, 28)), 4, 48), g = new THREE.PlaneGeometry(size, size, res, res).rotateX(-Math.PI / 2);
      const m = mesh('waves', [1, 1, 1], colour(opts.color ?? opts.colour, 0x2f6f9f), place(opts), null, 0, clamp(num(opts.opacity, 1), 0.05, 1), g);
      if (m.isMesh) { m.userData.noRange = true; m.userData.wave = { h: clamp(num(opts.h ?? opts.height, 0.4), 0, 10), speed: num(opts.speed, 1), len: clamp(num(opts.length, 6), 0.5, 100) }; S.waves.push(m); }
      return m;
    },
    fog(amount = 0.4, c) { const f = clamp(amount === true ? 0.4 : num(amount, 0)); S.fogAmount = f; S.fogColour = c != null ? new THREE.Color(colour(c, 0xffffff)) : null; S.scene.fog = f > 0 ? new THREE.Fog(S.fogColour || S.sky, 30 * (1 - f) ** 2, 25 + 200 * (1 - f) ** 2) : null; return api; },
    sun(opts = {}) { const o = Array.isArray(opts) ? { at: opts } : typeof opts === 'object' && opts ? opts : { power: opts }; if (o.at) S.sun.position.set(...pos3(o.at, [6, 10, 4])); if (o.color ?? o.colour) { S.sunColour = true; S.sun.color.setHex(colour(o.color ?? o.colour, 0xffffff)); } if (isNum(o.power)) S.sunPower = clamp(o.power, 0, 4); relight(); return S.sun; },
    light(opts = {}) {                       // a point light: at most four
      if (S.lights >= KIT_LIMITS.lights) { note(`only ${KIT_LIMITS.lights} lights: the rest were left out`); return BLANK(); }
      S.lights++; const l = new THREE.PointLight(colour(opts.color ?? opts.colour, 0xffe9a8), clamp(num(opts.power ?? opts.intensity, 1), 0, 10) * 30, clamp(num(opts.range ?? opts.r, 30), 1, 200)); l.position.set(...place(opts)); if (!opts.at && !opts.pos && opts.y == null) l.position.y = 4; S.scene.add(l); return l;
    },

    row(n, what, opts) { [n, what, opts] = layoutArgs(n, what, opts); const gap = num(opts.gap ?? opts.spacing, 3), ax = opts.axis === 'z' ? 2 : opts.axis === 'y' ? 1 : 0, c = pos3(opts.at); return each(n, what, (i, N) => { const p = c.slice(); p[ax] += (i - (N - 1) / 2) * gap; return p; }); },
    grid(nx, nz, what, opts) {
      let total = 0;                         // K.grid(7, make): seven things, in rows as square as they go
      if (typeof nz !== 'number') { opts = what; what = nz; total = clamp(Math.round(num(nx, 9)), 1, KIT_LIMITS.perCall); nx = Math.ceil(Math.sqrt(total)); nz = Math.ceil(total / nx); }
      [, what, opts] = layoutArgs(0, what, opts); nx = clamp(Math.round(nx), 1, 60); nz = clamp(Math.round(nz), 1, 60);
      const g = v3(opts.gap ?? opts.spacing, [3, 3, 3]), gx = g[0], gz = Array.isArray(opts.gap ?? opts.spacing) ? num((opts.gap ?? opts.spacing)[1], gx) : gx, c = pos3(opts.at), j = clamp(num(opts.jitter, 0), 0, 1);
      return each(total || nx * nz, what, i => [c[0] + (i % nx - (nx - 1) / 2) * gx + (S.rand() - 0.5) * j * gx, c[1], c[2] + (Math.floor(i / nx) - (nz - 1) / 2) * gz + (S.rand() - 0.5) * j * gz]);
    },
    ring(n, what, opts) { [n, what, opts] = layoutArgs(n, what, opts); const r = num(opts.r ?? opts.radius, 8), c = pos3(opts.at), face = opts.face; return each(n, what, (i, N) => { const a = i / N * TAU; return [c[0] + r * Math.cos(a), c[1], c[2] + r * Math.sin(a), face === 'in' ? Math.PI - a : face === 'out' ? -a : null]; }); },
    scatter(n, what, opts) {                 // at random over an area, the same every time for the same seed; { clear: 4 } keeps the middle free
      [n, what, opts] = layoutArgs(n, what, opts); const R = num(opts.area ?? opts.r ?? opts.radius, 20) / (opts.area != null ? 2 : 1), c = pos3(opts.at), clear = clamp(num(opts.clear ?? opts.inner, 0), 0, R * 0.95);
      const rnd = opts.seed != null ? mulberry32(Math.round(num(opts.seed, 1))) : S.rand;
      return each(n, what, () => { const a = rnd() * TAU, r = Math.sqrt(lerp((clear / R) ** 2, 1, rnd())) * R; return [c[0] + r * Math.cos(a), c[1], c[2] + r * Math.sin(a), opts.turn === false ? null : undefined]; });
    },
    along(points, n, what, opts) {           // evenly along a path, each turned the way the path goes
      if (!Array.isArray(points) || points.length < 2) return K.row(n, what, opts);
      [n, what, opts] = layoutArgs(n, what, opts); const curve = new THREE.CatmullRomCurve3(points.slice(0, 60).map(p => new THREE.Vector3(...pos3(p))), !!opts.closed), tan = new THREE.Vector3();
      return each(n, what, (i, N) => { const u = N > 1 ? i / (opts.closed ? N : N - 1) : 0.5, p = curve.getPointAt(u); curve.getTangentAt(u, tan); return [p.x, p.y, p.z, Math.atan2(-tan.z, tan.x)]; });
    },

    rand(a, b) { const r = S.rand(); return a === undefined ? r : Array.isArray(a) ? a[Math.floor(r * a.length)] : b === undefined ? r * num(a, 1) : lerp(num(a, 0), num(b, 1), r); },
    pick(list) { return Array.isArray(list) && list.length ? list[Math.floor(S.rand() * list.length)] : undefined; },
    seed(n) { S.rand = mulberry32(Math.round(num(n, 1))); return api; },
    noise, lerp: (a, b, k) => lerp(num(a, 0), num(b, 0), num(k, 0)), clamp: (v, a = 0, b = 1) => clamp(num(v, 0), Math.min(a, b), Math.max(a, b)), TAU, PI: Math.PI,
    mix(a, b, k) { return '#' + tmpC.setHex(colour(a, 0)).lerp(new THREE.Color(colour(b, 0xffffff)), clamp(num(k, 0.5))).getHexString(); },      // between two colours
    hsl(h, s = 0.7, l = 0.55) { return '#' + tmpC.setHSL((((num(h, 0) % 360) + 360) % 360) / 360, clamp(s), clamp(l)).getHexString(); },
    every(seconds, fn) { return timer(seconds, fn, true); }, after(seconds, fn) { return timer(seconds, fn, false); },
    speed(k) { S.timeScale = clamp(num(k, 1), 0, 20); return api; },             // 2 is twice as fast, 0 stands still
    update(fn) { if (typeof fn === 'function' && S.frames.length < 32) S.frames.push(fn); return api; },
    tween(target, to, seconds = 1, easing = 'inout', done) {
      if (!target || typeof to !== 'object' || !to) return { stop() {} };
      if (typeof easing === 'function') { done = easing; easing = 'inout'; }
      if (S.tweens.length >= KIT_LIMITS.tweens) S.tweens.shift();
      const tw = { target, keys: [], t: 0, dur: clamp(num(seconds, 1), 0.001, 600), ease: EASE[easing] || EASE.inout, done: typeof done === 'function' ? done : null, stop() { tw.dead = true; } };
      const is3 = target.isObject3D;
      for (const k in to) {
        const v = to[k];
        if (is3 && (k === 'at' || k === 'pos' || k === 'position')) { const p = pos3(v); ['x', 'y', 'z'].forEach((ax, i) => tw.keys.push({ get: () => target.position[ax], set: x => { target.position[ax] = x; }, to: p[i] })); }
        else if (is3 && (k === 'x' || k === 'y' || k === 'z') && isNum(v)) tw.keys.push({ get: () => target.position[k], set: x => { target.position[k] = x; }, to: v });
        else if (is3 && /^r[xyz]$/.test(k) && isNum(v)) tw.keys.push({ get: () => target.rotation[k[1]], set: x => { target.rotation[k[1]] = x; }, to: v * D2R });
        else if (is3 && (k === 'turn' || k === 'rot') && isNum(v)) tw.keys.push({ get: () => target.rotation.y, set: x => { target.rotation.y = x; }, to: v * D2R });
        else if (is3 && (k === 's' || k === 'scale' || k === 'size') && isNum(v)) tw.keys.push({ get: () => target.scale.x, set: x => { target.scale.setScalar(Math.max(1e-3, x)); }, to: v });
        else if (isNum(v) && isNum(target[k])) tw.keys.push({ get: () => target[k], set: x => { target[k] = x; }, to: v });
      }
      for (const k of tw.keys) k.from = k.get();
      S.tweens.push(tw); return tw;
    },
    /* games */
    get keys() { S.usesKeys = true; return input.keys; }, get pointer() { S.usesPointer = true; return pointer; }, get mouse() { S.usesPointer = true; return pointer; },
    onKey(name, fn) { S.usesKeys = true; if (typeof name === 'function') { fn = name; name = 'any'; } if (typeof fn === 'function') (S.keyFns[keyName(name)] = S.keyFns[keyName(name)] || []).push(fn); return api; },
    onClick(fn) { S.usesPointer = true; if (typeof fn === 'function' && S.clickFns.length < 16) S.clickFns.push(fn); return api; },
    hit(a, b, pad = 0) {                     // do two things touch? b may be a list: the first one touched is returned
      if (Array.isArray(b)) { for (const o of b) if (o && K.hit(a, o, pad)) return o; return null; }
      if (Array.isArray(a)) { for (const o of a) if (o && K.hit(o, b, pad)) return o; return null; }
      if ((a && a.isObject3D && (a.userData.removed || !a.visible)) || (b && b.isObject3D && (b.userData.removed || !b.visible))) return false;
      const A = ballOf(a, vA), B = ballOf(b, vB); if (A == null || B == null) return false;
      return vA.distanceTo(vB) < A + B + num(pad, 0) ? (b && b.isObject3D ? b : true) : false;
    },
    dist(a, b) { ballOf(a, vA); ballOf(b, vB); return vA.distanceTo(vB); },
    /* A short line of text for the page to show ("You win"). At most four a second get through. */
    say(text) { const now = performance.now(); if (S.live && now - (S.saidAt || 0) > 250) { S.saidAt = now; port.postMessage({ type: 'say', text: String(text).slice(0, 200) }); } return api; },
    define(name, fn) {                       // a named part, kept by the page and offered back later: K.define('fish', o => { ... })
      name = String(name || '').trim(); if (!/^[A-Za-z_][\w]{0,30}$/.test(name) || typeof fn !== 'function') { note('K.define needs a name and a function'); return api; }
      if (name in api) { note(`K.define: the name "${name}" is taken by the kit, so the part was not made. Use another name`); return api; }
      const src = Function.prototype.toString.call(fn);
      if (src.length <= 4000 && !/\[native code\]/.test(src)) S.defs[name] = src; else note(`the part "${name}" is too long to keep`);
      compiled[name] = fn; return api;
    },
    make(name, ...a) { return partOf(String(name))(...a); },
  };
  const timer = (seconds, fn, repeat) => {
    const h = { stop() { h.dead = true; } }; if (typeof seconds === 'function') [seconds, fn] = [fn, seconds];
    if (typeof fn !== 'function') return h;
    if (S.timers.length >= KIT_LIMITS.timers) { note(`only ${KIT_LIMITS.timers} timers: the rest were left out`); return h; }
    const s = clamp(num(seconds, 1), repeat ? 0.02 : 0, 36000); Object.assign(h, { fn, every: repeat ? s : 0, due: S.t + s, n: 0 }); S.timers.push(h); return h;
  };
  const keyName = n => { n = String(n).toLowerCase().replace(/^arrow/, '').replace(/^key/, ''); return n === ' ' || n === 'spacebar' ? 'space' : n === 'return' ? 'enter' : n; };
  /* where an object is and how big, as a ball: for K.hit and K.dist. An array or a point counts as a ball of size 0. */
  const box = new THREE.Box3();
  function ballOf(o, out) {
    if (!o) return null;
    if (!o.isObject3D) { const p = pos3(o); out.set(p[0], p[1], p[2]); return 0; }
    let b = o.userData.ball;
    if (!b) { o.updateWorldMatrix(true, true); box.setFromObject(o); if (box.isEmpty()) { o.getWorldPosition(out); return 0; } box.getBoundingSphere(sph); const sc = o.getWorldScale(vC), k = Math.max(sc.x, sc.y, sc.z) || 1;
      b = o.userData.ball = { c: o.worldToLocal(sph.center.clone()), r: sph.radius * 0.8 / k }; }
    o.updateWorldMatrix(true, false); out.copy(b.c); o.localToWorld(out); const sc = o.getWorldScale(vC); return b.r * Math.max(sc.x, sc.y, sc.z);
  }
  const ray = new THREE.Raycaster(), plane = new THREE.Plane(), ndc = new THREE.Vector2();
  const pointer = {
    get x() { return input.px; }, get y() { return input.py; }, get down() { return input.down; }, get clicked() { return input.clicked; },
    /* the spot under the pointer: on the ground, or on the upright sheet that faces the camera through a thing (or a point) */
    get ground() { ndc.set(input.px, input.py); ray.setFromCamera(ndc, S.camera); plane.set(vA.set(0, 1, 0), 0); return ray.ray.intersectPlane(plane, new THREE.Vector3()) || new THREE.Vector3(S.look.x, 0, S.look.z); },
    point(target) { ndc.set(input.px, input.py); ray.setFromCamera(ndc, S.camera); S.camera.getWorldDirection(fwd); const p = target && target.isObject3D ? target.getWorldPosition(vB) : vB.set(...pos3(target)); plane.setFromNormalAndCoplanarPoint(fwd, p); return ray.ray.intersectPlane(plane, new THREE.Vector3()) || p.clone(); },
  };

  /* Names a small model reaches for that mean something the kit has. */
  const ALIAS = { cube: 'box', block: 'box', wall: 'box', ball: 'sphere', orb: 'sphere', dome: 'sphere', circle: 'sphere', pillar: 'cylinder', column: 'cylinder', pole: 'cylinder', disc: 'cylinder', disk: 'cylinder',
    spike: 'cone', donut: 'torus', hoop: 'torus', pill: 'capsule', floor: 'ground', slab: 'plane', pipe: 'tube', path: 'tube', shape: 'extrude', label: 'text', word: 'text',
    building: 'tower', skyscraper: 'tower', hut: 'house', cabin: 'house', cottage: 'house', home: 'house', ship: 'boat', sailboat: 'boat', human: 'person', man: 'person', woman: 'person', figure: 'person', player: 'person', npc: 'person',
    dog: 'animal', cat: 'animal', cow: 'animal', sheep: 'animal', horse: 'animal', pig: 'animal', deer: 'animal', creature: 'animal', boulder: 'rock', stone: 'rock', hill: 'mountain', peak: 'mountain', gate: 'arch', streetlight: 'lamp', lantern: 'lamp',
    desk: 'table', seat: 'chair', stool: 'chair', bench: 'table', water: 'waves', castle: 'tower', fort: 'tower', church: 'tower', skyscrapers: 'tower',
    dragon: 'animal', dinosaur: 'animal', monster: 'animal', wolf: 'animal', fox: 'animal', bear: 'animal', lion: 'animal', tiger: 'animal', rabbit: 'animal', elephant: 'animal', goat: 'animal',
    truck: 'car', bus: 'car', van: 'car', taxi: 'car', vehicle: 'car', canoe: 'boat', raft: 'boat', yacht: 'boat', kid: 'person', child: 'person', girl: 'person', boy: 'person', robot: 'person', villager: 'person', character: 'person', sea: 'waves', ocean: 'waves', camera: 'cam', random: 'rand', rnd: 'rand', background: 'sky', setSky: 'sky', spawn: 'make', create: 'make', component: 'define',
    onUpdate: 'update', onFrame: 'update', loop: 'update', animate: 'update', interval: 'every', setInterval: 'every', timeout: 'after', setTimeout: 'after', delay: 'after', collide: 'hit', collides: 'hit', touching: 'hit', overlap: 'hit', distance: 'dist',
    circleOf: 'ring', line: 'row', random_scatter: 'scatter', spread: 'scatter', pointLight: 'light', heightmap: 'terrain', hills: 'terrain', wavefield: 'waves', waveField: 'waves', keyboard: 'keys', key: 'keys', input: 'keys' };
  const editDist = (a, b) => { const d = Array.from({ length: a.length + 1 }, (_, i) => [i]); for (let j = 1; j <= b.length; j++) d[0][j] = j;
    for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) { d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)); if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1); }      // two letters swapped count once
    return d[a.length][b.length]; };
  /* A part by name: one defined in this code, one from the library the page sent, else nothing. */
  function partOf(name) {
    if (!compiled[name] && typeof lib[name] === 'string') {
      try { const f = new Function('K', 'THREE', '__g', '__w', 'with(__w){return (' + guardLoops(lib[name]) + '\n)}')(K, THREE, guard, WITH); if (typeof f === 'function') compiled[name] = f; } catch (e) { note(`the part "${name}" does not compile: ${errText(e)}`); lib[name] = null; }
    }
    const f = compiled[name]; if (!f) return null;
    return (...a) => {
      S.used.add(name);
      const saved = S.scope, mine = S.scope = []; let out;
      const o = a.find(x => x && typeof x === 'object' && !Array.isArray(x) && !x.isObject3D) || {};
      try { out = f(...(a.length ? a : [{}])); } finally { S.scope = saved; }
      if (Array.isArray(out)) out = K.group(out); else if (!out || !out.isObject3D) out = mine.length === 1 ? mine[0] : mine.length ? K.group(mine) : BLANK();
      if (out.userData && !out.userData.made) out.userData.made = name;      // for K.find('fish')
      if (saved && !saved.includes(out) && out.parent === S.scene) saved.push(out);
      /* at, size and rot work on every part, also when its own code does not read them */
      if ((o.at ?? o.pos ?? o.position) != null && out.position.lengthSq() === 0) out.position.set(...pos3(o.at ?? o.pos ?? o.position));
      const s = o.size ?? o.s ?? o.scale; if (s != null && out.scale.x === 1 && out.scale.y === 1 && !/\b(size|scale)\b|\bs\b/.test(lib[name] || S.defs[name] || '')) out.scale.set(...v3(s, [1, 1, 1]));
      if ((o.rot ?? o.rotation) != null && out.rotation.y === 0 && isNum(o.rot ?? o.rotation)) out.rotation.y = (o.rot ?? o.rotation) * D2R;
      return out;
    };
  }
  kitNames = Object.keys(Object.getOwnPropertyDescriptors(api));
  K = new Proxy(api, {
    get(target, name) {
      if (typeof name !== 'string' || name in target) return target[name];
      if (name === 'then' || name === 'toJSON') return undefined;
      const part = partOf(name); if (part) return part;
      const low = name.toLowerCase().replace(/^(add|make|create|new|draw)(?=[a-z])/, '');
      const hit = ALIAS[name] || ALIAS[low] || kitNames.find(k => k.toLowerCase() === low) || (compiled[low] || lib[low] ? low : null);
      if (hit) return target[hit] ?? partOf(hit);
      const plural = low.endsWith('s') ? low.slice(0, -1) : null;
      const near = name.length > 3 ? [...kitNames, ...Object.keys(lib)].find(k => k.length > 3 && editDist(k.toLowerCase(), plural || low) <= (low.length > 6 ? 2 : 1)) : null;
      if (near) return target[near] ?? partOf(near);
      /* "pinetree", "palmTree", "oakTree", "redCar": the longest thing the kit makes whose name is inside the word */
      const inside = [...Object.keys(COMP), ...Object.keys(lib)].filter(k => k.length >= 3 && k !== 'blob' && low.includes(k.toLowerCase())).sort((a, b) => b.length - a.length)[0];
      if (inside) return target[inside] ?? partOf(inside);
      note(`K.${name.slice(0, 30)} is not in the kit: a plain blob stands in`);
      return (...a) => COMP.blob(...a.filter(x => x && typeof x === 'object' && !Array.isArray(x) && !x.isObject3D && typeof x !== 'function'));
    },
    set(target, name, value) { if (name === 'state') target.state = value; else if (typeof name === 'string' && !(name in target)) { if (typeof value === 'function' && /^(update|tick|loop|onUpdate|onFrame)$/.test(name)) target.update(value); else S.state[name] = value; } return true; },
  });
  /* What "with" looks names up in: the kit's own names and the parts, nothing else, so a real typo is still an error.
     A name the code assigns without declaring it ("score = 0") becomes the code's own from then on. */
  WITH = new Proxy({}, {
    has: (_, name) => typeof name === 'string' && name !== 'K' && name !== 'THREE' && name !== '__g' && name !== '__w' && (name in S.shadow || name in api || !!compiled[name] || typeof lib[name] === 'string'),
    get: (_, name) => name === Symbol.unscopables ? undefined : typeof name === 'string' && name in S.shadow ? S.shadow[name] : K[name],
    set: (_, name, value) => { S.shadow[name] = value; return true; },
  });
  /* Model code that drives itself with requestAnimationFrame still runs: the callbacks are called on each tick. */
  G.requestAnimationFrame = fn => { if (S && typeof fn === 'function' && S.raf.length < 8 && !S.raf.includes(fn)) S.raf.push(fn); return 1; };
  G.cancelAnimationFrame = () => { if (S) S.raf.length = 0; };
  /* setInterval and setTimeout in model code are the kit's timers: they end with the scene, run on the scene's clock
     and report their errors like every other call. The browser's own would go on running inside the next scene. */
  G.setInterval = (fn, ms) => S ? timer((Number(ms) || 0) / 1000, fn, true) : { stop() {} };
  G.setTimeout = (fn, ms) => S ? timer((Number(ms) || 0) / 1000, fn, false) : { stop() {} };
  G.clearInterval = G.clearTimeout = h => { if (h && typeof h.stop === 'function') h.stop(); };

  /* ---- calling into model code: every call is timed for the loop guard, and its errors are kept short ---- */
  function call(fn, ...a) {
    callStart = performance.now(); guardN = 0;
    try { return fn(...a); }
    catch (e) { const text = errText(e, runCode); if (S.errors.length < 4 && !S.errors.includes(text)) { S.errors.push(text); if (S.live) port.postMessage({ type: 'error', text }); } S.failed = true; return undefined; }
  }

  function dispose(s) {
    if (!s) return;
    s.own.forEach(x => x.dispose()); if (s.ground) s.ground.geometry.dispose();
    s.scene.traverse(m => { if (m.isInstancedMesh) m.dispose(); });
  }
  const a0 = { level: 0, bass: 0, mid: 0, treble: 0, beat: 0, hue: 0, beatNow: false, beatCount: 0, spectrum: null };

  /* Run new scene code. On any error the scene that was showing stays. */
  function run(msg) {
    const old = S, oldCompiled = compiled, oldLib = lib, oldCode = runCode, t0 = performance.now();
    const code = String(msg.code || '').slice(0, 60000);
    const c = compile(code);
    if (c.error) return { ok: false, error: errText(c.error) };
    lib = {}; for (const k in msg.lib || {}) if (typeof msg.lib[k] === 'string') lib[k] = msg.lib[k];
    compiled = {}; runCode = code; paletteAt = 0;
    S = fresh(num(msg.seed, 1)); relight(); input.clicked = false;
    let upd;
    callStart = performance.now(); guardN = 0;
    try {
      upd = c.fn(K, THREE, guard, WITH);
      if (typeof upd === 'function' && !S.raf.includes(upd)) S.frames.unshift(upd);      // a loop that already asked for frames itself is not run twice
      else if (upd && typeof upd === 'object' && typeof upd.update === 'function') S.frames.unshift(upd.update);
      if (!S.ground && S.groundKind === 'none' && !S.groundSet) { /* no ground asked for: none is drawn */ }
      if (!S.rig && !S.manual) cam.orbit();
      /* two trial frames, so an error in the update function is found now and can go back to the model */
      for (const dt of [0, 1 / 30]) { step(dt, dt, a0, true); if (S.failed) throw new Error(S.errors[0] || 'the update function failed'); }
      let shapes = 0; S.scene.traverse(m => { if (m.isMesh && !m.userData.ground) shapes++; });
      if (!shapes && !S.ground) throw new Error('the code ran but made nothing to see: call K.box, K.tree and so on');
    } catch (e) {
      const text = S.failed && S.errors.length ? S.errors[0] : errText(e, code);
      dispose(S); S = old; compiled = oldCompiled; lib = oldLib; runCode = oldCode;
      return { ok: false, error: text };
    }
    dispose(old);
    S.t = 0; S.clock = 0; S.tLast = null; S.live = true; S.errors.length = 0;
    return { ok: true, notes: S.notes.slice(), info: { shapes: S.meshes, triangles: Math.round(S.triangles), ms: Math.round(performance.now() - t0) }, defs: { ...S.defs }, used: [...S.used].filter(n => typeof lib[n] === 'string' || S.defs[n]),
      keys: S.usesKeys, pointer: S.usesPointer };
  }

  /* One step of the scene: model code first, then what the kit keeps moving, then the camera and the depth range. */
  function step(t, dt, a, trial) {
    S.t = t; S.dt = dt; S.inUpdate = true;
    if (!trial) {
      for (const h of S.timers) { let n = 0; while (!h.dead && t >= h.due && n++ < 4) { call(h.fn, h.n++); if (h.every) h.due = Math.max(h.due + h.every, t - h.every * 4); else h.dead = true; } }
      if (S.timers.some(h => h.dead)) S.timers = S.timers.filter(h => !h.dead);
      for (const tw of S.tweens) { if (tw.dead) continue; tw.t += dt; const k = clamp(tw.t / tw.dur), e = tw.ease(k); for (const key of tw.keys) key.set(lerp(key.from, key.to, e)); if (k >= 1) { tw.dead = true; if (tw.done) call(tw.done); } }
      if (S.tweens.some(x => x.dead)) S.tweens = S.tweens.filter(x => !x.dead);
      if (S.raf.length) { const fns = S.raf; S.raf = []; for (const f of fns) call(f, t * 1000); }
    }
    for (const f of S.frames) call(f, t, dt, a);
    S.inUpdate = false;
    runAnims(t, dt);
    for (const m of S.waves) { if (m.userData.removed) continue; const w = m.userData.wave, p = m.geometry.attributes.position; for (let i = 0; i < p.count; i++) { const x = p.getX(i), z = p.getZ(i); p.setY(i, w.h * (Math.sin(x / w.len * TAU * 0.5 + t * w.speed) * 0.6 + Math.sin(z / w.len * TAU * 0.37 + t * w.speed * 1.3 + x * 0.05) * 0.4)); } p.needsUpdate = true; if ((S.nth & 3) === 0) m.geometry.computeVertexNormals(); }
    const camera = S.camera;
    if (S.rig) { try { S.rig(t, dt); } catch (e) { S.rig = null; } }
    const floor = num(S.groundAt(camera.position.x, camera.position.z), 0) + 0.5;
    if (S.groundKind !== 'none' && camera.position.y < floor) camera.position.y = floor;
    if (![camera.position.x, camera.position.y, camera.position.z].every(Number.isFinite)) camera.position.set(0, 5, 18);
    if (S.shakeLeft > 0) { const k = S.shake * S.shakeLeft / S.shakeFor; camera.position.x += k * noise(t * 31, 1); camera.position.y += k * noise(t * 29, 7); S.shakeLeft -= dt; }
    if (!S.manual || S.lookSet) camera.lookAt(S.look);
    S.lookDist = camera.position.distanceTo(S.look);
    S.scene.updateMatrixWorld();
    for (const o of S.billboards || []) o.quaternion.copy(camera.quaternion);
    range(dt);
    S.nth++;
  }

  /* The depth range, as in world.js: near sits just in front of the nearest thing in view but never closer than a
     third of the typical distance; far sits just behind the farthest. Near drops at once and rises slowly.
     The same walk over the scene keeps the limits for shapes that were added with raw THREE. */
  const dists = new Float32Array(KIT_LIMITS.meshes + 64);
  function range(dt) {
    const camera = S.camera, cp = camera.position; camera.getWorldDirection(fwd);
    let zn = Infinity, zf = 0, seen = 0, count = 0, tri = 0; const bills = [];
    S.scene.traverseVisible(m => {
      if (m.userData.billboard) bills.push(m);
      if (!m.isMesh) return;
      count++; tri += triCount(m.geometry) * (m.isInstancedMesh ? m.count : 1);
      if (count > KIT_LIMITS.meshes + 60 || tri > KIT_LIMITS.triangles * 1.2) { m.visible = false; note('the scene is over its limits: some shapes were hidden'); return; }
      if (m.userData.noRange) return;
      let r;
      if (m.isInstancedMesh) { vA.setFromMatrixPosition(m.matrixWorld); r = (m.userData.r || 1) * m.matrixWorld.getMaxScaleOnAxis(); }
      else { const g = m.geometry; if (!g.boundingSphere) g.computeBoundingSphere(); sph.copy(g.boundingSphere).applyMatrix4(m.matrixWorld); vA.copy(sph.center); r = sph.radius; }
      if (!(r > 0) || !Number.isFinite(r)) return;
      const dx = vA.x - cp.x, dy = vA.y - cp.y, dz = vA.z - cp.z, d = dx * fwd.x + dy * fwd.y + dz * fwd.z;
      if (!Number.isFinite(d)) return;                // a shape at a position that is not a number
      if (d + r < 0.3) return;
      const side = Math.sqrt(Math.max(0, dx * dx + dy * dy + dz * dz - d * d));
      if (side - r > Math.max(d, 0.3) * tanH * 1.15 + 0.5) return;
      /* a ball is a loose fit for a long thin shape: the reach along the view is cut to what the shape can have */
      const reach = Math.min(r, r * 0.85 + 0.2);
      if (d + reach > zf) zf = d + reach;
      const zo = Math.max(0.1, d - reach); if (zo < zn) zn = zo;
      if (seen < dists.length) dists[seen++] = Math.max(zo, d);
    });
    S.billboards = bills;
    const beta = Math.asin(clamp(-fwd.y, -1, 1)) + VFOV, groundZ = h => h > 0.05 && beta > 0.03 ? h / Math.sin(beta) * Math.cos(VFOV) : Infinity;
    if (S.groundKind !== 'none') zn = Math.min(zn, groundZ(cp.y - num(S.groundAt(cp.x, cp.z), 0) - (S.groundKind === 'flat' || S.groundKind === 'water' ? 0 : 1.2)));
    if (!Number.isFinite(zn)) zn = 2;
    let typical = zn; if (seen) { const part = dists.subarray(0, seen); part.sort(); typical = part[seen >> 1]; }
    const D = S.lookDist || 18;
    const nearTo = clamp(Math.max(zn * 0.9, typical * 0.3), 0.25, 80), farTo = clamp(Math.max(zf * 1.05, nearTo * 6, S.groundKind !== 'none' ? Math.min(70, D * 3) : 0), nearTo + 2, 250);
    if (S.first) { S.near = nearTo; S.far = farTo; S.first = false; }
    else { S.near = nearTo < S.near ? nearTo : ease(S.near, nearTo, 1.5, dt); S.far = farTo > S.far ? farTo : ease(S.far, farTo, 1.5, dt); }
    if (!Number.isFinite(S.near) || !Number.isFinite(S.far) || !(S.far > S.near)) { S.near = 1; S.far = 60; S.first = true; }
  }

  function draw() {
    depthMat.uniforms.uNear.value = S.near; depthMat.uniforms.uFar.value = S.far;
    const scene = S.scene, camera = S.camera;
    const pass = (x, depth) => {
      if (!two) { renderer.setViewport(x, 0, W, H); renderer.setScissor(x, 0, W, H); renderer.setScissorTest(true); }
      scene.overrideMaterial = depth ? depthMat : null; scene.background = depth ? black : S.sky;
      const fog = scene.fog; if (depth) scene.fog = null;
      renderer.render(scene, camera); scene.fog = fog;
    };
    if (two) { pass(0, false); const colour = grab(); pass(0, true); const depth = grab(); return { colour, depth }; }
    pass(0, false); pass(W, true); return { bitmap: grab() };
  }
  const grab = () => canvas.transferToImageBitmap ? canvas.transferToImageBitmap() : createImageBitmap(canvas);

  let busy = false;
  async function tick(msg) {
    if (!S || !S.live || busy) { port.postMessage({ type: 'frame', id: msg.id, skipped: true }); return; }
    busy = true;
    try {
      const t0 = performance.now(), tAbs = num(msg.t, 0);
      if (S.tLast == null) S.tLast = tAbs;
      const dt = clamp(tAbs - S.tLast, 0, 0.1) * S.timeScale; S.tLast = tAbs; S.clock += dt; const t = S.clock;
      const a = msg.audio || {}, was = audio.beatCount;
      for (const k of ['level', 'bass', 'mid', 'treble', 'beat', 'hue']) audio[k] = num(a[k], 0);
      audio.beatCount = num(a.beatCount, 0); audio.beatNow = audio.beatCount !== was && audio.beat > 0; audio.spectrum = Array.isArray(a.spectrum) ? a.spectrum : null;
      const inp = msg.input || {};
      input.px = clamp(num(inp.x, 0), -1, 1); input.py = clamp(num(inp.y, 0), -1, 1); input.down = !!inp.down; input.clicked = false;
      const ks = inp.keys || {}, kk = input.keys;
      kk.left = !!(ks.left || ks.a); kk.right = !!(ks.right || ks.d); kk.up = !!(ks.up || ks.w); kk.down = !!(ks.down || ks.s); kk.space = !!ks.space; kk.enter = !!ks.enter;
      kk.x = (kk.right ? 1 : 0) - (kk.left ? 1 : 0); kk.y = (kk.up ? 1 : 0) - (kk.down ? 1 : 0); kk.w = !!ks.w; kk.a = !!ks.a; kk.s = !!ks.s; kk.d = !!ks.d;
      S.inUpdate = true;
      for (const ev of Array.isArray(inp.events) ? inp.events.slice(0, 16) : []) {
        if (ev && ev.type === 'key') { const n = keyName(ev.name); for (const f of [...(S.keyFns[n] || []), ...(S.keyFns.any || []), ...(n === 'a' ? S.keyFns.left || [] : n === 'd' ? S.keyFns.right || [] : n === 'w' ? S.keyFns.up || [] : n === 's' ? S.keyFns.down || [] : [])]) call(f, n); }
        else if (ev && ev.type === 'click') { input.clicked = true; for (const f of S.clickFns) call(f, pointer); }
      }
      step(t, dt, audio, false);
      const t1 = performance.now(), out = draw(), t2 = performance.now();
      const pics = two ? [await out.colour, await out.depth] : [await out.bitmap];
      const reply = { type: 'frame', id: msg.id, t, near: S.near, far: S.far, shapes: S.meshes, ms: { update: t1 - t0, draw: t2 - t1, grab: performance.now() - t2 } };
      if (two) { reply.colour = pics[0]; reply.depth = pics[1]; } else reply.bitmap = pics[0];
      port.postMessage(reply, pics);
    } catch (e) { port.postMessage({ type: 'frame', id: msg.id, skipped: true, error: errText(e) }); }
    busy = false;
  }

  port.onmessage = e => {
    const m = e.data || {};
    if (m.type === 'tick') tick(m);
    else if (m.type === 'run') { let r; try { r = run(m); } catch (err) { r = { ok: false, error: errText(err) }; } port.postMessage({ type: 'ran', id: m.id, ...r }); }
    else if (m.type === 'ping') port.postMessage({ type: 'pong', id: m.id });
  };
  const gl = renderer.getContext(), dbg = gl.getExtension('WEBGL_debug_renderer_info');
  port.postMessage({ type: 'ready', mode: two ? 'two' : 'sbs', worker: typeof document === 'undefined', gl: dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)).slice(0, 120) : '', names: kitNames });
}
