// The scene agent: a request in plain words goes to a language model, and a new scene comes back.
// The model answers in one of two ways. JSON mode: a small JSON description (see normalizeSpec in world.js); this file
// pulls the JSON out of whatever the model said, repairs the usual small mistakes, and hands it on. Code mode: a few
// lines of JavaScript that call the scene kit (scene_kit.js), for scenes with movement, rules or a small game.
// Model code never runs in this page: it is handed, as text, to the sandbox (world.setCode, scene_host.js), which
// also does the syntax check. This file only cuts the code out of the answer and sends an error back for one retry.
// The model is reached the way OpenAI's chat completions are: POST <base>/chat/completions. Ollama, llama.cpp,
// LM Studio and NVIDIA NIM all speak that. The address "demo" answers from a few keywords with no model at all.
//   const agent = createAgent({ normalize: normalizeSpec, builtins: BUILTIN_SPECS });
//   const r = await agent.ask({ text, spec, base, model, key, maxTokens });   // { spec, notes, raw, stats }; throws an Error in plain words
//   with code:  createAgent({ normalize, builtins, run: (code, o) => world.setCode(code, o), library })
//               agent.ask({ ..., code: world.code, mode: 'auto' | 'json' | 'code' })   // { kind: 'code', code, caption, name, parts, ... } or { kind: 'json', spec, ... }
// Tested with a stand-in endpoint only, not with a real language model.
import { BUILTIN_CODE, DEMO_CODE } from './scene_code_examples.js';

/* Short on purpose: a model of about 2 billion parameters has to follow it. The format is given once, then two tiny
   examples. The scene so far is sent as data in the user message, never as the model's own earlier words. */
export const SYSTEM_PROMPT = `You edit a small 3D scene made of simple shapes. Answer with one JSON object and nothing else.

Format:
{"name":"short name","caption":"one sentence that describes the picture","sky":"#rrggbb","ground":{"color":"#rrggbb","kind":"flat|hills|water|none"},"fog":0,"camera":{"path":"orbit|dolly|fly|still","height":5,"distance":18,"speed":1},"objects":[{"shape":"box|sphere|cylinder|cone|torus|plane|capsule","color":"#rrggbb","pos":[x,y,z],"size":[width,height,depth],"rot":[x,y,z],"repeat":{"count":8,"layout":"row|grid|ring|scatter","spacing":3,"radius":8,"jitter":0.5,"seed":1},"anim":{"kind":"spin|bob|orbit|sway|pulse|drift","speed":1,"amount":1},"group":[objects placed relative to this one]}]}

Rules:
- Metres. y is up. The ground is y 0. Keep things within 20 of the centre.
- "pos" is the bottom centre of a shape: y 0 stands on the ground. In "group", pos starts at the parent's bottom centre.
- Use "repeat" for many alike. At most 14 objects: a few big shapes read better than many small ones. Only "objects" is required.
- Be brief: write the JSON on one line and leave out every field you do not need (no "rot", "anim", "repeat" or "fog" unless they matter).
- Indoors: leave out the front wall and use camera path "dolly".
- You get the scene as it is now and a request. Return the whole new scene, also the parts that stay.

Example 1
Scene now: {"objects":[]}
Request: a tree on a hill
{"name":"tree","caption":"a lone tree on a green hill","sky":"#bfe0f5","ground":{"color":"#5f9a4a","kind":"hills"},"objects":[{"shape":"cylinder","color":"#6b4a2f","pos":[0,0,0],"size":[0.6,3,0.6],"group":[{"shape":"sphere","color":"#3f8f4a","pos":[0,2.5,0],"size":[4,3.5,4]}]}]}

Example 2
Scene now: {"name":"tree","caption":"a lone tree on a green hill","sky":"#bfe0f5","ground":{"color":"#5f9a4a","kind":"hills"},"objects":[{"shape":"cylinder","color":"#6b4a2f","pos":[0,0,0],"size":[0.6,3,0.6],"group":[{"shape":"sphere","color":"#3f8f4a","pos":[0,2.5,0],"size":[4,3.5,4]}]}]}
Request: make it a forest at night
{"name":"forest","caption":"a dark forest at night under the moon","sky":"#0b1026","ground":{"color":"#2f4a2c","kind":"hills"},"fog":0.3,"objects":[{"shape":"cylinder","color":"#6b4a2f","pos":[0,0,0],"size":[0.6,3,0.6],"repeat":{"count":30,"layout":"scatter","radius":16,"jitter":0.6},"group":[{"shape":"sphere","color":"#2f6b3f","pos":[0,2.5,0],"size":[4,3.5,4]}]},{"shape":"sphere","color":"#f5f3d7","pos":[-12,18,-30],"size":4}]}`;

const sleep = ms => new Promise(r => setTimeout(r, ms));
const plain = (msg, extra) => Object.assign(new Error(msg), extra || {});

/* ---- pulling a scene out of a model's answer ----
   Models wrap JSON in code fences, think out loud first, leave a comma before a closing bracket, use single quotes,
   or put the scene inside another key. All of that is repaired. An answer that stops in the middle is not: half a
   scene is refused, and the scene on screen stays. */
function outermost(s) {
  const start = s.search(/[{[]/);
  if (start < 0) return null;
  let depth = 0, quote = '', esc = false;
  for (let i = start; i < s.length; i++) {
    const ch = s[i];
    if (quote) { if (esc) esc = false; else if (ch === '\\') esc = true; else if (ch === quote) quote = ''; continue; }
    if (ch === '"' || ch === "'") quote = ch;
    else if (ch === '{' || ch === '[') depth++;
    else if (ch === '}' || ch === ']') { depth--; if (depth === 0) return { text: s.slice(start, i + 1), whole: true }; }
  }
  return { text: s.slice(start), whole: false };
}
function repair(s) {
  /* Strings are taken out first (and single quotes turned into double ones), so the fixes below cannot touch
     words inside a caption. Comments go. Then the strings are put back. */
  const strs = []; let out = '', quote = '', esc = false, cur = '';
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (quote) {
      if (esc) { esc = false; if (ch === "'") cur = cur.slice(0, -1); cur += ch; continue; }       // \' is not JSON
      if (ch === '\\') { esc = true; cur += ch; continue; }
      if (ch === quote) { quote = ''; strs.push('"' + cur + '"'); out += '\u0001' + (strs.length - 1) + '\u0001'; continue; }
      cur += ch === '"' ? '\\"' : ch === '\n' ? '\\n' : ch === '\t' ? ' ' : ch; continue;
    }
    if (ch === '"' || ch === "'") { quote = ch; cur = ''; continue; }
    if (ch === '/' && s[i + 1] === '/') { while (i < s.length && s[i] !== '\n') i++; continue; }
    if (ch === '/' && s[i + 1] === '*') { const e = s.indexOf('*/', i + 2); i = e < 0 ? s.length : e + 1; continue; }
    out += ch;
  }
  return out.replace(/,(\s*[}\]])/g, '$1')                                       // a comma before a closing bracket
    .replace(/([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)/g, '$1"$2"$3')            // keys without quotes
    .replace(/\bTrue\b/g, 'true').replace(/\bFalse\b/g, 'false').replace(/\bNone\b/g, 'null')
    .replace(/([\[,:]\s*)\+(\d)/g, '$1$2').replace(/([\[,:]\s*-?)\.(\d)/g, '$10.$2')       // +3 and .5
    .replace(/\u0001(\d+)\u0001/g, (m, i) => strs[Number(i)]);
}
const hasShapes = a => Array.isArray(a) && a.some(o => o && typeof o === 'object' && !Array.isArray(o));
export function extractSpec(answer) {
  let s = String(answer == null ? '' : answer);
  s = s.replace(/<think>[\s\S]*?<\/think>/gi, ' ').replace(/<\|channel>[\s\S]*?<channel\|>/g, ' ').replace(/<\/?think>/gi, ' ');
  s = s.replace(/<turn\|>|<eos>|<\|im_end\|>|<\|eot_id\|>|<\/s>/g, ' ');
  const fence = /```[a-zA-Z0-9]*\s*([\s\S]*?)```/.exec(s);
  if (fence && /[{[]/.test(fence[1])) s = fence[1]; else s = s.replace(/```[a-zA-Z0-9]*/g, ' ');
  if (!s.trim()) throw plain('The model answered with nothing.');
  const got = outermost(s);
  if (!got) throw plain('The answer has no JSON in it.');
  if (!got.whole) throw plain('The answer stops in the middle, so the scene in it is not whole.', { cut: true });
  let v;
  try { v = JSON.parse(got.text); } catch (e1) {
    try { v = JSON.parse(repair(got.text)); } catch (e2) { throw plain('The answer is not valid JSON (' + String(e2.message).slice(0, 90) + ').'); }
  }
  /* Where the scene is: the object itself, a bare list of objects, or one level down under any key. */
  if (Array.isArray(v)) v = { objects: v };
  if (v && typeof v === 'object' && !Array.isArray(v.objects)) {
    const inner = Object.values(v).find(x => x && typeof x === 'object' && !Array.isArray(x) && Array.isArray(x.objects));
    const list = Object.entries(v).find(([k, x]) => hasShapes(x) && x.some(o => o && (o.shape || o.type || o.pos || o.size)));
    if (inner) v = inner; else if (list) v = { ...v, objects: list[1] };
  }
  if (!v || typeof v !== 'object') throw plain('The answer is not a scene: it has to be a JSON object.');
  if (!Array.isArray(v.objects)) throw plain('The answer has no "objects" list.');
  if (!hasShapes(v.objects)) throw plain('The "objects" list is empty.');
  return v;
}

/* ---- things said that need no model: "go to beach", "bookmark two", "next", "undo", "save as harbour" ---- */
const NUMBERS = { one: 1, two: 2, to: 2, too: 2, three: 3, four: 4, for: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9,
  first: 1, second: 2, third: 3, fourth: 4, fifth: 5, sixth: 6, seventh: 7, eighth: 8, ninth: 9 };
const key = z => String(z).toLowerCase().replace(/[^a-z0-9]/g, '');
/* names: the bookmarks in the order the page lists them, each { names: [...] }. Returns the index, -1 for no such name, -2 for a number past the end. */
function findBookmark(said, names, numbersToo) {
  const w = said.trim().toLowerCase();
  if (numbersToo) { const n = /^\d$/.test(w) ? Number(w) : Object.hasOwn(NUMBERS, w) ? NUMBERS[w] : 0; if (n) return n <= names.length ? n - 1 : -2; }
  const k = key(w.replace(/^the\s+/, ''));
  if (!k) return -1;
  let i = names.findIndex(b => b.names.some(n => key(n) === k));
  if (i < 0 && k.length >= 3) i = names.findIndex(b => b.names.some(n => key(n).startsWith(k) || key(n).endsWith(k) || k.endsWith(key(n))));
  return i;
}
export function localCommand(said, names) {
  const t = String(said).toLowerCase().replace(/[.!?,]+/g, ' ').replace(/\s+/g, ' ').trim().replace(/^please /, '').replace(/ please$/, '');
  if (/^(undo|undo that|undo it|go back|revert|revert that|take that back)$/.test(t)) return { type: 'undo' };
  if (/^next( scene| bookmark| one)?$/.test(t)) return { type: 'step', by: 1 };
  if (/^(previous|prev)( scene| bookmark| one)?$/.test(t)) return { type: 'step', by: -1 };
  let m = /^save(?: (?:this|it|that|the scene|scene))?(?: as)?(?: (.+))?$/.exec(t);
  if (m) return { type: 'save', name: (m[1] || '').trim() };
  m = /^(?:bookmark|scene|preset|number)(?: number)? (\S+)$/.exec(t);
  if (m) { const i = findBookmark(m[1], names, true); return i >= 0 ? { type: 'goto', index: i } : { type: 'missing', what: m[1] }; }
  m = /^(?:go to|goto|go back to|switch to|show me|show|load|open|take me to|jump to)(?: the)?(?: (?:bookmark|scene|preset|number))?(?: number)? (.+?)(?: scene| bookmark)?$/.exec(t);
  if (m) { const i = findBookmark(m[1], names, true); return i >= 0 ? { type: 'goto', index: i } : i === -2 ? { type: 'missing', what: m[1] } : null; }      // no bookmark of that name: let the model have it
  return null;
}

/* ---- the demo: no model, a few keywords. For trying the whole path offline. ---- */
const DEMO_SCENES = [[/\b(city|town|skyline|skyscrapers?|downtown|street)\b/, 'city'], [/\b(beach|island|seaside|shore|coast|tropical)\b/, 'beach'],
  [/\b(forest|woods|woodland|jungle|pines?)\b/, 'forest'], [/\b(desert|canyon|mesa|dunes?)\b/, 'canyon'], [/\b(space|station|orbit|planet|stars)\b/, 'station'],
  [/\b(reef|underwater|coral|aquarium|sea ?bed|ocean)\b/, 'reef'], [/\b(room|lounge|indoors?|interior|sofa|house)\b/, 'room']];
const TINTS = { red: '#d23b3b', blue: '#3f6ea8', green: '#3f8f4a', yellow: '#e8c93b', purple: '#7a3fa0', pink: '#e88ab8', orange: '#e8873b', white: '#f2f2f2', golden: '#d9a441', gold: '#d9a441' };
export const DEMO_WORDS = 'city, beach, forest, desert, space, reef, room; and more, fewer, bigger, smaller, taller, shorter, faster, slower, night, day, sunset, fog, clear, snow, or a colour';
const mix = (a, b, k) => '#' + [1, 3, 5].map(i => Math.round(parseInt(a.slice(i, i + 2), 16) * (1 - k) + parseInt(b.slice(i, i + 2), 16) * k).toString(16).padStart(2, '0')).join('');
export function demoAnswer(text, spec, builtins) {
  const t = ' ' + String(text).toLowerCase() + ' ';
  let hits = 0, s;
  const scene = DEMO_SCENES.find(([re]) => re.test(t));
  if (scene && builtins[scene[1]]) { s = JSON.parse(JSON.stringify(builtins[scene[1]])); hits++; } else s = JSON.parse(JSON.stringify(spec || { objects: [] }));
  const each = (list, f) => (list || []).forEach(o => { f(o); each(o.group, f); });
  const size3 = o => { o.size = typeof o.size === 'number' ? [o.size, o.size, o.size] : (o.size || [1, 1, 1]).slice(); return o.size; };
  const r2 = v => Math.round(v * 100) / 100, has = re => re.test(t) && ++hits;
  const scale = (kx, ky) => each(s.objects, o => { if (o.shape === 'plane') return; const z = size3(o); o.size = [r2(z[0] * kx), r2(z[1] * ky), r2(z[2] * kx)]; if (o.pos) o.pos = [o.pos[0], r2(o.pos[1] * ky), o.pos[2]]; });
  const counts = k => (s.objects || []).forEach(o => {
    if (o.repeat) o.repeat.count = Math.max(1, Math.round(o.repeat.count * k));
    else if (k > 1 && o.shape !== 'plane' && size3(o)[0] < 8) o.repeat = { count: 3, layout: 'scatter', radius: 4, jitter: 0.5 };
  });
  const caption = (add, drop) => { let c = s.caption || s.name || 'a scene'; if (drop) c = c.replace(drop, ''); if (add && !c.includes(add)) c += ', ' + add; s.caption = c.replace(/\s+,/g, ',').replace(/,\s*,/g, ',').trim(); };
  if (has(/\b(more|add|many|denser|crowded)\b/)) counts(1.6);
  if (has(/\b(fewer|less|sparser?|remove some|empty)\b/)) counts(0.6);
  if (has(/\b(bigger|larger|huge|giant)\b/)) scale(1.3, 1.3);
  if (has(/\b(smaller|tiny|little)\b/)) scale(0.75, 0.75);
  if (has(/\b(taller|higher)\b/)) scale(1, 1.5);
  if (has(/\b(shorter|lower)\b/)) scale(1, 0.67);
  s.camera = s.camera || {};
  if (has(/\bfaster\b/)) s.camera.speed = r2(Math.min(5, (s.camera.speed ?? 1) * 1.6));
  if (has(/\bslower\b/)) s.camera.speed = r2((s.camera.speed ?? 1) * 0.6);
  if (has(/\b(night|midnight|dark|moonlit)\b/)) { s.sky = '#0b1026'; caption('at night', /,? ?(at dusk|at sunset|at golden hour|in the morning|in daylight)/); }
  else if (has(/\b(sunset|dusk|evening)\b/)) { s.sky = '#f6b26b'; caption('at sunset', /,? ?(at night|at dusk|in the morning|in daylight)/); }
  else if (has(/\b(day|daytime|daylight|noon|sunny|morning)\b/)) { s.sky = '#9ec7e8'; caption('in daylight', /,? ?(at night|at dusk|at sunset)/); }
  if (has(/\b(fog|foggy|mist|misty|haze|hazy)\b/)) { s.fog = 0.6; caption('thick fog'); }
  else if (has(/\b(clear|no fog)\b/)) { s.fog = 0; caption('', /,? ?thick fog/); }
  if (has(/\b(snow|snowy|winter|frozen)\b/)) { s.ground = { ...(s.ground || {}), color: '#f2f5f7' }; if (s.ground.kind === 'none') s.ground.kind = 'flat'; caption('covered in snow'); }
  for (const w in TINTS) if (has(new RegExp('\\b' + w + '\\b'))) { each(s.objects, o => { o.color = mix(/^#[0-9a-f]{6}$/i.test(o.color || '') ? o.color : '#888888', TINTS[w], 0.6); }); caption('in ' + w); }
  if (!hits) throw plain('The demo has no model behind it and only knows these words: ' + DEMO_WORDS + '.');
  return JSON.stringify(s);
}

/* ---- code mode ----
   The prompt is a one-screen list of what the kit has, not its source, and two tiny examples. The kit has more than
   the list names (extrude, along, terrain, waves, light, pyramid, dist, onClick...): the list is what a small model
   needs most, and a name it guesses is matched to the nearest one the kit has.
   Edits: the model gets the code as it is and returns the whole new code. A scene is 8 to 20 short lines, so a whole
   answer costs about as much as the JSON answers do, and nothing has to be merged. A patch form exists ("// add" on
   line 1, then only new lines; see applyAdd) but the prompt only offers it when createAgent is given patch: true:
   whether a 2 to 5 billion parameter model picks the right form reliably has not been measured. */
export const CODE_PROMPT = `You write a small 3D scene as JavaScript that calls the kit K. Answer with code only: no fences, no explanation.
Line 1 is a comment that describes the picture. Metres, y is up, the ground is y 0, "at" is the bottom centre.
To move things, end with: return (t, dt, a) => { ... }  It runs every frame. t, dt: seconds. a: the sound, a.bass a.beat from 0 to 1.

On K, as in K.box({size: [2, 1, 2], color: 'red', at: [0, 0, 3]}):
shapes: box sphere cylinder cone capsule torus plane text tube
things: tree palm house tower bridge car boat person animal rock cloud mountain arch fence lamp table chair
world: sky(color) ground('grass') ground('water') ground('hills') fog(0.3)
many: row grid ring scatter, as in K.ring(8, i => K.tree(), {r: 9}). The list takes the object calls too.
object: o.x o.y o.z o.at(x,y,z) o.size(s) o.turn(deg) o.color(c) o.glow(k) o.hide() o.remove()
motion, said once: o.spin() o.bob() o.sway() o.pulse() o.orbit(radius)
camera: cam.orbit({r,h}) cam.still({at,look}) cam.follow(o) cam.fly(points) cam.shake()
time: every(seconds, fn) after(seconds, fn) tween(o, {y: 5}, seconds) speed(k)
maths: rand(a,b) pick(list) noise(x) clamp(v,a,b) mix(color1,color2,k)
input: keys.x keys.y (arrows, -1 to 1) keys.space pointer.x pointer.y pointer.down onKey('space', fn) hit(a, b) score(n)
colours: 'red' 'sand' 'night' '#rrggbb'. K.THREE is three.js.
new part: K.define('name', o => K.group(a, b)), then K.name({...}){PARTS}{PATCH}

You get the code as it is now and a request. Return the whole new code, also the lines that stay.

Example 1
Request: palms on a beach at sunset
// palm trees on a sandy beach at sunset
K.sky('sunset'); K.ground('sand');
K.scatter(12, i => K.palm({h: 4 + K.rand(2)}), {area: 30}).sway();
K.sphere({size: 6, color: 'sun', glow: 1, at: [0, 6, -30]});
K.cam.orbit({r: 22, h: 5});

Example 2
Request: a ball I move with the arrow keys, a point when it touches the cube
// a red ball chases a spinning gold cube on a green field
K.ground('grass');
const ball = K.sphere({size: 1.5, color: 'red'});
const cube = K.box({size: 1.5, color: 'gold', at: [5, 0, 0]}).spin();
let points = 0; K.score(0);
K.cam.still({at: [0, 14, 16]});
return (t, dt) => {
  ball.x += K.keys.x * 8 * dt; ball.z -= K.keys.y * 8 * dt;
  if (K.hit(ball, cube)) { K.score(++points); cube.at(K.rand(-8, 8), 0, K.rand(-8, 8)); }
};`;
const PATCH_LINES = `
If the request only adds things, you may instead answer with "// add" on line 1 and then only the new lines. Use K.update((t, dt, a) => { ... }) for their motion.`;
/* The prompt as sent. parts: "fish({color,size}) bird({color})", names and options only. */
export function codePrompt({ parts = '', patch = false } = {}) {
  return CODE_PROMPT.replace('{PARTS}', parts ? '\nparts: ' + parts : '').replace('{PATCH}', patch ? PATCH_LINES : '');
}

/* Auto: JSON for "a scene of X" when a description will do; code when the request is about movement, rules, a game,
   a reaction, or says when or if. A scene that is code stays code for every edit: JSON cannot hold its logic.
   pickMode(text, { code, spec }): code is the code on screen ('' for none), spec the description on screen. */
const DYNAMIC = /\b(games?|play|playable|scores?|points?|win|lose|catch|chase|chases|avoid|avoids|flee|follow|follows|when|whenever|if|until|every time|each time|react|reacts|respond|responds|click|tap|press|keys?|arrows?|keyboard|pointer|mouse|touch|moves?|moving|walk|walks|walking|runs?|running|drive|drives|driving|fly|flies|flying|swim|swims|swimming|jump|jumps|bounce|bounces|bouncing|fall|falls|falling|rise|rises|rising|grow|grows|growing|shrink|shrinks|chang(?:e|es|ing) (?:over|with)|cycle|cycles|day and night|pulse|pulses|pulsing|beat|beats|music|sound|dance|dances|dancing|random(?:ly)?|spawn|spawns|shoot|race|timer|count|counts|counter|logic|rules?|code|script|animate|animated|animation|simulate|simulation|explode|launch|launches|collide|collides|controls?|steer|interactive|faster|slower|speed)\b/i;
const FRESH = /^\s*(?:please\s+)?(?:(?:make|turn|change)\s+(?:this|it|the scene)\s+(?:into|to)\s+|show(?: me)?\s+|give me\s+|create\s+|build\s+|draw\s+|paint\s+|i want\s+)?(?:a|an|the)?\s*(?:new\s+)?(?:scene|picture|view|world|landscape)\s+(?:of|with|showing)\b/i;
/* With a scene from a description on screen, code would start again from its caption and lose what was built. So an
   edit of such a scene goes to code only for words that a description cannot hold: a game, input, a rule. */
const STRONG = /\b(games?|play|playable|scores?|win|lose|catch|chase|chases|avoid|avoids|flee|flees|when|whenever|every time|each time|react|reacts|respond|responds|click|clicks|tap|press|keys|arrows|arrow keys?|keyboard|pointer|mouse|interactive|controls?|steer|shoot|race|timer|simulate|simulation|collide|collides|spawn|spawns|(?:to|with|on) the (?:music|beat|sound|bass))\b/i;
export function pickMode(text, { code = '', spec = null } = {}) {
  const t = String(text || '');
  if (code) return FRESH.test(t) && !DYNAMIC.test(t) ? 'json' : 'code';
  const built = !!(spec && Array.isArray(spec.objects) && spec.objects.length);
  return (built && !FRESH.test(t) ? STRONG : DYNAMIC).test(t) ? 'code' : 'json';
}

/* Scanning code text without running it: where the top-level "return" is, and which names it declares. Strings,
   template text and comments are skipped. Only used to put added lines in the right place; nothing here runs code. */
function scanTop(code) {
  const s = String(code); let depth = 0, lastReturn = -1; const names = new Set();
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === '"' || ch === "'" || ch === '`') { const q = ch; for (i++; i < s.length && s[i] !== q; i++) { if (s[i] === '\\') i++; else if (q !== '`' && s[i] === '\n') break; } continue; }
    if (ch === '/' && s[i + 1] === '/') { while (i < s.length && s[i] !== '\n') i++; continue; }
    if (ch === '/' && s[i + 1] === '*') { const e = s.indexOf('*/', i + 2); i = e < 0 ? s.length : e + 1; continue; }
    if (ch === '(' || ch === '[' || ch === '{') depth++; else if (ch === ')' || ch === ']' || ch === '}') depth--;
    else if (depth === 0 && /[a-z]/.test(ch) && !/[\w$.]/.test(s[i - 1] || ' ')) {
      const m = /^(return\b|(?:const|let|var)\s+([A-Za-z_$][\w$]*))/.exec(s.slice(i, i + 80));
      if (m) { if (m[2]) names.add(m[2]); else lastReturn = i; i += m[0].length - 1; }
    }
  }
  return { lastReturn, names };
}
/* Put lines before the code's final top-level "return", or at the end when it has none. */
export function insertBeforeReturn(code, lines) {
  const s = String(code).replace(/\s+$/, ''), at = scanTop(s).lastReturn, add = String(lines).trim();
  return at < 0 ? s + '\n' + add : s.slice(0, at).replace(/[ \t]+$/, '') + add + '\n' + s.slice(at);
}
/* The patch form: "// add" and new lines. It is only taken as a patch when it cannot be a whole scene in disguise:
   no sky, ground or camera of its own, no top-level return, no name the code on screen already declares. */
export function applyAdd(current, added) {
  const body = String(added).replace(/^\s*\/\/\s*add\b[^\n]*\n?/i, '').trim(), a = scanTop(body), c = scanTop(current);
  if (!body || !String(current).trim() || a.lastReturn >= 0 || /\bK\.(sky|ground|terrain)\s*\(|\bK\.cam\.(orbit|still|fly|dolly|top)\s*\(/.test(body) || [...a.names].some(n => c.names.has(n))) return null;
  return insertBeforeReturn(current, body);
}

/* ---- pulling code out of a model's answer ----
   Models wrap code in fences, think out loud first, say "Here is the code:", add a closing sentence, or write an
   import line. All of that is cut away. What is left is not run or checked here: the sandbox does that. */
const CODE_LINE = /^\s*(\/\/|\/\*|K\b|const\b|let\b|var\b|function\b|return\b|for\b|if\b|while\b|\(|\}|\{|[A-Za-z_$][\w$.]*\s*(\(|=|\+\+|--|\.)|import\b|export\b)/;
export function extractCode(answer) {
  let s = String(answer == null ? '' : answer);
  s = s.replace(/<think>[\s\S]*?<\/think>/gi, ' ').replace(/<\|channel>[\s\S]*?<channel\|>/g, ' ').replace(/<\/?think>/gi, ' ');
  s = s.replace(/<turn\|>|<eos>|<\|im_end\|>|<\|eot_id\|>|<\/s>/g, ' ');
  const fences = [...s.matchAll(/```[a-zA-Z0-9]*[ \t]*\n?([\s\S]*?)```/g)].map(m => m[1]).filter(x => x.trim());
  if (fences.length) s = fences.sort((a, b) => b.length - a.length)[0];
  else if (/```/.test(s)) s = s.slice(s.indexOf('```')).replace(/```[a-zA-Z0-9]*/g, '');          // a fence that was never closed
  let lines = s.replace(/\r/g, '').split('\n');
  if (!fences.length) {
    while (lines.length && !CODE_LINE.test(lines[0])) lines.shift();                              // "Here is the code:"
    while (lines.length && (!lines[lines.length - 1].trim() || (!CODE_LINE.test(lines[lines.length - 1]) && !/[;{}()\[\],]\s*$/.test(lines[lines.length - 1])))) lines.pop();     // "Let me know if..."
  }
  lines = lines.filter(l => !/^\s*import\s[^(]*from\s*['"]|^\s*import\s*['"]/.test(l));
  const code = lines.join('\n').replace(/^\s*\n/, '').replace(/\s+$/, '');
  if (!code.trim()) throw plain(String(answer || '').trim() ? 'The answer has no code in it.' : 'The model answered with nothing.');
  if (!/[(=]/.test(code)) throw plain('The answer has no code in it.');
  const first = /^\s*\/\/\s*(.+)$/.exec(code.split('\n')[0]) || /^\s*\/\*\s*([^*\n]+?)\s*\*\//.exec(code);
  const add = /^\s*\/\/\s*add\b/i.test(code);
  return { code, caption: first && !add ? first[1].replace(/^(caption|scene|picture)\s*:\s*/i, '').trim().slice(0, 300) : '', add };
}

/* ---- parts: named components that are kept and offered back ----
   A part is the source text of a function of one options object, written against the kit. The page keeps parts in
   the browser; a later prompt lists them by name and options only ("fish({color,size})"), so the model calls them
   instead of writing them again. The text is only ever run in the sandbox. */
export function partSignature(name, src) {
  const m = /^\s*(?:async\s+)?(?:function\s*[\w$]*\s*)?\(?\s*(\{[^}]*\}|[A-Za-z_$][\w$]*)?/.exec(String(src)) || [];
  let keys = [];
  if (m[1] && m[1][0] === '{') keys = m[1].slice(1, -1).split(',').map(k => k.split(/[=:]/)[0].trim()).filter(k => /^[\w$]+$/.test(k));
  else if (m[1]) keys = [...new Set([...String(src).matchAll(new RegExp('\\b' + m[1].replace(/\$/g, '\\$') + '\\.([A-Za-z_]\\w*)', 'g'))].map(x => x[1]))];
  return `${name}(${keys.length ? '{' + keys.slice(0, 4).join(',') + '}' : ''})`;
}
const PART_NAME = /^[A-Za-z_]\w{0,30}$/, PART_MAX = { own: 48, chars: 4000 };
/* load() returns what was kept ({ name: source }), save(map) keeps it. starter: parts that are always there. */
export function createLibrary({ load = () => ({}), save = () => true, starter = {} } = {}) {
  const clean = v => { const out = {}; if (v && typeof v === 'object' && !Array.isArray(v)) for (const k of Object.keys(v)) if (PART_NAME.test(k) && typeof v[k] === 'string' && v[k].trim() && v[k].length <= PART_MAX.chars) out[k] = v[k]; return out; };
  let own = clean(load());
  for (const k of Object.keys(own)) if (k in starter) delete own[k];        // a starter's name stays the starter's
  const lib = {
    skipped: [],                           // names the last add() did not keep, because a starter part has them
    all: () => ({ ...own, ...starter }),
    own: () => ({ ...own }),
    /* newest own parts first, then the starters */
    list: () => [...Object.keys(own).reverse().map(name => ({ name, own: true, sig: partSignature(name, own[name]) })), ...Object.keys(starter).filter(n => !(n in own)).map(name => ({ name, own: false, sig: partSignature(name, starter[name]) }))],
    /* a person's or the model's own parts with their options, the starters by name only: they all take { color, size or h, at } */
    promptLine: (max = 30) => lib.list().slice(0, max).map(p => p.own ? p.sig : p.name).join(' '),
    /* Keep parts a scene defined. Returns the names that are new or changed. */
    add(defs) {
      const d = clean(defs), changed = []; lib.skipped = [];
      for (const k of Object.keys(d)) { if (k in starter) { if (starter[k] !== d[k]) lib.skipped.push(k); continue; } if (own[k] === d[k]) continue; delete own[k]; own[k] = d[k]; changed.push(k); }
      const names = Object.keys(own); while (names.length > PART_MAX.own) delete own[names.shift()];
      if (changed.length) save({ ...own });
      return changed;
    },
    remove(name) { if (!(name in own)) return false; delete own[name]; save({ ...own }); return true; },
    /* the sources a scene needs to travel: the parts it used, as text */
    pick(names) { const out = {}, all = lib.all(); for (const n of names || []) if (typeof all[n] === 'string') out[n] = all[n]; return out; },
  };
  return lib;
}

/* ---- bookmarks, export and import: a scene is a spec or code ----
   A code scene travels as one JSON object: {"name", "caption", "code", "parts": {name: source}}. A spec travels as
   before. Import takes either, and also bare code. Nothing is run here. */
export const isCodeScene = v => !!v && typeof v === 'object' && typeof v.code === 'string' && v.code.trim() !== '';
export function codeScene({ code, name = '', caption = '', parts = {} }) {
  const p = {}; for (const k of Object.keys(parts || {})) if (PART_NAME.test(k) && typeof parts[k] === 'string' && parts[k].length <= PART_MAX.chars) p[k] = parts[k];
  const first = /^\s*\/\/\s*(.+)$/.exec(String(code).split('\n')[0]);
  const cap = String(caption || (first ? first[1] : '') || name || 'a scene').slice(0, 300);
  return { name: String(name || cap).replace(/\s+/g, ' ').trim().slice(0, 40) || 'scene', caption: cap, code: String(code), ...(Object.keys(p).length ? { parts: p } : {}) };
}
export function exportScene(value) { return isCodeScene(value) ? JSON.stringify(codeScene(value), null, 1) : JSON.stringify(value); }
/* Returns { kind: 'code', scene: { name, caption, code, parts } } or { kind: 'json', value } (value goes to normalize). Throws in plain words. */
export function importScene(text) {
  const s = String(text == null ? '' : text).trim();
  if (!s) throw plain('There is no text to import.');
  if (/^[{[]/.test(s)) {
    let v = null; try { v = JSON.parse(s); } catch (e) { /* a spec with small mistakes, or code that starts with a bracket */ }
    if (isCodeScene(v)) { if (v.code.length > 60000) throw plain('The code is too long.'); return { kind: 'code', scene: codeScene(v) }; }
    try { return { kind: 'json', value: extractSpec(s) }; } catch (e) { if (v || !/\bK\.|=>|\bconst\b/.test(s)) throw e; }
  }
  const got = extractCode(s);
  return { kind: 'code', scene: codeScene({ code: got.code, caption: got.caption }) };
}

/* ---- the demo in code mode: no model, a few keywords ---- */
export const DEMO_CODE_WORDS = DEMO_CODE.words;
export function demoCode(text, code) {
  const t = ' ' + String(text).toLowerCase() + ' ';
  const scene = DEMO_CODE.scenes.find(([re]) => re.test(t)), adds = DEMO_CODE.adds.filter(([re]) => re.test(t)).map(a => a[1]);
  let out = scene && !(code && adds.length && !/\b(game|village|aquarium)\b/.test(t)) ? BUILTIN_CODE[scene[1]].code : code || '';
  if (!scene && !adds.length) throw plain('The demo has no model behind it. In code mode it only knows these words: ' + DEMO_CODE.words + '.');
  if (!out) out = "// a green field under a blue sky\nK.sky('day'); K.ground('grass');\nK.cam.orbit({r: 24, h: 6});";
  for (const line of adds) if (!out.includes(line)) out = insertBeforeReturn(out, line);
  return out;
}

/* ---- asking the model ---- */
const TIMEOUT_MS = 120000;
const BUSY_WAIT_MS = 30000;          // how long a "busy" or "still loading" answer is asked again before it is reported
/* The scene as it is sent to the model, without the fields that hold their default (world.js puts the same values
   back), so a small model has less to read and less to write back. */
export function compactSpec(spec) {
  const s = JSON.parse(JSON.stringify(spec || { objects: [] }));
  if (s.fog === 0) delete s.fog;
  const c = s.camera;
  if (c && typeof c === 'object') {
    if (c.path === 'orbit') delete c.path; if (c.height === 5) delete c.height; if (c.distance === 18) delete c.distance; if (c.speed === 1) delete c.speed;
    if (!Object.keys(c).length) delete s.camera;
  }
  const each = list => { if (Array.isArray(list)) for (const o of list) { if (!o || typeof o !== 'object') continue;
    if (Array.isArray(o.pos) && o.pos.length === 3 && o.pos.every(v => v === 0)) delete o.pos;
    if (o.anim && o.anim.speed === 1) delete o.anim.speed;
    each(o.group); } };
  each(s.objects);
  return s;
}
/* A rough count of tokens: JSON with numbers and colours comes to about 2.4 characters a token. Not exact. */
export const roughTokens = text => Math.ceil(String(text).length / 2.4);
const SMALL_CONTEXT = 3500;           // above this, a model run with a 4096-token context loses the start of the prompt
const CODE_CONTEXT = 7500;            // above this, code to edit and its answer do not fit a context of 8192 tokens either
export function createAgent({ normalize, builtins = {}, run = null, library = null, patch = false }) {
  let running = null, models = {};
  async function post(base, key, body, signal) {
    const headers = { 'Content-Type': 'application/json' }; if (key) headers.Authorization = 'Bearer ' + key;      // a key never goes into an address
    let r;
    try { r = await fetch(base + '/chat/completions', { method: 'POST', headers, body: JSON.stringify(body), signal, cache: 'no-store', credentials: 'omit', referrerPolicy: 'no-referrer' }); }
    catch (e) { if (e.name === 'AbortError') throw e; throw plain(`No answer from ${base}. Is the language model running, and does it take requests from this page?`, { net: true }); }
    let j = null, text = '';
    try { text = await r.text(); j = JSON.parse(text); } catch (e) { /* not JSON: handled below */ }
    if (!r.ok) {
      const said = j && (typeof j.error === 'string' ? j.error : j.error && j.error.message || j.message || j.detail) || '';
      const code = j && j.error && typeof j.error === 'object' ? String(j.error.code || '') : '';
      const why = r.status === 401 || r.status === 403 ? 'it refused the key or the token' : r.status === 404 ? 'nothing is there (an address usually ends in /v1), or it does not know the model'
        : code === 'loading' ? 'it is still loading' : code === 'load_failed' ? 'it did not load' : r.status === 429 || r.status === 503 ? 'it is busy' : r.status === 413 ? 'the request was too long for it' : 'it reported an error';
      throw plain(`The language model did not answer: ${why} (HTTP ${r.status}${said ? ': ' + String(said).slice(0, 160) : ''}).`, { status: r.status, code });
    }
    if (!j) throw plain('The language model answered with something that is not JSON. Is the address an OpenAI-style one, ending in /v1?');
    return j;
  }
  async function firstModel(base, key, signal) {
    if (models[base]) return models[base];
    try {
      const r = await fetch(base + '/models', { headers: key ? { Authorization: 'Bearer ' + key } : {}, signal, cache: 'no-store', credentials: 'omit', referrerPolicy: 'no-referrer' });
      const j = await r.json(), id = j && j.data && j.data[0] && j.data[0].id;
      if (id) return (models[base] = id);
    } catch (e) { if (e.name === 'AbortError') throw e; }
    throw plain('Type the model name: the address did not list its models.');
  }
  /* One call. Thinking is asked off in the three ways servers know (Ollama: think and reasoning_effort; llama.cpp and
     vLLM: chat_template_kwargs), and JSON output is asked for. A server that refuses fields it does not know gets the
     same request again without them. */
  /* Busy (429) or still loading: ask again every second for a while. The model server answers one request at a time,
     and a request this page gave up on can still be running there for a moment. */
  async function chat(target, messages, maxTokens, signal, json = true) {
    for (const t0 = performance.now(); ;) {
      try { return await chatOnce(target, messages, maxTokens, signal, json); }
      catch (e) {
        if (!(e.status === 429 || (e.status === 503 && e.code === 'loading')) || performance.now() - t0 > BUSY_WAIT_MS) throw e;
        await sleep(1000); if (signal.aborted) throw plain('', { name: 'AbortError' });
      }
    }
  }
  async function chatOnce(target, messages, maxTokens, signal, json) {
    const body = { model: target.model, messages, temperature: 0.2, max_tokens: maxTokens, stream: false };
    const extras = { think: false, reasoning_effort: 'none', chat_template_kwargs: { enable_thinking: false } };
    if (json) extras.response_format = { type: 'json_object' };                  // not for code: the answer is JavaScript
    let j;
    if (target.plain) j = await post(target.base, target.key, body, signal);
    else try { j = await post(target.base, target.key, { ...body, ...extras }, signal); }
      catch (e) { if (e.status !== 400 && e.status !== 422) throw e; target.plain = true; j = await post(target.base, target.key, body, signal); }
    const ch = j.choices && j.choices[0] || {}, msg = ch.message || {};
    let content = typeof msg.content === 'string' ? msg.content : Array.isArray(msg.content) ? msg.content.map(p => p && p.text || '').join('') : '';
    if (!content.trim() && (msg.reasoning_content || msg.reasoning)) throw plain('The model used all its tokens thinking and gave no answer. Switch its thinking off, or raise the longest answer.', { raw: String(msg.reasoning_content || msg.reasoning) });
    return { content, cut: ch.finish_reason === 'length', usage: j.usage || {}, timing: j.timing || j.timings || null, model: j.model || target.model };
  }

  /* Code mode. The answer's code goes to run() (the sandbox), which says whether it compiled and ran. A failure goes
     back to the model once, with the error. Whatever fails, the scene on screen stays: the sandbox keeps the old one. */
  async function askCode({ text, spec, code, base, model, key, maxTokens, serverCap }, ctl, stats, out) {
    if (typeof run !== 'function') throw plain('Scenes as code are not set up on this page.');
    const parts = library ? library.all() : {};
    const gone = () => { if (ctl.signal.aborted) throw plain('', { name: 'AbortError' }); };
    const tryRun = async (src, caption) => {
      let r;
      /* run() only throws when the sandbox itself cannot start. That is not the model's fault: say so once, no retry. */
      try { r = await run(src, { parts, name: nameOf(caption || text), caption: caption || text }); }
      catch (e) { gone(); throw plain('The scene sandbox did not start: ' + String(e && e.message || e).slice(0, 240), { final: true }); }
      gone();
      if (r && r.superseded) throw plain('', { name: 'AbortError' });
      return r || { ok: false, error: 'The sandbox gave no answer.' };
    };
    const finish = (src, caption, r) => {
      const kept = library && r.defs ? library.add(r.defs) : [];
      const used = [...new Set([...(r.used || []), ...Object.keys(r.defs || {})])];
      return { kind: 'code', code: src, caption: caption || text, name: nameOf(caption || text), notes: [...(r.notes || []), ...kept.map(n => `kept the part "${n}"`), ...(library && r.defs ? library.skipped : []).map(n => `"${n}" is a built-in part: the new one is used in this scene only`)], info: r.info || {}, keys: !!r.keys, pointer: !!r.pointer,
        parts: library ? library.pick(used) : { ...(r.defs || {}) } };
    };
    if (base === 'demo') {
      await sleep(250); gone();
      stats.model = 'demo'; stats.tries = 1;
      out.raw = demoCode(text, code);
      const got = extractCode(out.raw), r = await tryRun(got.code, got.caption);
      if (!r.ok) throw plain('The demo scene did not run: ' + r.error, { raw: out.raw });
      return finish(got.code, got.caption, r);
    }
    const target = { base, key, model: model || await firstModel(base, key, ctl.signal) };
    stats.model = target.model;
    const system = codePrompt({ parts: library ? library.promptLine() : '', patch });
    /* No code yet: the model gets the caption, and the description itself when it is short, to build the same picture. */
    const desc = !code && spec && Array.isArray(spec.objects) && spec.objects.length ? JSON.stringify(compactSpec(spec)) : '';
    const now = code ? 'Code now:\n' + code : 'Code now: none' + (spec && spec.caption ? '. The picture shows: ' + spec.caption : '') + (desc && desc.length <= 3000 ? '\nThe scene now, as a description (keep what it shows): ' + desc : '');
    const messages = [{ role: 'system', content: system }, { role: 'user', content: now + '\n\nRequest: ' + text }];
    /* What the model needs room for: the prompt, and an answer about as long as the code. Counted as for JSON, which
       is on the high side for code. Far too long is refused before asking; a little too long is said when it fails. */
    const need = roughTokens(system + now + text) + Math.max(300, roughTokens(code));
    if (need > CODE_CONTEXT) throw plain(`This scene's code is too long for the model to edit: about ${Math.round(need / 100) * 100} tokens to read and write. Start a new scene, or change the code by hand (Export, edit, Import).`, { final: true });
    const big = need > SMALL_CONTEXT ? ` This scene is big for a small model's memory: about ${Math.round(need / 100) * 100} tokens to read and write. The model needs a context of 8192 tokens (Ollama often runs with 4096).` : '';
    for (let attempt = 1; attempt <= 2; attempt++) {
      const a = await chat(target, messages, maxTokens, ctl.signal, false);
      out.raw = a.content; stats.tries = attempt; stats.model = a.model;
      stats.prompt_tokens += a.usage.prompt_tokens || 0; stats.output_tokens += a.usage.completion_tokens || 0;
      if (a.timing && a.timing.tokens_per_s) stats.tokens_per_s = a.timing.tokens_per_s;
      let why, sent = out.raw;
      try {
        if (a.cut) throw plain(`The answer was cut off at ${maxTokens} tokens, so the code in it is not whole. Ask for something simpler, or ` + (serverCap ? 'start the model server with a larger --llm-max-tokens.' : 'raise the longest answer.') + big, { raw: out.raw, final: true });
        /* A model that answers with a JSON scene after all: that is a scene too. */
        if (/^\s*(```(json)?\s*)?\{\s*"/.test(out.raw)) { try { const n = normalize(extractSpec(out.raw)); if (n.spec.objects.length) return { kind: 'json', spec: n.spec, notes: n.notes }; } catch (e) { /* not a spec: go on as code */ } }
        const got = extractCode(out.raw);
        let src = got.code;
        if (got.add) { const merged = code ? applyAdd(code, got.code) : null; src = merged || got.code.replace(/^\s*\/\/\s*add\b[^\n]*\n?/i, ''); }
        sent = src;
        const r = await tryRun(src, got.add ? '' : got.caption);
        if (r.ok) return finish(src, got.add ? (spec && spec.caption) || '' : got.caption, r);
        why = r.error;
      } catch (e) { if (e.name === 'AbortError' || e.final) throw e; why = e.message; }
      if (attempt === 2) throw plain('The code from the model did not run: ' + why + ' It was the second try.' + big, { raw: out.raw });
      messages.push({ role: 'assistant', content: sent.length > 1500 ? sent.slice(0, 1500) + ' …' : sent }, { role: 'user', content: 'That code failed: ' + why + ' Answer again with the whole corrected code and nothing else.' });
    }
  }
  const nameOf = caption => String(caption || 'scene').replace(/[^\w\s'-]/g, ' ').replace(/^\s*(a|an|the)\s+/i, '').trim().split(/\s+/).slice(0, 3).join(' ').slice(0, 40) || 'scene';

  /* text: the request; spec: the scene now (normalised); code: the scene's code when it is a code scene, else '';
     mode: 'json' (the default, as before), 'code', or 'auto' (see pickMode).
     Returns { kind: 'json', spec, notes, raw, stats } or { kind: 'code', code, caption, name, parts, notes, info, raw, stats }.
     A code scene is already showing when this returns: running it is how it was checked.
     A newer ask() ends an older one: the older promise rejects with name "AbortError". */
  async function ask({ text, spec, code = '', mode = 'json', base, model = '', key = '', maxTokens = 2000, serverCap = false }) {
    if (running) running.abort();
    const ctl = running = new AbortController(), t0 = performance.now();
    const timer = setTimeout(() => { ctl.timedOut = true; ctl.abort(); }, TIMEOUT_MS);
    const stats = { seconds: 0, tries: 0, prompt_tokens: 0, output_tokens: 0, tokens_per_s: 0, model: model || '', mode: 'json' };
    let raw = '';
    const done = () => { stats.seconds = (performance.now() - t0) / 1000; clearTimeout(timer); if (running === ctl) running = null; };
    const rate = () => { if (!stats.tokens_per_s && stats.output_tokens && stats.seconds > 0) stats.tokens_per_s = stats.output_tokens / stats.seconds; };
    try {
      let useCode = mode === 'code' || (mode === 'auto' && typeof run === 'function' && pickMode(text, { code, spec }) === 'code');
      /* The demo in auto: words the code demo does not know go to the JSON demo, when there is no code scene to lose. */
      if (useCode && mode === 'auto' && base === 'demo' && !code) { try { demoCode(text, code); } catch (e) { useCode = false; } }
      if (useCode) {
        stats.mode = 'code';
        const out = { raw: '' };
        let r;
        try { r = await askCode({ text, spec, code, base, model, key, maxTokens, serverCap }, ctl, stats, out); } finally { raw = out.raw; }
        if (r.kind === 'json') stats.mode = 'json';
        done(); rate();
        return { ...r, raw, stats };
      }
      let value;
      if (base === 'demo') {
        await sleep(250); if (ctl.signal.aborted) throw plain('', { name: 'AbortError' });
        stats.model = 'demo'; stats.tries = 1;
        raw = demoAnswer(text, spec, builtins); value = extractSpec(raw);
      } else {
        const target = { base, key, model: model || await firstModel(base, key, ctl.signal) };
        stats.model = target.model;
        const scene = JSON.stringify(compactSpec(spec));
        const messages = [{ role: 'system', content: SYSTEM_PROMPT }, { role: 'user', content: 'Scene now: ' + scene + '\n\nRequest: ' + text }];
        /* What the model needs room for: the prompt, and an answer about as long as the scene. Said only when it fails. */
        const need = roughTokens(SYSTEM_PROMPT + scene + text) + Math.max(300, roughTokens(scene));
        const big = need > SMALL_CONTEXT ? ` This scene is big for a small model's memory: about ${Math.round(need / 100) * 100} tokens to read and write. The model needs a context of 8192 tokens (Ollama often runs with 4096).` : '';
        for (let attempt = 1; attempt <= 2 && !value; attempt++) {
          const a = await chat(target, messages, maxTokens, ctl.signal);
          raw = a.content; stats.tries = attempt; stats.model = a.model;
          stats.prompt_tokens += a.usage.prompt_tokens || 0; stats.output_tokens += a.usage.completion_tokens || 0;
          if (a.timing && a.timing.tokens_per_s) stats.tokens_per_s = a.timing.tokens_per_s;
          try { value = extractSpec(raw); } catch (e) {
            /* Cut off by the token limit: asking again would be cut off again. Anything else gets one more try,
               with the model's own answer and what was wrong with it. */
            if (a.cut) throw plain(`The answer was cut off at ${maxTokens} tokens, so the scene in it is not whole. Ask for something simpler, or ` +
              (serverCap ? 'start the model server with a larger --llm-max-tokens.' : 'raise the longest answer.'), { raw });
            if (attempt === 2) throw plain(e.message + ' It was the second try.' + big, { raw });
            /* Only the start of the bad answer goes back: the whole of it would double the prompt. */
            messages.push({ role: 'assistant', content: raw.length > 300 ? raw.slice(0, 300) + ' …' : raw }, { role: 'user', content: 'That could not be used: ' + e.message + ' Answer again with the whole scene as one JSON object and nothing else.' });
          }
        }
      }
      const n = normalize(value);
      if (!n.spec.objects.length) throw plain('The scene in the answer has no usable objects.', { raw });
      done(); rate();
      return { kind: 'json', spec: n.spec, notes: n.notes, raw, stats };
    } catch (e) {
      done();
      if (e.name === 'AbortError' && ctl.timedOut) throw plain(`No answer after ${TIMEOUT_MS / 1000} seconds. The model may still be loading; try again.`, { raw });
      if (e.raw == null && raw) e.raw = raw;
      throw e;
    }
  }
  return { ask, abort() { if (running) running.abort(); }, get busy() { return !!running; } };
}
