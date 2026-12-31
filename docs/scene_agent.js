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
// A third way to answer, for changes to what is on screen: a few edit lines ("set sky night", "scale tower.2 1.5", see
// EDIT_PROMPT). With stream: true the answer is read as it is written and each edit is applied when its line is whole.
//   createAgent({ ..., show: spec => world.setSpec(spec) })
//   agent.ask({ ..., mode: 'auto' | 'edits' | 'json' | 'code', stream: true, onApply: info => {}, onProgress: p => {}, onPartial: fields => {} })
//     -> { kind: 'edits', on: 'json' | 'code', spec | code, applied: [...], skipped: [{ line, why }], stats: { first_ms, last_ms, ... } }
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

/* ---- edits: a few short lines that change the scene on screen ----
   The third answer form. A whole scene costs 190 to 240 tokens to write; "set sky night" costs four. The model gets
   the scene as a list, one object a line with a short name, and answers with edit lines. Each line is parsed and
   applied by itself, so the first change can show while the model is still writing the second.
   The language is small on purpose (a 2 to 5 billion parameter model has to keep to it) and the parser is forgiving:
   a leading dash or number, commas, quotes, extra words and plurals are all taken; a line that cannot be used is
   skipped and reported, and the lines around it still count. Nothing here runs code: on a scene from a description
   the lines change the JSON, on a code scene they become kit calls that the sandbox runs.
   Tested with a stand-in model only. Whether a real 2 B model keeps to the language has not been measured. */
export const EDIT_VERBS = ['add', 'remove', 'move', 'scale', 'turn', 'recolor', 'count', 'anim', 'set', 'cam', 'caption'];
export const EDIT_PROMPT = `You change a small 3D scene with short edit lines. Answer with edit lines only: one per line, nothing else, as few as the request needs.

Lines:
add KIND [xN] [name NAME] [at X Y Z | near NAME] [size S] [COLOR]
remove NAME
move NAME to X Y Z
move NAME by X Y Z
move NAME near NAME
scale NAME K
turn NAME DEGREES
recolor NAME COLOR
count NAME N
anim NAME spin|bob|sway|pulse|orbit|drift|none [SPEED]
set sky COLOR
set ground COLOR
set ground flat|hills|water|none
set fog 0..1
cam orbit|dolly|fly|still [r=DISTANCE] [h=HEIGHT] [speed=K]
caption ONE SENTENCE THAT DESCRIBES THE NEW PICTURE

KIND: box sphere cylinder cone torus plane capsule tree pine palm bush house tower building rock cloud mountain lamp person car boat fence bridge sun moon.
NAME: a name from the scene list (tower.2), a kind for all of them (towers), or all.
COLOR: #rrggbb or a word: red, white, night, sunset, day, sand. Metres. y is up. The ground is y 0. scale 2 is twice as big.
When the picture changes, end with a caption line.

Example
Scene:
tree.1 tree x30 at 0 0 0 size 5 #3f8f4a
moon.1 sphere at -12 18 -30 size 4 #f5f3d7
world: sky #0b1026, ground hills #2f4a2c, fog 0.3, cam orbit r=18 h=5
Request: add a cabin by the trees, make the moon bigger and take the fog away
add house name cabin near tree.1
scale moon.1 1.5
set fog 0
caption a cabin in a dark forest under a big moon`;
/* The same language as a llama.cpp grammar (GBNF), for servers that take one. Optional and off by default: a grammar
   is checked on the CPU for every token, and the parser above already takes what a grammar would forbid. It only
   pins the verb and one line per edit; names and numbers stay free text. */
export const EDIT_GRAMMAR = `root ::= line ("\\n" line){0,11} "\\n"?
line ::= ("add" | "remove" | "move" | "scale" | "turn" | "recolor" | "count" | "anim" | "set" | "cam" | "caption") " " rest
rest ::= [^\\n|]{1,120}`;

const WORD_COLOURS = { night: '#0b1026', midnight: '#0b1026', sunset: '#f6b26b', dusk: '#30344f', dawn: '#f3c9a8', day: '#9ec7e8', daylight: '#9ec7e8', noon: '#9ec7e8',
  sand: '#e8d29a', grass: '#5f9a4a', leaf: '#3f8f4a', wood: '#6b4a2f', trunk: '#6b4a2f', stone: '#8a8d91', water: '#2f7fb0', sea: '#2f7fb0', sun: '#ffd75e', moon: '#f5f3d7',
  snow: '#f2f5f7', golden: '#d9a441', cream: '#f1e6c8', sky: '#9ec7e8', dark: '#22252e', light: '#e8e8e8', grey: '#808080' };
const GROUND_KINDS = { flat: 'flat', plain: 'flat', hills: 'hills', hill: 'hills', hilly: 'hills', water: 'water', sea: 'water', ocean: 'water', lake: 'water', none: 'none', nothing: 'none', off: 'none' };
const ANIMS = { spin: 'spin', rotate: 'spin', spinning: 'spin', bob: 'bob', float: 'bob', bounce: 'bob', sway: 'sway', swing: 'sway', wave: 'sway', pulse: 'pulse', throb: 'pulse', orbit: 'orbit', circle: 'orbit', drift: 'drift', slide: 'drift',
  none: 'none', off: 'none', stop: 'none', still: 'none' };
const CAM_PATHS = { orbit: 'orbit', circle: 'orbit', dolly: 'dolly', zoom: 'dolly', fly: 'fly', flyover: 'fly', still: 'still', fixed: 'still', static: 'still' };
const VERB_OF = { add: 'add', put: 'add', place: 'add', create: 'add', spawn: 'add', insert: 'add', remove: 'remove', delete: 'remove', del: 'remove', erase: 'remove', rm: 'remove', drop: 'remove',
  move: 'move', mv: 'move', shift: 'move', scale: 'scale', resize: 'scale', grow: 'scale', shrink: 'scale', turn: 'turn', rotate: 'turn', rot: 'turn',
  recolor: 'recolor', recolour: 'recolor', color: 'recolor', colour: 'recolor', paint: 'recolor', tint: 'recolor', count: 'count', copies: 'count', repeat: 'count',
  anim: 'anim', animate: 'anim', animation: 'anim', motion: 'anim', set: 'set', cam: 'cam', camera: 'cam', caption: 'caption', title: 'caption', describe: 'caption', description: 'caption',
  sky: 'set', fog: 'set', ground: 'set', name: 'set' };
const SHAPE_WORDS = { box: 'box', cube: 'box', block: 'box', wall: 'box', sphere: 'sphere', ball: 'sphere', orb: 'sphere', cylinder: 'cylinder', pillar: 'cylinder', column: 'cylinder', pole: 'cylinder',
  cone: 'cone', pyramid: 'cone', torus: 'torus', ring: 'torus', hoop: 'torus', plane: 'plane', slab: 'plane', floor: 'plane', capsule: 'capsule', pill: 'capsule' };
/* Things made of two or three shapes, for scenes from a description. c is the colour asked for, or null. h is the
   height the thing has at scale 1; "size S" in an add line scales it to S metres. */
const THINGS = {
  tree: c => ({ h: 5, e: { shape: 'cylinder', color: '#6b4a2f', size: [0.5, 2.8, 0.5], group: [{ shape: 'sphere', color: c || '#3f8f4a', pos: [0, 2.2, 0], size: [3.5, 3, 3.5] }] } }),
  pine: c => ({ h: 6, e: { shape: 'cylinder', color: '#6b4a2f', size: [0.5, 1.8, 0.5], group: [{ shape: 'cone', color: c || '#2f6b3f', pos: [0, 1.4, 0], size: [3, 4.6, 3] }] } }),
  palm: c => ({ h: 6, e: { shape: 'cylinder', color: '#8a6a45', size: [0.35, 5, 0.35], rot: [0, 0, -6], group: [{ shape: 'sphere', color: c || '#4f9a4a', pos: [0, 4.6, 0], size: [4, 1.2, 4] }] } }),
  bush: c => ({ h: 1.4, e: { shape: 'sphere', color: c || '#3f8f4a', size: [2, 1.4, 2] } }),
  house: c => ({ h: 4.4, e: { shape: 'box', color: c || '#d9c9a8', size: [4, 2.6, 3.4], group: [{ shape: 'cone', color: '#a0523d', pos: [0, 2.6, 0], size: [5.2, 1.8, 5.2] }] } }),
  tower: c => ({ h: 10, e: { shape: 'cylinder', color: c || '#b9b4aa', size: [2.4, 8, 2.4], group: [{ shape: 'cone', color: '#7a4a3a', pos: [0, 8, 0], size: [3, 2, 3] }] } }),
  building: c => ({ h: 10, e: { shape: 'box', color: c || '#8890a0', size: [4, 10, 4] } }),
  rock: c => ({ h: 1.4, e: { shape: 'sphere', color: c || '#8a8d91', size: [2.2, 1.4, 1.8] } }),
  cloud: c => ({ h: 2, lift: 14, e: { shape: 'sphere', color: c || '#ffffff', size: [7, 2, 4], anim: { kind: 'drift', speed: 0.3 } } }),
  mountain: c => ({ h: 14, e: { shape: 'cone', color: c || '#7f8791', size: [18, 14, 18] } }),
  lamp: c => ({ h: 3.6, e: { shape: 'cylinder', color: '#3a3a40', size: [0.15, 3.2, 0.15], group: [{ shape: 'sphere', color: c || '#ffe9a0', pos: [0, 3.1, 0], size: 0.5 }] } }),
  person: c => ({ h: 1.8, e: { shape: 'capsule', color: c || '#c05a4a', size: [0.5, 1.4, 0.5], group: [{ shape: 'sphere', color: '#e8c9a8', pos: [0, 1.35, 0], size: 0.45 }] } }),
  car: c => ({ h: 1.5, e: { shape: 'box', color: c || '#c0392b', size: [3.8, 0.9, 1.7], group: [{ shape: 'box', color: '#cfd8e0', pos: [0, 0.9, 0], size: [2, 0.6, 1.5] }] } }),
  boat: c => ({ h: 3.4, e: { shape: 'box', color: c || '#7a5a3a', size: [4.4, 0.8, 1.6], group: [{ shape: 'cylinder', color: '#e8e2d0', pos: [0, 0.8, 0], size: [0.12, 2.6, 0.12] }] } }),
  fence: c => ({ h: 1.1, e: { shape: 'box', color: c || '#9a7a55', size: [6, 1.1, 0.15] } }),
  bridge: c => ({ h: 2.6, e: { shape: 'box', color: c || '#8a8d91', pos: [0, 2, 0], size: [12, 0.5, 3], group: [{ shape: 'box', color: '#6f7277', pos: [-4.5, -2, 0], size: [1, 2, 3] }, { shape: 'box', color: '#6f7277', pos: [4.5, -2, 0], size: [1, 2, 3] }] } }),
  sun: c => ({ h: 4, at: [-12, 18, -30], e: { shape: 'sphere', color: c || '#ffd75e', size: 4 } }),
  moon: c => ({ h: 4, at: [-12, 18, -30], e: { shape: 'sphere', color: c || '#f5f3d7', size: 4 } }),
};
const THING_ALIAS = { cabin: 'house', hut: 'house', cottage: 'house', home: 'house', barn: 'house', shed: 'house', lighthouse: 'tower', castle: 'tower', turret: 'tower', skyscraper: 'building', office: 'building',
  boulder: 'rock', stone: 'rock', shrub: 'bush', hedge: 'bush', fir: 'pine', oak: 'tree', streetlight: 'lamp', lantern: 'lamp', man: 'person', woman: 'person', figure: 'person', human: 'person', robot: 'person',
  truck: 'car', bus: 'car', van: 'car', ship: 'boat', canoe: 'boat', hill: 'mountain', peak: 'mountain', wall: 'fence' };
const NUM = /^[-+]?(?:\d+\.?\d*|\.\d+)$/, HEX = /^#(?:[0-9a-f]{3}|[0-9a-f]{6})$/i;
const single = w => { const s = String(w).toLowerCase(); return s.length > 3 && /(?:[sx]|sh|ch)es$/.test(s) ? s.slice(0, -2) : s.length > 2 && s.endsWith('s') && !s.endsWith('ss') ? s.slice(0, -1) : s; };
const stemOf = name => String(name).toLowerCase().replace(/[.#_-]?\d+$/, '');
const rr = v => Math.round(v * 100) / 100, short = v => String(rr(v));
const ORDINALS = { first: 1, second: 2, third: 3, fourth: 4, fifth: 5, last: -1 };
const REF_STOP = new Set(['to', 'by', 'near', 'beside', 'at', 'size', 'color', 'colour', 'in', 'into', 'onto', 'on', 'with', 'next', 'around', 'x', 'up', 'down',
  'darker', 'lighter', 'brighter', 'bigger', 'larger', 'smaller', 'taller', 'shorter', 'double', 'half', 'spin', 'bob', 'sway', 'pulse', 'orbit', 'drift', 'none', 'off', 'stop', 'still', 'rotate', 'float', 'bounce', 'swing']);
const FILLER = new Set(['the', 'a', 'an', 'some', 'of', 'that', 'this', 'my', 'please', 'object', 'objects', 'named', 'called']);

/* One line of the model's answer, cleaned and split into words. Returns null for a line with nothing in it. */
function editWords(raw) {
  let s = String(raw == null ? '' : raw).replace(/<turn\|>|<eos>|<\|im_end\|>|<\|eot_id\|>|<\/s>|<end_of_turn>/g, ' ').trim();
  if (!s || /^```/.test(s) || /^(\/\/|#(?![0-9a-f]{3,6}\b))/i.test(s)) return null;
  s = s.replace(/^(?:[-*•>]+|\d{1,2}[.)])\s+/, '').replace(/^[`"'“”]+|[`"'“”;]+$/g, '').replace(/^edit\s*\d*\s*:\s*/i, '').trim();
  if (!s) return null;
  const m = /^([A-Za-z]+)\s*[:=]?\s*([\s\S]*)$/.exec(s);
  if (!m) return { verb: '', rest: s, words: [] };
  const rest = m[2].trim();
  /* r=20, r: 20 and r 20 are the same; brackets, commas and quotes are only decoration */
  const words = rest.replace(/[()[\]{}"'`“”:]/g, ' ').replace(/\s*=\s*/g, '=').replace(/,/g, ' ').replace(/\.(?=\s|$)/g, ' ').split(/\s+/).filter(Boolean);
  return { verb: m[1].toLowerCase(), rest, words };
}
const colourWord = w => { const k = String(w).toLowerCase(); return HEX.test(k) ? k : /^[0-9a-f]{6}$/.test(k) ? '#' + k : Object.hasOwn(WORD_COLOURS, k) ? WORD_COLOURS[k] : null; };
const CSS_WORDS = new Set('red green blue yellow orange purple pink white black gray brown cyan magenta teal navy gold silver beige tan olive maroon violet indigo turquoise coral salmon khaki lime crimson ivory lavender'.split(' '));
const anyColour = w => colourWord(w) || (CSS_WORDS.has(String(w).toLowerCase()) ? String(w).toLowerCase() : null);
function takeNums(words, i, most) { const out = []; while (i < words.length && out.length < most && NUM.test(words[i])) out.push(Number(words[i++])); return { nums: out, next: i }; }
/* The words that say which object: up to a word like "to" or a number. Returns { words, index, all, next }.
   A whole number after the name is "which one" ("remove tower 2") only when the name has no number of its own and no
   number follows: "move tower.1 2 0 3" and "move box 4 0 -3" are places, with the word "to" left out. */
function takeRef(words, i, numberIsIndex) {
  const ref = { words: [], index: 0, all: false };
  for (; i < words.length; i++) {
    const w = words[i].toLowerCase();
    if (NUM.test(w)) { if (numberIsIndex && ref.words.length && !ref.index && /^\d+$/.test(w) && !/\d$/.test(ref.words[ref.words.length - 1]) && !NUM.test(words[i + 1] || '')) { ref.index = Number(w); i++; } break; }
    if (REF_STOP.has(w) && (ref.words.length || ref.all)) break;
    if (w === 'all' || w === 'every' || w === 'each' || w === 'everything' || w === 'them' || w === 'it') { ref.all = true; continue; }
    if (Object.hasOwn(ORDINALS, w)) { ref.index = ORDINALS[w]; continue; }
    if (FILLER.has(w) || w.includes('=')) continue;
    if (anyColour(w) && (ref.words.length || ref.all)) break;
    ref.words.push(w.replace(/^#(?=\d+$)/, ''));
  }
  return { ref, next: i };
}
/* A line as an edit: { verb, ... }. { skip: why } for a line that is not one; null for a line with nothing in it. */
export function parseEdit(line) {
  const got = editWords(line);
  if (!got) return null;
  let { verb, words, rest } = got;
  if (/^(done|end|ok|okay|none|nothing|edits?|lines?|answer|here|sure)$/.test(verb) && words.length < 2) return null;
  const v = VERB_OF[verb];
  if (!v) return { skip: verb ? `"${verb}" is not an edit word` : 'not an edit line' };
  if (v === 'set' && verb !== 'set') words = [verb, ...words];                 // "fog 0.3" is "set fog 0.3"
  if (v === 'caption') { const c = rest.replace(/^[:=\s"'“]+|["'”\s]+$/g, '').replace(/\s+/g, ' '); return c ? { verb: 'caption', text: c.slice(0, 300) } : { skip: 'the caption is empty' }; }
  const lower = words.map(w => w.toLowerCase());
  if (v === 'set') {
    const what = lower.find(w => ['sky', 'ground', 'fog', 'name', 'background', 'floor', 'speed'].includes(w));
    const i = lower.indexOf(what), tail = lower.slice(i + 1).filter(w => !FILLER.has(w) && w !== 'to' && w !== 'color' && w !== 'colour' && w !== 'kind');
    if (!what) return { skip: 'set needs sky, ground or fog' };
    if (what === 'fog') { const n = tail.find(w => NUM.test(w)); const k = n != null ? Number(n) : /^(none|off|no|clear)$/.test(tail[0] || '') ? 0 : tail.length ? null : 0.4; return k == null ? { skip: 'fog needs a number from 0 to 1' } : { verb: 'set', what: 'fog', value: Math.min(1, Math.max(0, k > 1 ? k / 100 : k)) }; }
    if (what === 'name') return tail.length ? { verb: 'set', what: 'name', value: words.slice(i + 1).join(' ').slice(0, 40) } : { skip: 'the name is empty' };
    if (what === 'speed') { const n = tail.find(w => NUM.test(w)); return n == null ? { skip: 'speed needs a number' } : { verb: 'cam', speed: Number(n) }; }
    const out = { verb: 'set', what: what === 'background' ? 'sky' : what === 'floor' ? 'ground' : what };
    for (const w of tail) { if (out.what === 'ground' && Object.hasOwn(GROUND_KINDS, w) && !out.kind) out.kind = GROUND_KINDS[w]; else if (w === 'darker' || w === 'lighter' || w === 'brighter') out.shade = w === 'darker' ? -1 : 1; else if (anyColour(w) && (!out.color || out.vague)) { out.color = anyColour(w); out.vague = w === 'dark' || w === 'light'; } }
    delete out.vague;
    return out.color || out.kind || out.shade ? out : { skip: `${out.what} needs a colour` + (out.what === 'ground' ? ' or flat, hills, water, none' : '') };
  }
  if (v === 'cam') {
    const out = { verb: 'cam' }; const keys = { r: 'distance', d: 'distance', dist: 'distance', distance: 'distance', radius: 'distance', h: 'height', height: 'height', y: 'height', s: 'speed', speed: 'speed' };
    for (let i = 0; i < lower.length; i++) {
      const w = lower[i], kv = /^([a-z]+)=(.+)$/.exec(w);
      if (kv && keys[kv[1]] && NUM.test(kv[2])) out[keys[kv[1]]] = Number(kv[2]);
      else if (keys[w] && NUM.test(lower[i + 1] || '')) out[keys[w]] = Number(lower[++i]);
      else if (Object.hasOwn(CAM_PATHS, w) && !out.path) out.path = CAM_PATHS[w];
      else if (w === 'closer' || w === 'nearer') out.zoom = 0.7; else if (w === 'farther' || w === 'further' || w === 'back') out.zoom = 1.4;
      else if (w === 'higher') out.lift = 1.5; else if (w === 'lower') out.lift = 0.67; else if (w === 'faster') out.faster = 1.6; else if (w === 'slower') out.faster = 0.6;
    }
    return Object.keys(out).length > 1 ? out : { skip: 'cam needs orbit, dolly, fly or still, or r= h= speed=' };
  }
  if (v === 'add') {
    const out = { verb: 'add', kind: '', n: 1 }; let pending = null;
    for (let i = 0; i < words.length; i++) {
      const w = lower[i], kv = /^([a-z]+)=(.+)$/.exec(w), xn = /^(?:x|×)(\d+)$|^(\d+)x$/.exec(w);
      if (xn) out.n = Number(xn[1] || xn[2]);
      else if (w === 'x' && /^\d+$/.test(lower[i + 1] || '')) out.n = Number(lower[++i]);
      else if (kv) { if (NUM.test(kv[2])) { const n = Number(kv[2]); if (kv[1] === 'n' || kv[1] === 'count') out.n = n; else if (kv[1] === 'r' || kv[1] === 'radius') out.r = n; else if (kv[1] === 'size' || kv[1] === 'h' || kv[1] === 's') out.size = [n]; } else if (kv[1] === 'name') out.name = kv[2]; else if (kv[1] === 'color' || kv[1] === 'colour') out.color = anyColour(kv[2]) || out.color; }
      else if ((w === 'name' || w === 'named' || w === 'called' || w === 'as') && words[i + 1]) out.name = lower[++i];
      else if (w === 'at' || w === 'pos' || w === 'position') { const t = takeNums(lower, i + 1, 3); if (t.nums.length) { out.at = t.nums.length === 2 ? [t.nums[0], 0, t.nums[1]] : [t.nums[0], t.nums[1] ?? 0, t.nums[2] ?? 0]; i = t.next - 1; } }
      else if (w === 'near' || w === 'by' || w === 'beside' || w === 'around' || w === 'on' || w === 'onto' || (w === 'next' && lower[i + 1] === 'to') || (w === 'in' && lower[i + 1] === 'front')) {
        if (w === 'next') i++; if (w === 'in') i += 2;
        const t = takeRef(lower, i + 1, true); if (t.ref.words.length || t.ref.all) { out.near = t.ref; if (w === 'on' || w === 'onto') out.on = true; } i = t.next - 1; }
      else if (w === 'size' || w === 'scale' || w === 'height') { const t = takeNums(lower, i + 1, 3); if (t.nums.length) { out.size = t.nums; i = t.next - 1; } }
      else if (w === 'color' || w === 'colour') { if (anyColour(lower[i + 1] || '')) out.color = anyColour(lower[++i]); }
      else if (['ring', 'row', 'grid', 'scatter', 'scattered', 'circle', 'line'].includes(w) && out.kind) out.layout = { scattered: 'scatter', circle: 'ring', line: 'row' }[w] || w;
      else if (NUM.test(w)) { if (!out.kind && /^\d+$/.test(w)) out.n = Number(w); else if (!out.at) { const t = takeNums(lower, i, 3); if (t.nums.length === 3) { out.at = t.nums; i = t.next - 1; } } }
      else if (anyColour(w)) { if (!out.kind && !HEX.test(w) && !pending) pending = { w, before: out.color }; out.color = anyColour(w); }
      else if (!out.kind && !FILLER.has(w) && /^[a-z][\w-]*$/.test(w)) out.kind = single(w);
    }
    if (!out.kind && pending) { out.kind = single(pending.w); if (out.color === anyColour(pending.w)) out.color = pending.before; }      // "add sun": the word is the thing, not its colour
    if (!out.kind) return { skip: 'add needs a kind, as in "add tree"' };
    out.n = Math.min(60, Math.max(1, Math.round(out.n)));
    if (out.name) out.name = out.name.replace(/[^a-z0-9_.-]/g, '').slice(0, 24) || undefined;
    return out;
  }
  /* the rest start with which object */
  const t = takeRef(lower, 0, v === 'remove' || v === 'recolor' || v === 'move');
  const ref = t.ref, tail = lower.slice(t.next);
  if (!ref.words.length && !ref.all) return { skip: `${v} needs a name from the scene list` };
  if (v === 'remove') return { verb: 'remove', ref };
  if (v === 'move') {
    const how = tail.find(w => ['to', 'by', 'near', 'beside', 'onto', 'on', 'up', 'down'].includes(w)) || 'to', i = tail.indexOf(how);
    if (how === 'near' || how === 'beside' || how === 'onto' || how === 'on') { const r = takeRef(tail, i + 1, true); return r.ref.words.length ? { verb: 'move', ref, near: r.ref, on: how === 'on' || how === 'onto' } : { skip: 'move near needs a name' }; }
    const nums = tail.filter(w => NUM.test(w)).map(Number);
    if (how === 'up' || how === 'down') return nums.length ? { verb: 'move', ref, by: [0, (how === 'up' ? 1 : -1) * nums[0], 0] } : { skip: 'move up needs a number' };
    if (nums.length < 2) return { skip: 'move needs three numbers: x y z' };
    const p = nums.length === 2 ? [nums[0], 0, nums[1]] : nums.slice(0, 3);
    return how === 'by' ? { verb: 'move', ref, by: p } : { verb: 'move', ref, to: p };
  }
  if (v === 'scale') {
    let nums = tail.filter(w => NUM.test(w.replace(/^x|x$|%$/g, ''))).map(w => { const n = Number(w.replace(/^x|x$|%$/g, '')); return w.endsWith('%') ? n / 100 : n; }).filter(n => n > 0);
    if (!nums.length) { const word = tail.find(w => ['bigger', 'larger', 'smaller', 'taller', 'shorter', 'double', 'half'].includes(w)); const k = { bigger: 1.5, larger: 1.5, smaller: 0.67, double: 2, half: 0.5 }[word]; if (k) nums = [k]; else if (word === 'taller') nums = [1, 1.5, 1]; else if (word === 'shorter') nums = [1, 0.67, 1]; else if (verb === 'grow') nums = [1.5]; else if (verb === 'shrink') nums = [0.67]; }
    else if (verb === 'shrink' && nums.length === 1 && nums[0] > 1) nums = [1 / nums[0]];
    if (!nums.length) return { skip: 'scale needs a number, as in "scale tower.1 1.5"' };
    return { verb: 'scale', ref, k: nums.length >= 3 ? nums.slice(0, 3).map(n => Math.min(50, Math.max(0.02, n))) : [Math.min(50, Math.max(0.02, nums[0]))] };
  }
  if (v === 'turn') { const n = tail.find(w => NUM.test(w.replace(/(deg|degrees|°)$/, ''))); return n == null ? { skip: 'turn needs degrees' } : { verb: 'turn', ref, deg: Number(n.replace(/(deg|degrees|°)$/, '')) }; }
  if (v === 'recolor') {
    const c = tail.map(anyColour).find(Boolean), shade = tail.includes('darker') ? -1 : tail.includes('lighter') || tail.includes('brighter') ? 1 : 0;
    return c || shade ? { verb: 'recolor', ref, color: c || null, shade } : { skip: 'recolor needs a colour' };
  }
  if (v === 'count') { const n = tail.find(w => /^\d+$/.test(w.replace(/^x/, ''))); return n == null ? { skip: 'count needs a number' } : { verb: 'count', ref, n: Math.min(400, Math.max(1, Number(n.replace(/^x/, '')))) }; }
  if (v === 'anim') {
    const kind = tail.map(w => ANIMS[w]).find(Boolean), nums = tail.filter(w => NUM.test(w)).map(Number);
    return kind ? { verb: 'anim', ref, kind, speed: nums[0], amount: nums[1] } : { skip: 'anim needs spin, bob, sway, pulse, orbit, drift or none' };
  }
  return { skip: 'not an edit line' };
}

/* ---- names: every object of a scene from a description gets a short, stable one ("tower.2") ----
   A spec has no place for a name (world.js drops what it does not know), so the names live beside it: guessed from
   the shapes the first time, then kept for as long as the same objects are on screen. */
export function guessKind(e) {
  if (!e || typeof e !== 'object') return 'box';
  const kids = Array.isArray(e.group) ? e.group : [], s = typeof e.size === 'number' ? [e.size, e.size, e.size] : Array.isArray(e.size) ? e.size : [1, 1, 1];
  const top = kids.find(k => k && Array.isArray(k.pos) && k.pos[1] > 0);
  if ((e.shape === 'cylinder' || e.shape === 'box' || e.shape === 'capsule') && top && s[1] >= 1.5 * Math.max(s[0], s[2]) && (top.shape === 'sphere' || top.shape === 'cone')) {
    const ts = typeof top.size === 'number' ? [top.size, top.size, top.size] : top.size || [1, 1, 1];
    if (e.shape === 'capsule') return 'person';
    return ts[0] > 1.8 * s[0] ? 'tree' : top.shape === 'cone' ? 'tower' : 'lamp';
  }
  if (e.shape === 'box' && top && top.shape === 'cone') return 'house';
  if (e.shape === 'sphere' && !kids.length && Array.isArray(e.pos) && e.pos[1] >= 10) { const c = /^#[0-9a-f]{6}$/i.test(e.color || '') ? e.color : '#ffffff'; return parseInt(c.slice(1, 3), 16) >= 0xd0 && parseInt(c.slice(5, 7), 16) < 0xb0 ? 'sun' : 'moon'; }
  if ((e.shape === 'box' || e.shape === 'cylinder') && !kids.length && s[1] >= 2.5 * Math.max(s[0], s[2]) && s[1] >= 4) return 'tower';
  return e.shape || 'box';
}
const freshName = (stem, names) => { const s = String(stem).toLowerCase().replace(/[^a-z0-9_]/g, '').slice(0, 20) || 'thing'; let n = 0; for (const x of names) if (stemOf(x) === s) n = Math.max(n, Number((/(\d+)$/.exec(x) || [0, 1])[1])); return s + '.' + (n + 1); };
export function nameObjects(spec, known = null) {
  const list = spec && Array.isArray(spec.objects) ? spec.objects : [];
  if (Array.isArray(known) && known.length === list.length && known.every(n => typeof n === 'string' && n)) return known.slice();
  const names = []; for (const e of list) names.push(freshName(guessKind(e), names));
  return names;
}
const size3 = e => typeof e.size === 'number' ? [e.size, e.size, e.size] : Array.isArray(e.size) ? e.size.slice() : [1, 1, 1];
const heightOf = e => Math.max(size3(e)[1], ...(e.group || []).map(k => (k.pos ? k.pos[1] : 0) + heightOf(k)));
const LEAFY = ['tree', 'pine', 'palm', 'lamp'];
const mainOf = (e, name) => { const kids = e.group || []; return kids.length && (LEAFY.includes(stemOf(name || '')) || LEAFY.includes(guessKind(e))) ? kids[0] : e; };      // the part a colour means: a tree's leaves, not its trunk
/* The scene as the model reads it: one object a line, then one line for the world. About a fifth of the JSON. */
export function sceneListing(spec, names) {
  const s = spec || {}, list = Array.isArray(s.objects) ? s.objects : [], nm = nameObjects(s, names);
  const lines = list.map((e, i) => {
    const kind = guessKind(e), p = e.pos || [0, 0, 0], m = mainOf(e, nm[i]);
    return `${nm[i]} ${kind}${e.repeat ? ' x' + e.repeat.count : ''} at ${short(p[0])} ${short(p[1])} ${short(p[2])} size ${short(heightOf(e))} ${m.color || e.color || ''}${e.anim ? ' ' + e.anim.kind : ''}`.trim();
  });
  const g = s.ground || {}, c = s.camera || {};
  lines.push(`world: sky ${s.sky || '#9ec7e8'}, ground ${g.kind || 'flat'} ${g.color || ''}`.trim() + `, fog ${short(s.fog || 0)}, cam ${c.path || 'orbit'} r=${short(c.distance ?? 18)} h=${short(c.height ?? 5)}`);
  return (lines.length > 1 ? '' : '(no objects)\n') + lines.join('\n');
}
/* Which objects a reference means: indexes into spec.objects. */
export function findObjects(ref, spec, names) {
  const list = spec.objects || [], nm = nameObjects(spec, names), all = list.map((_, i) => i);
  if (!ref || (!ref.words.length && ref.all)) return all;
  const pickNth = (hits, n) => n === -1 ? hits.slice(-1) : n > 0 ? (hits[n - 1] != null ? [hits[n - 1]] : []) : hits;
  for (let k = ref.words.length - 1; k >= 0; k--) {
    const w = ref.words[k];
    const exact = all.filter(i => nm[i] === w); if (exact.length) return exact;
    const m = /^(.*?[a-z])[.#_-]?(\d+)$/.exec(w), stem = single(m ? m[1] : w), n = m ? Number(m[2]) : ref.index;
    const kindHits = all.filter(i => stemOf(nm[i]) === stem || guessKind(list[i]) === stem || list[i].shape === (SHAPE_WORDS[stem] || stem) || THING_ALIAS[stem] === stemOf(nm[i]) || THING_ALIAS[stem] === guessKind(list[i]));
    if (m) { const byName = all.filter(i => stemOf(nm[i]) === stem && Number((/(\d+)$/.exec(nm[i]) || [0, 0])[1]) === n); if (byName.length) return byName; }
    if (kindHits.length) return pickNth(kindHits, n);
  }
  return [];
}
const shadeHex = (hex, dir) => { const h = /^#[0-9a-f]{6}$/i.test(hex || '') ? hex : '#888888'; return mix(h, dir < 0 ? '#000000' : '#ffffff', 0.3); };
const scaleEntry = (e, k) => {
  const s = size3(e).map((v, i) => rr(v * k[i]));
  e.size = typeof e.size === 'number' && k[0] === k[1] && k[1] === k[2] ? rr(e.size * k[0]) : s;
  for (const ch of e.group || []) { if (Array.isArray(ch.pos)) ch.pos = ch.pos.map((v, i) => rr(v * k[i])); scaleEntry(ch, k); }
};
const spot = (target, own, i, on) => {                 // a place beside (or on top of) another object
  const p = target.pos || [0, 0, 0], ts = size3(target), os = size3(own);
  if (on) return [p[0], rr(p[1] + heightOf(target)), p[2]];
  const r = (Math.max(ts[0], ts[2]) + Math.max(os[0], os[2])) / 2 + 1.5 + (target.repeat ? (target.repeat.radius || 8) * 0.6 : 0), a = 0.9 + i * 2.4;
  return [rr(p[0] + r * Math.cos(a)), 0, rr(p[2] + r * Math.sin(a))];
};
/* One edit on a scene from a description. Returns { spec, names, did } and leaves what it was given alone; throws an
   Error in plain words (with skip: true) when the edit cannot be used. The result still goes through normalizeSpec. */
export function applyEdit(spec, names, op) {
  const s = JSON.parse(JSON.stringify(spec || { objects: [] })); if (!Array.isArray(s.objects)) s.objects = [];
  let nm = nameObjects(s, names);
  const need = ref => { const hit = findObjects(ref, s, nm); if (!hit.length) throw plain(`there is no "${[...(ref.words || []), ref.index > 0 ? ref.index : ''].join(' ').trim() || 'object'}" in the scene`, { skip: true }); return hit; };
  let did = '';
  if (op.verb === 'caption') { s.caption = op.text; did = 'caption'; }
  else if (op.verb === 'set') {
    if (op.what === 'fog') s.fog = op.value;
    else if (op.what === 'name') s.name = op.value;
    else if (op.what === 'sky') s.sky = op.color || shadeHex(s.sky, op.shade);
    else { s.ground = { ...(s.ground || {}) }; if (op.kind) s.ground.kind = op.kind; if (op.color) s.ground.color = op.color; else if (op.shade) s.ground.color = shadeHex(s.ground.color, op.shade); else if (op.kind === 'water') s.ground.color = '#2f7fb0'; if (s.ground.kind === 'none' && op.color && !op.kind) s.ground.kind = 'flat'; }
    did = 'set ' + op.what;
  } else if (op.verb === 'cam') {
    const c = s.camera = { ...(s.camera || {}) };
    if (op.path) c.path = op.path; if (op.distance != null) c.distance = op.distance; if (op.height != null) c.height = op.height; if (op.speed != null) c.speed = op.speed;
    if (op.zoom) c.distance = rr((c.distance ?? 18) * op.zoom); if (op.lift) c.height = rr((c.height ?? 5) * op.lift); if (op.faster) c.speed = rr((c.speed ?? 1) * op.faster);
    did = 'camera';
  } else if (op.verb === 'add') {
    const kind = THING_ALIAS[op.kind] || op.kind, shape = SHAPE_WORDS[kind];
    let e, h = 1, lift = 0, at = null, note = '';
    if (THINGS[kind]) { const t = THINGS[kind](op.color); e = t.e; h = t.h; lift = t.lift || 0; at = t.at || null; }
    else { e = { shape: shape || 'box', color: op.color || '#c9b08a', size: shape === 'plane' ? [6, 0.05, 6] : shape === 'cylinder' || shape === 'cone' || shape === 'capsule' ? [1, 2, 1] : 2 }; h = heightOf(e); if (!shape) note = `no part called "${op.kind}": a box stands in`; }
    if (op.size && op.size.length >= 3 && !THINGS[kind]) e.size = op.size.slice(0, 3).map(v => Math.max(0.02, v));
    else if (op.size && op.size.length) { const k = Math.min(50, Math.max(0.02, op.size[0] / h)); scaleEntry(e, [k, k, k]); }
    const i0 = s.objects.length;
    if (op.at) e.pos = op.at.map(rr);
    else if (op.near) { const hit = need(op.near); e.pos = spot(s.objects[hit[0]], e, i0, op.on); }
    else if (at) e.pos = at.slice();
    else if (op.n === 1) { const a = i0 * 2.4, r = i0 ? 5 + (i0 % 4) : 0; e.pos = [rr(r * Math.cos(a)), 0, rr(r * Math.sin(a))]; }
    if (lift) e.pos = [(e.pos || [0, 0, 0])[0], rr((e.pos || [0, 0, 0])[1] + lift), (e.pos || [0, 0, 0])[2]];
    if (op.n > 1) { const lay = op.layout || 'scatter'; e.repeat = { count: op.n, layout: lay, seed: 1 + i0, ...(lay === 'row' || lay === 'grid' ? { spacing: rr(Math.max(size3(e)[0], size3(e)[2]) + 1.5) } : { radius: op.r || rr(Math.max(3, 1.6 * Math.sqrt(op.n) * Math.max(1, size3(e)[0] * 0.5))) }), ...(lay === 'scatter' ? { jitter: 0.5 } : {}) }; }
    s.objects.push(e);
    const name = op.name && !nm.includes(op.name) ? op.name : freshName(op.name || op.kind, nm); nm = [...nm, name];
    did = 'added ' + name + (note ? ' (' + note + ')' : '');
  } else {
    const hit = need(op.ref), objs = hit.map(i => s.objects[i]);
    if (op.verb === 'remove') { s.objects = s.objects.filter((_, i) => !hit.includes(i)); const gone = hit.map(i => nm[i]); nm = nm.filter((_, i) => !hit.includes(i)); did = 'removed ' + gone.join(', '); }
    else if (op.verb === 'move') {
      if (op.near) { const to = findObjects(op.near, s, nm).filter(i => !hit.includes(i)); if (!to.length) throw plain(`there is no "${op.near.words.join(' ')}" to move it to`, { skip: true }); objs.forEach((e, k) => { e.pos = spot(s.objects[to[0]], e, hit[k], op.on); }); }
      else if (op.by) objs.forEach(e => { const p = e.pos || [0, 0, 0]; e.pos = [rr(p[0] + op.by[0]), rr(p[1] + op.by[1]), rr(p[2] + op.by[2])]; });
      else objs.slice(0, 1).forEach(e => { e.pos = op.to.map(rr); });
      did = 'moved ' + (op.to ? nm[hit[0]] : hit.map(i => nm[i]).join(', '));
    } else if (op.verb === 'scale') { const k = op.k.length === 3 ? op.k : [op.k[0], op.k[0], op.k[0]]; objs.forEach(e => scaleEntry(e, k)); did = 'scaled ' + hit.map(i => nm[i]).join(', '); }
    else if (op.verb === 'turn') { objs.forEach(e => { const r = Array.isArray(e.rot) ? e.rot.slice() : [0, 0, 0]; r[1] = op.deg; e.rot = r; }); did = 'turned ' + hit.map(i => nm[i]).join(', '); }
    else if (op.verb === 'recolor') {
      hit.forEach(i => { const e = s.objects[i], m = mainOf(e, nm[i]), was = m.color, c = op.color || shadeHex(was, op.shade); m.color = c; if (m === e) for (const ch of e.group || []) if (ch.color === was) ch.color = c; });
      did = 'recoloured ' + hit.map(i => nm[i]).join(', ');
    } else if (op.verb === 'count') {
      objs.forEach((e, k) => { if (op.n <= 1) delete e.repeat; else if (e.repeat) e.repeat = { ...e.repeat, count: op.n }; else e.repeat = { count: op.n, layout: 'scatter', radius: rr(Math.max(4, 1.6 * Math.sqrt(op.n) * Math.max(1, size3(e)[0] * 0.5))), jitter: 0.5, seed: 1 + hit[k] }; });
      did = 'count of ' + hit.map(i => nm[i]).join(', ');
    } else if (op.verb === 'anim') {
      objs.forEach(e => { if (op.kind === 'none') delete e.anim; else { e.anim = { kind: op.kind, speed: op.speed ?? 1 }; if (op.amount != null) e.anim.amount = op.amount; } });
      did = (op.kind === 'none' ? 'stopped ' : op.kind + ' ') + hit.map(i => nm[i]).join(', ');
    } else throw plain('not an edit line', { skip: true });
  }
  return { spec: s, names: nm, did };
}

/* ---- the same edits on a code scene: each becomes one kit line, put before the code's final "return" ----
   An object the code keeps in a variable ("const basket = K.box(...)") is addressed by that name; anything else by
   K.find('tree.2') or K.find('trees'), which the kit resolves among what the code made. */
const MAKERS = /^(?:box|sphere|cylinder|cone|pyramid|capsule|plane|torus|tube|text|tree|pine|palm|house|tower|bridge|car|boat|person|animal|rock|cloud|mountain|arch|fence|lamp|table|chair|row|grid|ring|scatter|along|group|make)$/;
export function codeNames(code) {
  const out = [], s = String(code), re = /(?:^|[;\n{])\s*(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:K\.)?([A-Za-z_]\w*)\s*\(\s*(\d+)?\s*,?\s*(?:['"]([A-Za-z_]\w*)['"]|[\w$]*\s*=>\s*(?:K\.)?([A-Za-z_]\w*))?/g;
  for (let m; (m = re.exec(s));) { const layout = /^(row|grid|ring|scatter|along)$/.test(m[2]); if (!MAKERS.test(m[2]) && !layout) continue; out.push({ name: m[1], kind: layout ? (m[4] || m[5] || 'thing') : m[2], n: layout && m[3] ? Number(m[3]) : 1 }); }
  return out;
}
export function codeListing(code) {
  const s = String(code), named = codeNames(s), lines = named.map(o => `${o.name} ${o.kind}${o.n > 1 ? ' x' + o.n : ''}`);
  const kinds = new Set(); for (const m of s.matchAll(/\bK\.([a-z]\w*)\s*\(|['"]([a-z]\w*)['"]\s*,\s*\{/g)) { const k = m[1] || m[2]; if (MAKERS.test(k) && !/^(row|grid|ring|scatter|along|group|make)$/.test(k)) kinds.add(k); }
  const loose = [...kinds].filter(k => !named.some(o => o.kind === k));
  if (loose.length) lines.push('without a name: ' + loose.map(k => k + 's').join(' '));
  const last = re => { let v = null; for (const m of s.matchAll(re)) v = m[1]; return v; };
  const sky = last(/\bK\.sky\(\s*['"]([^'"]+)['"]/g), ground = last(/\bK\.ground\(\s*['"]([^'"]+)['"]/g), fog = last(/\bK\.fog\(\s*([\d.]+)/g), cam = last(/\bK\.cam\.([a-z]+)\s*\(/g);
  lines.push('world: ' + [sky && 'sky ' + sky, ground && 'ground ' + ground, fog && 'fog ' + fog, cam && 'cam ' + cam].filter(Boolean).join(', ') + (sky || ground || fog || cam ? '' : 'set by the code'));
  return lines.join('\n');
}
const KIT_THINGS = /^(?:tree|pine|palm|house|tower|bridge|car|boat|person|animal|rock|cloud|mountain|arch|fence|lamp|table|chair)$/;
const RESERVED = /^(?:K|THREE|new|class|const|let|var|function|return|if|else|for|while|do|in|of|this|true|false|null|void|delete|typeof|default|case|switch|break|continue|try|catch|throw|import|export|yield|await|async|super|with|sky|ground|fog|cam|rand|pick|keys|pointer|score|every|after|tween|speed|hit|mix|noise|clamp|update|find|where)$/;
const q = v => "'" + String(v).replace(/[^\w #.,-]/g, '').slice(0, 40) + "'";
const refText = ref => [...(ref.all && !ref.words.length ? ['all'] : ref.words), ...(ref.index > 0 && !/\d$/.test(ref.words.join('')) ? [String(ref.index)] : [])].join(' ').replace(/ (\d+)$/, '.$1');
const WORLD_GROUND = { flat: 'grass', hills: 'hills', water: 'water', none: 'none' };
/* One edit as kit code. env: { names: Set of the code's own variable names }. Returns { line } or { caption };
   throws (skip: true) for what a code scene cannot take. */
export function editToCode(op, env = { names: new Set() }) {
  const own = env.names || new Set();
  const target = ref => { const w = ref.words.length === 1 && !ref.index ? ref.words[0] : ''; const id = [...own].find(n => n.toLowerCase() === w || n.toLowerCase() === single(w)); return id || `K.find(${q(refText(ref))})`; };
  const where = ref => `K.where(${(() => { const t = target(ref); return t.startsWith('K.find(') ? t.slice(7, -1) : t; })()})`;
  if (op.verb === 'caption') return { caption: op.text };
  if (op.verb === 'set') {
    if (op.what === 'fog') return { line: `K.fog(${rr(op.value)});` };
    if (op.what === 'sky') { if (!op.color) throw plain('"darker" needs a colour in a code scene', { skip: true }); return { line: `K.sky(${q(op.color)});` }; }
    if (op.what === 'ground') { if (!op.kind && !op.color) throw plain('"darker" needs a colour in a code scene', { skip: true }); return { line: op.color ? `K.ground(${q(op.kind || 'flat')}, {color: ${q(op.color)}});` : `K.ground(${q(WORLD_GROUND[op.kind])});` }; }
    throw plain('a code scene has no name to set', { skip: true });
  }
  if (op.verb === 'cam') {
    const o = [op.distance != null && `r: ${rr(op.distance)}`, op.height != null && `h: ${rr(op.height)}`, op.speed != null && `speed: ${rr(op.speed)}`].filter(Boolean).join(', ');
    if (!op.path && !o) throw plain('in a code scene cam needs numbers: r= h= speed=', { skip: true });
    return { line: `K.cam.${op.path || 'orbit'}({${o}});` };
  }
  if (op.verb === 'add') {
    const kind = /^[a-z_]\w{0,30}$/.test(op.kind) ? op.kind : 'box';
    let id = (op.name || kind).replace(/[^A-Za-z0-9_]/g, '').replace(/^\d+/, '') || 'thing'; if (!op.name || own.has(id) || MAKERS.test(id) || RESERVED.test(id)) { let n = 1; while (own.has(id.replace(/\d+$/, '') + n)) n++; id = id.replace(/\d+$/, '') + n; }
    const o = [op.color && `color: ${q(op.color)}`, op.size && (op.size.length >= 3 ? `size: [${op.size.slice(0, 3).map(rr).join(', ')}]` : `${KIT_THINGS.test(kind) ? 'h' : 'size'}: ${rr(op.size[0])}`), op.n === 1 && op.at && `at: [${op.at.map(rr).join(', ')}]`].filter(Boolean).join(', ');
    const centre = op.near ? where(op.near) : op.at ? `[${op.at.map(rr).join(', ')}]` : '';
    const line = op.n > 1
      ? `const ${id} = K.${op.layout || 'scatter'}(${op.n}, () => K.${kind}({${o}}), {r: ${rr(op.r || Math.max(3, 2 * Math.sqrt(op.n)))}${centre ? ', at: ' + centre : ''}});`
      : `const ${id} = K.${kind}({${o}})` + (op.near ? `.at(${centre}).move(${op.on ? '0, 2, 0' : '3, 0, 1.5'})` : '') + ';';
    return { line, name: id };
  }
  const t = target(op.ref);
  if (op.verb === 'remove') return { line: `${t}.remove();` };
  if (op.verb === 'move') return { line: op.near ? `${t}.at(${where(op.near)}).move(${op.on ? '0, 2, 0' : '3, 0, 1.5'});` : op.by ? `${t}.move(${op.by.map(rr).join(', ')});` : `${t}.at(${op.to.map(rr).join(', ')});` };
  if (op.verb === 'scale') {
    /* Three factors multiply, as on a scene from a description; the kit's size() would SET the scale. */
    const k = op.k.map(rr);
    return { line: op.k.length === 3 ? `for (const o_ of [${t}].flat()) o_.scale.set(o_.scale.x * ${k[0]}, o_.scale.y * ${k[1]}, o_.scale.z * ${k[2]});` : `${t}.grow(${k[0]});` };
  }
  if (op.verb === 'turn') return { line: `${t}.turn(${rr(op.deg)});` };
  if (op.verb === 'recolor') { if (!op.color) throw plain('"darker" needs a colour in a code scene', { skip: true }); return { line: `${t}.color(${q(op.color)});` }; }
  if (op.verb === 'anim') { const k = op.kind === 'drift' ? 'orbit' : op.kind; return { line: k === 'none' ? `${t}.still();` : k === 'spin' ? `${t}.spin(${rr(op.speed ?? 1)});` : k === 'orbit' ? `${t}.orbit(${rr(op.amount ?? 3)}, ${rr(op.speed ?? 1)});` : `${t}.${k}(${op.amount != null ? rr(op.amount) : 'undefined'}, ${rr(op.speed ?? 1)});` }; }
  if (op.verb === 'count') throw plain('count works on a scene from a description; in a code scene say "add tree x5"', { skip: true });
  throw plain('not an edit line', { skip: true });
}
/* The code with one edit in it. Returns { code, caption } or throws (skip: true). A line that already is kit code
   ("K.sky('night')") is taken as it is: the sandbox checks it like all model code. */
export function applyEditToCode(code, op) {
  const names = new Set(scanTop(code).names);
  if (op.raw) return { code: insertBeforeReturn(code, op.raw) };
  const r = editToCode(op, { names });
  if (r.caption) return { code: /^\s*\/\/[^\n]*/.test(code) ? String(code).replace(/^\s*\/\/[^\n]*/, '// ' + r.caption) : '// ' + r.caption + '\n' + code, caption: r.caption };
  return { code: insertBeforeReturn(code, r.line) };
}

/* Text that arrives in pieces, cut into whole lines. "|" ends a line too. Reasoning blocks never reach the lines. */
export function lineFeed() {
  let raw = '', done = 0;
  const clean = () => { let s = raw.replace(/<think>[\s\S]*?<\/think>/gi, '').replace(/<\|channel>[\s\S]*?<channel\|>/g, ''); const open = s.search(/<think>|<\|channel>/i); return open < 0 ? s : s.slice(0, open); };
  const cut = all => { const s = clean(), out = []; for (;;) { const m = /[\n|]/.exec(s.slice(done)); if (!m) break; out.push(s.slice(done, done + m.index)); done += m.index + 1; } if (all && done < s.length) { out.push(s.slice(done)); done = s.length; } return out.filter(l => l.trim()); };
  return { push(text) { raw += String(text || ''); return cut(false); }, end() { return cut(true); }, get text() { return raw; }, get rest() { return clean().slice(done); } };
}

/* Which form fits a request. 'edits': change what is there. 'whole': a new scene, or a change edits cannot say.
   pickForm(text, { code, spec }) */
const WHOLE = /^\s*(?:please\s+)?(?:(?:a|an)\s+\w|new\b|start over|from scratch)|\b(?:make|turn|change|transform)\s+(?:it|this|that|the (?:scene|world|picture)|everything)\s+(?:in)?to\b|\b(?:make|turn|change)\s+(?:it|this|that)\s+(?:a|an)\b|\b(?:new scene|another scene|different scene|start over|from scratch|replace (?:it|everything|the scene)|scene (?:of|with|showing))\b/i;
const EDITY = /^\s*(?:please\s+|now\s+|and\s+|then\s+|also\s+)*(?:add|put|place|move|shift|remove|delete|erase|take (?:away|out)|get rid of|recolou?r|colou?r|paint|scale|resize|rotate|turn|grow|shrink|raise|lower|zoom|set|more|fewer|less|no\b|make\s+(?:the|all|every|each|it|them|that|this|those|these|everything)\b|change\s+(?:the|its)\b|give\s+(?:the|it)\b)|\b(?:bigger|larger|smaller|taller|shorter|darker|lighter|brighter|closer|farther|further away|foggy|foggier|fog)\b|^\s*(?:at\s+)?(?:night|day|daytime|sunset|dusk|dawn|snow|winter)\s*$/i;
export function pickForm(text, { code = '', spec = null } = {}) {
  const t = String(text || '');
  const built = !!code || !!(spec && Array.isArray(spec.objects) && spec.objects.length);
  if (!built || WHOLE.test(t) || FRESH.test(t)) return 'whole';
  if (STRONG.test(t)) return 'whole';                    // a game, input, a rule: that is new code, not an edit
  return EDITY.test(t) ? 'edits' : 'whole';
}

/* The demo as edits: no model, a few keywords, so streaming can be tried offline. */
export function demoEdits(text) {
  const t = ' ' + String(text).toLowerCase() + ' ', out = [];
  const n = (/\b(\d+)\b/.exec(t) || [0, 3])[1], thing = Object.keys(THINGS).concat(Object.keys(THING_ALIAS)).find(k => new RegExp('\\b' + k + 's?\\b').test(t));
  if (/\b(add|put|place|more)\b/.test(t) && thing) out.push(`add ${thing}${/\b(a|an|one)\b/.test(t) && !/\d/.test(t) ? '' : ' x' + n}`);
  if (/\b(remove|delete|no)\b/.test(t) && thing && !out.length) out.push(`remove ${thing}s`);
  if (/\b(night|dark|midnight)\b/.test(t)) out.push('set sky night'); else if (/\b(sunset|dusk|evening)\b/.test(t)) out.push('set sky sunset'); else if (/\b(day|daylight|sunny|morning)\b/.test(t)) out.push('set sky day');
  if (/\bno fog|clear\b/.test(t)) out.push('set fog 0'); else if (/\bfog|mist|haze\b/.test(t)) out.push('set fog 0.5');
  if (/\b(bigger|larger|huge)\b/.test(t)) out.push(`scale ${thing ? thing + 's' : 'all'} 1.4`); if (/\b(smaller|tiny)\b/.test(t)) out.push(`scale ${thing ? thing + 's' : 'all'} 0.7`);
  if (/\bsnow|winter\b/.test(t)) out.push('set ground snow'); if (/\bwater|flood|sea\b/.test(t) && !thing) out.push('set ground water');
  if (/\b(closer|zoom in)\b/.test(t)) out.push('cam closer'); if (/\b(farther|further|zoom out)\b/.test(t)) out.push('cam farther');
  for (const w in TINTS) if (new RegExp('\\b' + w + '\\b').test(t) && !/\bsky\b/.test(t)) out.push(`recolor ${thing ? thing + 's' : 'all'} ${TINTS[w]}`);
  if (!out.length) throw plain('The demo has no model behind it. As edits it only knows: add or remove a tree, house, tower, rock…; night, day, sunset, fog, bigger, smaller, snow, closer, farther, or a colour.');
  return out.join('\n');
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
/* What a request may write, by form: an edit answer is a few short lines, a whole answer is about as long as the scene
   it rewrites. The cap only stops an answer that runs away; it does not make a normal answer faster. */
export function tokenBudget(form, size, most) {
  const want = form === 'edits' ? 220 : Math.max(form === 'code' ? 700 : 600, 3 * size + 400);
  return Math.max(64, Math.min(most, Math.round(want)));
}
const STOPS = { edits: ['\nRequest:', '\nScene:', '\n\n\n'], json: ['\nRequest:', '\nExample'], code: ['\nRequest:', '\nExample '] };
/* The first values of a whole-scene answer that is still being written: sky, ground and camera come before "objects"
   in the format, so they can show early. Only complete values are taken. */
export function partialScene(text) {
  const s = String(text), end = s.search(/"objects"\s*:/), head = end < 0 ? s : s.slice(0, end), out = {};
  let m = /"sky"\s*:\s*"(#[0-9a-fA-F]{6})"/.exec(head); if (m) out.sky = m[1];
  for (const k of ['ground', 'camera']) { m = new RegExp('"' + k + '"\\s*:\\s*(\\{[^{}]*\\})').exec(head); if (m) { try { const v = JSON.parse(m[1]); if (v && typeof v === 'object') out[k] = v; } catch (e) { /* not whole yet */ } } }
  m = /"fog"\s*:\s*([0-9.]+)\s*[,}]/.exec(head); if (m) out.fog = Number(m[1]);
  return out;
}
export function createAgent({ normalize, builtins = {}, run = null, library = null, patch = false, show = null }) {
  let running = null, models = {};
  const keptNames = new Map();          // JSON of a scene's objects -> the names they were given, for the scenes of this visit
  const namesFor = spec => nameObjects(spec, keptNames.get(JSON.stringify(spec.objects || [])) || null);
  const keepNames = (spec, names) => { const k = JSON.stringify(spec.objects || []); keptNames.delete(k); keptNames.set(k, names); if (keptNames.size > 40) keptNames.delete(keptNames.keys().next().value); };
  /* Read a streamed answer (server-sent events, the OpenAI way). onText gets each piece of text as it comes. A server
     that ignores "stream" and answers with one JSON body is read as before. */
  async function postStream(base, key, body, signal, onText) {
    const headers = { 'Content-Type': 'application/json', Accept: 'text/event-stream' }; if (key) headers.Authorization = 'Bearer ' + key;
    let r;
    try { r = await fetch(base + '/chat/completions', { method: 'POST', headers, body: JSON.stringify(body), signal, cache: 'no-store', credentials: 'omit', referrerPolicy: 'no-referrer' }); }
    catch (e) { if (e.name === 'AbortError') throw e; throw plain(`No answer from ${base}. Is the language model running, and does it take requests from this page?`, { net: true }); }
    const type = (r.headers && r.headers.get && r.headers.get('content-type')) || '';
    if (!r.ok || !/event-stream/i.test(type) || !r.body || !r.body.getReader) return readWhole(r);
    const reader = r.body.getReader(), dec = new TextDecoder(), t0 = performance.now();
    const out = { choices: [{ message: { content: '' }, finish_reason: null }], usage: null, timing: null, model: '', streamed: true, pieces: 0, first_token_ms: null };
    let buf = '', reasoning = '';
    const event = data => {
      if (data === '[DONE]') return;
      let j; try { j = JSON.parse(data); } catch (e) { return; }
      if (j.error) throw plain('The language model stopped in the middle of its answer: ' + String(typeof j.error === 'string' ? j.error : j.error.message || 'an error').slice(0, 200), { midway: true });
      if (j.model) out.model = j.model; if (j.usage) out.usage = j.usage; if (j.timing || j.timings) out.timing = j.timing || j.timings;
      const ch = j.choices && j.choices[0]; if (!ch) return;
      if (ch.finish_reason) out.choices[0].finish_reason = ch.finish_reason;
      const d = ch.delta || ch.message || {}, piece = typeof d.content === 'string' ? d.content : '';
      if (d.reasoning_content || d.reasoning) reasoning += String(d.reasoning_content || d.reasoning);
      if (piece) { if (out.first_token_ms == null) out.first_token_ms = performance.now() - t0; out.pieces++; out.choices[0].message.content += piece; onText(piece, out); }
    };
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        for (let i; (i = buf.indexOf('\n')) >= 0;) { const line = buf.slice(0, i).replace(/\r$/, ''); buf = buf.slice(i + 1); if (line.startsWith('data:')) event(line.slice(5).trim()); }
      }
      if (buf.startsWith('data:')) event(buf.slice(5).trim());
    } catch (e) {
      try { Promise.resolve(reader.cancel()).catch(() => {}); } catch (e2) { /* closed already */ }
      if (e.name === 'AbortError' || e.midway) throw e;
      throw plain('The connection to the language model broke in the middle of its answer.', { midway: true, net: true });
    }
    if (reasoning) out.choices[0].message.reasoning_content = reasoning;
    return out;
  }
  async function readWhole(r) {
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
  async function post(base, key, body, signal) {
    const headers = { 'Content-Type': 'application/json' }; if (key) headers.Authorization = 'Bearer ' + key;      // a key never goes into an address
    let r;
    try { r = await fetch(base + '/chat/completions', { method: 'POST', headers, body: JSON.stringify(body), signal, cache: 'no-store', credentials: 'omit', referrerPolicy: 'no-referrer' }); }
    catch (e) { if (e.name === 'AbortError') throw e; throw plain(`No answer from ${base}. Is the language model running, and does it take requests from this page?`, { net: true }); }
    return readWhole(r);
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
  /* Busy (429) or still loading: ask again for a while (four times a second at first, then every second). The model server answers one request at a time,
     and a request this page gave up on can still be running there for a moment. */
  async function chat(target, messages, maxTokens, signal, json = true, o = {}) {
    for (const t0 = performance.now(); ;) {
      try { return await chatOnce(target, messages, maxTokens, signal, json, o); }
      catch (e) {
        if (!(e.status === 429 || (e.status === 503 && e.code === 'loading')) || performance.now() - t0 > BUSY_WAIT_MS) throw e;
        await sleep(performance.now() - t0 < 2500 ? 250 : 1000); if (signal.aborted) throw plain('', { name: 'AbortError' });      // quick at first: the request this one replaced is usually gone in a moment
      }
    }
  }
  /* o: { form: 'edits' | 'json' | 'code', stream, onText, grammar }. Edits are asked for with no randomness at all: the
     answer is a handful of words from a fixed list, and the same request should give the same lines. */
  async function chatOnce(target, messages, maxTokens, signal, json, o = {}) {
    const form = o.form || (json ? 'json' : 'code'), edits = form === 'edits';
    const body = { model: target.model, messages, temperature: edits ? 0 : 0.2, max_tokens: maxTokens, stream: !!o.stream, stop: STOPS[form] };
    if (o.stream) body.stream_options = { include_usage: true };
    const extras = { think: false, reasoning_effort: 'none', chat_template_kwargs: { enable_thinking: false }, top_k: edits ? 1 : 40 };
    if (json) extras.response_format = { type: 'json_object' };                  // not for code or edits: the answer is not JSON
    if (edits && o.grammar) extras.grammar = EDIT_GRAMMAR;                       // llama.cpp only, and only when asked for
    const send = b => o.stream ? postStream(target.base, target.key, b, signal, o.onText || (() => {})) : post(target.base, target.key, b, signal);
    let j;
    if (target.plain) j = await send(body);
    else try { j = await send({ ...body, ...extras }); }
      catch (e) { if (e.status !== 400 && e.status !== 422) throw e; target.plain = true; j = await send(body); }
    const ch = j.choices && j.choices[0] || {}, msg = ch.message || {};
    let content = typeof msg.content === 'string' ? msg.content : Array.isArray(msg.content) ? msg.content.map(p => p && p.text || '').join('') : '';
    if (!content.trim() && (msg.reasoning_content || msg.reasoning)) throw plain('The model used all its tokens thinking and gave no answer. Switch its thinking off, or raise the longest answer.', { raw: String(msg.reasoning_content || msg.reasoning) });
    return { content, cut: ch.finish_reason === 'length', usage: j.usage || {}, timing: j.timing || j.timings || null, model: j.model || target.model, streamed: !!j.streamed, pieces: j.pieces || 0, first_token_ms: j.first_token_ms ?? null };
  }
  const count = (stats, a) => {
    stats.model = a.model || stats.model; stats.prompt_tokens += a.usage.prompt_tokens || 0; stats.output_tokens += a.usage.completion_tokens || (a.timing && a.timing.predicted_n) || (a.streamed ? a.pieces : 0);
    const t = a.timing || {}; if (t.tokens_per_s || t.predicted_per_second) stats.tokens_per_s = t.tokens_per_s || t.predicted_per_second;
    if (t.cached_tokens != null || t.cache_n != null) stats.cached_tokens = t.cached_tokens ?? t.cache_n;
    if (a.first_token_ms != null && stats.first_token_ms == null) stats.first_token_ms = Math.round(a.first_token_ms);
    if (a.streamed) stats.streamed = true;
  };

  /* Edits. The scene goes out as a list (sceneListing, or codeListing for a code scene) and short lines come back.
     On a scene from a description each whole line is applied at once through show() (world.setSpec). On a code scene
     a change means running the whole code again in the sandbox (run()), which starts the scene over; so there the
     lines are collected while the answer streams and run together, once, when it ends. Only if that run fails are
     they run one at a time, to find and skip the line at fault. A line that cannot be used is skipped and reported;
     the lines that were applied stay, whatever happens later in the answer. */
  async function askEdits({ text, spec, code, base, model, key, maxTokens, stream, grammar, onApply, onProgress }, ctl, stats, out, t0) {
    const onCode = !!code;
    if (onCode && typeof run !== 'function') throw plain('Scenes as code are not set up on this page.');
    let curSpec = spec, names = onCode ? null : namesFor(spec || { objects: [] }), curCode = code, caption = '', chain = Promise.resolve(), plainLines = 0;
    const applied = [], skipped = [], notes = [];
    const gone = () => ctl.signal.aborted;
    const runOpts = () => ({ parts: library ? library.all() : {}, name: nameOf(caption || text), caption: caption || text });
    const done = line => {
      applied.push(line.slice(0, 160));
      const ms = Math.round(performance.now() - t0); if (stats.first_ms == null) stats.first_ms = ms; stats.last_ms = ms; stats.lines = applied.length;
      if (typeof onApply === 'function') onApply({ line, n: applied.length, ms, on: onCode ? 'code' : 'json', spec: onCode ? null : curSpec, code: onCode ? curCode : '' });
    };
    /* Code scene: the lines waiting for the one run at the end, and the code with all of them in it. */
    let pend = [], pendCode = code, pendCaption = '';
    const flushCode = async () => {
      const batch = pend; pend = [];
      if (!batch.length || gone()) return;
      const was = caption; if (pendCaption) caption = pendCaption;
      const ran = await run(pendCode, runOpts());
      if (gone() || (ran && ran.superseded)) return;
      if (ran && ran.ok) { curCode = pendCode; out.ran = ran; for (const b of batch) done(b.line); return; }
      caption = was;
      for (const b of batch) {                         // the batch did not run: one line at a time, as before
        if (gone()) return;
        try {
          const r = applyEditToCode(curCode, b.op), cap0 = caption;
          if (r.caption) caption = r.caption;
          const ran1 = await run(r.code, runOpts());
          if (gone() || (ran1 && ran1.superseded)) return;
          if (!ran1 || !ran1.ok) { caption = cap0; throw plain(String(ran1 && ran1.error || 'the code did not run').slice(0, 200), { skip: true }); }
          curCode = r.code; out.ran = ran1; done(b.line);
        } catch (e) {
          if (!e.skip) throw e;
          if (skipped.length < 12) skipped.push({ line: b.line.slice(0, 120), why: e.message });
        }
      }
      pendCode = curCode;                              // a run that fails leaves the scene before it on screen (the sandbox keeps it)
    };
    const one = async raw => {
      if (gone()) return;
      const line = String(raw).trim();
      let op = onCode && /^(?:K\.|const\s|let\s|[A-Za-z_$][\w$]*\.(?:at|move|size|grow|turn|color|remove|spin|bob|sway|pulse|orbit|still|glow|hide|show)\()/.test(line) ? { raw: line.replace(/;?\s*$/, ';') } : parseEdit(line);
      if (!op) return;
      if (op.skip) { plainLines++; if (skipped.length < 12) skipped.push({ line: line.slice(0, 120), why: op.skip }); return; }
      try {
        if (onCode) {
          const r = applyEditToCode(pendCode, op);
          if (r.caption) pendCaption = r.caption;
          pendCode = r.code; pend.push({ line, op });
          return;
        } else {
          const r = applyEdit(curSpec, names, op), n = normalize(r.spec);
          for (const x of n.notes) if (!notes.includes(x)) notes.push(x);
          curSpec = n.spec; names = n.spec.objects.length === r.names.length ? r.names : nameObjects(n.spec); keepNames(curSpec, names);
          if (r.did.includes('(')) notes.push(r.did.slice(r.did.indexOf('(') + 1, -1));
          if (typeof show === 'function') show(curSpec);
        }
      } catch (e) {
        if (!e.skip) throw e;
        if (skipped.length < 12) skipped.push({ line: line.slice(0, 120), why: e.message });
        return;
      }
      done(line);
    };
    const feed = lineFeed(), queue = lines => { for (const l of lines) chain = chain.then(() => one(l)); };
    const finish = async () => {
      await chain;
      if (onCode) await flushCode();
      if (gone()) throw plain('', { name: 'AbortError', applied: applied.length });
      const base0 = { applied, skipped, notes, caption: caption || (onCode ? '' : curSpec.caption || '') };
      if (!applied.length) return null;
      if (onCode) { const r = out.ran || {}; return { kind: 'edits', on: 'code', code: curCode, name: nameOf(caption || text), info: r.info || {}, keys: !!r.keys, pointer: !!r.pointer, parts: library ? library.pick([...new Set([...(r.used || []), ...Object.keys(r.defs || {})])]) : {}, ...base0, notes: [...notes, ...(r.notes || []), 'a scene made of code starts again when it is edited'] }; }
      return { kind: 'edits', on: 'json', spec: curSpec, names, ...base0 };
    };
    if (base === 'demo') {
      stats.model = 'demo'; stats.tries = 1;
      out.raw = demoEdits(text);
      for (const l of out.raw.split('\n')) { await sleep(stream ? 180 : 0); if (gone()) break; queue([l]); await chain; }
      const r = await finish(); if (!r) throw plain('The demo\'s edits did not fit this scene: ' + skipped.map(s => s.why).join('; ') + '.', { raw: out.raw });
      return r;
    }
    const target = { base, key, model: model || await firstModel(base, key, ctl.signal) };
    stats.model = target.model;
    const listing = onCode ? codeListing(code) : sceneListing(spec, names);
    const messages = [{ role: 'system', content: EDIT_PROMPT }, { role: 'user', content: 'Scene:\n' + listing + '\nRequest: ' + text }];
    let a = null, broke = '';
    const onText = (piece, so) => { queue(feed.push(piece)); if (typeof onProgress === 'function') onProgress({ tokens: so.pieces, seconds: (performance.now() - t0) / 1000, changes: applied.length, form: 'edits' }); };
    try { a = await chat(target, messages, tokenBudget('edits', 0, maxTokens), ctl.signal, false, { form: 'edits', stream, onText, grammar }); }
    catch (e) {
      out.raw = feed.text;
      if (e.name === 'AbortError') { await chain.catch(() => {}); e.applied = applied.length; throw e; }
      if (!e.midway) throw e;
      broke = e.message;                               // the answer broke off: what was whole and applied stays
    }
    stats.tries = 1;
    if (a) { out.raw = a.content; count(stats, a); if (!a.streamed) queue(feed.push(a.content)); }
    /* The last line has no line break after it. Cut off by the token limit or a broken connection, it may be half a
       line ("move tower.2 to 4"): it is left out. */
    const tail = feed.rest.trim();
    if (a && !a.cut) queue(feed.end()); else if (tail) skipped.push({ line: tail.slice(0, 120), why: a ? 'cut off by the token limit' : 'the answer broke off here' });
    const r = await finish();
    if (!r) {
      /* Not edits at all? A model that wrote a whole scene after all still gets used. */
      if (a && !onCode && /^\s*(```(json)?\s*)?\{/.test(a.content)) { try { const n = normalize(extractSpec(a.content)); if (n.spec.objects.length) return { kind: 'json', spec: n.spec, notes: n.notes }; } catch (e) { /* no */ } }
      throw plain(broke || ('The model\'s answer had no edit that could be used' + (skipped.length ? ': ' + skipped.slice(0, 3).map(s => `"${s.line.slice(0, 40)}" (${s.why})`).join('; ') : '') + '.'), { raw: out.raw, noEdits: !broke });
    }
    if (broke) r.broke = broke;
    if (a && a.cut) r.notes = [...r.notes, 'the answer was cut off by the token limit'];
    return r;
  }

  /* Code mode. The answer's code goes to run() (the sandbox), which says whether it compiled and ran. A failure goes
     back to the model once, with the error. Whatever fails, the scene on screen stays: the sandbox keeps the old one. */
  async function askCode({ text, spec, code, base, model, key, maxTokens, serverCap, stream, onProgress }, ctl, stats, out, t0) {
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
    /* The system message never changes, so the server's prefix cache holds it from one request to the next. What does
       change (the parts kept in this browser, the code, the request) comes after it, in the user message. */
    const system = codePrompt({ patch }), partsLine = library ? library.promptLine() : '';
    /* No code yet: the model gets the caption, and the description itself when it is short, to build the same picture. */
    const desc = !code && spec && Array.isArray(spec.objects) && spec.objects.length ? JSON.stringify(compactSpec(spec)) : '';
    const now = code ? 'Code now:\n' + code : 'Code now: none' + (spec && spec.caption ? '. The picture shows: ' + spec.caption : '') + (desc && desc.length <= 3000 ? '\nThe scene now, as a description (keep what it shows): ' + desc : '');
    const messages = [{ role: 'system', content: system }, { role: 'user', content: (partsLine ? 'Parts you can also call as K.name({...}): ' + partsLine + '\n\n' : '') + now + '\n\nRequest: ' + text }];
    const budget = tokenBudget('code', roughTokens(code), maxTokens);
    const onText = typeof onProgress === 'function' ? (piece, so) => onProgress({ tokens: so.pieces, seconds: (performance.now() - t0) / 1000, form: 'code' }) : null;
    /* What the model needs room for: the prompt, and an answer about as long as the code. Counted as for JSON, which
       is on the high side for code. Far too long is refused before asking; a little too long is said when it fails. */
    const need = roughTokens(system + partsLine + now + text) + Math.max(300, roughTokens(code));
    if (need > CODE_CONTEXT) throw plain(`This scene's code is too long for the model to edit: about ${Math.round(need / 100) * 100} tokens to read and write. Start a new scene, or change the code by hand (Export, edit, Import).`, { final: true });
    const big = need > SMALL_CONTEXT ? ` This scene is big for a small model's memory: about ${Math.round(need / 100) * 100} tokens to read and write. The model needs a context of 8192 tokens (Ollama often runs with 4096).` : '';
    for (let attempt = 1; attempt <= 2; attempt++) {
      const a = await chat(target, messages, budget, ctl.signal, false, { form: 'code', stream, onText });
      out.raw = a.content; stats.tries = attempt; count(stats, a);
      let why, sent = out.raw;
      try {
        if (a.cut) throw plain(`The answer was cut off at ${budget} tokens, so the code in it is not whole. Ask for something simpler, or ` + (serverCap && budget === maxTokens ? 'start the model server with a larger --llm-max-tokens.' : 'raise the longest answer.') + big, { raw: out.raw, final: true });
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
  async function ask({ text, spec, code = '', mode = 'json', base, model = '', key = '', maxTokens = 2000, serverCap = false, stream = false, grammar = false, onApply = null, onProgress = null, onPartial = null }) {
    if (running) running.abort();
    const ctl = running = new AbortController(), t0 = performance.now();
    const timer = setTimeout(() => { ctl.timedOut = true; ctl.abort(); }, TIMEOUT_MS);
    const stats = { seconds: 0, tries: 0, prompt_tokens: 0, output_tokens: 0, tokens_per_s: 0, model: model || '', mode: 'json', form: 'whole', first_ms: null, last_ms: null, first_token_ms: null, streamed: false };
    let raw = '';
    const done = () => { stats.seconds = (performance.now() - t0) / 1000; clearTimeout(timer); if (running === ctl) running = null; };
    const rate = () => { if (!stats.tokens_per_s && stats.output_tokens && stats.seconds > 0) stats.tokens_per_s = stats.output_tokens / stats.seconds; };
    try {
      /* Edits first, when the request changes what is there. In auto, an answer with no usable edit falls back to a
         whole answer: one more request, and said in the result. */
      const built = !!code || !!(spec && Array.isArray(spec.objects) && spec.objects.length);
      let fellBack = '';
      if (mode === 'edits' || (mode === 'auto' && pickForm(text, { code, spec }) === 'edits')) {
        if (!built) { if (mode === 'edits') throw plain('There is nothing to edit yet. Ask for a scene first, or set "Answer as" to Auto.'); }
        else {
          stats.form = 'edits'; stats.mode = code ? 'code' : 'json';
          const out = { raw: '' };
          let r = null;
          try { r = await askEdits({ text, spec, code, base, model, key, maxTokens, stream, grammar, onApply, onProgress }, ctl, stats, out, t0); }
          catch (e) {
            raw = out.raw;
            /* the demo knows more words as a whole answer than as edits: in auto it simply goes on to that */
            if (!(mode === 'auto' && (e.noEdits || (base === 'demo' && e.name !== 'AbortError')))) throw e;
            if (base !== 'demo') fellBack = 'the edit answer could not be used, so the whole scene was asked for';
          }
          if (r) { raw = out.raw; if (r.kind === 'json') stats.form = 'whole'; done(); rate(); return { ...r, raw, stats }; }
          stats.form = 'whole'; stats.first_ms = stats.last_ms = null;
        }
      }
      const fall = r => fellBack ? { ...r, notes: [...(r.notes || []), fellBack] } : r;
      let useCode = mode === 'code' || ((mode === 'auto' || mode === 'edits') && typeof run === 'function' && (code ? !(FRESH.test(text) && !DYNAMIC.test(text)) : mode === 'auto' && pickMode(text, { code, spec }) === 'code'));
      /* The demo in auto: words the code demo does not know go to the JSON demo, when there is no code scene to lose. */
      if (useCode && mode === 'auto' && base === 'demo' && !code) { try { demoCode(text, code); } catch (e) { useCode = false; } }
      if (useCode) {
        stats.mode = 'code';
        const out = { raw: '' };
        let r;
        try { r = await askCode({ text, spec, code, base, model, key, maxTokens, serverCap, stream, onProgress }, ctl, stats, out, t0); } finally { raw = out.raw; }
        if (r.kind === 'json') stats.mode = 'json';
        done(); rate();
        return fall({ ...r, raw, stats });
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
        const budget = tokenBudget('json', roughTokens(scene), maxTokens);
        for (let attempt = 1; attempt <= 2 && !value; attempt++) {
          /* While a whole scene is being written: how far it is, and its sky, ground and camera as soon as they are whole. */
          let sofar = '', shown = '';
          const onText = (piece, so) => {
            sofar += piece;
            if (typeof onProgress === 'function') onProgress({ tokens: so.pieces, seconds: (performance.now() - t0) / 1000, form: 'json' });
            if (typeof onPartial !== 'function' || attempt > 1) return;
            const part = partialScene(sofar), k = JSON.stringify(part);
            if (k !== shown && k !== '{}') { shown = k; if (stats.first_ms == null) stats.first_ms = Math.round(performance.now() - t0); onPartial(part); }
          };
          const a = await chat(target, messages, budget, ctl.signal, true, { form: 'json', stream, onText });
          raw = a.content; stats.tries = attempt; count(stats, a);
          try { value = extractSpec(raw); } catch (e) {
            /* Cut off by the token limit: asking again would be cut off again. Anything else gets one more try,
               with the model's own answer and what was wrong with it. */
            if (a.cut) throw plain(`The answer was cut off at ${budget} tokens, so the scene in it is not whole. Ask for something simpler, or ` +
              (serverCap && budget === maxTokens ? 'start the model server with a larger --llm-max-tokens.' : 'raise the longest answer.'), { raw });
            if (attempt === 2) throw plain(e.message + ' It was the second try.' + big, { raw });
            /* Only the start of the bad answer goes back: the whole of it would double the prompt. */
            messages.push({ role: 'assistant', content: raw.length > 300 ? raw.slice(0, 300) + ' …' : raw }, { role: 'user', content: 'That could not be used: ' + e.message + ' Answer again with the whole scene as one JSON object and nothing else.' });
          }
        }
      }
      const n = normalize(value);
      if (!n.spec.objects.length) throw plain('The scene in the answer has no usable objects.', { raw });
      done(); rate(); stats.last_ms = Math.round(stats.seconds * 1000);
      return fall({ kind: 'json', spec: n.spec, notes: n.notes, raw, stats });
    } catch (e) {
      done();
      if (e.name === 'AbortError' && ctl.timedOut) throw plain(`No answer after ${TIMEOUT_MS / 1000} seconds. The model may still be loading; try again.`, { raw });
      if (e.raw == null && raw) e.raw = raw;
      throw e;
    }
  }
  return { ask, abort() { if (running) running.abort(); }, get busy() { return !!running; } };
}
