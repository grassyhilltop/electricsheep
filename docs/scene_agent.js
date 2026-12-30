// The scene agent: a request in plain words goes to a language model, and a new scene spec comes back.
// The model never writes code that runs here. It writes a small JSON description (see normalizeSpec in world.js);
// this file pulls the JSON out of whatever the model said, repairs the usual small mistakes, and hands it on.
// The model is reached the way OpenAI's chat completions are: POST <base>/chat/completions. Ollama, llama.cpp,
// LM Studio and NVIDIA NIM all speak that. The address "demo" answers from a few keywords with no model at all.
//   const agent = createAgent({ normalize: normalizeSpec, builtins: BUILTIN_SPECS });
//   const r = await agent.ask({ text, spec, base, model, key, maxTokens });   // { spec, notes, raw, stats }; throws an Error in plain words
// Tested with a stand-in endpoint only, not with a real language model.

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
export function createAgent({ normalize, builtins = {} }) {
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
  async function chat(target, messages, maxTokens, signal) {
    for (const t0 = performance.now(); ;) {
      try { return await chatOnce(target, messages, maxTokens, signal); }
      catch (e) {
        if (!(e.status === 429 || (e.status === 503 && e.code === 'loading')) || performance.now() - t0 > BUSY_WAIT_MS) throw e;
        await sleep(1000); if (signal.aborted) throw plain('', { name: 'AbortError' });
      }
    }
  }
  async function chatOnce(target, messages, maxTokens, signal) {
    const body = { model: target.model, messages, temperature: 0.2, max_tokens: maxTokens, stream: false };
    const extras = { response_format: { type: 'json_object' }, think: false, reasoning_effort: 'none', chat_template_kwargs: { enable_thinking: false } };
    let j;
    if (target.plain) j = await post(target.base, target.key, body, signal);
    else try { j = await post(target.base, target.key, { ...body, ...extras }, signal); }
      catch (e) { if (e.status !== 400 && e.status !== 422) throw e; target.plain = true; j = await post(target.base, target.key, body, signal); }
    const ch = j.choices && j.choices[0] || {}, msg = ch.message || {};
    let content = typeof msg.content === 'string' ? msg.content : Array.isArray(msg.content) ? msg.content.map(p => p && p.text || '').join('') : '';
    if (!content.trim() && (msg.reasoning_content || msg.reasoning)) throw plain('The model used all its tokens thinking and gave no answer. Switch its thinking off, or raise the longest answer.', { raw: String(msg.reasoning_content || msg.reasoning) });
    return { content, cut: ch.finish_reason === 'length', usage: j.usage || {}, timing: j.timing || j.timings || null, model: j.model || target.model };
  }

  /* text: the request; spec: the scene now (normalised). Returns { spec, notes, raw, stats }.
     A newer ask() ends an older one: the older promise rejects with name "AbortError". */
  async function ask({ text, spec, base, model = '', key = '', maxTokens = 2000, serverCap = false }) {
    if (running) running.abort();
    const ctl = running = new AbortController(), t0 = performance.now();
    const timer = setTimeout(() => { ctl.timedOut = true; ctl.abort(); }, TIMEOUT_MS);
    const stats = { seconds: 0, tries: 0, prompt_tokens: 0, output_tokens: 0, tokens_per_s: 0, model: model || '' };
    let raw = '';
    const done = () => { stats.seconds = (performance.now() - t0) / 1000; clearTimeout(timer); if (running === ctl) running = null; };
    try {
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
      done();
      if (!stats.tokens_per_s && stats.output_tokens && stats.seconds > 0) stats.tokens_per_s = stats.output_tokens / stats.seconds;
      return { spec: n.spec, notes: n.notes, raw, stats };
    } catch (e) {
      done();
      if (e.name === 'AbortError' && ctl.timedOut) throw plain(`No answer after ${TIMEOUT_MS / 1000} seconds. The model may still be loading; try again.`, { raw });
      if (e.raw == null && raw) e.raw = raw;
      throw e;
    }
  }
  return { ask, abort() { if (running) running.abort(); }, get busy() { return !!running; } };
}
