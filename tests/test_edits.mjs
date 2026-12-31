// The edit language of the scene agent (docs/scene_agent.js): parsing, applying to a scene from a description and to a
// code scene, the scene list the model reads, the choice between edits and a whole answer, and a streamed answer
// applied line by line. Runs in Node with a stand-in for fetch; no browser, no model.
//   node tests/test_edits.mjs
import * as M from '../docs/scene_agent.js';
import { normalizeSpec } from '../docs/world.js';

let fails = 0;
const eq = (name, got, want) => { const ok = JSON.stringify(got) === JSON.stringify(want); if (!ok) fails++; console.log(ok ? 'ok  ' : 'FAIL', name, ok ? '' : '\n   got  ' + JSON.stringify(got) + '\n   want ' + JSON.stringify(want)); };
const yes = (name, v, detail = '') => { if (!v) fails++; console.log(v ? 'ok  ' : 'FAIL', name, v ? '' : detail); };
const P = M.parseEdit;

/* ---- parsing: the lines of the task, and the ways a small model bends them ---- */
eq('add palm x3 near beach', P('add palm x3 near beach'), { verb: 'add', kind: 'palm', n: 3, near: { words: ['beach'], index: 0, all: false } });
eq('set sky', P('set sky #0b1026'), { verb: 'set', what: 'sky', color: '#0b1026' });
eq('set fog .3', P('set fog .3'), { verb: 'set', what: 'fog', value: 0.3 });
eq('move to', P('move tower.2 to 4 0 -3'), { verb: 'move', ref: { words: ['tower.2'], index: 0, all: false }, to: [4, 0, -3] });
eq('scale', P('scale trees 1.5'), { verb: 'scale', ref: { words: ['trees'], index: 0, all: false }, k: [1.5] });
eq('remove', P('remove box.1'), { verb: 'remove', ref: { words: ['box.1'], index: 0, all: false } });
eq('recolor', P('recolor towers #88aaff'), { verb: 'recolor', ref: { words: ['towers'], index: 0, all: false }, color: '#88aaff', shade: 0 });
eq('cam', P('cam orbit r=20 h=5'), { verb: 'cam', path: 'orbit', distance: 20, height: 5 });
eq('anim', P('anim lighthouse spin .5'), { verb: 'anim', ref: { words: ['lighthouse'], index: 0, all: false }, kind: 'spin', speed: 0.5, amount: undefined });
eq('caption', P('caption a harbour at night'), { verb: 'caption', text: 'a harbour at night' });
eq('leading dash, quotes, full stop', P('- "set fog 0.3".'), { verb: 'set', what: 'fog', value: 0.3 });
eq('leading number', P('2. remove the box.1;'), { verb: 'remove', ref: { words: ['box.1'], index: 0, all: false } });
eq('commas and brackets', P('move tower.2 to (4, 0, -3)'), { verb: 'move', ref: { words: ['tower.2'], index: 0, all: false }, to: [4, 0, -3] });
eq('extra words', P('add a red box at 1 0 2 please'), { verb: 'add', kind: 'box', n: 1, color: 'red', at: [1, 0, 2] });
eq('number first', P('add 5 trees'), { verb: 'add', kind: 'tree', n: 5 });
eq('add sun is a thing, not a colour', P('add sun'), { verb: 'add', kind: 'sun', n: 1 });
eq('add with a name', P('add house name cabin near tree.1'), { verb: 'add', kind: 'house', n: 1, name: 'cabin', near: { words: ['tree.1'], index: 0, all: false } });
eq('verb alias', P('delete all towers').verb, 'remove');
eq('bare sky', P('sky night'), { verb: 'set', what: 'sky', color: '#0b1026' });
eq('fog as a percentage', P('fog 30'), { verb: 'set', what: 'fog', value: 0.3 });
eq('ground kind', P('set ground water'), { verb: 'set', what: 'ground', kind: 'water' });
eq('ground colour', P('set the ground to snow'), { verb: 'set', what: 'ground', color: '#f2f5f7' });
eq('colon after the verb', P('caption: "a red barn"'), { verb: 'caption', text: 'a red barn' });
eq('r: 20', P('camera orbit r: 20, height 6'), { verb: 'cam', path: 'orbit', distance: 20, height: 6 });
eq('scale by word', P('scale moon.1 bigger').k, [1.5]);
eq('darker', P('recolor towers darker'), { verb: 'recolor', ref: { words: ['towers'], index: 0, all: false }, color: null, shade: -1 });
eq('tower 2 as an index', P('remove tower 2').ref, { words: ['tower'], index: 2, all: false });
eq('second tower', P('remove the second tower').ref, { words: ['tower'], index: 2, all: false });
eq('blank', P('   '), null);
eq('fence line', P('```'), null);
eq('done', P('Done.'), null);
yes('prose is skipped with a reason', !!P('Here are the edits you asked for').skip);
yes('unknown verb', /not an edit word/.test(P('explode tower.1').skip));
yes('move without numbers', !!P('move tower.1 to the left').skip);
yes('every verb of the prompt parses', M.EDIT_VERBS.every(v => M.EDIT_PROMPT.includes('\n' + v + ' ')));

/* ---- names and the list the model reads ---- */
const forest = normalizeSpec({ name: 'forest', caption: 'a dark forest at night under the moon', sky: '#0b1026', ground: { color: '#2f4a2c', kind: 'hills' }, fog: 0.3,
  objects: [{ shape: 'cylinder', color: '#6b4a2f', pos: [0, 0, 0], size: [0.6, 3, 0.6], repeat: { count: 30, layout: 'scatter', radius: 16, jitter: 0.6 }, group: [{ shape: 'sphere', color: '#2f6b3f', pos: [0, 2.5, 0], size: [4, 3.5, 4] }] },
    { shape: 'sphere', color: '#f5f3d7', pos: [-12, 18, -30], size: 4 }, { shape: 'box', color: '#8890a0', pos: [5, 0, 2], size: [2, 8, 2] }, { shape: 'box', color: '#8890a0', pos: [9, 0, 2], size: [2, 8, 2] }] }).spec;
const names = M.nameObjects(forest);
eq('names', names, ['tree.1', 'moon.1', 'tower.1', 'tower.2']);
const listing = M.sceneListing(forest, names);
eq('listing', listing.split('\n'), ['tree.1 tree x30 at 0 0 0 size 6 #2f6b3f', 'moon.1 moon at -12 18 -30 size 4 #f5f3d7', 'tower.1 tower at 5 0 2 size 8 #8890a0', 'tower.2 tower at 9 0 2 size 8 #8890a0',
  'world: sky #0b1026, ground hills #2f4a2c, fog 0.3, cam orbit r=18 h=5']);
yes('the list is much shorter than the JSON', listing.length < 0.6 * JSON.stringify(M.compactSpec(forest)).length, `${listing.length} against ${JSON.stringify(M.compactSpec(forest)).length}`);
eq('find by name', M.findObjects({ words: ['tower.2'], index: 0, all: false }, forest, names), [3]);
eq('find by kind', M.findObjects({ words: ['towers'], index: 0, all: false }, forest, names), [2, 3]);
eq('find by shape', M.findObjects({ words: ['boxes'], index: 0, all: false }, forest, names), [2, 3]);
eq('find the second', M.findObjects({ words: ['tower'], index: 2, all: false }, forest, names), [3]);
eq('find all', M.findObjects({ words: [], index: 0, all: true }, forest, names), [0, 1, 2, 3]);
eq('find nothing', M.findObjects({ words: ['dragon'], index: 0, all: false }, forest, names), []);

/* ---- applying to a scene from a description ---- */
const run = (spec, nm, lines) => { let s = spec, n = nm; const log = []; for (const l of lines) { try { const r = M.applyEdit(s, n, P(l)); s = normalizeSpec(r.spec).spec; n = r.names; log.push(r.did); } catch (e) { log.push('SKIP ' + e.message); } } return { s, n, log }; };
let r = run(forest, names, ['add house name cabin near tree.1', 'scale moon.1 1.5', 'set fog 0', 'caption a cabin in a dark forest under a big moon']);
eq('four edits', r.log, ['added cabin', 'scaled moon.1', 'set fog', 'caption']);
eq('names after an add', r.n, ['tree.1', 'moon.1', 'tower.1', 'tower.2', 'cabin']);
eq('the moon grew', r.s.objects[1].size, 6);
eq('fog and caption', [r.s.fog, r.s.caption], [0, 'a cabin in a dark forest under a big moon']);
eq('the cabin is a house beside the trees', [r.s.objects[4].shape, r.s.objects[4].group[0].shape, Math.hypot(r.s.objects[4].pos[0], r.s.objects[4].pos[2]) > 4], ['box', 'cone', true]);
yes('the input was left alone', forest.objects.length === 4 && forest.fog === 0.3);
r = run(forest, names, ['remove tower.1', 'move tower.2 to 4 0 -3', 'recolor trees #88aaff', 'count trees 12', 'turn tower.2 45', 'anim moon.1 bob 2']);
eq('names stay after a remove', r.n, ['tree.1', 'moon.1', 'tower.2']);
eq('moved', r.s.objects[2].pos, [4, 0, -3]);
eq('a tree is recoloured at its leaves', [r.s.objects[0].color, r.s.objects[0].group[0].color], ['#6b4a2f', '#88aaff']);
eq('count', r.s.objects[0].repeat.count, 12);
eq('turn and anim', [r.s.objects[2].rot, r.s.objects[1].anim], [[0, 45, 0], { kind: 'bob', speed: 2 }]);
r = run(forest, names, ['remove dragon.1', 'set sky sunset', 'cam still r=30 h=9', 'add palm x3', 'add ufo at 0 6 0', 'set ground water']);
yes('a line about nothing is skipped, the rest apply', /^SKIP there is no "dragon.1"/.test(r.log[0]) && r.s.sky === '#f6b26b' && r.s.camera.path === 'still' && r.s.camera.distance === 30);
eq('palms as one entry with copies', [r.n[4], r.s.objects[4].repeat.count], ['palm.1', 3]);
yes('an unknown thing is a box, and said', r.s.objects[5].shape === 'box' && /a box stands in/.test(r.log[4]) && r.n[5] === 'ufo.1');
eq('water', r.s.ground, { color: '#2f7fb0', kind: 'water' });
r = run(normalizeSpec({ objects: [{ shape: 'box' }] }).spec, null, ['scale all 2', 'recolor all red', 'remove all']);
eq('all', [r.log, r.s.objects.length], [['scaled box.1', 'recoloured box.1', 'removed box.1'], 0]);

/* ---- the same edits on a code scene ---- */
const CODE = "// a basket on a meadow\nK.sky('day'); K.ground('grass');\nK.scatter(7, 'tree', {area: 60});\nconst basket = K.box({size: [3, 1, 2], color: 'wood'});\nconst fish = K.scatter(22, i => K.fish({size: 1}), {area: 16});\nK.cam.orbit({r: 20});\nreturn (t, dt) => { basket.x += dt; };";
eq('names in code', M.codeNames(CODE), [{ name: 'basket', kind: 'box', n: 1 }, { name: 'fish', kind: 'fish', n: 22 }]);
eq('code listing', M.codeListing(CODE).split('\n'), ['basket box', 'fish fish x22', 'without a name: trees', 'world: sky day, ground grass, cam orbit']);
const C = l => M.editToCode(P(l), { names: new Set(['basket', 'fish']) }).line;
eq('code: move a variable', C('move basket to 4 0 -3'), 'basket.at(4, 0, -3);');
eq('code: scale by kind', C('scale trees 1.5'), "K.find('trees').grow(1.5);");
eq('code: by index', C('remove tree.2'), "K.find('tree.2').remove();");
eq('code: recolor', C('recolor fish #88aaff'), "fish.color('#88aaff');");
eq('code: sky fog cam', [C('set sky night'), C('set fog .3'), C('cam orbit r=20 h=5')], ["K.sky('#0b1026');", 'K.fog(0.3);', 'K.cam.orbit({r: 20, h: 5});']);
eq('code: add', C('add palm x3 near basket'), "const palm1 = K.scatter(3, () => K.palm({}), {r: 3.46, at: K.where(basket)});");
eq('code: add one with a name', C('add tower name lighthouse at 8 0 -2 size 12 white'), "const lighthouse = K.tower({color: 'white', h: 12, at: [8, 0, -2]});");
eq('code: anim', C('anim basket spin .5'), 'basket.spin(0.5);');
let threw = ''; try { C('count trees 5'); } catch (e) { threw = e.message; }
yes('code: count is refused in words', /add tree x5/.test(threw));
const edited = M.applyEditToCode(CODE, P('set sky night')).code;
yes('code: the line goes before the final return', edited.indexOf("K.sky('#0b1026');") > 0 && edited.indexOf("K.sky('#0b1026');") < edited.indexOf('return (t, dt)'));
eq('code: caption replaces line 1', M.applyEditToCode(CODE, P('caption a basket at night')).code.split('\n')[0], '// a basket at night');
new Function('K', edited.replace(/^return /m, 'return '));      // it is still JavaScript

/* ---- lines out of a stream ---- */
const f = M.lineFeed();
eq('pieces to lines', [f.push('set sk'), f.push('y night\nadd tr'), f.push('ee x3 | set fog'), f.push(' .2\n'), f.end()], [[], ['set sky night'], ['add tree x3 '], [' set fog .2'], []]);
const f2 = M.lineFeed();
eq('thinking never reaches the lines', [f2.push('<think>add box\nremove'), f2.push(' all\n</think>set fog 0'), f2.end()], [[], [], ['set fog 0']]);

/* ---- edits or a whole answer ---- */
const full = { spec: forest }, none = { spec: { objects: [] } };
for (const [t, want] of [['add three palms near the beach', 'edits'], ['make the moon bigger', 'edits'], ['remove the towers', 'edits'], ['make it darker', 'edits'], ['move the tower to the left', 'edits'], ['more fog', 'edits'],
  ['paint the trees red', 'edits'], ['night', 'edits'], ['make it a city at night', 'whole'], ['a beach at sunset', 'whole'], ['turn it into a desert', 'whole'], ['new scene of a harbour', 'whole'], ['a scene of a city', 'whole'],
  ['add a ball I move with the arrow keys', 'whole'], ['something calmer', 'whole']]) eq('form: ' + t, M.pickForm(t, full), want);
eq('form: nothing to edit yet', M.pickForm('add a tree', none), 'whole');
eq('form: a code scene', M.pickForm('make the basket red', { code: CODE }), 'edits');

/* ---- budgets and partial scenes ---- */
eq('budget', [M.tokenBudget('edits', 0, 2000), M.tokenBudget('json', 200, 2000), M.tokenBudget('json', 900, 2000), M.tokenBudget('edits', 0, 100)], [220, 1000, 2000, 100]);
eq('partial: sky only', M.partialScene('{"name":"x","caption":"the sky is \\"sky\\":","sky":"#0b1026","ground":{"color":"#2f4a'), { sky: '#0b1026' });
eq('partial: sky, ground, camera', M.partialScene('{"sky":"#0b1026","ground":{"color":"#2f4a2c","kind":"hills"},"fog":0.3,"camera":{"path":"dolly"},"objects":[{"sky":"#ffffff"'), { sky: '#0b1026', ground: { color: '#2f4a2c', kind: 'hills' }, camera: { path: 'dolly' }, fog: 0.3 });

/* ---- a streamed answer, applied as it arrives: a stand-in for fetch that sends server-sent events at a set rate ---- */
const sse = (text, { perToken = 20, breakAt = -1, usage = true, chars = 0 } = {}) => {
  const pieces = (chars ? text.match(new RegExp('[\\s\\S]{1,' + chars + '}', 'g')) : text.match(/\s*\S+/g)) || [];
  return new ReadableStream({ async start(c) {
    const enc = new TextEncoder(), put = o => c.enqueue(enc.encode('data: ' + (typeof o === 'string' ? o : JSON.stringify(o)) + '\n\n'));
    for (let i = 0; i < pieces.length; i++) {
      if (i === breakAt) { c.error(new Error('reset')); return; }
      await new Promise(res => setTimeout(res, perToken)); put({ choices: [{ index: 0, delta: { content: pieces[i] } }] });
    }
    put({ choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] });
    if (usage) put({ choices: [], usage: { prompt_tokens: 400, completion_tokens: pieces.length }, timing: { tokens_per_s: 50 } });
    put('[DONE]'); c.close();
  } });
};
const SEEN = [];
const fakeFetch = answer => async (url, init) => {
  const body = JSON.parse(init.body); SEEN.push(body);
  const a = typeof answer === 'function' ? answer(body) : answer;
  if (!body.stream) return new Response(JSON.stringify({ choices: [{ message: { content: a.text }, finish_reason: 'stop' }], usage: { prompt_tokens: 400, completion_tokens: 30 } }), { headers: { 'content-type': 'application/json' } });
  return new Response(sse(a.text, a), { headers: { 'content-type': 'text/event-stream' } });
};
const shown = [], applied = [];
const agent = M.createAgent({ normalize: normalizeSpec, show: s => shown.push({ at: performance.now(), s }) });
const ask = (text, fetchAs, extra = {}) => { globalThis.fetch = fakeFetch(fetchAs); shown.length = applied.length = 0; return agent.ask({ text, spec: forest, base: 'http://x/v1', model: 'm', mode: 'auto', stream: true, onApply: i => applied.push(i), ...extra }); };

let t0 = performance.now();
let a = await ask('add a cabin by the trees, make the moon bigger and take the fog away', { text: 'add house name cabin near tree.1\nscale moon.1 1.5\nset fog 0\ncaption a cabin in a dark forest under a big moon', perToken: 25 });
eq('stream: four edits applied', [a.kind, a.on, a.applied.length, a.skipped.length, shown.length], ['edits', 'json', 4, 0, 4]);
yes('stream: the first change shows long before the last', a.stats.first_ms < 0.6 * a.stats.last_ms && shown[0].at - t0 < 0.6 * (shown[3].at - t0), JSON.stringify(a.stats));
eq('stream: the scene at the end', [a.spec.objects.length, a.spec.fog, a.spec.caption], [5, 0, 'a cabin in a dark forest under a big moon']);
eq('stream: what was sent', [SEEN.at(-1).stream, SEEN.at(-1).temperature, SEEN.at(-1).top_k, SEEN.at(-1).max_tokens, SEEN.at(-1).response_format, SEEN.at(-1).messages[0].content === M.EDIT_PROMPT, SEEN.at(-1).messages[1].content.startsWith('Scene:\ntree.1 tree x30')], [true, 0, 1, 220, undefined, true, true]);
eq('stream: counted', [a.stats.form, a.stats.output_tokens > 10, a.stats.tokens_per_s, a.stats.streamed], ['edits', true, 50, true]);
/* the names given in one request are the names of the next */
a = await ask('remove the cabin', { text: 'remove cabin' }, { spec: a.spec });
eq('stream: a name from the last request still works', [a.applied, a.spec.objects.length], [['remove cabin'], 4]);

a = await ask('make the towers blue and move one', { text: 'Sure, here are the edits:\n- recolor towers blue\n- move tower.9 to 1 0 1\n- explode tower.1\nset fog 0.1' });
eq('stream: bad lines are skipped and reported, good ones stay', [a.applied.length, a.skipped.map(s => s.why)], [2, ['"sure" is not an edit word', 'there is no "tower.9" in the scene', '"explode" is not an edit word']]);

a = await ask('make the moon bigger', { text: 'scale moon.1 2\nset fog 0\nmove tower.1 to 4 0 2\ncaption x', breakAt: 7 });
yes('stream: a broken connection keeps what was applied and says so', a.applied.length === 2 && /broke/.test(a.broke) && shown.length === 2, JSON.stringify([a.applied, a.broke]));

/* nothing usable: in auto the whole scene is asked for next */
a = await ask('make the moon bigger', b => b.messages[0].content === M.EDIT_PROMPT ? { text: 'I cannot do that.' } : { text: '{"sky":"#101020","objects":[{"shape":"sphere","size":9}]}' });
eq('stream: no usable edit falls back to a whole scene', [a.kind, a.spec.objects.length, a.notes.at(-1), a.stats.form], ['json', 1, 'the edit answer could not be used, so the whole scene was asked for', 'whole']);
let err = ''; try { await ask('make the moon bigger', { text: 'I cannot do that.' }, { mode: 'edits' }); } catch (e) { err = e.message; }
yes('stream: with the form fixed to edits it is an error in words', /no edit that could be used/.test(err), err);

/* a newer request ends the older one mid-stream; what the older one applied stays */
globalThis.fetch = fakeFetch({ text: 'set fog 0\nset sky night\nscale moon.1 2\ncaption late', perToken: 40 }); shown.length = 0;
const old = agent.ask({ text: 'make it night', spec: forest, base: 'http://x/v1', model: 'm', mode: 'edits', stream: true }).catch(e => e);
await new Promise(res => setTimeout(res, 230));
globalThis.fetch = fakeFetch({ text: 'set fog 0.9' });
const newer = await agent.ask({ text: 'more fog', spec: forest, base: 'http://x/v1', model: 'm', mode: 'edits', stream: true });
const oldErr = await old;
yes('stream: a newer request aborts the older stream', oldErr.name === 'AbortError' && oldErr.applied >= 1 && newer.spec.fog === 0.9 && shown.at(-1).s.fog === 0.9, JSON.stringify([oldErr.name, oldErr.applied]));

/* whole JSON, streamed: progress, and sky / ground early */
const parts = [], prog = [];
globalThis.fetch = fakeFetch({ text: '{"name":"dusk","sky":"#30344f","ground":{"color":"#3a3a40","kind":"flat"},"objects":[{"shape":"box","size":[3, 8, 3]},{"shape":"sphere","size":2}]}', perToken: 8, chars: 4 });
a = await agent.ask({ text: 'a city at dusk', spec: forest, base: 'http://x/v1', model: 'm', mode: 'auto', stream: true, onPartial: p => parts.push(p), onProgress: p => prog.push(p.tokens) });
eq('whole JSON streamed: the scene', [a.kind, a.spec.objects.length, a.stats.form], ['json', 2, 'whole']);
yes('whole JSON streamed: sky first, then ground, before the end', parts.length >= 2 && parts[0].sky === '#30344f' && !parts[0].ground && parts.at(-1).ground.kind === 'flat' && a.stats.first_ms < a.stats.last_ms, JSON.stringify(parts));
yes('whole JSON streamed: progress counts up', prog.length > 3 && prog.at(-1) > prog[0]);
eq('whole JSON: what was sent', [SEEN.at(-1).response_format, SEEN.at(-1).temperature, SEEN.at(-1).max_tokens, SEEN.at(-1).messages[0].content === M.SYSTEM_PROMPT], [{ type: 'json_object' }, 0.2, M.tokenBudget('json', M.roughTokens(JSON.stringify(M.compactSpec(forest))), 2000), true]);

/* a server that does not stream still works */
a = await ask('take the fog away', { text: 'set fog 0\ncaption clear' }, { stream: false });
eq('not streamed', [a.applied.length, a.stats.streamed], [2, false]);

/* edits on a code scene: each line is run by the sandbox (here: a stand-in that refuses one line) */
const ran = [];
const codeAgent = M.createAgent({ normalize: normalizeSpec, run: async code => { ran.push(code); return /K\.find\('dragons'\)/.test(code) ? { ok: false, error: 'boom' } : { ok: true, notes: [], info: { shapes: 9 }, used: [], defs: {} }; } });
globalThis.fetch = fakeFetch({ text: "set sky night\nremove dragons\nmove basket to 2 0 2\nK.fog(0.2)\ncaption a basket at night" });
a = await codeAgent.ask({ text: 'make it night and move the basket', spec: forest, code: CODE, base: 'http://x/v1', model: 'm', mode: 'auto', stream: true });
eq('code scene: edits', [a.kind, a.on, a.applied.length, a.skipped.map(s => s.why), a.caption], ['edits', 'code', 4, ['boom'], 'a basket at night']);
yes('code scene: the code holds the edits before its return, and not the refused one', a.code.includes("K.sky('#0b1026');\nbasket.at(2, 0, 2);\nK.fog(0.2);\nreturn (t, dt)") && !a.code.includes('dragons') && a.code.startsWith('// a basket at night'), a.code);
yes('code scene: the prompt is the same as for a description', SEEN.at(-1).messages[0].content === M.EDIT_PROMPT && SEEN.at(-1).messages[1].content.startsWith('Scene:\nbasket box\nfish fish x22'));

/* the demo, as edits */
a = await agent.ask({ text: 'add trees and make it night with fog', spec: forest, base: 'demo', mode: 'auto', stream: true });
eq('demo edits', a.applied, ['add tree x3', 'set sky night', 'set fog 0.5']);
a = await M.createAgent({ normalize: normalizeSpec, builtins: { city: { name: 'city', objects: [{ shape: 'box' }] } } }).ask({ text: 'more of them', spec: forest, base: 'demo', mode: 'auto' });
eq('demo: a word only the whole-answer demo knows still works in auto', [a.kind, a.spec.objects[0].repeat.count], ['json', 48]);

/* the prompt prefix does not change from one request to the next */
const sys = SEEN.filter(b => b.messages[0].content === M.EDIT_PROMPT).map(b => b.messages[0].content);
yes('the system message is byte for byte the same every time', sys.length > 5 && sys.every(x => x === sys[0]));

console.log(fails ? `\n${fails} FAILED` : '\nall passed');
process.exit(fails ? 1 : 0);
