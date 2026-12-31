// Time the scene agent against a real language model, without a browser: the page's own code (docs/scene_agent.js)
// asks the same ten requests as edit lines and as a whole scene, streamed, and this prints what a person would wait:
// time to the first applied change, time to the last, output tokens, tokens a second, lines applied and skipped.
//   node tests/edits_bench.mjs --base http://127.0.0.1:8790/llm/v1 [--token-file /content/esheep_token] [--model name]
//        [--forms edits,json] [--scene forest] [--no-stream] [--grammar] [--out result.json]
// --base is the stream server's door (/llm/v1) or a model server's own address (http://127.0.0.1:8091/v1,
// http://127.0.0.1:11434/v1). "First change" here is the moment the edit is applied to the scene's data; drawing it
// adds a few milliseconds in the page. The first request of each form is not counted in the medians (it fills the
// server's prompt cache). Needs Node 18 or newer. Not run against a real model yet.
import fs from 'node:fs';
import * as M from '../docs/scene_agent.js';
import { normalizeSpec } from '../docs/world.js';
import { BUILTIN_SPECS } from '../docs/scenes.js';

const arg = (name, def) => { const i = process.argv.indexOf('--' + name); return i > 0 ? (process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[i + 1] : true) : def; };
const base = String(arg('base', 'http://127.0.0.1:8790/llm/v1')).replace(/\/+$/, ''), model = arg('model', '') === true ? '' : arg('model', '');
const key = arg('token-file', '') ? fs.readFileSync(arg('token-file'), 'utf8').trim() : '';
const forms = String(arg('forms', 'edits,json')).split(','), stream = !arg('no-stream', false), grammar = !!arg('grammar', false);
const sceneName = arg('scene', 'forest'), scene = normalizeSpec(BUILTIN_SPECS[sceneName] || BUILTIN_SPECS.forest).spec;
const REQUESTS = ['make it night', 'add three palm trees near the middle', 'make the trees bigger', 'more fog', 'remove the fog and make the sky orange like a sunset', 'add a red house and a tower next to it',
  'paint the ground white like snow', 'move the camera closer and lower', 'add a moon high in the sky and make it spin slowly', 'fewer trees, and make them dark green'];
const median = a => { const s = a.filter(v => v != null).sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : null; };

const out = { base, scene: sceneName, stream, grammar, date: new Date().toISOString(), listing_chars: M.sceneListing(scene).length, json_chars: JSON.stringify(M.compactSpec(scene)).length, forms: {} };
for (const form of forms) {
  const agent = M.createAgent({ normalize: normalizeSpec, show: () => {} }), rows = [];
  for (const text of REQUESTS) {
    const row = { text };
    try {
      const r = await agent.ask({ text, spec: scene, base, model, key, mode: form, stream, grammar, maxTokens: 2000, onPartial: () => {} });      // onPartial: so the early sky of a whole answer counts as its first change
      const st = r.stats;
      Object.assign(row, { kind: r.kind, seconds: +st.seconds.toFixed(3), first_change_ms: st.first_ms, last_change_ms: st.last_ms, first_token_ms: st.first_token_ms, output_tokens: st.output_tokens, prompt_tokens: st.prompt_tokens,
        cached_tokens: st.cached_tokens ?? null, tokens_per_s: st.tokens_per_s ? +Number(st.tokens_per_s).toFixed(1) : null, tries: st.tries, applied: r.applied ? r.applied.length : null,
        skipped: r.skipped ? r.skipped.map(s => `${s.line} (${s.why})`) : null, notes: r.notes || [], objects: r.spec ? r.spec.objects.length : null, raw: String(r.raw || '').slice(0, 600) });
    } catch (e) { Object.assign(row, { error: String(e.message || e).slice(0, 300), raw: String(e.raw || '').slice(0, 600) }); }
    rows.push(row);
    console.error(`${form.padEnd(5)} ${row.error ? 'ERROR ' + row.error : `${row.seconds}s first ${row.first_change_ms}ms ${row.output_tokens} tok ${row.tokens_per_s}/s` + (row.applied != null ? ` applied ${row.applied} skipped ${row.skipped.length}` : '')}  · ${text}`);
  }
  const ok = rows.slice(1).filter(r => !r.error);
  out.forms[form] = { answered: rows.filter(r => !r.error).length, of: rows.length, fell_back_to_whole: rows.filter(r => form === 'edits' && r.kind === 'json').length,
    median_seconds: median(ok.map(r => r.seconds)), median_first_change_ms: median(ok.map(r => r.first_change_ms)), median_last_change_ms: median(ok.map(r => r.last_change_ms)), median_output_tokens: median(ok.map(r => r.output_tokens)),
    median_tokens_per_s: median(ok.map(r => r.tokens_per_s)), median_cached_tokens: median(ok.map(r => r.cached_tokens)), lines_applied: ok.reduce((n, r) => n + (r.applied || 0), 0), lines_skipped: ok.reduce((n, r) => n + (r.skipped ? r.skipped.length : 0), 0), rows };
}
const text = JSON.stringify(out, null, 1);
if (arg('out', '')) fs.writeFileSync(arg('out'), text);
console.log(JSON.stringify(Object.fromEntries(Object.entries(out.forms).map(([k, v]) => [k, Object.fromEntries(Object.entries(v).filter(([kk]) => kk !== 'rows'))])), null, 1));
