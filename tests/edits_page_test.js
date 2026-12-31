// The scene agent's streamed edits in a real page: headless Chromium, the stream server with the mock engine on 8755,
// and a pretend language model that writes at a set rate on 8756 (tests/fake_llm_upstream.py, as llama-server).
// It measures what a person waits for: the time from Send to the first change on screen, and to the last.
//   node tests/edits_page_test.js [--rate 50] [--python <python with aiohttp>] [--playwright <folder with node_modules>]
// Prints one JSON object. Everything it starts it stops. No GPU, no model: the times are those of the pretend
// model's rate, not of a real one.
const path = require('path'), { spawn, execSync } = require('child_process');
const arg = (name, def) => { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : def; };
const ROOT = path.resolve(__dirname, '..'), RATE = arg('rate', '50'), PY = arg('python', process.env.PYTHON || 'python3');
const { chromium } = require(require.resolve('playwright', { paths: [arg('playwright', process.cwd()), process.cwd(), ROOT] }));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const run = (args, name) => spawn(PY, args, { cwd: ROOT, stdio: ['ignore', 'ignore', 'ignore'] });
const up = async url => { for (let i = 0; i < 80; i++) { try { execSync(`curl -sf -o /dev/null ${url}`); return; } catch (e) { await sleep(400); } } throw new Error(url + ' did not start'); };

(async () => {
  const res = { rate_pieces_per_s: Number(RATE), first_ms_of_the_pretend_model: 150 }, errs = [];
  const procs = [run(['tests/fake_llm_upstream.py', '--port', '8756', '--dialect', 'llamacpp', '--rate', RATE, '--first-ms', '150']),
    run(['-m', 'cosmos_stream.server', '--engine', 'mock', '--model', ROOT, '--taehv', ROOT, '--port', '8755', '--llm-url', 'http://127.0.0.1:8756/v1', '--llm-model', 'fake-stream'])];
  let browser;
  try {
    await up('http://127.0.0.1:8756/_seen'); await up('http://127.0.0.1:8755/health');
    browser = await chromium.launch({ args: ['--autoplay-policy=no-user-gesture-required', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
    const page = await (await browser.newContext({ viewport: { width: 1380, height: 900 } })).newPage();
    page.on('pageerror', e => errs.push('pageerror: ' + e.message));
    const status = async () => (await page.textContent('#agStatus')).trim();
    await page.goto('http://127.0.0.1:8755/'); await page.waitForFunction(() => !document.getElementById('btnStart').disabled, null, { timeout: 30000 });
    await page.selectOption('#source', 'world'); await page.waitForFunction(() => document.getElementById('agBook').options.length > 3, null, { timeout: 20000 });
    await page.selectOption('#sceneSel', 'custom'); await sleep(500);
    res.where = { choice: await page.inputValue('#agWhere'), hint: (await page.textContent('#agModelHint')).slice(0, 60) };

    /* Every setSpec and setCode is timed from the click on Send. */
    await page.evaluate(() => {
      window.__marks = []; window.__t0 = 0;
      const w = S.world, setSpec = w.setSpec.bind(w), setCode = w.setCode.bind(w);
      w.setSpec = spec => { const r = setSpec(spec); window.__marks.push({ ms: Math.round(performance.now() - window.__t0), kind: 'spec', objects: r.spec.objects.length, sky: r.spec.sky, fog: r.spec.fog }); return r; };
      w.setCode = async (code, o) => { const r = await setCode(code, o); window.__marks.push({ ms: Math.round(performance.now() - window.__t0), kind: 'code', ok: !!r.ok, error: r.error || '' }); return r; };
      document.getElementById('agSend').addEventListener('click', () => { window.__t0 = performance.now(); window.__marks.length = 0; }, true);
    });
    const ask = async (text, mode, ms = 30000) => {
      await page.selectOption('#agMode', mode); await page.fill('#agText', text); await page.click('#agSend');
      await page.waitForFunction(() => { const t = document.getElementById('agStatus').textContent; return /( in [\d.]+ s|kept\.|stay;)/.test(t) && !/thinking…|writing…/.test(t); }, null, { timeout: ms });
      const marks = await page.evaluate(() => window.__marks.slice());
      return { status: await status(), changes: marks.length, first_change_ms: marks.length ? marks[0].ms : null, last_change_ms: marks.length ? marks[marks.length - 1].ms : null, marks };
    };
    const scene = () => page.evaluate(() => ({ objects: S.world.spec.objects.length, sky: S.world.spec.sky, fog: S.world.spec.fog, caption: S.world.spec.caption || '', undo: AG.undo.length, kind: S.world.kind, scene_text: document.getElementById('scene').value }));

    /* 1. a scene from a description: edits, streamed */
    await page.selectOption('#agBook', 'b:forest'); await sleep(400);
    const before = await scene();
    const e1 = await ask('add trees and more fog at night', 'auto');
    const after = await scene();
    res.edits_streamed = { status: e1.status, changes: e1.changes, first_change_ms: e1.first_change_ms, last_change_ms: e1.last_change_ms, sky: after.sky, fog: after.fog, objects: [before.objects, after.objects], caption_to_prompt: after.scene_text };
    /* 2. Undo takes the whole request back, in one step */
    const undoBefore = after.undo; await page.click('#agUndo'); await sleep(300);
    const undone = await scene();
    res.undo = { undo_entries_for_one_request: undoBefore - before.undo, back_to: [undone.objects, undone.sky, undone.fog], was: [before.objects, before.sky, before.fog] };
    /* 3. the same request with streaming off: nothing shows before the whole answer is in */
    await page.uncheck('#agStream');
    const e2 = await ask('add trees and more fog at night', 'edits');
    res.edits_not_streamed = { status: e2.status, changes: e2.changes, first_change_ms: e2.first_change_ms, last_change_ms: e2.last_change_ms };
    await page.check('#agStream'); await page.click('#agUndo'); await sleep(200);
    /* 4. a whole description for the same wish, streamed: the old way, with early sky and ground */
    const e3 = await ask('add trees and more fog at night', 'json');
    res.whole_json_streamed = { status: e3.status, changes: e3.changes, first_change_ms: e3.first_change_ms, last_change_ms: e3.last_change_ms, objects_after: (await scene()).objects };
    await page.click('#agUndo'); await sleep(200);
    res.undo_after_whole = (await scene()).objects === before.objects;
    /* 5. a line the scene cannot take is skipped and said; the others apply */
    const e4 = await ask('nonsense and more fog', 'edits');
    res.bad_line = { status: e4.status, changes: e4.changes };
    /* 6. a newer request ends the one that is streaming */
    await page.selectOption('#agMode', 'edits'); await page.fill('#agText', 'add trees, a house, a tower, bigger, red, closer, more fog at night'); await page.click('#agSend');
    await page.waitForFunction(() => window.__marks.length >= 2, null, { timeout: 15000 });
    const midway = await page.evaluate(() => window.__marks.length);
    const e5 = await ask('more fog', 'edits');
    await sleep(1500);
    res.newer_request = { changes_of_the_old_one_when_the_new_one_was_sent: midway, new_status: e5.status, changes_after_it_finished: await page.evaluate(() => window.__marks.length), busy_retried: /change/.test(e5.status) };
    /* 7. a code scene: edits become kit calls, run by the sandbox (K.find, K.where) */
    await page.selectOption('#agBook', 'b:village'); await page.waitForFunction(() => S.world.kind === 'code', null, { timeout: 30000 }); await sleep(800);
    const e6 = await ask('make it night with more fog, add a tower and remove the sphere', 'auto', 40000);
    res.code_scene = { status: e6.status, changes: e6.changes, first_change_ms: e6.first_change_ms, last_change_ms: e6.last_change_ms, runs_ok: e6.marks.filter(m => m.ok).length,
      tail: await page.evaluate(() => S.world.code.split('\n').slice(-8, -1).filter(l => /K\.(sky|fog|find|tower)|= K\./.test(l))), kind: (await scene()).kind };
    /* K.find against what the code made: by kind, by index, all, a missing name */
    res.kit_find = await page.evaluate(async () => {
      const r = await S.world.setCode("K.ground('grass');\nK.scatter(4, 'tree', {area: 20});\nK.box({name: 'crate', at: [3, 0, 0]});\nK.find('trees').grow(2);\nK.find('tree.2').color('red');\nK.find('crate').at(K.where('tree.1')).move(1, 0, 0);\nK.find('dragons').remove();\nK.say(K.find('trees').length + ' ' + K.find('all').length + ' ' + K.where('crate').map(v => Math.round(v)).join(','));", {});
      return { ok: r.ok, error: r.error || '', notes: r.notes || [], shapes: r.info && r.info.shapes };
    });
    /* 8. where the model runs, as one choice */
    await page.evaluate(() => { document.getElementById('agModelBox').open = true; });
    await page.selectOption('#agWhere', 'ollama');
    res.where_local = { address: await page.inputValue('#agUrl'), hint: (await page.textContent('#agWhereHint')).slice(0, 80), model_hint: (await page.textContent('#agModelHint')).slice(0, 50) };
    await page.selectOption('#agWhere', 'demo');
    const e7 = await ask('add a tree and make it night', 'auto');
    res.demo_edits = { address: await page.inputValue('#agUrl'), status: e7.status, changes: e7.changes };
    await page.selectOption('#agWhere', 'server');
    res.where_back = await page.inputValue('#agUrl');
    res.upstream = JSON.parse(execSync('curl -s http://127.0.0.1:8756/_seen').toString()).map(e => ({ stream: e.body.stream, max_tokens: e.body.max_tokens, temperature: e.body.temperature, top_k: e.body.top_k, cache_prompt: e.body.cache_prompt, id_slot: e.body.id_slot,
      stop: (e.body.stop || []).length, json: !!e.body.response_format, system: (e.body.messages[0].content || '').slice(0, 24), end: e.end })).slice(1);
  } catch (e) { errs.push('test: ' + String(e && e.message || e).slice(0, 400)); }
  finally {
    res.page_errors = errs;
    if (browser) await browser.close();
    for (const p of procs) p.kill();
  }
  console.log(JSON.stringify(res, null, 1));
  process.exit(errs.length ? 1 : 0);
})();
