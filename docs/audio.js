// Listens to sound and turns it into a few slow numbers a picture can follow: loudness, three bands, beats, pitch.
// All of it runs in this page. No sound is recorded or sent anywhere.
//   const audio = createAudio();  await audio.start('mic' | 'tab' | 'file', { deviceId, element });
//   const s = audio.update();     // once per animation frame; s is audio.state
//   audio.stop();                 // start() gives null when stop() or a newer start() overtook it
// Tested with generated sound through Chromium's fake microphone only, not with real music or a real room.

export const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const N = 2048;                         // samples per look: 43 ms at 48 kHz, 23 Hz per bin
const BANDS = { bass: [30, 200], mid: [200, 2000], treble: [2000, 8000] };
const SPECTRUM = 16;                    // bars for a spectrum display, 40 Hz to 12 kHz on a log scale

/* Pitch by the McLeod method: how well the wave matches itself shifted by one period. Returns the frequency and a
   clarity from 0 to 1. It may answer an octave low for high notes; the colour only uses the note name, so that is fine. */
function pitchOf(x, rate, nsdf, lo = 80, hi = 2500) {
  const W = 1024, tMin = Math.max(2, Math.floor(rate / hi)), tMax = Math.min(N - W - 2, Math.ceil(rate / lo));
  let e0 = 0, eT = 0;
  for (let i = 0; i < W; i++) e0 += x[i] * x[i];
  if (e0 / W < 1e-6) return { hz: 0, clarity: 0 };                      // too quiet to say
  for (let i = tMin - 1; i < tMin - 1 + W; i++) eT += x[i] * x[i];
  for (let t = tMin - 1; t <= tMax + 1; t++) {
    let r = 0;
    for (let i = 0; i < W; i++) r += x[i] * x[i + t];
    nsdf[t] = 2 * r / (e0 + eT + 1e-12);
    eT += x[t + W] * x[t + W] - x[t] * x[t];
  }
  // The highest point of each positive stretch after the first dip below zero; then the first one close to the best.
  const peaks = []; let seenNeg = false, top = -1;
  for (let t = tMin; t <= tMax; t++) {
    if (nsdf[t] < 0) { seenNeg = true; if (top > 0) peaks.push(top); top = -1; continue; }
    if (seenNeg && nsdf[t] > nsdf[t - 1] && nsdf[t] >= nsdf[t + 1] && (top < 0 || nsdf[t] > nsdf[top])) top = t;
  }
  if (top > 0) peaks.push(top);
  let best = 0; for (const t of peaks) best = Math.max(best, nsdf[t]);
  if (best < 0.3) return { hz: 0, clarity: best };
  const t = peaks.find(p => nsdf[p] >= 0.9 * best), a = nsdf[t - 1], b = nsdf[t], c = nsdf[t + 1];
  const d = (a - 2 * b + c) ? 0.5 * (a - c) / (a - 2 * b + c) : 0;      // parabola through three points: sub-sample period
  return { hz: rate / (t + d), clarity: clamp(b - 0.25 * (a - c) * d) };
}

export function createAudio() {
  let ctx = null, an = null, anPitch = null, hp = null, node = null, stream = null, kind = '', last = 0, tick = 0, gen = 0;
  const elNodes = new WeakMap();       // an <audio> element can be wired to a context only once
  const time = new Float32Array(N), ptime = new Float32Array(N), freq = new Float32Array(N / 2), mag = new Float32Array(N / 2);
  const prev = new Float32Array(N / 2), nsdf = new Float32Array(N), flux = new Float32Array(64);
  /* Slow auto-gain: each value is divided by its own recent peak, which fades over about 12 s. Quiet and loud music
     both use the whole range, and a loud passage after a quiet one still reads as loud for a while. */
  const gains = {}, gain = (key, v, dt, floor) => { const pk = Math.max(v, (gains[key] || 0) * Math.exp(-dt / 12), floor); gains[key] = pk; return Math.min(1, v / pk); };
  const follow = (cur, to, dt) => cur + (to - cur) * (1 - Math.exp(-dt / (to > cur ? 0.03 : 0.2)));   // rise fast, fall slowly
  let fluxI = 0, lastBeat = 0, gaps = [], pcPrev = -1, hx = 1, hy = 0;
  const s = { on: false, level: 0, bass: 0, mid: 0, treble: 0, beat: 0, beatCount: 0, bpm: 0, hue: 0, pitchHz: 0, pitchConfidence: 0,
    note: '', spectrum: new Float32Array(SPECTRUM) };

  function stop() {
    s.on = false; gen++;               // a start that is still waiting for the browser gives up when it comes back
    if (node && an) { try { node.disconnect(an); } catch (e) {} try { node.disconnect(hp); } catch (e) {} }
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    node = null; kind = '';
    Object.assign(s, { level: 0, bass: 0, mid: 0, treble: 0, beat: 0, pitchConfidence: 0, pitchHz: 0, note: '' }); s.spectrum.fill(0);
  }

  async function start(what, { deviceId = '', element = null, onended = null } = {}) {
    stop();
    /* The browser may take long to answer (a permission prompt). If stop() or another start() ran meanwhile, this
       call lost: it closes what it was given and returns null, so no stream is left open without an owner. */
    const my = gen, lost = st => { if (my === gen) return false; if (st) st.getTracks().forEach(t => t.stop()); return true; };
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) throw new Error('This browser has no Web Audio.');
    if (!ctx) {
      ctx = new AC();
      an = ctx.createAnalyser(); an.fftSize = N; an.smoothingTimeConstant = 0;       // smoothing is done here, where beats need the raw frames
      /* Pitch is read after a high-pass, so that a bass line or a kick drum does not win over a whistle or a violin. */
      hp = ctx.createBiquadFilter(); hp.type = 'highpass'; hp.frequency.value = 120;
      anPitch = ctx.createAnalyser(); anPitch.fftSize = N; hp.connect(anPitch);
    }
    if (ctx.state !== 'running') await ctx.resume();
    if (lost()) return null;
    let got = null;
    if (what === 'file') {
      node = elNodes.get(element);
      if (!node) { node = ctx.createMediaElementSource(element); elNodes.set(element, node); node.connect(ctx.destination); }   // a file is also heard
    } else {
      const audio = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };    // music, not a phone call
      if (what === 'tab') {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) throw new Error('This browser cannot share tab or system audio.');
        /* The browser only gives sound together with a picture. The picture is asked for small and slow and never used.
           Its track is kept open: whether stopping it also ends the sound differs between browsers (not tested). */
        got = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 1, width: 320 }, audio: { ...audio, suppressLocalAudioPlayback: false }, systemAudio: 'include' });
        if (lost(got)) return null;
        if (!got.getAudioTracks().length) { got.getTracks().forEach(t => t.stop()); throw new Error('NOAUDIO'); }
      } else {
        got = await navigator.mediaDevices.getUserMedia({ audio: deviceId ? { ...audio, deviceId: { exact: deviceId } } : audio, video: false });
        if (lost(got)) return null;
      }
      stream = got;
      const tr = stream.getAudioTracks()[0];
      if (onended) tr.addEventListener('ended', onended);
      node = ctx.createMediaStreamSource(stream);       // to the analysers only, never to the speakers: no feedback loop
    }
    node.connect(an); node.connect(hp);
    kind = what; last = 0; fluxI = 0; flux.fill(0); prev.fill(0); gaps = []; s.on = true;
    return s;
  }

  function update(now = performance.now()) {
    if (!s.on) return s;
    const dt = last ? clamp((now - last) / 1000, 0.001, 0.1) : 0.016; last = now;
    const rate = ctx.sampleRate, hz = rate / N;
    an.getFloatTimeDomainData(time); an.getFloatFrequencyData(freq);
    let sq = 0; for (let i = 0; i < N; i++) sq += time[i] * time[i];
    const rms = Math.sqrt(sq / N), silent = rms < 0.0005;
    const top = Math.min(N / 2 - 1, Math.ceil(12000 / hz));
    for (let i = 1; i <= top; i++) mag[i] = freq[i] > -140 ? Math.pow(10, freq[i] / 20) : 0;      // decibels to amplitude
    const band = (lo, hi) => { const a = Math.max(1, Math.round(lo / hz)), b = Math.min(top, Math.round(hi / hz)); let e = 0; for (let i = a; i <= b; i++) e += mag[i] * mag[i]; return Math.sqrt(e / Math.max(1, b - a + 1)); };

    s.level = follow(s.level, silent ? 0 : gain('level', rms, dt, 0.01), dt);
    for (const k in BANDS) s[k] = follow(s[k], silent ? 0 : gain(k, band(BANDS[k][0], BANDS[k][1]), dt, 0.0005), dt);
    for (let j = 0; j < SPECTRUM; j++) {
      const lo = 40 * Math.pow(300, j / SPECTRUM), hi = 40 * Math.pow(300, (j + 1) / SPECTRUM);
      s.spectrum[j] = follow(s.spectrum[j], silent ? 0 : gain('s' + j, band(lo, hi), dt, 0.0005), dt);
    }

    /* Beats: how much the bass grew since the last frame, against what is usual for the last second. A beat needs a
       jump well above the usual, and at least a quarter of a second since the last one (240 beats a minute at most). */
    const b0 = Math.max(1, Math.round(30 / hz)), b1 = Math.round(180 / hz);
    let f = 0; for (let i = b0; i <= b1; i++) { f += Math.max(0, mag[i] - prev[i]); prev[i] = mag[i]; }
    f = silent ? 0 : gain('flux', f, dt, 0.002);
    let mean = 0, sd = 0; for (let i = 0; i < flux.length; i++) mean += flux[i]; mean /= flux.length;
    for (let i = 0; i < flux.length; i++) sd += (flux[i] - mean) ** 2; sd = Math.sqrt(sd / flux.length);
    flux[fluxI++ % flux.length] = f;
    s.beat *= Math.exp(-dt / 0.22);
    if (f > 0.25 && f > mean + 2 * sd && now - lastBeat > 260) {
      const gap = now - lastBeat; lastBeat = now; s.beat = 1; s.beatCount++;
      if (gap < 1500) { gaps.push(gap); if (gaps.length > 12) gaps.shift(); } else gaps = [];
      if (gaps.length >= 4) { const m = gaps.slice().sort((a, b) => a - b)[gaps.length >> 1]; s.bpm = Math.round(60000 / m); }
    }
    if (now - lastBeat > 4000) { s.bpm = 0; gaps = []; }

    /* Pitch on every second frame (it is the costly part). The hue only moves when two readings in a row agree on the
       note, so a noisy passage holds the colour instead of flickering through all of them. */
    if (++tick % 2 === 0) {
      anPitch.getFloatTimeDomainData(ptime);
      const p = silent ? { hz: 0, clarity: 0 } : pitchOf(ptime, rate, nsdf);
      s.pitchConfidence += (p.clarity - s.pitchConfidence) * (1 - Math.exp(-2 * dt / 0.12));
      if (s.pitchConfidence < 0.2) { s.pitchHz = 0; s.note = ''; }      // silence or noise: no note, so nothing keeps showing the last one
      if (p.hz && p.clarity > 0.55) {
        const oct = Math.log2(p.hz / 261.626), pc = (oct - Math.floor(oct)) * 12;         // 0 = C … 11.99 = just below the next C
        const apart = Math.abs(((pc - pcPrev + 18) % 12) - 6);
        if (pcPrev >= 0 && apart < 1) {
          const ang = pc / 12 * 2 * Math.PI, k = 1 - Math.exp(-2 * dt * p.clarity / 0.12);
          hx += (Math.cos(ang) - hx) * k; hy += (Math.sin(ang) - hy) * k;                 // averaged on the colour wheel, so 359 and 1 meet
          s.hue = (Math.atan2(hy, hx) * 180 / Math.PI + 360) % 360;                       // one octave is once round the wheel; C is red
          s.pitchHz = p.hz;
          const midi = Math.round(69 + 12 * Math.log2(p.hz / 440)); s.note = NOTE_NAMES[((midi % 12) + 12) % 12] + (Math.floor(midi / 12) - 1);
        }
        pcPrev = pc;
      } else pcPrev = -1;
    }
    return s;
  }

  return { state: s, start, stop, update, get kind() { return kind; }, get context() { return ctx; } };
}
