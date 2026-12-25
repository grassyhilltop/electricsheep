// Small, stable 3D worlds of primitives to drive the diffusion model instead of a camera.
// The engine keeps objects and geometry consistent; the model only has to restyle what it is shown.
//   const world = createWorld(canvas);  world.render(seconds);  world.depth = true|false (depth view instead of colour)
//   world.scenes (names);  world.setScene(name);  world.audio = { level, bass, mid, treble, beat, beatCount, hue, pitchConfidence }
// "room" is a fixed room with a few moving things. The other scenes are abstract and follow world.audio; with no
// sound they still move slowly, so each works as a source by itself.
import * as THREE from './vendor/three.module.min.js';

const TAU = Math.PI * 2;
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
// Move part of the way to a target, by the same amount per second whatever the frame rate. Everything a sound drives
// goes through this, so a beat swells and fades instead of flashing.
const ease = (cur, to, rate, dt) => cur + (to - cur) * (1 - Math.exp(-rate * dt));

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

  const builders = { room: buildRoom, orbs: buildOrbs, tunnel: buildTunnel, bars: buildBars, ribbons: buildRibbons, kaleido: buildKaleido };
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
    render(t) {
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
      camera.near = world.depth ? cur.near : 0.1; camera.far = world.depth ? cur.far : 60; camera.updateProjectionMatrix();
      scene.overrideMaterial = world.depth ? depthMat : null;
      scene.background = world.depth ? black : (cur.bg.isColor ? cur.bg : bg.set(cur.bg));
      renderer.render(scene, camera);
    },
  };
  world.setScene('room');
  return world;
}
