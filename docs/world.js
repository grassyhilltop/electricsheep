// A small, stable 3D world of primitives to drive the diffusion model instead of a camera.
// The engine keeps objects and geometry consistent; the model only has to restyle what it is shown.
//   const world = createWorld(canvas);  world.render(seconds);  world.depth = true|false (depth view instead of colour)
import * as THREE from './vendor/three.module.min.js';

export function createWorld(canvas, { width = 640, height = 352 } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setSize(width, height, false);
  renderer.shadowMap.enabled = true;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xbfd6ea);
  const camera = new THREE.PerspectiveCamera(55, width / height, 0.1, 60);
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
  const body = add(new THREE.CapsuleGeometry(0.3, 0.8, 6, 14), 0x7a3fa0, -1.9, 0.9, 0.4);
  const head = add(new THREE.SphereGeometry(0.24, 20, 14), 0xe8b890, -1.9, 1.75, 0.4);
  const arm = add(new THREE.CapsuleGeometry(0.08, 0.5, 4, 10), 0x7a3fa0, -1.5, 1.35, 0.4);

  const depthMat = new THREE.MeshDepthMaterial();
  const world = {
    depth: false, renderer, scene, camera,
    render(t) {
      const a = 0.35 * Math.sin(t * 0.5);                       // slow orbit
      camera.position.set(6.2 * Math.sin(a), 2.0 + 0.2 * Math.sin(t * 0.7), 6.2 * Math.cos(a));
      camera.lookAt(0, 1.0, -1.2);
      ball.position.y = 1.34 + Math.abs(Math.sin(t * 2.2)) * 0.9;  // bouncing ball
      cube.rotation.y = t * 0.8;
      arm.rotation.z = -0.9 + 0.7 * Math.sin(t * 3.0);          // waving arm
      arm.position.set(-1.5, 1.45 + 0.1 * Math.sin(t * 3.0), 0.4);
      head.rotation.y = 0.4 * Math.sin(t * 0.9);
      // The depth material spans the camera's near..far range as inverse depth. With the colour camera's 0.1..60 the
      // whole room would land in 2% of the brightness range, so the depth pass uses a range that hugs the scene.
      camera.near = world.depth ? 1.0 : 0.1; camera.far = world.depth ? 22 : 60; camera.updateProjectionMatrix();
      scene.overrideMaterial = world.depth ? depthMat : null;
      scene.background.set(world.depth ? 0x000000 : 0xbfd6ea);
      renderer.render(scene, camera);
    },
  };
  return world;
}
